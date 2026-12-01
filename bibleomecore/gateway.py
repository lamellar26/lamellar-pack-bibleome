"""Three-Layer Gateway Localization Engine (Layer 1 Original + Layer 2 English OIA -> Layer 3 Target OIA).

Architecture:
- Layer 1 (Source of Truth): Original Hebrew WLC / Greek OpenGNT + morphology + Strong's + b/c/v coordinates.
- Layer 2 (Gateway Exegesis): Deep verified English OIA anchored to Layer 1 coordinates & Strong's.
- Layer 3 (Localized OIA): Schema-aware, scripture-aligned target language OIA (e.g. zh-HK aligned to CUT),
  deterministically locking every b/c/v citation, Strong's ID, original Hebrew/Greek token, and enum ID
  from Layers 1+2 before running the full 5-gate verification suite.
"""

from __future__ import annotations

import copy
import json
import os
import re
import time
import urllib.request
from typing import Any, Callable

from .checker import (
    ORIG_TOKEN_RE,
    _iter_prose_strings,
    _token_in_glossary,
    autofill_missing_glossary,
    build_repair_whitelist_hint,
    check_oia_json,
    extract_json_object,
    norm_orig,
)

MAX_GLOSSARY_BASE = 14
MAX_UNCITED_GLOSSARY = 6

LATIN_TRANSLIT_RE = re.compile(
    r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF][A-Za-z\u00C0-\u024F\u1E00-\u1EFF'’ʼ`-]{1,}"
)
PAREN_TRANSLIT_RE = re.compile(
    r"[（(]\s*[A-Za-z\u00C0-\u024F\u1E00-\u1EFF][A-Za-z\u00C0-\u024F\u1E00-\u1EFF'’ʼ`\s,;/\-]{1,40}\s*[）)]"
)
ALLOWED_PROSE_LATIN = {
    "OIA", "WLC", "LXX", "MT", "OT", "NT",
    "KJV", "WEB", "YLT", "ASV", "CUT", "CUNP", "NIV", "ESV", "NASB", "NRSV", "NET", "BBE",
}
_STRUCTURAL_SKIP_KEYS = {
    "strong", "tradition", "kind", "basis", "principle_type", "trans", "rendering", "orig", "question",
}


def default_llm_call(
    messages: list[dict[str, str]],
    *,
    api_url: str | None = None,
    model: str | None = None,
    timeout: int = 360,
) -> str:
    """Call an Ollama native /api/chat endpoint (think=False, format='json') or OpenAI-compatible /v1/chat/completions."""
    url = api_url or os.environ.get("BIBLEOME_GATEWAY_URL", "http://127.0.0.1:11434/api/chat")
    mdl = model or os.environ.get("BIBLEOME_GATEWAY_MODEL", "gemma3:27b")
    is_openai = url.rstrip("/").endswith("/chat/completions")
    if is_openai:
        payload: dict[str, Any] = {
            "model": mdl,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 8192,
            "stream": False,
        }
    else:
        payload = {
            "model": mdl,
            "messages": messages,
            "think": False,
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 8192},
        }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    if is_openai:
        msg = (res.get("choices") or [{}])[0].get("message") or {}
    else:
        msg = res.get("message") or {}
    return str(msg.get("content") or "").strip()


def strip_api_labels(oia: dict[str, Any]) -> dict[str, Any]:
    """Remove read-only display labels added by GET /api/passage/{id}/ai (basis_label, kind_label, tradition_label)."""
    out = copy.deepcopy(oia)
    for seg in (out.get("segments") or []):
        if isinstance(seg, dict):
            seg.pop("basis_label", None)
    for obs in (out.get("observations") or []):
        if isinstance(obs, dict):
            obs.pop("kind_label", None)
    for ten in (out.get("tensions") or []):
        if isinstance(ten, dict):
            for pos in (ten.get("positions") or []):
                if isinstance(pos, dict):
                    pos.pop("tradition_label", None)
    return out


def strip_paren_latin_translits(obj: Any, *, key: str = "") -> Any:
    """Deterministically strip parenthetical Latin transliterations like '(wayyetsê)' or '（waw）' from Chinese prose."""
    if key in _STRUCTURAL_SKIP_KEYS:
        return obj
    if isinstance(obj, dict):
        return {k: strip_paren_latin_translits(v, key=k) for k, v in obj.items()}
    if isinstance(obj, list):
        return [strip_paren_latin_translits(v, key=key) for v in obj]
    if isinstance(obj, str):
        def _repl(m: re.Match[str]) -> str:
            inner = m.group(0)[1:-1].strip()
            if re.fullmatch(r"[HG]\d+[a-z]?(?:\s*[,、/]\s*[HG]\d+[a-z]?)*", inner, re.I):
                return m.group(0)
            if re.fullmatch(r"v\d+(?:[-–~]\d+)?", inner, re.I):
                return m.group(0)
            if inner.upper() in ALLOWED_PROSE_LATIN:
                return m.group(0)
            return ""
        return PAREN_TRANSLIT_RE.sub(_repl, obj)
    return obj


def find_stray_latin_tokens(obj: Any, *, path: str = "", key: str = "") -> list[str]:
    """Find leftover English words or Hebrew/Greek Latin transliterations (including diacritics) in zh-HK prose."""
    if key in _STRUCTURAL_SKIP_KEYS:
        return []
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            hits.extend(find_stray_latin_tokens(v, path=f"{path}.{k}" if path else k, key=k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(find_stray_latin_tokens(v, path=f"{path}[{i}]", key=key))
    elif isinstance(obj, str):
        for tok in LATIN_TRANSLIT_RE.findall(obj):
            clean = tok.strip("'’ʼ`-")
            if len(clean) < 2:
                continue
            if re.fullmatch(r"[HG]\d+[a-z]?", clean, re.I):
                continue
            if re.fullmatch(r"v\d+", clean, re.I):
                continue
            if clean.upper() in ALLOWED_PROSE_LATIN:
                continue
            hits.append(f"{path}: 含英文/音譯 `{clean}`（請刪去音譯或改為純繁體中文／希伯來希臘原文字形）")
    return hits


def prune_excess_uncited_glossary(data: dict[str, Any]) -> int:
    """Keep 100% of prose-cited glossary entries and trim excess uncited entries within checker caps."""
    glossary = data.get("glossary")
    if not isinstance(glossary, list) or not glossary:
        return 0
    prose_orig_norms: set[str] = set()
    for _, prose in _iter_prose_strings(data):
        for tok in ORIG_TOKEN_RE.findall(prose):
            prose_orig_norms.add(norm_orig(tok))
    cited: list[dict[str, Any]] = []
    uncited: list[dict[str, Any]] = []
    for entry in glossary:
        if not isinstance(entry, dict):
            continue
        orig_w = (entry.get("orig") or "").strip()
        subs = ORIG_TOKEN_RE.findall(orig_w)
        is_cited = any(_token_in_glossary(sub, prose_orig_norms) for sub in subs)
        if is_cited:
            cited.append(entry)
        else:
            uncited.append(entry)
    cap_total = max(MAX_GLOSSARY_BASE, len(prose_orig_norms) + 4)
    allowed_uncited = min(MAX_UNCITED_GLOSSARY, max(0, cap_total - len(cited)))
    kept = cited + uncited[:allowed_uncited]
    if len(kept) > cap_total:
        kept = kept[:cap_total]
    removed = len(glossary) - len(kept)
    if removed > 0:
        data["glossary"] = kept
    return removed


def lock_structure_from_en(
    zh_obj: dict[str, Any],
    en_oia: dict[str, Any],
    zh_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically enforce structural, coordinate, enum, and Strong's fidelity from verified English OIA."""
    out = strip_api_labels(zh_obj)
    g = zh_bundle.get("group") or {}

    # 1. meta enums & clean title (strip appended chapter:verse suffixes like '：創世記 3:16-21')
    if isinstance(out.get("meta"), dict) and isinstance(en_oia.get("meta"), dict):
        if en_oia["meta"].get("principle_type") in ("direct", "abstracted"):
            out["meta"]["principle_type"] = en_oia["meta"]["principle_type"]
        if "sensitive" in en_oia["meta"]:
            out["meta"]["sensitive"] = en_oia["meta"]["sensitive"]
        t_str = str(out["meta"].get("title") or "").strip()
        t_clean = re.sub(
            r"[：:（(]\s*[\u4e00-\u9fffA-Za-z]+\s*\d+[:：]\d+(?:\s*[-–—~]\s*\d+)?\s*[）)]?$",
            "",
            t_str,
        ).strip()
        if len(t_clean) >= 4:
            out["meta"]["title"] = t_clean

    # 2. segments geometry & basis enum
    en_segs = en_oia.get("segments") or []
    zh_segs = out.get("segments") or []
    if isinstance(zh_segs, list) and len(zh_segs) == len(en_segs):
        for zs, es in zip(zh_segs, en_segs):
            if isinstance(zs, dict) and isinstance(es, dict):
                for k in ("level", "v_start", "v_end", "basis"):
                    if k in es:
                        zs[k] = es[k]
                zs.pop("basis_label", None)

    # 3. observations kind & support
    en_obs = en_oia.get("observations") or []
    zh_obs = out.get("observations") or []
    if isinstance(zh_obs, list) and len(zh_obs) == len(en_obs):
        for zo, eo in zip(zh_obs, en_obs):
            if isinstance(zo, dict) and isinstance(eo, dict):
                if "kind" in eo:
                    zo["kind"] = eo["kind"]
                if "support" in eo:
                    zo["support"] = copy.deepcopy(eo["support"])

    # 4. theses support
    en_th = en_oia.get("theses") or []
    zh_th = out.get("theses") or []
    if isinstance(zh_th, list) and len(zh_th) == len(en_th):
        for zt, et in zip(zh_th, en_th):
            if isinstance(zt, dict) and isinstance(et, dict) and "support" in et:
                zt["support"] = copy.deepcopy(et["support"])

    # 5. answers: align exact zh-HK system question text + lock support
    zh_qs = [str(q.get("q") or "") for q in (g.get("questions") or []) if isinstance(q, dict) and q.get("q")]
    en_ans = en_oia.get("answers") or []
    zh_ans = out.get("answers") or []
    if isinstance(zh_ans, list):
        for idx, za in enumerate(zh_ans):
            if not isinstance(za, dict):
                continue
            if idx < len(zh_qs):
                za["question"] = zh_qs[idx]
            if idx < len(en_ans) and isinstance(en_ans[idx], dict) and "support" in en_ans[idx]:
                za["support"] = copy.deepcopy(en_ans[idx]["support"])

    # 6. tensions: lock tradition IDs & support
    en_ten = en_oia.get("tensions") or []
    zh_ten = out.get("tensions") or []
    if isinstance(zh_ten, list) and len(zh_ten) == len(en_ten):
        for zt, et in zip(zh_ten, en_ten):
            if not (isinstance(zt, dict) and isinstance(et, dict)):
                continue
            zpos = zt.get("positions") or []
            epos = et.get("positions") or []
            if isinstance(zpos, list) and len(zpos) == len(epos):
                for zp, ep in zip(zpos, epos):
                    if isinstance(zp, dict) and isinstance(ep, dict):
                        if "tradition" in ep:
                            zp["tradition"] = ep["tradition"]
                        if "support" in ep:
                            zp["support"] = copy.deepcopy(ep["support"])
                        zp.pop("tradition_label", None)

    # 7. applications: lock support & ensure trailing full-width question mark
    en_app = en_oia.get("applications") or []
    zh_app = out.get("applications") or []
    if isinstance(zh_app, list):
        for idx, za in enumerate(zh_app):
            if not isinstance(za, dict):
                continue
            if idx < len(en_app) and isinstance(en_app[idx], dict) and "support" in en_app[idx]:
                za["support"] = copy.deepcopy(en_app[idx]["support"])
            q_s = str(za.get("question") or "").strip()
            if q_s and q_s[-1] not in ("?", "？"):
                za["question"] = q_s.rstrip("。.!！") + "？"

    # 8. allusion_notes: lock exact ref coordinates
    en_allu = en_oia.get("allusion_notes") or []
    zh_allu = out.get("allusion_notes") or []
    if isinstance(zh_allu, list) and len(zh_allu) == len(en_allu):
        for za, ea in zip(zh_allu, en_allu):
            if isinstance(za, dict) and isinstance(ea, dict) and "ref" in ea:
                za["ref"] = copy.deepcopy(ea["ref"])

    # 9. glossary: lock exact orig & strong from verified English OIA + dedupe verbose synonym lists
    en_glo = en_oia.get("glossary") or []
    zh_glo = out.get("glossary") or []
    if isinstance(zh_glo, list) and len(zh_glo) == len(en_glo):
        for zg, eg in zip(zh_glo, en_glo):
            if isinstance(zg, dict) and isinstance(eg, dict):
                if "orig" in eg:
                    zg["orig"] = eg["orig"]
                if "strong" in eg:
                    zg["strong"] = eg["strong"]
                z_val = str(zg.get("zh") or "").strip()
                if z_val:
                    parts = [p.strip() for p in re.split(r"[、,，;；/／]+", z_val) if p.strip()]
                    dedup: list[str] = []
                    for p in parts:
                        if p not in dedup:
                            dedup.append(p)
                    if len(dedup) >= 2:
                        zg["zh"] = "／".join(dedup[:2])
                    elif dedup:
                        zg["zh"] = dedup[0]

    # 10. divergence_notes: filter strictly to valid target xt_verses + valid trans codes
    xt_map = {
        int(x["v"]): set((x.get("xt_texts") or {}).keys())
        for x in (g.get("xt_verses") or [])
        if isinstance(x, dict) and "v" in x
    }
    clean_divs = []
    for d in (out.get("divergence_notes") or []):
        if not isinstance(d, dict):
            continue
        dv = d.get("v")
        if not isinstance(dv, int) or dv not in xt_map:
            continue
        valid_tr = xt_map[dv]
        clean_r = []
        for r in (d.get("readings") or []):
            if not isinstance(r, dict):
                continue
            trs = r.get("trans") or []
            if isinstance(trs, str):
                trs = [trs]
            trs = [t for t in trs if t in valid_tr]
            if trs:
                rr = dict(r)
                rr["trans"] = trs
                clean_r.append(rr)
        if len(clean_r) >= 2:
            dd = dict(d)
            dd["readings"] = clean_r
            clean_divs.append(dd)
    out["divergence_notes"] = clean_divs

    return out


def build_en2zh_prompt(en_oia: dict[str, Any], zh_bundle: dict[str, Any]) -> str:
    """Build the scripture-aligned Layer 1+2 -> Layer 3 (zh-HK) localization prompt."""
    g = zh_bundle.get("group") or {}
    ref = g.get("ref") or f"pid={zh_bundle.get('passage_id')}"
    verses_txt = "\n".join(f"- {g.get('c')}:{v['v']} {v['text']}" for v in (g.get("verses") or []))
    qs = [q["q"] for q in (g.get("questions") or []) if isinstance(q, dict) and q.get("q")]
    qs_txt = "\n".join(f"{i}. {q}" for i, q in enumerate(qs, 1)) or "(無)"
    xts = g.get("xt_verses") or []
    xt_lines = [f"- v{xt['v']}: " + json.dumps(xt.get("xt_texts") or {}, ensure_ascii=False) for xt in xts[:6]]
    xt_txt = "\n".join(xt_lines) or "(無)"

    span_hints = []
    seen_st: set[str] = set()
    for vd in (zh_bundle.get("verses_detail") or {}).values():
        for w in (vd.get("words") or []):
            st = str(w.get("strong") or "").upper()
            sp = str(w.get("zh_span") or "").strip()
            lm = str(w.get("lemma") or w.get("surface") or "").strip()
            if st and sp and st not in seen_st:
                seen_st.add(st)
                span_hints.append(f"{lm}({st})→和合本「{sp}」")
    span_txt = "、".join(span_hints[:35])

    return (
        f"你係專業聖經釋經與香港繁體中文（zh-HK）神學翻譯編輯。請將以下已通過五重原文驗證嘅【英文 OIA 研經 JSON】，精準、自然、忠實地翻譯為**香港繁體中文（zh-HK）OIA JSON**。\n\n"
        f"## 本段經文（{ref}，和合本繁體 CUT — 譯文引用經文用語時須對齊和合本措辭）\n{verses_txt}\n\n"
        f"## 本段原文字對照和合本參考\n{span_txt}\n\n"
        f"## 本段中文系統問題清單（answers[] 必須逐條對應並原樣保留中文 question）\n{qs_txt}\n\n"
        f"## 本段中文站 xt_verses（divergence_notes 如有，只可用此清單內嘅 v 與譯本代碼）\n{xt_txt}\n\n"
        "## 嚴格翻譯鐵律（必須 100% 遵守）\n"
        "1. **零結構改動**：必須保留全部 11 個頂層欄位，並原封不動保留所有 `b/c/v` 數字座標、`strong` 編號、`orig` 希伯來／希臘原文字、`tradition` / `kind` / `basis` / `principle_type` 枚舉 ID、`segments` 節號範圍，以及各陣列項目數量。\n"
        "2. **地道香港繁體中文（反翻譯腔）＋保留原文字形**：除希伯來／希臘原文字形、`strong`（如 H1285/G26）、合法枚舉 ID 及 `divergence_notes[].readings[].rendering` 外，**所有中文散文欄嚴禁夾雜任何英文單詞或拉丁音譯（包括短音譯如 `ki`、`el`、`logos`），亦嚴禁簡體字或異國亂碼**。凡英文母本散文出現原文字形或拉丁音譯，直接換成對應希伯來／希臘原文字形（如「『神』（אֱלֹהִים）」、「連接詞 כִּי（因為）」）。行文須為自然流暢嘅華人神學釋經繁體中文，切勿逐字硬譯英文句式！\n"
        "3. **神學專詞規範對照（必須準確意譯，嚴禁直譯錯義）**：\n"
        "   - `divine council` → **「天上議會」或「神聖議會」**（嚴禁譯作「眾神議會」）\n"
        "   - `plural of majesty` → **「尊榮複數」或「威嚴複數」**\n"
        "   - `anthropocentric` → **「以人為中心」**（標題切勿硬譯生硬詞）\n"
        "   - `anthropomorphic` → 指神人位格互動時宜譯**「位格關係／神人對應關係」**，指擬人修辭時譯**「擬人修辭」**\n"
        "   - `coats of skins / clothing` → **「皮衣／賜衣遮蓋」**\n"
        "   - `stewardship` → **「管家職分」**；`hapax legomenon` → **「全本聖經僅見一次的孤詞」**；`etiology` → **「起源敘述／成因論」**；`inclusio` → **「首尾呼應」**；`chiasm` → **「交錯結構」**；`merism` → **「對舉修辭」**\n"
        "4. **標題、詞表與各層質素**：\n"
        "   - `meta.title`：自然精練（12 字內），**切勿**加上「：創世記 3:16-21」等經節尾綴。\n"
        "   - `glossary[].zh`：只寫 **1–2 個精煉語境義**（優先對齊上方和合本詞義，以 `／` 分隔），嚴禁貼出四五個近義詞清單或重複字詞。\n"
        "   - 完整保留所有原文洞見與多傳統張力（每條 `tensions[].positions[].reading` 至少 25 字繁體中文，切勿壓縮敷衍）。\n"
        "5. **應用題（applications）**：`for_whom` 須保留具體處境對象；`question` 須為直指內心張力嘅開放式反思問句並以 `？` 結尾，嚴禁說教指令句。\n"
        "6. **只輸出單一合法 JSON 物件**（前後不加 ```json 或任何解釋文字）。\n\n"
        "## 待翻譯之已驗證英文 OIA JSON\n"
        + json.dumps(strip_api_labels(en_oia), ensure_ascii=False)
    )


def translate_en_oia_to_zh(
    en_oia: dict[str, Any],
    zh_bundle: dict[str, Any],
    *,
    kal_hits: list[dict[str, Any]] | None = None,
    llm_call: Callable[[list[dict[str, str]]], str] | None = None,
) -> dict[str, Any]:
    """Translate verified English Gateway OIA JSON -> Traditional Chinese (zh-HK) OIA JSON with 5-gate verification."""
    t0 = time.time()
    caller = llm_call or default_llm_call
    bundle_chk = dict(zh_bundle)
    if kal_hits:
        bundle_chk["kal_hits"] = kal_hits

    user_prompt = build_en2zh_prompt(en_oia, zh_bundle)
    messages = [
        {
            "role": "system",
            "content": "You are a precise Biblical exegesis translator producing strictly valid JSON in Traditional Chinese (Hong Kong, zh-HK). Output ONLY one valid JSON object.",
        },
        {"role": "user", "content": user_prompt},
    ]

    raw = caller(messages)
    parsed, parse_err = extract_json_object(raw)
    autofilled: list[str] = []

    if isinstance(parsed, dict):
        parsed = lock_structure_from_en(parsed, en_oia, zh_bundle)
        parsed = strip_paren_latin_translits(parsed)
        autofilled = autofill_missing_glossary(parsed, bundle_chk, lang="zh-HK")
        prune_excess_uncited_glossary(parsed)
        report = check_oia_json(parsed, bundle_chk, lang="zh-HK", strict_all_questions=True, require_glossary_coverage=True)
        stray_lat = find_stray_latin_tokens(parsed)
        if stray_lat:
            report["passed"] = False
            report["errors"] = list(report.get("errors") or []) + stray_lat[:10]
            report["error_count"] = len(report["errors"])
    else:
        report = {"passed": False, "error_count": 1, "errors": [f"JSON parse failed: {parse_err}"], "parsed": None}

    repaired = False
    if not report["passed"]:
        repaired = True
        errs_txt = "\n".join(f"- {e}" for e in (report.get("errors") or [])[:12])
        wl_hint = build_repair_whitelist_hint(bundle_chk)
        repair_msg = (
            f"你剛才翻譯嘅繁體中文 OIA JSON 未通過驗收，請針對以下錯誤修正並重新輸出完整單一合法 JSON：\n{errs_txt}\n\n"
            "特別提醒：\n"
            "- 所有中文欄位嚴禁夾雜英文單字、拉丁音譯或簡體字；\n"
            "- 切勿改動任何 b/c/v 座標、Strong's 號或原文字；\n"
            f"{wl_hint}\n"
            "只輸出修正後嘅單一合法 JSON 物件（前後不加文字）。"
        )
        messages.append({"role": "assistant", "content": raw[:12000]})
        messages.append({"role": "user", "content": repair_msg})
        raw2 = caller(messages)
        parsed2, parse_err2 = extract_json_object(raw2)
        if isinstance(parsed2, dict):
            parsed2 = lock_structure_from_en(parsed2, en_oia, zh_bundle)
            parsed2 = strip_paren_latin_translits(parsed2)
            autofilled2 = autofill_missing_glossary(parsed2, bundle_chk, lang="zh-HK")
            prune_excess_uncited_glossary(parsed2)
            autofilled.extend(autofilled2)
            report = check_oia_json(parsed2, bundle_chk, lang="zh-HK", strict_all_questions=True, require_glossary_coverage=True)
            stray_lat2 = find_stray_latin_tokens(parsed2)
            if stray_lat2:
                report["passed"] = False
                report["errors"] = list(report.get("errors") or []) + stray_lat2[:10]
                report["error_count"] = len(report["errors"])
            parsed = parsed2
        else:
            report = {"passed": False, "error_count": 1, "errors": [f"Repair JSON parse failed: {parse_err2}"], "parsed": None}
            parsed = None

    return {
        "passed": bool(report.get("passed")),
        "error_count": int(report.get("error_count") or 0),
        "errors": report.get("errors") or [],
        "repaired": repaired,
        "autofilled_glossary": autofilled,
        "elapsed_s": round(time.time() - t0, 1),
        "parsed": parsed,
    }
