"""5-Gate Deterministic O/I/A Verification Checker for Bibleome Round 1 outputs.

Runs in pure Python (<100ms, zero LLM calls) to guard Round 1's "honest mining" floor
so fabricated verses, invented Greek/Hebrew tokens, dogmatic single-view tensions, or
preachy clichés never poison Round 2/3.
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

from .hashtags import validate_hashtags
from .lang_profiles import ZH_SIMPLIFIED_STRICT, get_profile
from .vocab import (
    OBS_KIND,
    PREACHY_PATTERNS,
    REQUIRED_TOP_KEYS,
    SEG_BASIS,
    TRADITIONS,
    VERDICT_PATTERNS,
)

# Original-language scripts: Greek (basic + extended) and Hebrew
ORIG_TOKEN_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]+|[\u0590-\u05ff]+")
STRICT_GREEK_WORD_RE = re.compile(r"^[\u0370-\u03ff\u1f00-\u1fff\u0300-\u036f'’]+$")
STRICT_HEBREW_WORD_RE = re.compile(r"^[\u0590-\u05ff\u0300-\u036f'’]+$")
LATIN_TOKEN_RE = re.compile(r"[A-Za-z\u00c0-\u024f\u1e00-\u1eff\u0300-\u036f]{3,}")
CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S | re.I)

# Insight-specific quality guards (anti-academic-bloat + anti-romanized-translit)
_INSIGHT_JARGON_EN_RE = re.compile(
    r"\b(?:ontolog\w*|epistem\w*|somatic\w*|soteriolog\w*|typolog\w*|"
    r"vertical[- ]horizontal|rhetorical\s+vehicle|socio-political\s+typology)\b",
    re.I,
)
_INSIGHT_JARGON_ZH: tuple[str, ...] = (
    "本體論", "認識論", "身體解剖", "類型學", "社會病理學", "縱向與橫向", "修辭載體",
)
# Diacritic/modifier-letter Hebrew/Greek transliterations (e.g. ṭôwb, dôwr, ʻabar, ʼivvelet, maḥmad)
_INSIGHT_DIACRITIC_TRANSLIT_RE = re.compile(
    r"(?:[A-Za-zʼʻʾʿ]*[\u0100-\u024f\u1e00-\u1effʼʻʾʿ][A-Za-z\u0100-\u024f\u1e00-\u1effʼʻʾʿ']*)"
)
_INSIGHT_BARE_TRANSLIT_RE = re.compile(
    r"\b(?:hebel|chesed|hesed|etsah|sakal|mirmah|heser|onash|atarah|delaf|"
    r"mashkilet|nibohal|asham|hebin|mekon|tehayye|kollo|g'mul|bayit|shalom|"
    r"berit|ruach|nephesh|torah|agape|charis|pistis|logos|pneuma|sarx|hamartia)\b",
    re.I,
)

# Built-in fallback glosses for common Greek/Hebrew function words (mirrors Bibleome app.py)
_FUNC_GLOSS_ZH: dict[str, str] = {
    "G3588": "（冠詞）", "G2532": "與／並且", "G1161": "但／而", "G1063": "因為",
    "G1722": "在⋯⋯裡", "G1519": "到／進入", "G1537": "出於／由", "G575": "從",
    "G4314": "向／對", "G1223": "藉著／因", "G2596": "按照／向下", "G3326": "與／之後",
    "G5228": "為了／代替", "G4012": "關於／為", "G1909": "在⋯⋯之上", "G5259": "被／在⋯⋯之下",
    "G3844": "從／在⋯⋯旁", "G4862": "與⋯⋯一同", "G3756": "不／無", "G3361": "不／不可",
    "G3767": "所以", "G686": "所以／那麼", "G3568": "如今", "G2443": "為了／使",
    "G3754": "因為／就是", "G1487": "若", "G1437": "若", "G235": "卻／而是",
    "G2228": "或者", "G5613": "如同／當", "G3739": "那／所（關係代名詞）",
    "G846": "他／自己", "G1473": "我", "G4771": "你", "G2249": "我們", "G5210": "你們",
    "G3778": "這", "G1565": "那", "G5100": "某／任何", "G5101": "誰／甚麼",
    "G3956": "所有／一切", "G1510": "是", "G1096": "成為／發生", "G2192": "有",
    "G3303": "一方面", "G1211": "的確", "G2531": "正如", "G3752": "當", "G3753": "當",
    "G2089": "仍然", "G2235": "已經", "G5119": "那時", "G5620": "以致",
    "G1360": "因為", "G1893": "既然", "G2400": "看哪",
    "H853": "（受詞記號）", "H3605": "所有", "H3808": "不／無", "H834": "那／所",
    "H413": "向／到", "H5921": "在⋯⋯之上", "H4480": "從", "H1961": "是／成為",
    "H3588": "因為／當", "H1571": "也", "H518": "若", "H3651": "所以／如此",
}
_FUNC_GLOSS_EN: dict[str, str] = {
    "G3588": "(the)", "G2532": "and", "G1161": "but / and", "G1063": "for",
    "G1722": "in", "G1519": "into / for", "G1537": "out of", "G575": "from",
    "G4314": "toward", "G1223": "through / because of", "G2596": "according to",
    "G3326": "with", "G5228": "for / on behalf of", "G4012": "concerning",
    "G1909": "upon / on", "G5259": "by / under", "G3756": "not", "G3361": "not",
    "G3767": "therefore", "G686": "so then", "G3568": "now", "G2443": "so that",
    "G3754": "that / because", "G1487": "if", "G1437": "if", "G235": "but",
    "G5613": "as", "G5119": "then", "G5620": "so that",
    "H853": "(object marker)", "H3605": "all", "H3808": "not", "H834": "which",
    "H413": "to / toward", "H5921": "on / over", "H4480": "from", "H1961": "to be",
    "H3588": "for / when", "H1571": "also", "H518": "if", "H3651": "thus / so",
}


def is_strict_orig_word(s: str) -> bool:
    """True iff s is a single pure Greek or pure Hebrew word (rejects Katakana/Latin/mixed/phrases)."""
    s_nfc = unicodedata.normalize("NFC", (s or "").strip())
    return bool(s_nfc and (STRICT_GREEK_WORD_RE.fullmatch(s_nfc) or STRICT_HEBREW_WORD_RE.fullmatch(s_nfc)))

# Mirror Bibleome app.py ORIG_WHITELIST for Chinese prose Latin-word/translit check
LATIN_WHITELIST = (
    {
        "direct", "abstracted", "unclear", "json", "sblgnt", "wlc", "lxx", "tsk",
        "strong", "strongs", "cos", "ai", "bibleome", "kjv", "web",
        "cut", "cus", "chiunl", "asv", "ylt", "darby", "bbe", "webster",
        "cuv", "wenli",
    }
    | {p for k in TRADITIONS for p in k.split("_")}
    | {p for k in SEG_BASIS for p in k.split("_")}
    | {p for k in OBS_KIND for p in k.split("_")}
)


def norm_orig(s: str) -> str:
    """Strip diacritics / accents and lowercase (matches Bibleome app.py _nrm)."""
    return "".join(
        c for c in unicodedata.normalize("NFD", (s or "").lower())
        if not unicodedata.combining(c)
    )


_NEXT_KEY_RE = re.compile(r'"[A-Za-z_][A-Za-z0-9_]*"\s*:')


def _repair_json_syntax(candidate: str) -> str:
    """Pure-Python deterministic repair for common LLM JSON syntax slips (unescaped interior quotes,
    raw newlines inside strings, trailing commas, and missing commas on single-line or multi-line JSON).
    Never alters theological content; only invoked when strict json.loads() fails.
    """
    n = len(candidate)
    out: list[str] = []
    in_str = False
    escape = False
    i = 0
    while i < n:
        ch = candidate[i]
        if not in_str:
            if ch == '"':
                in_str = True
            out.append(ch)
            i += 1
            continue

        # Inside JSON string
        if escape:
            out.append(ch)
            escape = False
            i += 1
            continue
        if ch == "\\":
            out.append(ch)
            escape = True
            i += 1
            continue
        if ch == "\n":
            out.append("\\n")
            i += 1
            continue
        if ch == "\r":
            i += 1
            continue
        if ch == '"':
            j = i + 1
            while j < n and candidate[j] in " \t\r\n":
                j += 1
            nxt = candidate[j] if j < n else ""
            if nxt in ("", "}", "]", ":"):
                in_str = False
                out.append('"')
            elif nxt == ",":
                k = j + 1
                while k < n and candidate[k] in " \t\r\n":
                    k += 1
                ac = candidate[k] if k < n else ""
                valid_after_comma = (
                    ac in ('"', "{", "[", "-", "}", "]")
                    or ac.isdigit()
                    or candidate.startswith("true", k)
                    or candidate.startswith("false", k)
                    or candidate.startswith("null", k)
                )
                if valid_after_comma:
                    in_str = False
                    out.append('"')
                else:
                    out.append('\\"')
            elif nxt == '"' and _NEXT_KEY_RE.match(candidate, j):
                # Missing comma on single-line JSON before next object key: `"val" "next_key":`
                in_str = False
                out.append('",')
            else:
                # Interior unescaped ASCII double-quote inside prose string
                out.append('\\"')
            i += 1
            continue
        out.append(ch)
        i += 1

    fixed = "".join(out)
    # 1) Trailing comma before } or ]
    fixed = re.sub(r",(\s*[}\]])", r"\1", fixed)
    # 2) Missing comma at end of line before next JSON key or object/string element
    fixed = re.sub(r'(["}\]]|\btrue|\bfalse|\bnull|\d)(\s*\n\s*)(["{\[])', r'\1,\2\3', fixed)
    # 3) Missing comma on single line between closing } / ] and next key or object/array
    fixed = re.sub(r'([}\]])(\s*)(?="[A-Za-z_][A-Za-z0-9_]*"\s*:|[{\[])', r'\1,\2', fixed)
    return fixed


def _try_parse_json_lenient(candidate: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse JSON strictly first; if control-char, unescaped interior quote, or missing-comma typo, apply safe structural repair."""
    try:
        obj = json.loads(candidate, strict=False)
        if isinstance(obj, dict):
            return obj, None
        return None, f"頂層必須係 JSON 物件，實際係 {type(obj).__name__}"
    except json.JSONDecodeError as err:
        fixed = _repair_json_syntax(candidate)
        if fixed != candidate:
            try:
                obj = json.loads(fixed, strict=False)
                if isinstance(obj, dict):
                    return obj, None
            except json.JSONDecodeError:
                pass
        return None, f"JSON 語法錯誤：{err}"


def normalize_oia_format(data: dict[str, Any]) -> dict[str, Any]:
    """Apply safe, strictly structural normalizations without changing any exegetical content."""
    if not isinstance(data, dict):
        return data
    divs = data.get("divergence_notes")
    if isinstance(divs, list):
        for d in divs:
            if not isinstance(d, dict):
                continue
            for r in d.get("readings") or []:
                if isinstance(r, dict) and isinstance(r.get("trans"), str):
                    tr = r["trans"].strip()
                    r["trans"] = [tr] if tr else []
    return data


def extract_json_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(text, str):
        text = text.replace("\\rightarrow", "→").replace("\rightarrow", "→").replace("\r" + "ightarrow", "→")
    """Parse raw JSON or a ```json ... ``` fenced block from model output."""
    if isinstance(text, dict):
        return normalize_oia_format(text), None
    s = (text or "").strip()
    if not s:
        return None, "輸出為空"
    # Try direct JSON first
    obj, err = _try_parse_json_lenient(s)
    if obj is not None:
        return normalize_oia_format(obj), None
    # Try fenced block
    m = CODE_FENCE_RE.search(s)
    if m:
        obj, err_f = _try_parse_json_lenient(m.group(1))
        if obj is not None:
            return normalize_oia_format(obj), None
        return None, f"JSON 語法錯誤（code fence 內）：{err_f}"
    # Try outermost braces
    first, last = s.find("{"), s.rfind("}")
    if first != -1 and last > first:
        obj, err_b = _try_parse_json_lenient(s[first : last + 1])
        if obj is not None:
            return normalize_oia_format(obj), None
        return None, err_b
    return None, "搵唔到合法嘅 JSON 物件"


def collect_allowed_refs(bundle: dict[str, Any]) -> set[tuple[int, int, int]]:
    """Collect every (b, c, v) verse reference allowed by the passage bundle."""
    g = bundle["group"]
    b, c = int(g["b"]), int(g["c"])
    refs: set[tuple[int, int, int]] = {(b, c, int(v["v"])) for v in (g.get("verses") or [])}

    for a in g.get("anchors") or []:
        if a.get("b") is not None:
            refs.add((int(a["b"]), int(a["c"]), int(a["v"])))

    al = bundle.get("allusions") or {}
    if isinstance(al, dict):
        for bucket in ("confirmed", "strong", "candidate"):
            for x in al.get(bucket) or []:
                if x.get("b") is not None:
                    refs.add((int(x["b"]), int(x["c"]), int(x["v"])))
    elif isinstance(al, list):
        for x in al:
            if isinstance(x, dict) and x.get("b") is not None:
                refs.add((int(x["b"]), int(x["c"]), int(x["v"])))

    xr = bundle.get("xrefs") or {}
    if isinstance(xr, dict):
        for bucket in ("top", "items"):
            for x in xr.get(bucket) or []:
                if x.get("b") is not None:
                    refs.add((int(x["b"]), int(x["c"]), int(x["v"])))
    elif isinstance(xr, list):
        for x in xr:
            if isinstance(x, dict) and x.get("b") is not None:
                refs.add((int(x["b"]), int(x["c"]), int(x["v"])))

    # Also include anchors/cross_refs attached to individual verse details
    for vd in (bundle.get("verses_detail") or {}).values():
        for bucket in ("anchors", "cross_refs", "related"):
            for x in vd.get(bucket) or []:
                if isinstance(x, dict) and x.get("b") is not None:
                    refs.add((int(x["b"]), int(x["c"]), int(x["v"])))

    for kh in (bundle.get("kal_hits") or []):
        if isinstance(kh, dict) and kh.get("b") and kh.get("c") and kh.get("v_start"):
            kb, kc = int(kh["b"]), int(kh["c"])
            kv0 = int(kh["v_start"])
            kv1 = int(kh.get("v_end") or kv0)
            for kv in range(kv0, min(kv1, kv0 + 30) + 1):
                refs.add((kb, kc, kv))
    return refs


def collect_allowed_orig(bundle: dict[str, Any]) -> tuple[set[str], list[tuple[str, str]], set[str]]:
    """Collect allowed normalized original tokens, (norm_form, strong) pairs, and Strong's IDs."""
    allowed_tokens: set[str] = set()
    forms: list[tuple[str, str]] = []
    strongs: set[str] = set()

    for vd in (bundle.get("verses_detail") or {}).values():
        for w in vd.get("words") or []:
            st = (w.get("strong") or w.get("s") or "").strip().upper()
            if st:
                strongs.add(st)
                allowed_tokens.add(norm_orig(st))
            for key in ("surface", "lemma", "translit", "w", "l", "t"):
                val = w.get(key)
                if val:
                    nv = norm_orig(val)
                    if nv:
                        allowed_tokens.add(nv)
                        if key in ("surface", "lemma", "w", "l") and st:
                            forms.append((nv, st))

    # Also allow tokens appearing in group cues / repeats / questions (e.g. ἄρα, νῦν)
    g = bundle["group"]
    for txt in (
        json.dumps(g.get("cues") or {}, ensure_ascii=False),
        json.dumps(g.get("repeats") or [], ensure_ascii=False),
        json.dumps([q.get("q", "") for q in (g.get("questions") or [])], ensure_ascii=False),
    ):
        for tok in ORIG_TOKEN_RE.findall(txt):
            allowed_tokens.add(norm_orig(tok))

    return allowed_tokens, forms, strongs


def _orig_token_valid(tok: str, allowed_tokens: set[str], forms: list[tuple[str, str]]) -> bool:
    """Check token against passage surface/lemma tokens with >=5-char stem fallback (inflections)."""
    nt = norm_orig(tok)
    if not nt:
        return True
    if nt in allowed_tokens:
        return True
    # Valid Greek inflection prefix fallback (>=5 chars shared stem, matches Bibleome app.py)
    if len(nt) >= 5:
        for f, _ in forms:
            i = 0
            lim = min(len(f), len(nt))
            while i < lim and f[i] == nt[i]:
                i += 1
            if i >= 5:
                return True
    return False


def _token_in_glossary(tok: str, gloss_norms: set[str]) -> bool:
    nt = norm_orig(tok)
    if not nt:
        return True
    if nt in gloss_norms:
        return True
    if len(nt) >= 5:
        for gn in gloss_norms:
            i = 0
            lim = min(len(gn), len(nt))
            while i < lim and gn[i] == nt[i]:
                i += 1
            if i >= 5:
                return True
    return False


def _iter_prose_strings(data: dict[str, Any]) -> list[tuple[str, str]]:
    """Yield (field_path, text) for all prose fields that may cite Greek/Hebrew tokens."""
    out: list[tuple[str, str]] = []
    meta = data.get("meta")
    if isinstance(meta, dict):
        for k in ("title", "principle"):
            if isinstance(meta.get(k), str):
                out.append((f"meta.{k}", meta[k]))
    ln = data.get("layer_notes")
    if isinstance(ln, dict):
        for k in ("cues", "seven", "repeats"):
            if isinstance(ln.get(k), str):
                out.append((f"layer_notes.{k}", ln[k]))
    for idx, item in enumerate(data.get("observations") or []):
        if isinstance(item, dict) and isinstance(item.get("point"), str):
            out.append((f"observations[{idx}].point", item["point"]))
    for idx, item in enumerate(data.get("theses") or []):
        if isinstance(item, dict) and isinstance(item.get("claim"), str):
            out.append((f"theses[{idx}].claim", item["claim"]))
    for idx, item in enumerate(data.get("answers") or []):
        if isinstance(item, dict) and isinstance(item.get("answer"), str):
            out.append((f"answers[{idx}].answer", item["answer"]))
    for idx, item in enumerate(data.get("tensions") or []):
        if isinstance(item, dict):
            if isinstance(item.get("issue"), str):
                out.append((f"tensions[{idx}].issue", item["issue"]))
            for pidx, pos in enumerate(item.get("positions") or []):
                if isinstance(pos, dict) and isinstance(pos.get("reading"), str):
                    out.append((f"tensions[{idx}].positions[{pidx}].reading", pos["reading"]))
    for idx, item in enumerate(data.get("applications") or []):
        if isinstance(item, dict):
            for k in ("for_whom", "principle", "question"):
                if isinstance(item.get(k), str):
                    out.append((f"applications[{idx}].{k}", item[k]))
    ins = data.get("insight")
    if isinstance(ins, dict):
        for k in ("headline", "body"):
            if isinstance(ins.get(k), str):
                out.append((f"insight.{k}", ins[k]))
    elif isinstance(ins, str):
        out.append(("insight", ins))
    for idx, item in enumerate(data.get("allusion_notes") or []):
        if isinstance(item, dict) and isinstance(item.get("note"), str):
            out.append((f"allusion_notes[{idx}].note", item["note"]))
    for idx, item in enumerate(data.get("segments") or []):
        if isinstance(item, dict):
            for k in ("title", "why"):
                if isinstance(item.get(k), str):
                    out.append((f"segments[{idx}].{k}", item[k]))
    for idx, item in enumerate(data.get("divergence_notes") or []):
        if isinstance(item, dict):
            if isinstance(item.get("note"), str):
                out.append((f"divergence_notes[{idx}].note", item["note"]))
            for ridx, r in enumerate(item.get("readings") or []):
                if isinstance(r, dict) and isinstance(r.get("represents"), str):
                    out.append((f"divergence_notes[{idx}].readings[{ridx}].represents", r["represents"]))
    return out


def check_oia_json(
    raw_output: str | dict[str, Any],
    bundle: dict[str, Any],
    *,
    lang: str | None = None,
    strict_all_questions: bool = True,
    require_glossary_coverage: bool = True,
    min_tension_reading_chars: int | None = None,
    require_insight: bool = False,
    require_hashtags: bool = False,
    require_applications: bool = True,
) -> dict[str, Any]:
    """Run all 5 deterministic O/I/A gates (language-profile driven) and return a structured report."""
    prof = get_profile(lang or bundle.get("lang") or "zh-HK")
    gates: dict[str, list[str]] = {
        "gate1_schema_answers": [],
        "gate2_refs_zero_hallucination": [],
        "gate3_orig_tokens_glossary": [],
        "gate4_tensions_balance": [],
        "gate5_anti_preach_divergence": [],
    }
    soft_warnings: list[str] = []

    data, parse_err = extract_json_object(raw_output)
    if parse_err or data is None:
        gates["gate1_schema_answers"].append(f"無法解析 JSON：{parse_err}")
        return _finalize(gates, None, soft_warnings=soft_warnings)

    g = bundle["group"]
    v0, v1 = int(g["v_start"]), int(g["v_end"])
    expected_qs = g.get("questions") or []

    # ── Gate 1: JSON Schema & Question-Answer Completeness ──
    for key in REQUIRED_TOP_KEYS:
        if key == "applications" and not require_applications:
            continue
        if key not in data:
            gates["gate1_schema_answers"].append(f"缺少頂層欄位 `{key}`")

    meta = data.get("meta")
    if isinstance(meta, dict):
        if not (meta.get("title") or "").strip():
            gates["gate1_schema_answers"].append("meta.title 不可為空")
        if not (meta.get("principle") or "").strip():
            gates["gate1_schema_answers"].append("meta.principle 不可為空")
        if meta.get("principle_type") not in ("direct", "abstracted"):
            gates["gate1_schema_answers"].append(
                f"meta.principle_type 必須係 direct 或 abstracted，實際係 {meta.get('principle_type')!r}"
            )
    else:
        gates["gate1_schema_answers"].append("meta 必須係物件")

    ln = data.get("layer_notes")
    if isinstance(ln, dict):
        for k in ("cues", "seven", "repeats"):
            if not isinstance(ln.get(k), str) or not ln[k].strip():
                gates["gate1_schema_answers"].append(f"layer_notes.{k} 不可為空")
    else:
        gates["gate1_schema_answers"].append("layer_notes 必須係物件")

    obs = data.get("observations")
    if not isinstance(obs, list) or len(obs) < 3:
        gates["gate1_schema_answers"].append(
            f"observations 至少需要 3 條，實際只有 {len(obs) if isinstance(obs, list) else 0} 條"
        )
    else:
        for i, o in enumerate(obs):
            if not isinstance(o, dict):
                gates["gate1_schema_answers"].append(f"observations[{i}] 必須係物件")
                continue
            if o.get("kind") not in OBS_KIND:
                gates["gate1_schema_answers"].append(
                    f"observations[{i}].kind={o.get('kind')!r} 不在合法清單 {sorted(OBS_KIND)}"
                )
            if not (o.get("point") or "").strip():
                gates["gate1_schema_answers"].append(f"observations[{i}].point 不可為空")

    segs = data.get("segments")
    if not isinstance(segs, list) or not segs:
        gates["gate1_schema_answers"].append("segments 不可為空")
    else:
        for i, s in enumerate(segs):
            if not isinstance(s, dict):
                gates["gate1_schema_answers"].append(f"segments[{i}] 必須係物件")
                continue
            if s.get("basis") not in SEG_BASIS:
                gates["gate1_schema_answers"].append(
                    f"segments[{i}].basis={s.get('basis')!r} 不在合法清單"
                )
            sv0, sv1 = s.get("v_start"), s.get("v_end")
            if not isinstance(sv0, int) or not isinstance(sv1, int) or sv0 < v0 or sv1 > v1 or sv0 > sv1:
                gates["gate2_refs_zero_hallucination"].append(
                    f"segments[{i}] 節範圍 {sv0}-{sv1} 超出本段 {v0}-{v1}"
                )

    theses = data.get("theses")
    if not isinstance(theses, list) or len(theses) < 2:
        gates["gate1_schema_answers"].append("theses 至少需要 2 條")

    answers = data.get("answers")
    if not isinstance(answers, list):
        gates["gate1_schema_answers"].append("answers 必須係陣列")
    else:
        min_needed = len(expected_qs) if strict_all_questions else max(1, len(expected_qs) - 1)
        if expected_qs and len(answers) < min_needed:
            gates["gate1_schema_answers"].append(
                f"answers 數量不足：系統有 {len(expected_qs)} 條問題，實際只答咗 {len(answers)} 條"
            )
        for i, a in enumerate(answers):
            if not isinstance(a, dict) or not (a.get("answer") or "").strip():
                gates["gate1_schema_answers"].append(f"answers[{i}].answer 不可為空")

    # Optional/Required `insight` (洞見) schema check — backward-compatible by default (`require_insight=False`)
    ins = data.get("insight")
    if ins is None:
        if require_insight:
            gates["gate1_schema_answers"].append(
                "缺少頂層欄位 `insight`（必須為包含 headline、body、support 嘅物件，提煉 OIA 後全段最有汁嘅洞見）"
            )
    elif not isinstance(ins, dict):
        gates["gate1_schema_answers"].append("insight 必須係物件（包含 headline、body、support）")
    else:
        hl = (ins.get("headline") or "").strip() if isinstance(ins.get("headline"), str) else ""
        bd = (ins.get("body") or "").strip() if isinstance(ins.get("body"), str) else ""
        if not hl:
            gates["gate1_schema_answers"].append("insight.headline 不可為空")
        is_cjk_ins = prof.code.startswith(("zh", "ja", "ko"))
        min_ins_body = 20 if is_cjk_ins else 35
        bd_len = len(re.sub(r"\s+", "", bd)) if is_cjk_ins else len(bd)
        if not bd or bd_len < min_ins_body:
            gates["gate1_schema_answers"].append(
                f"insight.body 過短或為空（目前 {bd_len} 字，須至少 {min_ins_body} 字具體點出本段最有汁嘅解經洞見）"
            )

    # Optional/Required `hashtags` (Project 159 N-language situation tags) — backward-compatible by default
    ht_errs = validate_hashtags(data.get("hashtags"), lang=prof.code, require=require_hashtags)
    if ht_errs:
        gates["gate1_schema_answers"].extend(ht_errs)

    # ── Gate 2: Verse & {b,c,v} Support Zero-Hallucination Check ──
    allowed_refs = collect_allowed_refs(bundle)
    b_cur, c_cur = int(g["b"]), int(g["c"])

    def _check_support_list(path: str, sup: Any) -> None:
        if not isinstance(sup, list) or not sup:
            gates["gate2_refs_zero_hallucination"].append(f"{path} 缺少 support 經節引用")
            return
        for j, r in enumerate(sup):
            if not isinstance(r, dict) or not all(isinstance(r.get(k), int) for k in ("b", "c", "v")):
                gates["gate2_refs_zero_hallucination"].append(
                    f"{path}.support[{j}] 格式必須為 {{\"b\":int,\"c\":int,\"v\":int}}，實際係 {r!r}"
                )
                continue
            tup = (r["b"], r["c"], r["v"])
            if tup not in allowed_refs:
                gates["gate2_refs_zero_hallucination"].append(
                    f"{path}.support[{j}] 引用 {tup} 不在本段經文或已檢索 anchors/xrefs/allusions 內（本段正確座標為 b={b_cur}, c={c_cur}, v={v0}..{v1}，切勿填錯書卷號或章號）"
                )

    for idx, item in enumerate(obs if isinstance(obs, list) else []):
        if isinstance(item, dict):
            _check_support_list(f"observations[{idx}]", item.get("support"))
    for idx, item in enumerate(theses if isinstance(theses, list) else []):
        if isinstance(item, dict):
            _check_support_list(f"theses[{idx}]", item.get("support"))
    for idx, item in enumerate(answers if isinstance(answers, list) else []):
        if isinstance(item, dict):
            _check_support_list(f"answers[{idx}]", item.get("support"))
    for idx, item in enumerate(data.get("tensions") or []):
        if isinstance(item, dict):
            for pidx, pos in enumerate(item.get("positions") or []):
                if isinstance(pos, dict):
                    _check_support_list(f"tensions[{idx}].positions[{pidx}]", pos.get("support"))
    for idx, item in enumerate(data.get("applications") or []):
        if isinstance(item, dict):
            _check_support_list(f"applications[{idx}]", item.get("support"))
    if isinstance(ins, dict):
        _check_support_list("insight", ins.get("support"))
    for idx, item in enumerate(data.get("allusion_notes") or []):
        if isinstance(item, dict):
            ref = item.get("ref")
            if not isinstance(ref, dict) or not all(isinstance(ref.get(k), int) for k in ("b", "c", "v")):
                gates["gate2_refs_zero_hallucination"].append(
                    f"allusion_notes[{idx}].ref 格式錯誤：{ref!r}"
                )
            elif (ref["b"], ref["c"], ref["v"]) not in allowed_refs:
                gates["gate2_refs_zero_hallucination"].append(
                    f"allusion_notes[{idx}].ref {(ref['b'], ref['c'], ref['v'])} 不在已檢索 allusions/anchors 內"
                )

    # ── Gate 3: Greek/Hebrew Original Token Verification + Glossary Coverage & Quality ──
    MAX_GLOSSARY_BASE = 14
    MAX_UNCITED_GLOSSARY = 6
    FILLER_STRONGS = frozenset({
        "H853", "H3808", "H834", "H1931", "H2088", "H3605", "H5921", "H413", "H4480",
        "G3588", "G2532", "G846", "G1722", "G1519", "G3739",
    })

    allowed_orig, orig_forms, allowed_strongs = collect_allowed_orig(bundle)
    token_to_strongs: dict[str, set[str]] = {}
    for nf, st_id in orig_forms:
        if nf and st_id:
            token_to_strongs.setdefault(nf, set()).add(st_id)

    prose_orig_norms: set[str] = set()
    for _p, _prose in _iter_prose_strings(data):
        for _tok in ORIG_TOKEN_RE.findall(_prose):
            prose_orig_norms.add(norm_orig(_tok))

    glossary = data.get("glossary") or []
    gloss_norms: set[str] = set()
    uncited_glossary = 0
    if isinstance(glossary, list):
        for gi, entry in enumerate(glossary):
            if not isinstance(entry, dict):
                gates["gate3_orig_tokens_glossary"].append(f"glossary[{gi}] 必須係物件")
                continue
            orig_w = (entry.get("orig") or "").strip()
            st = (entry.get("strong") or "").strip().upper()
            zh = (entry.get("zh") or "").strip()
            if not orig_w or not zh:
                gates["gate3_orig_tokens_glossary"].append(f"glossary[{gi}] 缺少 orig 或 zh")
            else:
                if not is_strict_orig_word(orig_w):
                    gates["gate3_orig_tokens_glossary"].append(
                        f"glossary[{gi}] 原文字 `{orig_w}` 必須為單一純希臘文或純希伯來文字詞（嚴禁混入片假名／他語亂碼或詞組）"
                    )
                if prof.glossary_gloss_mode == "cjk" and not re.search(r"[\u4e00-\u9fff]", zh):
                    gates["gate3_orig_tokens_glossary"].append(f"glossary[{gi}] zh 譯義 `{zh}` 缺少目標中文譯文")
                elif prof.glossary_gloss_mode == "latin" and (ORIG_TOKEN_RE.search(zh) or len(zh) < 2 or norm_orig(zh) == norm_orig(orig_w)):
                    gates["gate3_orig_tokens_glossary"].append(f"glossary[{gi}] gloss `{zh}` must be a valid {prof.code} translation")
            subs = ORIG_TOKEN_RE.findall(orig_w)
            cited_in_prose = False
            expected_strongs: set[str] = set()
            for sub in subs:
                nsub = norm_orig(sub)
                gloss_norms.add(nsub)
                if _token_in_glossary(sub, prose_orig_norms):
                    cited_in_prose = True
                if allowed_orig and not _orig_token_valid(sub, allowed_orig, orig_forms):
                    gates["gate3_orig_tokens_glossary"].append(
                        f"glossary[{gi}] 原文字 `{sub}` 未出現於本段原文詞表（禁止憑記憶引用）"
                    )
                if nsub in token_to_strongs:
                    expected_strongs |= token_to_strongs[nsub]
                elif len(nsub) >= 5:
                    for nf, sset in token_to_strongs.items():
                        k = 0
                        lim = min(len(nf), len(nsub))
                        while k < lim and nf[k] == nsub[k]:
                            k += 1
                        if k >= 5:
                            expected_strongs |= sset
            if not cited_in_prose:
                uncited_glossary += 1
            if st and allowed_strongs and st not in allowed_strongs:
                gates["gate3_orig_tokens_glossary"].append(
                    f"glossary[{gi}] Strong's `{st}` 不在本段原文詞表內"
                )
            elif st and expected_strongs and st not in expected_strongs:
                gates["gate3_orig_tokens_glossary"].append(
                    f"glossary[{gi}] 原文字 `{orig_w}` 錯配 Strong's `{st}`（本段詞表對應為 {sorted(expected_strongs)}）"
                )
            if st in FILLER_STRONGS and not cited_in_prose:
                gates["gate3_orig_tokens_glossary"].append(
                    f"glossary[{gi}] `{orig_w}`（{st}）屬語法虛詞且散文未有討論，請刪除勿灌水"
                )
        glossary_cap = max(MAX_GLOSSARY_BASE, len(prose_orig_norms) + 4)
        if len(glossary) > glossary_cap or uncited_glossary > MAX_UNCITED_GLOSSARY:
            gates["gate3_orig_tokens_glossary"].append(
                f"glossary 過長或含過多散文未提及字詞（共 {len(glossary)} 條，上限 {glossary_cap}；散文未引用 {uncited_glossary} 條，上限 {MAX_UNCITED_GLOSSARY}）：只精選散文引用字＋關鍵神學／結構原文字，嚴禁逐字搬運整段經文"
            )

    seen_bad_orig: set[str] = set()
    seen_missing_gloss: set[str] = set()
    seen_bad_latin: set[str] = set()
    seen_bad_script: set[str] = set()
    seen_simp: set[str] = set()
    prose_entries = list(_iter_prose_strings(data))
    # Also scan glossary[].orig & glossary[].zh for foreign script (e.g. Arabic ل/ي inside Hebrew) / simplified-char leaks
    if isinstance(glossary, list):
        for gi, entry in enumerate(glossary):
            if isinstance(entry, dict):
                if isinstance(entry.get("orig"), str):
                    prose_entries.append((f"glossary[{gi}].orig", entry["orig"]))
                if isinstance(entry.get("zh"), str):
                    prose_entries.append((f"glossary[{gi}].zh", entry["zh"]))

    for path, prose in prose_entries:
        prose_nfc = unicodedata.normalize("NFC", prose)
        # 1) Dynamic per-language script whitelist (catches foreign hallucinated tokens like Bengali ঘুম)
        for ch in prose_nfc:
            if not prof.char_allowed(ch):
                if ch not in seen_bad_script:
                    seen_bad_script.add(ch)
                    gates["gate3_orig_tokens_glossary"].append(
                        f"{path} 含非目標語言（{prof.code}）之異常字元 `{ch}`（U+{ord(ch):04X}），請清除亂碼"
                    )
            elif prof.forbid_simplified and ch in ZH_SIMPLIFIED_STRICT:
                if ch not in seen_simp:
                    seen_simp.add(ch)
                    gates["gate3_orig_tokens_glossary"].append(
                        f"{path} 含簡體字 `{ch}`，請改為繁體中文（{prof.code}）"
                    )

        # Skip orig-token & latin check on glossary[].zh (already checked above)
        if path.startswith("glossary["):
            continue

        for tok in ORIG_TOKEN_RE.findall(prose_nfc):
            nt = norm_orig(tok)
            if allowed_orig and not _orig_token_valid(tok, allowed_orig, orig_forms):
                if nt not in seen_bad_orig:
                    seen_bad_orig.add(nt)
                    gates["gate3_orig_tokens_glossary"].append(
                        f"{path} 原文字 `{tok}` 不在本段原文詞表（sblgnt/wlc）內"
                    )
            elif require_glossary_coverage and not _token_in_glossary(tok, gloss_norms):
                if nt not in seen_missing_gloss:
                    seen_missing_gloss.add(nt)
                    gates["gate3_orig_tokens_glossary"].append(
                        f"{path} 使用原文字 `{tok}` 但 glossary 未收錄"
                    )

        # 2) Latin-in-prose guard (only for non-Latin scripts; off for en/es/fr!)
        # Strict alignment with Bibleome app.py check ③: only LATIN_WHITELIST is allowed (no raw translit like ĕlôhîym)
        if allowed_strongs:
            for st_code in re.findall(r"\b[GH]\d{1,4}\b", prose_nfc):
                if st_code not in allowed_strongs and st_code not in seen_bad_latin:
                    seen_bad_latin.add(st_code)
                    gates["gate3_orig_tokens_glossary"].append(
                        f"{path} 引用 Strong 編號 `{st_code}` 未出現於本段原文詞表（禁止憑記憶引用）"
                    )
        if prof.ban_latin_in_prose:
            for ltok in LATIN_TOKEN_RE.findall(prose_nfc):
                if re.fullmatch(r"[GHgh]\d{1,4}", ltok):
                    st_code = ltok.upper()
                    if allowed_strongs and st_code not in allowed_strongs and st_code not in seen_bad_latin:
                        seen_bad_latin.add(st_code)
                        gates["gate3_orig_tokens_glossary"].append(
                            f"{path} 引用 Strong 編號 `{st_code}` 未出現於本段原文詞表（禁止憑記憶引用）"
                        )
                    continue
                nl = norm_orig(ltok)
                if nl in LATIN_WHITELIST:
                    continue
                if nl not in seen_bad_latin:
                    seen_bad_latin.add(nl)
                    gates["gate3_orig_tokens_glossary"].append(
                        f"{path} 非英文欄混入英文／音譯 `{ltok}`，請改寫為純目標語言（{prof.code}）"
                    )

        # Soft lint: obvious adjacent 2-char Chinese word duplication typo (e.g. 信仰信仰)
        if prof.code.startswith("zh"):
            for mdup in re.finditer(r"([\u4e00-\u9fff]{2})\1", prose_nfc):
                w2 = mdup.group(1)
                if w2 not in ("人人", "日日", "年年", "常常", "家家", "代代", "步步", "處處", "層層"):
                    soft_warnings.append(f"[soft_typo] {path} 疑似重字筆誤「{w2}{w2}」")

    # Soft lint: empty boilerplate layer_notes (records warning without hard bounce)
    if isinstance(ln, dict) and prof.empty_layer_patterns:
        for k in ("cues", "seven", "repeats"):
            raw_v = ln.get(k)
            if not isinstance(raw_v, str):
                continue
            txt = raw_v.strip()
            low = txt.lower()
            for pat in prof.empty_layer_patterns:
                if pat in txt or pat in low:
                    soft_warnings.append(f"[soft_layer_notes] layer_notes.{k} 疑似空泛報表句「{pat}」")
                    break

    # ── Gate 4: Tensions Multi-Tradition, Book Compatibility & Non-Verdict Check ──
    tensions = data.get("tensions")
    if not isinstance(tensions, list) or len(tensions) < 2:
        gates["gate4_tensions_balance"].append(
            f"tensions 至少需要 2 條，實際只有 {len(tensions) if isinstance(tensions, list) else 0} 條"
        )
    else:
        for i, t in enumerate(tensions):
            if not isinstance(t, dict):
                gates["gate4_tensions_balance"].append(f"tensions[{i}] 必須係物件")
                continue
            pos_list = t.get("positions")
            if not isinstance(pos_list, list) or len(pos_list) < 2:
                gates["gate4_tensions_balance"].append(
                    f"tensions[{i}] 必須至少有 2 種立場（positions），目前只有 {len(pos_list) if isinstance(pos_list, list) else 0}"
                )
                continue
            trads: list[str] = []
            for j, p in enumerate(pos_list):
                if not isinstance(p, dict):
                    continue
                tr = p.get("tradition")
                if tr not in TRADITIONS:
                    gates["gate4_tensions_balance"].append(
                        f"tensions[{i}].positions[{j}].tradition={tr!r} 不在合法傳統 ID 清單內"
                    )
                else:
                    if b_cur <= 39 and tr == "new_perspective":
                        gates["gate4_tensions_balance"].append(
                            f"tensions[{i}].positions[{j}] 舊約經文（b={b_cur}）不可使用「保羅新觀（new_perspective）」標籤，請改用貼合舊約之傳統 ID"
                        )
                    trads.append(tr)
                rd = (p.get("reading") or "").strip()
                rd_low = rd.lower()
                # Substantive tension reading depth guard (blocks 10-char stub / strawman dismissals)
                is_cjk_lang = prof.code.startswith(("zh", "ja", "ko"))
                min_rd = min_tension_reading_chars if min_tension_reading_chars is not None else (18 if is_cjk_lang else 30)
                rd_compact_len = len(re.sub(r"\s+", "", rd)) if is_cjk_lang else len(rd)
                if min_rd > 0 and rd_compact_len < min_rd:
                    gates["gate4_tensions_balance"].append(
                        f"tensions[{i}].positions[{j}].reading 過短（僅 {rd_compact_len} 字，須至少 {min_rd} 字具體闡述該傳統之文本依據與釋經理據，切勿單句敷衍）"
                    )
                for sp in ("僅是單純", "只是單純", "單純的軍事", "單純的情緒", "merely a simple", "just a simple"):
                    if (sp in rd or sp in rd_low) and rd_compact_len < (35 if is_cjk_lang else 65):
                        gates["gate4_tensions_balance"].append(
                            f"tensions[{i}].positions[{j}].reading 含簡化稻草人句式「{sp}」，請具體陳述該學術／解經傳統之實質理據"
                        )
                        break
                for vp in prof.verdict_patterns:
                    if vp in rd or vp in rd_low:
                        gates["gate4_tensions_balance"].append(
                            f"tensions[{i}].positions[{j}] 含裁決式語氣「{vp}」，須保留不同讀法張力"
                        )
                for p1, p2 in prof.dual_stance_patterns:
                    # Check p1 still appears AFTER removing p2 (since "一種讀法" is a substring of "另一種讀法")
                    if (p2 in rd and p1 in rd.replace(p2, "")) or (p2 in rd_low and p1 in rd_low.replace(p2, "")):
                        gates["gate4_tensions_balance"].append(
                            f"tensions[{i}].positions[{j}] 單一立場格內同時寫入「{p1}」與「{p2}」，請拆分為獨立 position（每格只代表一個立場）"
                        )
            if len(set(trads)) < 2:
                gates["gate4_tensions_balance"].append(
                    f"tensions[{i}] 各 position 須代表至少 2 個唔同神學傳統 ID，實際係 {trads}"
                )

    # ── Gate 5: Anti-Preachiness Linter + Translation Divergence Check ──
    apps = data.get("applications")
    if apps is None and not require_applications:
        pass
    elif not isinstance(apps, list) or len(apps) < 2:
        gates["gate5_anti_preach_divergence"].append(
            f"applications 至少需要 2 條，實際只有 {len(apps) if isinstance(apps, list) else 0} 條"
        )
    else:
        for i, a in enumerate(apps):
            if not isinstance(a, dict):
                gates["gate5_anti_preach_divergence"].append(f"applications[{i}] 必須係物件")
                continue
            fw_txt = (a.get("for_whom") or "").strip() if isinstance(a.get("for_whom"), str) else ""
            q_txt = (a.get("question") or "").strip() if isinstance(a.get("question"), str) else ""
            p_txt = (a.get("principle") or "").strip() if isinstance(a.get("principle"), str) else ""
            if not fw_txt:
                gates["gate5_anti_preach_divergence"].append(f"applications[{i}].for_whom 不可為空")
            if not p_txt:
                gates["gate5_anti_preach_divergence"].append(f"applications[{i}].principle 不可為空")
            if not q_txt or q_txt[-1] not in ("?", "？"):
                gates["gate5_anti_preach_divergence"].append(
                    f"applications[{i}].question 必須以開放式問號（?／？）結尾：{q_txt!r}"
                )
            for field_name, txt in (("question", q_txt), ("principle", p_txt)):
                low = txt.lower()
                for pat in prof.preachy_patterns:
                    if pat in txt or pat in low:
                        gates["gate5_anti_preach_divergence"].append(
                            f"applications[{i}].{field_name} 含說教指令句「{pat.strip()}」，請改為開放式反思"
                        )

    if isinstance(ins, dict):
        for field_name in ("headline", "body"):
            txt = (ins.get(field_name) or "").strip() if isinstance(ins.get(field_name), str) else ""
            if not txt:
                continue
            low = txt.lower()
            for pat in prof.preachy_patterns:
                if pat in txt or pat in low:
                    gates["gate5_anti_preach_divergence"].append(
                        f"insight.{field_name} 含說教指令句「{pat.strip()}」，請聚焦文本解經洞見而非說教"
                    )
            for vp in prof.verdict_patterns:
                if vp in txt or vp in low:
                    gates["gate5_anti_preach_divergence"].append(
                        f"insight.{field_name} 含裁決式語氣「{vp}」，請改以文本依據陳述洞見"
                    )
            # Rule 1: Ban pretentious academic jargon in insight
            mj = _INSIGHT_JARGON_EN_RE.search(txt)
            if mj:
                gates["gate5_anti_preach_divergence"].append(
                    f"insight.{field_name} 含過度學院腔詞彙「{mj.group(0)}」，請改用具體、有畫面、普通讀者一睇就明嘅直白文字"
                )
            for jz in _INSIGHT_JARGON_ZH:
                if jz in txt:
                    gates["gate5_anti_preach_divergence"].append(
                        f"insight.{field_name} 含生硬學院黑話「{jz}」，請改用具體、直白、有畫面嘅日常繁體中文"
                    )
            # Rule 3: Ban romanized Hebrew/Greek transliterations in insight (even in EN!)
            mt_d = _INSIGHT_DIACRITIC_TRANSLIT_RE.search(txt)
            if mt_d and len(mt_d.group(0).strip("ʼʻʾʿ'")) >= 3:
                gates["gate5_anti_preach_divergence"].append(
                    f"insight.{field_name} 含拉丁音譯「{mt_d.group(0)}」，請改用純目標語言或本段實際出現並已入 glossary 嘅希伯來／希臘原文字"
                )
            mt_b = _INSIGHT_BARE_TRANSLIT_RE.search(txt)
            if mt_b:
                gates["gate5_anti_preach_divergence"].append(
                    f"insight.{field_name} 含拉丁音譯「{mt_b.group(0)}」，請改用純目標語言或本段實際出現並已入 glossary 嘅希伯來／希臘原文字"
                )

        # Rule 2: Prevent insight.body from merely recycling meta.principle
        if isinstance(meta, dict):
            mp_raw = str(meta.get("principle") or "").strip()
            ib_raw = str(ins.get("body") or "").strip()
            if mp_raw and ib_raw:
                is_cjk_dup = prof.code.startswith(("zh", "ja", "ko"))
                if is_cjk_dup:
                    mp_c = re.sub(r"[\s，。、；：！？「」『』（）()]+", "", mp_raw)
                    ib_c = re.sub(r"[\s，。、；：！？「」『』（）()]+", "", ib_raw)
                    mp_bg = {mp_c[k : k + 2] for k in range(max(0, len(mp_c) - 1))}
                    ib_bg = {ib_c[k : k + 2] for k in range(max(0, len(ib_c) - 1))}
                    overlap = (len(mp_bg & ib_bg) / len(mp_bg)) if mp_bg else 0.0
                    is_dup = (len(mp_c) >= 12 and mp_c in ib_c) or (len(mp_bg) >= 8 and overlap >= 0.72)
                else:
                    mp_w = set(re.findall(r"[a-z]{3,}", mp_raw.lower()))
                    ib_w = set(re.findall(r"[a-z]{3,}", ib_raw.lower()))
                    overlap = (len(mp_w & ib_w) / len(mp_w)) if mp_w else 0.0
                    is_dup = (len(mp_raw) >= 24 and mp_raw.lower() in ib_raw.lower()) or (len(mp_w) >= 6 and overlap >= 0.75)
                if is_dup:
                    gates["gate5_anti_preach_divergence"].append(
                        "insight.body 過於重覆 meta.principle，請挖出「表面讀會以為 A，細睇原文／結構其實係 B」嘅反直覺落差"
                    )

    xt_map = {int(x["v"]): set((x.get("xt_texts") or {}).keys()) for x in (g.get("xt_verses") or []) if "v" in x}
    divs = data.get("divergence_notes")
    if isinstance(divs, list):
        for i, d in enumerate(divs):
            if not isinstance(d, dict):
                continue
            dv = d.get("v")
            if xt_map and (not isinstance(dv, int) or dv not in xt_map):
                gates["gate5_anti_preach_divergence"].append(
                    f"divergence_notes[{i}].v={dv!r} 不在本段 xt_verses 清單 {sorted(xt_map)} 內"
                )
            elif isinstance(dv, int) and dv in xt_map:
                valid_trans = xt_map[dv]
                for ridx, r in enumerate(d.get("readings") or []):
                    if not isinstance(r, dict):
                        continue
                    for tr in r.get("trans") or []:
                        if valid_trans and tr not in valid_trans:
                            gates["gate5_anti_preach_divergence"].append(
                                f"divergence_notes[{i}].readings[{ridx}] 譯本代碼 `{tr}` 不在 v{dv} xt_texts 內"
                            )

    return _finalize(gates, data, soft_warnings=soft_warnings)


def _finalize(
    gates: dict[str, list[str]],
    parsed: dict[str, Any] | None,
    *,
    soft_warnings: list[str] | None = None,
) -> dict[str, Any]:
    all_errors: list[str] = []
    gate_summary: dict[str, dict[str, Any]] = {}
    for gname, errs in gates.items():
        gate_summary[gname] = {"passed": len(errs) == 0, "count": len(errs), "errors": errs}
        all_errors.extend(f"[{gname}] {e}" for e in errs)
    return {
        "passed": len(all_errors) == 0,
        "error_count": len(all_errors),
        "errors": all_errors,
        "soft_warnings": list(soft_warnings or []),
        "gates": gate_summary,
        "parsed": parsed,
    }


def autofill_missing_glossary(
    data: dict[str, Any],
    bundle: dict[str, Any],
    *,
    lang: str | None = None,
) -> list[str]:
    """Deterministically (<1ms) fill missing in-passage Greek/Hebrew tokens into data['glossary'].

    Never alters prose or existing glossary entries; only appends strictly verified single-word
    tokens that already exist in bundle['verses_detail'] (with zh_span / function-word gloss).
    """
    if not isinstance(data, dict) or not isinstance(bundle, dict):
        return []
    prof = get_profile(lang or bundle.get("lang") or "zh-HK")

    # 1) Build passage word index from verses_detail
    # norm_form -> {"orig": str, "strong": str, "zh_spans": list[str], "definition": str}
    word_by_norm: dict[str, dict[str, Any]] = {}
    word_by_strong: dict[str, dict[str, Any]] = {}
    forms: list[tuple[str, str]] = []
    for vd in (bundle.get("verses_detail") or {}).values():
        for w in vd.get("words") or []:
            st = (w.get("strong") or w.get("s") or "").strip().upper()
            lemma = unicodedata.normalize("NFC", (w.get("lemma") or w.get("l") or "").strip())
            surface = unicodedata.normalize("NFC", (w.get("surface") or w.get("w") or "").strip())
            best_orig = lemma if is_strict_orig_word(lemma) else (surface if is_strict_orig_word(surface) else "")
            if not st or not best_orig:
                continue
            zspan = unicodedata.normalize("NFC", (w.get("zh_span") or "").strip())
            defn = unicodedata.normalize("NFC", (w.get("definition") or w.get("d") or "").strip())
            for form_raw in (lemma, surface):
                nf = norm_orig(form_raw)
                if not nf:
                    continue
                rec = word_by_norm.get(nf)
                if rec is None:
                    rec = {"orig": best_orig, "strong": st, "zh_spans": [], "definition": defn}
                    word_by_norm[nf] = rec
                if zspan and zspan not in rec["zh_spans"]:
                    rec["zh_spans"].append(zspan)
                if defn and not rec["definition"]:
                    rec["definition"] = defn
                if st not in word_by_strong:
                    word_by_strong[st] = rec
                forms.append((nf, nf))

    if not word_by_norm:
        return []

    def _lookup_token(tok: str) -> dict[str, Any] | None:
        nt = norm_orig(tok)
        if not nt:
            return None
        if nt in word_by_norm:
            return word_by_norm[nt]
        if len(nt) >= 5:
            for nf, _ in forms:
                k = 0
                lim = min(len(nf), len(nt))
                while k < lim and nf[k] == nt[k]:
                    k += 1
                if k >= 5:
                    return word_by_norm.get(nf)
        return None

    def _build_gloss(rec: dict[str, Any]) -> str:
        st = rec["strong"]
        if prof.glossary_gloss_mode == "cjk":
            clean_spans: list[str] = []
            for sp in rec["zh_spans"]:
                sp_clean = re.sub(r"[\s，。、；：！？「」『』（）()]+", "", sp).strip()
                if not sp_clean or not re.search(r"[\u4e00-\u9fff]", sp_clean):
                    continue
                if prof.forbid_simplified and any(ch in ZH_SIMPLIFIED_STRICT for ch in sp_clean):
                    continue
                if not all(prof.char_allowed(ch) for ch in sp_clean):
                    continue
                if sp_clean not in clean_spans:
                    clean_spans.append(sp_clean)
                if len(clean_spans) >= 2:
                    break
            if clean_spans:
                return "／".join(clean_spans)
            fb = _FUNC_GLOSS_ZH.get(st, "")
            return fb
        # Latin/English target language
        defn = re.sub(ORIG_TOKEN_RE, "", rec.get("definition") or "").strip(" ;,:-")
        if defn:
            first = re.split(r"[;]", defn)[0].strip()
            if len(first) >= 2 and norm_orig(first) != norm_orig(rec["orig"]):
                return first[:48]
        return _FUNC_GLOSS_EN.get(st, "")

    glossary = data.get("glossary")
    if not isinstance(glossary, list):
        glossary = []
        data["glossary"] = glossary

    added: list[str] = []
    gloss_norms: set[str] = set()
    gloss_strongs: set[str] = set()
    for entry in glossary:
        if not isinstance(entry, dict):
            continue
        st_e = (entry.get("strong") or "").strip().upper()
        orig_e = unicodedata.normalize("NFC", (entry.get("orig") or "").strip())
        # Deterministically snap corrupted Hebrew/Greek glossary orig (e.g., Arabic-letter drift)
        # back to the exact verified WLC/OpenGNT passage token when Strong's number is valid.
        if st_e and st_e in word_by_strong:
            if (not is_strict_orig_word(orig_e)) or (norm_orig(orig_e) not in word_by_norm):
                canonical_orig = word_by_strong[st_e]["orig"]
                entry["orig"] = canonical_orig
                orig_e = canonical_orig
                added.append(f"snap:{canonical_orig} ({st_e})")
        if st_e:
            gloss_strongs.add(st_e)
        for sub in ORIG_TOKEN_RE.findall(orig_e):
            gloss_norms.add(norm_orig(sub))
    for _path, prose in _iter_prose_strings(data):
        for tok in ORIG_TOKEN_RE.findall(unicodedata.normalize("NFC", prose)):
            if _token_in_glossary(tok, gloss_norms):
                continue
            rec = _lookup_token(tok)
            if not rec:
                continue
            st = rec["strong"]
            if st in gloss_strongs:
                continue
            gloss = _build_gloss(rec)
            if not gloss:
                continue
            entry = {"orig": rec["orig"], "strong": st, "zh": gloss}
            glossary.append(entry)
            gloss_strongs.add(st)
            gloss_norms.add(norm_orig(rec["orig"]))
            gloss_norms.add(norm_orig(tok))
            added.append(f"{rec['orig']}({st})={gloss}")
    return added


def build_repair_whitelist_hint(bundle: dict[str, Any], max_items: int = 45) -> str:
    """Build a compact whitelist of allowed in-passage Strong's + original words for repair prompts.

    Directly prevents 422 repair loops where the LLM guesses Hebrew/Greek words or Strong's codes from memory.
    """
    if not isinstance(bundle, dict):
        return ""
    seen: set[str] = set()
    entries: list[str] = []
    for vd in (bundle.get("verses_detail") or {}).values():
        for w in vd.get("words") or []:
            st = (w.get("strong") or w.get("s") or "").strip().upper()
            if not st or st in seen:
                continue
            lemma = unicodedata.normalize("NFC", (w.get("lemma") or w.get("l") or "").strip())
            surface = unicodedata.normalize("NFC", (w.get("surface") or w.get("w") or "").strip())
            orig = lemma if is_strict_orig_word(lemma) else (surface if is_strict_orig_word(surface) else "")
            if not orig:
                continue
            seen.add(st)
            entries.append(f"{orig}({st})")
            if len(entries) >= max_items:
                break
        if len(entries) >= max_items:
            break
    if not entries:
        return ""
    return (
        "【本段唯一合法原文詞與 Strong's 白名單（節錄）】："
        + "、".join(entries)
        + "\n凡唔喺本段原文詞表嘅希伯來／希臘字、音譯或 Strong's 號，請直接從 prose 及 glossary 刪除，切勿憑記憶補寫。"
    )


def format_bounce_feedback(
    report: dict[str, Any],
    max_items: int = 12,
    bundle: dict[str, Any] | None = None,
) -> str:
    """Format gate violations into concise, actionable bounce instructions for before_delivery."""
    errs = report.get("errors") or []
    head = f"[bibleome] O/I/A 五重確定性驗收未通過（共 {len(errs)} 項違規），請逐項修正後重新輸出單一合法 JSON（前後不加文字）："
    body = "\n".join(f"- {e}" for e in errs[:max_items])
    if len(errs) > max_items:
        body += f"\n- ...（另有 {len(errs) - max_items} 項，請一併檢查）"
    extra = ""
    if bundle is not None and any("gate3_orig_tokens_glossary" in e or "Strong" in e or "原文" in e for e in errs):
        hint = build_repair_whitelist_hint(bundle)
        if hint:
            extra = "\n\n" + hint
    return f"{head}\n{body}{extra}"
