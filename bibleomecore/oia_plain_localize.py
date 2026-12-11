#!/usr/bin/env python3
"""De-JSONed Plain-Text + think=True Local Stage 2 OIA Localizer (0 cloud cost).

Architecture (3-step zero-translationese pipeline):
  1. Python locks 100% of JSON structure, support verse coordinates, enum IDs,
     divergence_notes.rendering/trans, answers[].question, and glossary orig/strong.
  2. Local `gemma26-duet` (MoE 26B/A4B) runs with `think=True` on 3 small plain-text
     `[TAG]` chunks aligned with Modern Traditional CUV (`cut`) verses, eliminating
     JSON-schema cognitive load and English syntax calques (~80-110s/passage, $0).
  3. Python reassembles the JSON, locks structure from EN, auto-fills/prunes glossary,
     and runs `oia_sanitizer.sanitize_oia_before_import` before strict `app.py` import.
"""

from __future__ import annotations

import copy
import json
import os
import re
import time
import urllib.request
from typing import Any

from .gateway import (
    apply_locale_cleanups,
    autofill_missing_glossary,
    load_locale_pack,
    lock_structure_from_en,
    prune_excess_uncited_glossary,
)
from .oia_sanitizer import sanitize_oia_before_import

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_PLAIN_MODEL = "gemma26-duet:latest"

_DEVOTION244_DIR = os.environ.get("DEVOTION244_DATA_DIR", "")
_COLLOC_CACHE: dict[str, dict[str, list[str]]] = {}
_SCORER_CACHE: dict[str, Any] = {}
_ORIG_GLYPH_RE = re.compile(r"[\u0590-\u05ff\u0370-\u03ff\u1f00-\u1fff]+")

_EN_THEME_SIGNALS: dict[str, tuple[str, ...]] = {
    "trust_waiting": ("trust", "wait", "faith", "obey", "surrender", "rely", "patience", "rest"),
    "suffering_comfort": ("suffer", "grief", "weak", "tear", "pain", "comfort", "heal", "valley", "afflict"),
    "grace_forgiveness": ("grace", "mercy", "forgiv", "repent", "redemp", "restore", "reconcil", "pardon"),
    "discernment_truth": ("discern", "idol", "false", "truth", "humbl", "pride", "tempt", "watch", "deceiv"),
    "work_calling": ("leader", "shepherd", "steward", "serve", "calling", "work", "authority", "servant"),
    "community_family": ("communit", "brother", "sister", "family", "fellowship", "unity", "love", "neighbor"),
    "prayer_worship": ("pray", "worship", "praise", "cry", "interced", "thanks", "blessing", "sanctuary"),
    "hope_renewal": ("hope", "promis", "renew", "eternal", "kingdom", "glory", "courage", "peace", "joy"),
}


def _resolve_fluency_pack(locale: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return enabled fluency_pack config from a locale pack, or None if not configured."""
    if not isinstance(locale, dict):
        return None
    fp = locale.get("fluency_pack")
    if not isinstance(fp, dict) or not fp.get("enabled"):
        return None
    return fp


def _resolve_pack_file(fp: dict[str, Any], filename: str) -> str | None:
    if not filename:
        return None
    if os.path.isabs(filename) and os.path.exists(filename):
        return filename
    env_var = str(fp.get("data_dir_env") or "DEVOTION244_DATA_DIR")
    candidates = [
        os.environ.get(env_var, ""),
        _DEVOTION244_DIR,
    ]
    for base in candidates:
        if not base:
            continue
        p = os.path.join(base, filename)
        if os.path.exists(p):
            return p
    return None


def _load_collocations(locale: dict[str, Any] | None = None) -> dict[str, list[str]]:
    fp = _resolve_fluency_pack(locale)
    if not fp:
        return {}
    fname = str(fp.get("collocations_file") or "")
    resolved = _resolve_pack_file(fp, fname)
    if not resolved:
        return {}
    if resolved in _COLLOC_CACHE:
        return _COLLOC_CACHE[resolved]
    data: dict[str, list[str]] = {}
    try:
        data = json.load(open(resolved, encoding="utf-8")).get("by_theme") or {}
    except Exception:
        data = {}
    _COLLOC_CACHE[resolved] = data
    return data


def _get_fluency_scorer(locale: dict[str, Any] | None = None):
    fp = _resolve_fluency_pack(locale)
    if not fp:
        return None
    scorer_id = str(fp.get("scorer") or "").strip().lower()
    if not scorer_id:
        return None
    anchors_file = str(fp.get("anchors_file") or "")
    resolved = _resolve_pack_file(fp, anchors_file) if anchors_file else None
    cache_key = f"{scorer_id}|{resolved or ''}"
    if cache_key in _SCORER_CACHE:
        return _SCORER_CACHE[cache_key]
    scorer_obj: Any = None
    if scorer_id == "hk_zh":
        try:
            from pathlib import Path
            from .hk_fluency_scorer import HKFluencyScorer

            scorer_obj = HKFluencyScorer(anchors_path=Path(resolved) if resolved else None)
        except Exception:
            scorer_obj = None
    _SCORER_CACHE[cache_key] = scorer_obj
    return scorer_obj


def _pick_collocation_hints(
    items: list[tuple[str, str]],
    locale: dict[str, Any] | None = None,
    max_n: int = 10,
) -> list[str]:
    by_theme = _load_collocations(locale)
    if not by_theme:
        return []
    blob = " ".join(v.lower() for _, v in items)
    scored: list[tuple[int, str]] = []
    for th, kws in _EN_THEME_SIGNALS.items():
        hits = sum(1 for kw in kws if kw in blob)
        if hits > 0 and th in by_theme:
            scored.append((hits, th))
    scored.sort(reverse=True)
    picked: list[str] = []
    for _, th in scored[:3]:
        for ph in by_theme.get(th, [])[:5]:
            if ph not in picked:
                picked.append(ph)
            if len(picked) >= max_n:
                return picked
    return picked

_TAG_LINE_RE = re.compile(r"^\s*\[([A-Z0-9_]+)\]\s*(.*)$")


def _extract_verses_text(target_bundle: dict[str, Any]) -> tuple[str, str]:
    g = target_bundle.get("group") or {}
    ref = str(g.get("ref") or "")
    ch = g.get("c") or ""
    lines = []
    for v in (g.get("verses") or [])[:25]:
        if isinstance(v, dict) and v.get("text"):
            txt = re.sub(r"\s+", "", str(v["text"]))
            lines.append(f"{ch}:{v.get('v')} {txt}")
    return ref, "\n".join(lines)


def _extract_target_questions(target_bundle: dict[str, Any]) -> list[str]:
    out: list[str] = []
    g = target_bundle.get("group") or {}
    qs = g.get("questions") or target_bundle.get("questions") or []
    for q in qs:
        if isinstance(q, dict) and q.get("q"):
            out.append(str(q["q"]).strip())
        elif isinstance(q, str) and q.strip():
            out.append(q.strip())
    return out


def _collect_chunks(
    en_oia: dict[str, Any],
    target_questions: list[str],
) -> tuple[list[tuple[str, list[tuple[str, str]]]], dict[str, Any]]:
    """Extract all translatable prose slots into 3 focused plain-text chunks.

    Returns (chunks, slot_map) where each slot_map[tag] is a callable setter(out_dict, new_text).
    """
    slot_setters: dict[str, Any] = {}
    chunk1: list[tuple[str, str]] = []  # meta + segments + observations + layer_notes + insight
    chunk2: list[tuple[str, str]] = []  # theses + tensions + allusion_notes + divergence_notes
    chunk3: list[tuple[str, str]] = []  # answers + applications + hashtags + glossary

    def _add(chunk: list[tuple[str, str]], tag: str, src: Any, setter: Any) -> None:
        s = str(src or "").strip()
        if not s:
            return
        # Collapse embedded newlines so each tag stays single-line in prompt
        s_one = re.sub(r"\s*\n+\s*", " ", s)
        chunk.append((tag, s_one))
        slot_setters[tag] = setter

    # ── Chunk 1: meta, segments, observations, layer_notes, insight ──
    meta = en_oia.get("meta")
    if isinstance(meta, dict):
        _add(chunk1, "META_TITLE", meta.get("title"), lambda o, v: o["meta"].__setitem__("title", v))
        _add(chunk1, "META_PRIN", meta.get("principle"), lambda o, v: o["meta"].__setitem__("principle", v))
        if isinstance(meta.get("genre_frame"), str) and meta.get("genre_frame").strip():
            _add(chunk1, "META_GENRE", meta.get("genre_frame"), lambda o, v: o["meta"].__setitem__("genre_frame", v))
    rl = en_oia.get("reading_lens")
    if isinstance(rl, dict):
        for rk, rtag in (("speaker_addressee", "RL_SPK"), ("expectation_gap", "RL_GAP"), ("trap_alert", "RL_TRAP")):
            if isinstance(rl.get(rk), str) and rl.get(rk).strip():
                _add(chunk1, rtag, rl.get(rk), lambda o, v, key=rk: o["reading_lens"].__setitem__(key, v))
    ci = en_oia.get("context_insight")
    if isinstance(ci, dict):
        for ck, ctag in (("background_lens", "CI_LENS"), ("misreading_cleared", "CI_TRAP")):
            if isinstance(ci.get(ck), str) and ci.get(ck).strip():
                _add(chunk1, ctag, ci.get(ck), lambda o, v, key=ck: o["context_insight"].__setitem__(key, v))

    for i, seg in enumerate(en_oia.get("segments") or []):
        if isinstance(seg, dict):
            _add(chunk1, f"SEG_{i}_TITLE", seg.get("title"), lambda o, v, idx=i: o["segments"][idx].__setitem__("title", v))
            _add(chunk1, f"SEG_{i}_WHY", seg.get("why"), lambda o, v, idx=i: o["segments"][idx].__setitem__("why", v))

    for i, obs in enumerate(en_oia.get("observations") or []):
        if isinstance(obs, dict):
            _add(chunk1, f"OBS_{i}", obs.get("point"), lambda o, v, idx=i: o["observations"][idx].__setitem__("point", v))

    lnotes = en_oia.get("layer_notes")
    if isinstance(lnotes, dict):
        for k in list(lnotes.keys()):
            if isinstance(lnotes.get(k), str) and lnotes.get(k).strip():
                tag_k = re.sub(r"[^A-Z0-9]", "_", str(k).upper())
                _add(chunk1, f"LN_{tag_k}", lnotes[k], lambda o, v, key=k: o["layer_notes"].__setitem__(key, v))

    ins = en_oia.get("insight")
    if isinstance(ins, dict):
        _add(chunk1, "INS_HEAD", ins.get("headline"), lambda o, v: o["insight"].__setitem__("headline", v))
        _add(chunk1, "INS_BODY", ins.get("body"), lambda o, v: o["insight"].__setitem__("body", v))
    elif isinstance(ins, str) and ins.strip():
        _add(chunk1, "INS_STR", ins, lambda o, v: o.__setitem__("insight", v))

    # ── Chunk 2: theses, tensions, allusion_notes, divergence_notes ──
    for i, th in enumerate(en_oia.get("theses") or []):
        if isinstance(th, dict):
            _add(chunk2, f"THESIS_{i}", th.get("claim"), lambda o, v, idx=i: o["theses"][idx].__setitem__("claim", v))

    for i, ten in enumerate(en_oia.get("tensions") or []):
        if isinstance(ten, dict):
            _add(chunk2, f"TEN_{i}_ISSUE", ten.get("issue"), lambda o, v, idx=i: o["tensions"][idx].__setitem__("issue", v))
            for j, pos in enumerate(ten.get("positions") or []):
                if isinstance(pos, dict):
                    _add(
                        chunk2,
                        f"TEN_{i}_P{j}",
                        pos.get("reading"),
                        lambda o, v, idx=i, pidx=j: o["tensions"][idx]["positions"][pidx].__setitem__("reading", v),
                    )

    for i, al in enumerate(en_oia.get("allusion_notes") or []):
        if isinstance(al, dict):
            _add(chunk2, f"ALLU_{i}", al.get("note"), lambda o, v, idx=i: o["allusion_notes"][idx].__setitem__("note", v))
    for i, pc in enumerate(en_oia.get("parallel_comparison") or []):
        if isinstance(pc, dict):
            for pk, ptag in (("parallel_ref", "REF"), ("only_here", "HERE"), ("only_parallel", "PAR"), ("editorial_shift", "SHIFT")):
                if isinstance(pc.get(pk), str) and pc.get(pk).strip():
                    _add(chunk2, f"PC_{i}_{ptag}", pc.get(pk), lambda o, v, idx=i, key=pk: o["parallel_comparison"][idx].__setitem__(key, v))

    for i, dn in enumerate(en_oia.get("divergence_notes") or []):
        if isinstance(dn, dict):
            _add(chunk2, f"DIV_{i}_NOTE", dn.get("note"), lambda o, v, idx=i: o["divergence_notes"][idx].__setitem__("note", v))
            for j, rd in enumerate(dn.get("readings") or []):
                if isinstance(rd, dict):
                    _add(
                        chunk2,
                        f"DIV_{i}_R{j}",
                        rd.get("represents"),
                        lambda o, v, idx=i, ridx=j: o["divergence_notes"][idx]["readings"][ridx].__setitem__("represents", v),
                    )

    # ── Chunk 3: answers, applications, hashtags, glossary ──
    for i, ans in enumerate(en_oia.get("answers") or []):
        if isinstance(ans, dict):
            q_hint = target_questions[i] if i < len(target_questions) else ""
            src_ans = str(ans.get("answer") or "").strip()
            prompt_src = f"（對應問題：{q_hint}） {src_ans}" if q_hint else src_ans
            _add(chunk3, f"ANS_{i}", prompt_src, lambda o, v, idx=i: o["answers"][idx].__setitem__("answer", v))

    for i, app_item in enumerate(en_oia.get("applications") or []):
        if isinstance(app_item, dict):
            if isinstance(app_item.get("bridge"), str) and app_item.get("bridge").strip():
                _add(chunk3, f"APP_{i}_BRIDGE", app_item.get("bridge"), lambda o, v, idx=i: o["applications"][idx].__setitem__("bridge", v))
            _add(chunk3, f"APP_{i}_FOR", app_item.get("for_whom"), lambda o, v, idx=i: o["applications"][idx].__setitem__("for_whom", v))
            _add(chunk3, f"APP_{i}_PRIN", app_item.get("principle"), lambda o, v, idx=i: o["applications"][idx].__setitem__("principle", v))
            _add(chunk3, f"APP_{i}_Q", app_item.get("question"), lambda o, v, idx=i: o["applications"][idx].__setitem__("question", v))

    for i, ht in enumerate(en_oia.get("hashtags") or []):
        if isinstance(ht, dict):
            _add(chunk3, f"HT_{i}_LABEL", ht.get("label"), lambda o, v, idx=i: o["hashtags"][idx].__setitem__("label", v))
            _add(chunk3, f"HT_{i}_WHY", ht.get("why"), lambda o, v, idx=i: o["hashtags"][idx].__setitem__("why", v))

    for i, gl in enumerate(en_oia.get("glossary") or []):
        if isinstance(gl, dict):
            orig_tok = str(gl.get("orig") or "").strip()
            st_tok = str(gl.get("strong") or "").strip()
            en_gloss = str(gl.get("zh") or "").strip()
            gl_hint = f"{orig_tok} ({st_tok}) = {en_gloss}" if orig_tok else en_gloss
            _add(chunk3, f"GL_{i}", gl_hint, lambda o, v, idx=i: o["glossary"][idx].__setitem__("zh", v))

    MAX_ITEMS_PER_CHUNK = 10
    chunks: list[tuple[str, list[tuple[str, str]]]] = []
    for name, items in (("chunk1_core", chunk1), ("chunk2_interp", chunk2), ("chunk3_apply", chunk3)):
        if not items:
            continue
        if len(items) <= MAX_ITEMS_PER_CHUNK:
            chunks.append((name, items))
        else:
            for part_idx in range(0, len(items), MAX_ITEMS_PER_CHUNK):
                sub = items[part_idx : part_idx + MAX_ITEMS_PER_CHUNK]
                chunks.append((f"{name}_p{part_idx // MAX_ITEMS_PER_CHUNK + 1}", sub))
    return chunks, slot_setters


def _parse_tagged_lines(raw_text: str, valid_tags: set[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    cur_tag: str | None = None
    cur_parts: list[str] = []
    for line in (raw_text or "").splitlines():
        m = _TAG_LINE_RE.match(line)
        if m and m.group(1) in valid_tags:
            if cur_tag is not None:
                parsed[cur_tag] = " ".join(p for p in cur_parts if p).strip()
            cur_tag = m.group(1)
            cur_parts = [m.group(2).strip()] if m.group(2).strip() else []
        elif cur_tag is not None:
            s = line.strip()
            if s and not s.startswith("```"):
                cur_parts.append(s)
    if cur_tag is not None:
        parsed[cur_tag] = " ".join(p for p in cur_parts if p).strip()
    return parsed


def _is_still_english(text: str, tag: str) -> bool:
    s = (text or "").strip()
    if not s:
        return True
    cjk = len(re.findall(r"[\u4e00-\u9fff]", s))
    lat = len(re.findall(r"[A-Za-z]", s))
    if tag.startswith("GL_"):
        return cjk == 0
    if len(s) < 2:
        return True
    return cjk == 0 or (cjk < 3 and lat >= 4)


_CS_ALLOWED_EN = {
    "OIA", "YHWH", "LXX", "KJV", "WEB", "ASV", "YLT", "BBE", "CUV", "CUT", "CUS",
    "WLC", "SBLGNT", "MT", "ANE", "BC", "AD", "ESV", "NIV", "NRSV", "NASB", "BHS",
    "NT", "OT", "DARBY", "WEBSTER", "TSK", "CHIUNL", "WENLI", "AI", "BIBLEOME",
}
_CS_LATIN_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]{2,}(?![A-Za-z0-9_])")
_CS_FOREIGN_RE = re.compile(r"[\u3040-\u30ff\uac00-\ud7af\u0900-\u097f\u0980-\u09ff\u0c00-\u0c7f\u0400-\u04ff\u0e00-\u0e7f]")


def _has_code_switch(text: str, tag: str, lang: str = "zh-HK") -> bool:
    """Detect single-word English or non-target script slips inside zh prose BEFORE oia_sanitizer deletes them."""
    if not lang.lower().startswith("zh"):
        return False
    s = (text or "").strip()
    if not s or tag.startswith("GL_"):
        return False
    if _CS_FOREIGN_RE.search(s):
        return True
    for m in _CS_LATIN_RE.finditer(s):
        w = m.group(0)
        if w.upper() in _CS_ALLOWED_EN or re.fullmatch(r"[HGhg]\d{1,4}", w):
            continue
        return True
    return False


_CANTONESE_COLLOQ_RE = re.compile(
    r"(?:嘅|咗|佢哋|點樣|唔係|係咪|冇|喺|咁樣|嗰個|啲|呢個|用咗|講咗|寫咗)"
)


def _has_cantonese_colloquial(text: str, tag: str, lang: str = "zh-HK") -> bool:
    """Detect spoken Cantonese colloquial particles in formal written zh-HK prose slots."""
    if not lang.lower().startswith("zh"):
        return False
    s = (text or "").strip()
    if not s or tag.startswith(("GL_", "LN_")):
        return False
    return bool(_CANTONESE_COLLOQ_RE.search(s))


def _call_ollama_plain(
    api_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    timeout: int = 180,
    retries: int = 2,
    think: bool = True,
    num_predict: int = 8000,
) -> tuple[str, int]:
    is_openai = api_url.rstrip("/").endswith("/chat/completions")
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if is_openai:
        payload: dict[str, Any] = {
            "model": model,
            "messages": msgs,
            "temperature": 0.42,
            "max_tokens": num_predict,
            "stream": False,
        }
        if not think:
            payload["reasoning_effort"] = "none"
    else:
        payload = {
            "model": model,
            "messages": msgs,
            "stream": False,
            "think": think,
            "options": {"temperature": 0.42, "num_predict": num_predict},
        }
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                api_url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if is_openai:
                msg = ((data.get("choices") or [{}])[0].get("message") or {})
                return str(msg.get("content") or "").strip(), len(str(msg.get("reasoning_content") or ""))
            msg = data.get("message") or {}
            return str(msg.get("content") or "").strip(), len(str(msg.get("thinking") or ""))
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(2)
    raise RuntimeError(f"plain-think ollama call failed: {last_err!r}")


def _build_chunk_prompt(
    ref: str,
    verses_txt: str,
    items: list[tuple[str, str]],
    *,
    is_chunk3: bool = False,
    locale: dict[str, Any] | None = None,
) -> str:
    numbered = "\n".join(f"[{k}] {v}" for k, v in items)
    lang_code = str((locale or {}).get("code") or "zh-HK")
    colloc_hints = _pick_collocation_hints(items, locale=locale, max_n=10)

    # Generic locale-driven prompt for non-zh-HK languages (zero HK corpus leakage)
    if lang_code.lower() not in ("zh-hk", "zh"):
        native_name = str((locale or {}).get("native_name") or lang_code)
        bible_name = str((locale or {}).get("default_bible_name") or native_name)
        guidelines = "\n".join(f"- {g}" for g in ((locale or {}).get("style_guidelines") or []))
        colloc_opt = (
            f"- Idiomatic target-language collocations (use naturally if fitting): {', '.join(colloc_hints)}\n"
            if colloc_hints
            else ""
        )
        return (
            f"You are a senior biblical editor translating study notes into natural, idiomatic {native_name}.\n"
            f"Rules:\n"
            f"- Preserve 100% of the original meaning, nuance, and context without omitting ideas.\n"
            f"- Align direct Bible quotes and proper names with {bible_name} ({ref}) below.\n"
            f"{guidelines}\n"
            f"{colloc_opt}"
            f"- Keep every `[TAG]` prefix verbatim, one line per tag, no extra headings or commentary.\n\n"
            f"## Target Scripture ({ref})\n{verses_txt}\n\n"
            f"## Items ({len(items)})\n{numbered}\n"
        )

    extra_c3 = ""
    if is_chunk3:
        extra_c3 = (
            "6. `ANS_*` 請直接作答（不要在答案內重複抄寫「對應問題：……」）。\n"
            "7. `APP_*_FOR`（應用對象）：**必須完整保留英文中的所有處境與意思細節，切勿省略**，但嚴禁套用「那些……的……的……」歐化長定語；請改用自然中文短分句或「面對……時、……」動詞結構（例：勿譯「那些猶豫是否要針對特定人的獨特恩賜或需求提出要求的領導者」，宜譯「面對具體對象時，猶豫是否該主動詢問其獨特恩賜或需要的領袖」）。\n"
            "8. `APP_*_PRIN`（原則參考）：完整保留原意並以自然中文動詞改寫歐化句式（例：勿譯「賦予個人表達並承擔……的力量」，宜譯「讓對方有力量說出……並主動承擔……」）；若含經文直引，須對齊下方和合本字句。\n"
            "9. `APP_*_Q` 必須是開放反思問句（以「？」結尾），**嚴禁使用「你應該」「你要」「你必須」「你哋要」「請你」「試吓你」「你就要」「務要你」**。\n"
            "10. `GL_*` 只輸出簡潔中文詞義（2–8 個中文字，例：「聖靈」「創造」「定罪」），不要重複原文字或編號。\n"
            "11. `HT_*_LABEL` 輸出簡潔中文標籤名（4–8 字）。\n"
        )
    colloc_line = (
        f"   - 本段可參考之地道香港中文搭配詞組（按語境自然選用，勿硬湊）：{'、'.join(colloc_hints)}。\n"
        if colloc_hints
        else ""
    )
    return f"""你是一位香港資深牧師兼中文文字編輯。請把下方每條英文查經筆記，**完全忘掉英文句式，徹底意譯重寫**成自然流暢、鏗鏘有力的繁體中文（zh-HK 書面語）。

寫作要求（嚴格遵守）：
1. **全意保留＋自然重組（信與達兼備）**：**必須完整保留英文原文中的所有意思、層次與細節，嚴禁為求簡短而刪減或淡化原意**；先徹底讀懂神學與經文含義，再用道地自然的中文語序重新表達，不要英漢逐字直譯。
2. **拆解英文長定語與歐化動賓句式**：遇英文 `who / that / which` 長從句，**嚴禁硬套「那些……的……的……」或連串多層「的」字定語**，改用自然中文短分句或「當……時／面對……時……」結構；以下實證高頻翻譯腔一律改寫：`敘事→故事／記載`、`領導者→領袖`、`機制→方式／規律`、`框架→架構／視野`、`個體→個人`、`社區→群體`、`作為一種→是／成為`、`本體論→本質`、`認識論→認知`、`透過……來→藉著……`、`賦予……的力量→讓人有力量`、`進行＋動詞→直接用具體動詞`、`針對……提出→向……詢問／提出`。
{colloc_line}3. **對齊下方繁體和合本經文與引文**：凡直接引用本段聖經句子（特別是引號內的經文）及神名／專名／重要詞彙（如「神」「起初」「肉體」「聖靈」「使者」），**必須直接採用下方和合本措辭**，切勿將英文經文引句另行重譯。
4. **純繁體香港書面語（零粵語口語、零裁決式語氣）**：嚴禁簡體字；嚴禁任何粵語口語字（包括「嘅／咗／佢哋／點樣／喺／唔係／係咪／冇／啲／咁樣」）；嚴禁裁決式語氣（「顯然是」「毫無疑問」「正確的理解是」「無可否認」）；散文內**禁止殘留英文單字或拉丁音譯**（例如 `vav`, `pneuma`, `logos`, `bərēʾ`）；如原句帶有希臘文或希伯來文原文字（如 `πνεῦμα`、`אֱלֹהִים`），可按需要保留原文字或自然化入中文。
5. **嚴格保留每一行開頭的 `[標籤]`**，每條一行對應輸出，不要漏掉任何一條，不要輸出任何標題或額外說明。
{extra_c3}
## 本段繁體和合本經文（{ref}）
{verses_txt}

## 待意譯重寫條目（共 {len(items)} 條）
{numbered}
"""


def _fluency_polish_tags(
    all_translated: dict[str, str],
    tag_to_src: dict[str, str],
    ref: str,
    verses_txt: str,
    *,
    api_url: str,
    model: str,
    sys_prompt: str,
    locale: dict[str, Any] | None = None,
    score_threshold: float | None = None,
    max_polish_tags: int | None = None,
) -> dict[str, Any]:
    """Locale-scoped post-translation fluency gate + surgical think=False micro-polish on flagged tags only."""
    fp = _resolve_fluency_pack(locale)
    scorer = _get_fluency_scorer(locale)
    if not fp or not scorer:
        return {"enabled": False, "locale": (locale or {}).get("code")}
    if score_threshold is None:
        score_threshold = float(fp.get("score_threshold", 82.0))
    if max_polish_tags is None:
        max_polish_tags = int(fp.get("max_polish_tags", 6))

    prose_tags = [
        k for k in all_translated
        if not k.startswith(("GL_", "HT_", "META_TITLE")) and not k.endswith("_TITLE")
    ]
    whole_before = scorer.score_text("\n".join(all_translated[k] for k in prose_tags))["score"]

    hard_flags = (
        "naxie_long_attr",
        "long_pre_de",
        "empower_calque",
        "zhendui_calque",
        "touguo_lai",
        "triple_de",
        "jinxing_calque",
        "academic_jargon",
        "non_hk_idiom",
    )
    flagged: list[tuple[float, str, dict[str, Any]]] = []
    for k in prose_tags:
        r = scorer.score_text(all_translated[k])
        has_hard = any(fl.split(":")[0] in hard_flags for fl in r.get("flags") or [])
        if r["score"] < score_threshold or has_hard:
            flagged.append((r["score"], k, r))

    if not flagged:
        return {
            "enabled": True,
            "fluency_before": whole_before,
            "fluency_after": whole_before,
            "flagged_count": 0,
            "polished_tags": [],
            "polish_elapsed_s": 0.0,
        }

    flagged.sort(key=lambda x: x[0])
    chosen = flagged[:max_polish_tags]
    t_pol = time.time()
    blocks = []
    for _, k, r in chosen:
        src_en = tag_to_src.get(k, "")
        tips = "；".join(r.get("suggestions") or ["改順中文語序並去歐化翻譯腔"])
        blocks.append(f"[{k}]\n英文原意：{src_en}\n現有譯文：{all_translated[k]}\n修改提示：{tips}")

    polish_prompt = (
        f"你是資深香港繁體中文聖經文字編輯。以下 {len(chosen)} 條譯文被檢出有翻譯腔、非港式書面語或歐化長定語。\n"
        "請逐條潤色改寫，**嚴格遵守**：\n"
        "1. **100% 保留英文原意與所有細節，嚴禁刪減或改變神學意思**。\n"
        "2. **拆解長句而非只刪虛詞**：遇到超過 15 字的歐化長定語（「那些……的……」「……所進行……的……」）或三層「的」，不可只機械刪除「的／了」充數，必須主動拆成自然流暢的中文動詞短句，徹底消除「賦予……的力量／透過……來／進行……」等句式。\n"
        "3. **香港地道書面用詞**：使用香港教會與知識分子慣用語（用「藉著／透過」而非「藉由」、用「心懷／藏著」而非「懷揣著」、用「提升至」而非「提升到了」、用「領袖／個人」而非「領導者／個體」）。\n"
        "4. **嚴禁新塞入任何英文單字、拉丁音譯、Markdown 星號或 Strong's 編號**（例如絕不可出現 `weqatal`、`*himation*`，亦不可把英文中的 `H1060`、`G3056` 等編號新塞入原中文無編號的句子）；希伯來／希臘原文字形須原樣保留；引用聖經文句須對齊下方繁體和合本。\n"
        "5. 凡 `APP_*_FOR`（對象欄）必須輸出完整名詞短語（如「面對……時猶豫是否……的領袖／信徒」），**嚴禁以「……」省略號或句號作結**。\n"
        "6. 只按 `[標籤] 改寫後中文` 格式逐條輸出，不要任何解釋或額外標題。\n\n"
        f"## 本段繁體和合本經文（{ref}）\n{verses_txt}\n\n"
        "## 待潤色條目\n" + "\n\n".join(blocks)
    )

    _LATIN_OR_CODE_RE = re.compile(r"\b[A-Za-z]{2,}\b|\b[HG]\d{2,5}\b")
    polished_tags: list[str] = []
    try:
        raw_p, _ = _call_ollama_plain(
            api_url, model, sys_prompt, polish_prompt, timeout=90, retries=1, think=False, num_predict=2500
        )
        got_p = _parse_tagged_lines(raw_p, {k for _, k, _ in chosen})
        for old_score, k, old_res in chosen:
            cand = (got_p.get(k) or "").strip()
            if not cand or _is_still_english(cand, k) or _has_code_switch(cand, k, str((locale or {}).get("code") or "zh-HK")) or _has_cantonese_colloquial(cand, k, str((locale or {}).get("code") or "zh-HK")):
                continue
            old_txt = all_translated[k]
            # Reject if polish introduced any new Latin words, Strong's codes (H/G####), or markdown asterisks
            old_lat = set(_LATIN_OR_CODE_RE.findall(old_txt))
            new_lat = set(_LATIN_OR_CODE_RE.findall(cand))
            if (new_lat - old_lat) or ("*" in cand and "*" not in old_txt):
                continue
            # Reject incomplete APP_*_FOR phrases ending in ellipsis
            if k.startswith("APP_") and k.endswith("_FOR") and cand.rstrip().endswith(("…", "...", "便")):
                continue
            old_glyphs = set(_ORIG_GLYPH_RE.findall(old_txt))
            if old_glyphs and not old_glyphs.issubset(set(_ORIG_GLYPH_RE.findall(cand))):
                continue
            len_ratio = len(cand) / max(len(old_txt), 1)
            if not (0.65 <= len_ratio <= 1.55):
                continue
            new_res = scorer.score_text(cand)
            new_score = new_res["score"]
            old_hard = sum(1 for fl in (old_res.get("flags") or []) if fl.split(":")[0] in hard_flags)
            new_hard = sum(1 for fl in (new_res.get("flags") or []) if fl.split(":")[0] in hard_flags)
            if new_score >= old_score + 2.0 or (new_hard < old_hard and new_score >= old_score):
                all_translated[k] = cand
                polished_tags.append(k)
    except Exception:
        pass

    whole_after = scorer.score_text("\n".join(all_translated[k] for k in prose_tags))["score"]
    return {
        "enabled": True,
        "fluency_before": whole_before,
        "fluency_after": whole_after,
        "flagged_count": len(flagged),
        "polished_tags": polished_tags,
        "polish_elapsed_s": round(time.time() - t_pol, 1),
    }


def localize_oia_plain_think(
    en_oia: dict[str, Any],
    target_bundle: dict[str, Any],
    *,
    pid: int,
    lang: str = "zh-HK",
    api_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_PLAIN_MODEL,
    timeout: int = 180,
    retries: int = 2,
) -> dict[str, Any]:
    """De-JSONed plain-text + think=True local Stage 2 localizer."""
    t0 = time.time()
    locale = load_locale_pack(lang)
    ref, verses_txt = _extract_verses_text(target_bundle)
    target_qs = _extract_target_questions(target_bundle)
    chunks, slot_setters = _collect_chunks(en_oia, target_qs)

    if lang.lower() in ("zh-hk", "zh"):
        sys_prompt = (
            "你是精通繁體中文寫作的資深香港聖經教師與文字編輯，擅長把英文查經筆記轉化為清澈自然、"
            "毫無翻譯腔的繁體中文書面語。嚴格按照 `[標籤] 內容` 格式逐條輸出。"
            "內部思考務必簡短精煉（每條一兩句定調即可，切勿在思考內反覆草擬或重寫整段），直接輸出最終譯文。"
            "嚴禁在中文句子內夾雜任何英文單詞（例如 to/expose/sharp/covenant）、拉丁轉寫或日韓泰俄字元；除 Strong 編號（如 H5650）與譯本代號（如 LXX/KJV）外，一律寫成純粹自然的香港繁體中文。"
        )
    else:
        native_name = str(locale.get("native_name") or lang)
        sys_prompt = (
            f"You are an expert biblical translator and editor in {native_name}. "
            "Translate each `[TAG] content` line into natural, idiomatic prose strictly preserving `[TAG]` prefixes."
        )

    all_translated: dict[str, str] = {}
    chunk_timings: dict[str, float] = {}
    total_think_chars = 0
    retry_tags_count = 0

    for cname, items in chunks:
        ct0 = time.time()
        valid_tags = {k for k, _ in items}
        is_c3 = cname.startswith("chunk3_apply")
        prompt = _build_chunk_prompt(ref, verses_txt, items, is_chunk3=is_c3, locale=locale)
        raw, tchars = _call_ollama_plain(api_url, model, sys_prompt, prompt, timeout=timeout, retries=retries, think=True, num_predict=10000)
        total_think_chars += tchars
        got = _parse_tagged_lines(raw, valid_tags)

        # Retry any missing, still-English, or code-switched tags in small <=5-item batches
        missing = [(k, v) for k, v in items if k not in got or _is_still_english(got[k], k) or _has_code_switch(got[k], k, lang) or _has_cantonese_colloquial(got[k], k, lang)]
        if missing:
            retry_tags_count += len(missing)
            for m_idx in range(0, len(missing), 5):
                sub_m = missing[m_idx : m_idx + 5]
                p_miss = _build_chunk_prompt(ref, verses_txt, sub_m, is_chunk3=is_c3, locale=locale)
                if lang.lower().startswith("zh"):
                    p_miss += "\n⚠️ 上次輸出夾雜英文、外語或粵語口語字（如「嘅／咗／佢哋／點樣／喺／唔係」），今次務必 100% 改寫為純正香港標準書面繁體中文，零口語字、零英文單詞、零「顯然是／毫無疑問」。\n"
                raw2, tchars2 = _call_ollama_plain(api_url, model, sys_prompt, p_miss, timeout=90, retries=1, think=False, num_predict=2500)
                total_think_chars += tchars2
                got2 = _parse_tagged_lines(raw2, {k for k, _ in sub_m})
                for k, v in got2.items():
                    if not _is_still_english(v, k) and ((not _has_code_switch(v, k, lang) and not _has_cantonese_colloquial(v, k, lang)) or k not in got):
                        got[k] = v

        all_translated.update(got)
        chunk_timings[cname] = round(time.time() - ct0, 1)

    # Final ultra-fast rescue pass (think=False, <=4 tags/batch) for any stubborn missing/English tags
    tag_to_src = {k: v for _, items in chunks for k, v in items}
    missing_pre = [k for k in slot_setters if k not in all_translated or _is_still_english(all_translated[k], k) or _has_code_switch(all_translated[k], k, lang) or _has_cantonese_colloquial(all_translated[k], k, lang)]
    if missing_pre and len(missing_pre) <= max(12, int(len(slot_setters) * 0.25)):
        retry_tags_count += len(missing_pre)
        for m_idx in range(0, len(missing_pre), 4):
            sub_tags = missing_pre[m_idx : m_idx + 4]
            sub_m = [(k, tag_to_src[k]) for k in sub_tags if k in tag_to_src]
            if not sub_m:
                continue
            is_c3_sub = any(k.startswith(("ANS_", "APP_", "HT_", "GL_")) for k, _ in sub_m)
            p_fast = _build_chunk_prompt(ref, verses_txt, sub_m, is_chunk3=is_c3_sub, locale=locale)
            try:
                raw_f, _ = _call_ollama_plain(api_url, model, sys_prompt, p_fast, timeout=60, retries=1, think=False, num_predict=2048)
                got_f = _parse_tagged_lines(raw_f, {k for k, _ in sub_m})
                for k, v in got_f.items():
                    if not _is_still_english(v, k) and ((not _has_code_switch(v, k, lang) and not _has_cantonese_colloquial(v, k, lang)) or k not in all_translated):
                        all_translated[k] = v
            except Exception:
                pass

    # ZERO-TOLERANCE coverage gate: NEVER let untranslated English slip to oia_sanitizer and become 'to , of' residue!
    missing_final = [k for k in slot_setters if k not in all_translated or _is_still_english(all_translated[k], k)]
    if missing_final:
        return {
            "parsed": None,
            "repaired": False,
            "elapsed_s": round(time.time() - t0, 1),
            "errors": [f"plain_think zero-tolerance missing {len(missing_final)}/{len(slot_setters)} tags: {missing_final[:8]}"],
            "ensemble": {"decision": "plain_think_incomplete", "chunk_timings": chunk_timings},
        }

    # Locale-scoped post-translation fluency gate + surgical think=False micro-polish on flagged tags only
    fluency_info = _fluency_polish_tags(
        all_translated,
        tag_to_src,
        ref,
        verses_txt,
        api_url=api_url,
        model=model,
        sys_prompt=sys_prompt,
        locale=locale,
    )

    # Reassemble into a deep copy of en_oia (100% of locked fields stay intact!)
    out = copy.deepcopy(en_oia)
    for tag, setter in slot_setters.items():
        if tag in all_translated and not _is_still_english(all_translated[tag], tag):
            val = all_translated[tag].strip()
            # Clean any accidental leading/trailing markdown bold or quotes on glossary/labels
            if tag.startswith("GL_"):
                val = re.sub(r"^[「『\"'*•\-\s]+|[」』\"'*\s。\.]+$", "", val)[:24].strip()
                if not val:
                    val = "原文用詞"
            elif (tag.startswith("APP_") and tag.endswith("_FOR")) or (tag.startswith("HT_") and tag.endswith("_LABEL")):
                val = val.rstrip("。.!！ ")
            elif tag.startswith("APP_") and tag.endswith("_Q") and not any(ch in val for ch in "？?"):
                val = val.rstrip("。.") + "？"
            setter(out, val)

    # Deterministic localization of context_insight.source_tags (avoid oia_sanitizer stripping English tags to "")
    _CI_TAG_ZH_MAP = {
        "geo": "古代地理", "geography": "古代地理",
        "kinship": "實證家譜", "genealogy": "實證家譜",
        "chrono/calendar": "時間年曆", "chrono": "時間年曆", "chronology": "時間年曆", "calendar": "希伯來年曆",
        "realia": "考古實物", "archaeology": "考古實物", "inscription": "一線銘文",
        "culture": "時代文化", "cultural": "時代文化",
        "anti-myth": "假考古排雷", "antimyth": "假考古排雷",
    }
    if str(lang or "").lower().startswith("zh") and isinstance(out.get("context_insight"), dict):
        raw_tags = out["context_insight"].get("source_tags")
        if isinstance(raw_tags, list):
            mapped_tags = []
            for tg in raw_tags:
                s_tg = str(tg or "").strip()
                if not s_tg:
                    continue
                mapped_tags.append(_CI_TAG_ZH_MAP.get(s_tg.lower(), s_tg))
            out["context_insight"]["source_tags"] = mapped_tags

    # Deterministic structural lock + locale cleanups + glossary + sanitizer
    out = lock_structure_from_en(out, en_oia, target_bundle, locale)
    out = apply_locale_cleanups(out, locale)
    autofill_missing_glossary(out, target_bundle, lang=lang)
    prune_excess_uncited_glossary(out, bundle=target_bundle)
    out, san_stats = sanitize_oia_before_import(out, pid, lang=lang, bundle=target_bundle)

    elapsed = round(time.time() - t0, 1)
    return {
        "parsed": out,
        "repaired": retry_tags_count > 0,
        "elapsed_s": elapsed,
        "errors": [],
        "san_stats": san_stats,
        "ensemble": {
            "decision": "plain_think_host",
            "winner": "host",
            "mode": "plain_think_3chunk",
            "model": model,
            "chunk_timings": chunk_timings,
            "think_chars": total_think_chars,
            "retried_tags": retry_tags_count,
            "missing_after_retry": len(missing_final),
            "fluency": fluency_info,
            "host": {"passed": True, "elapsed_s": elapsed},
            "peer": {"passed": None, "elapsed_s": 0.0},
        },
    }
