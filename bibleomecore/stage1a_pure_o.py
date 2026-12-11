"""Option B — Stage 1a: Physically Isolated Pure Text-Only Observation (O) Engine.

Strict hermeneutical firewall:
  - Stage 1a sees ONLY the passage verses, original WLC/OpenGNT word-by-word morphology/lexicon,
    and purely textual mechanical signals (who/where/when, cues, repeats, chiasm, polysemy, BibleML).
  - Stage 1a is PHYSICALLY BLIND to external historical dates/timelines (mesh_facts), external
    biographies/kinship (kg_facts), cross-references (xrefs/allusions/anchors), and prior KAL notes.
  - Produces verified `segments`, `observations`, and `layer_notes` that are then locked before
    Stage 1b unlocks the Time/Place/People Historical Bridge for Interpretation (I) & Application (A).
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Callable

from .checker import extract_json_object
from .client import _extract_bibleml_blocks, extract_polysemy_hints
from .gateway import make_llm_caller
from .lang_profiles import get_profile

_EXTERNAL_ERA_RE = re.compile(
    r"(?:\b\d{1,4}\s*(?:BC|BCE|AD|CE)\b|\b(?:BC|AD)\s*\d{1,4}\b|主前\s*\d+|主後\s*\d+|公元前?\s*\d+)",
    re.I,
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

PURE_O_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "v_start": {"type": "integer"},
                    "v_end": {"type": "integer"},
                    "level": {"type": "integer"},
                    "label": {"type": "string"},
                },
                "required": ["v_start", "v_end", "level", "label"],
            },
        },
        "observations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string"},
                    "point": {"type": "string"},
                    "support": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "b": {"type": "integer"},
                                "c": {"type": "integer"},
                                "v": {"type": "integer"},
                            },
                            "required": ["b", "c", "v"],
                        },
                    },
                },
                "required": ["kind", "point", "support"],
            },
        },
        "layer_notes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "layer": {"type": "string"},
                    "note": {"type": "string"},
                },
                "required": ["layer", "note"],
            },
        },
    },
    "required": ["segments", "observations", "layer_notes"],
}


def build_stage1a_pure_o_prompt(bundle: dict[str, Any], *, lang: str = "en") -> str:
    """Build a physically isolated pure-text O prompt (ZERO mesh/kg/xrefs/KAL/history)."""
    prof = get_profile(lang)
    is_en = prof.code == "en"
    g = bundle["group"]
    vdet = bundle.get("verses_detail") or {}
    b, c, v0, v1 = int(g["b"]), int(g["c"]), int(g["v_start"]), int(g["v_end"])
    ref = g.get("ref") or f"b={b} {c}:{v0}-{v1}"

    _GENRE_EN = {
        "記敘": "Narrative", "律法": "Law", "詩歌智慧": "Poetry & Wisdom",
        "先知": "Prophecy", "論說": "Epistle / Discourse", "啟示": "Apocalyptic",
    }
    raw_genre = str(g.get("genre_label") or g.get("genre") or "").strip()
    genre_disp = _GENRE_EN.get(raw_genre, "Biblical Text" if _CJK_RE.search(raw_genre) else raw_genre) if is_en else raw_genre

    lines: list[str] = []
    if is_en:
        lines.append(
            f"# Stage 1a: Pure Text-Only Observation (O) for **{ref}** "
            f"(b={b}, c={c}, v={v0}..{v1}, genre={genre_disp})"
        )
        lines.append(
            "OBJECTIVITY LAW: Report ONLY facts directly observable inside the verses and original-language "
            "words below (structure, contrasts, repetitions, grammatical shifts, wordplay, deliberate silences). "
            "STRICTLY FORBIDDEN: external BC/AD dates, extra-biblical history, cross-book theological claims, "
            "or sermonizing. Every `support` item MUST use exact b={b}, c={c}, and v in {v0}..{v1}.".format(
                b=b, c=c, v0=v0, v1=v1
            )
        )
    else:
        lines.append(
            f"# Stage 1a：純文本客觀觀察（O 層盲讀）— **{ref}**（座標 b={b}, c={c}, v={v0}..{v1}，文體：{g.get('genre','')}）"
        )
        lines.append(
            "【純文本客觀鐵律】只准從以下本段經文與原文字詞搵出肉眼可見嘅事實（段落結構、對比轉折、重複詞根、文法詞態變化、留白）。"
            f"嚴禁寫入經文無提及嘅主前／主後年份、外部歷史推論或跨卷神學演繹。所有 support 座標必須為 b={b}, c={c}, v∈[{v0}..{v1}]。"
        )

    lines.append("")
    lines.append("## 1. Passage Verses" if is_en else "## 1. 本段經文")
    for v in g.get("verses") or []:
        if isinstance(v, dict):
            lines.append(f"- {{b:{b}, c:{c}, v:{v['v']}}} {v.get('text', '')}")

    # Original word tokens & lexicon (pure text, zero external history)
    if vdet:
        lines.append("")
        lines.append("## 2. Original Word-by-Word Tokens & Lexicon" if is_en else "## 2. 原文逐字詞表與詞典")
        _skip = {
            "H853", "H3808", "H834", "H1931", "H2088", "H3605", "H5921", "H413", "H4480",
            "G3588", "G2532", "G846", "G1722", "G1519", "G3739",
        }
        lex_seen: dict[str, str] = {}
        for v in g.get("verses") or []:
            vn = str(v["v"])
            vd = vdet.get(vn) or {}
            wlist = vd.get("words") or []
            if not wlist:
                continue
            toks = []
            for w in wlist:
                lm = w.get("lemma") or w.get("l") or ""
                st = w.get("strong") or w.get("s") or ""
                mo = w.get("morph") or w.get("m") or ""
                df_txt = (w.get("definition") or "").strip()
                toks.append(f"{lm}[{st}|{mo}]")
                if st and st.upper() not in _skip and st not in lex_seen and df_txt:
                    lex_seen[st] = f"{lm} ({st}): {df_txt[:70]}"
            lines.append(f"- v{vn}: " + " ".join(toks[:28]))
        if lex_seen:
            lines.append("### Lexicon" if is_en else "### 核心原文字義")
            for desc in list(lex_seen.values())[:28]:
                lines.append(f"- {desc}")

    # Purely textual mechanical signals
    lines.append("")
    lines.append("## 3. Mechanical Textual Signals" if is_en else "## 3. 文本結構與詞彙訊號")
    lines.append(f"- who: {json.dumps(g.get('who'), ensure_ascii=False)}")
    lines.append(f"- where: {json.dumps(g.get('where'), ensure_ascii=False)}")
    lines.append(f"- when: {json.dumps(g.get('when'), ensure_ascii=False)}")
    lines.append(f"- cues: {json.dumps(g.get('cues'), ensure_ascii=False)}")
    lines.append(f"- repeats: {json.dumps(g.get('repeats'), ensure_ascii=False)}")

    chiasm = bundle.get("chiasm")
    if isinstance(chiasm, dict) and chiasm.get("units"):
        u_txts = [
            f"{u.get('label','')}({u.get('ref','')}{' *center' if u.get('center') else ''})"
            for u in chiasm["units"] if isinstance(u, dict)
        ]
        lines.append("- chiasm: " + " / ".join(u_txts))

    phints = extract_polysemy_hints(bundle, lang=prof.code, max_items=5)
    if phints:
        lines.append("### Root Repetitions / Wordplay Clues" if is_en else "### 同字根重複與雙關線索")
        for h in phints:
            vstr = ",".join(f"v{x}" for x in h["verses"][:8])
            lines.append(f"- {h['strong']} `{h['lemma']}` ({vstr}): {h['summary_def']}")

    bml_lines = _extract_bibleml_blocks(bundle.get("bibleml") or {}, is_en=is_en)
    if bml_lines:
        lines.extend(bml_lines[:8])

    lines.append("")
    if is_en:
        lines.append(
            "Output ONLY one valid JSON object with keys `segments`, `observations`, `layer_notes`:\n"
            f"- `segments`: continuous level-1 units tiling EXACTLY v={v0}..{v1} with zero gaps/overlaps.\n"
            "- `observations`: 4-6 crisp, concrete textual observations (kind MUST be one of: repeat/contrast/order/actor/place/time/grammar/structure/quote/omission/voice_silence/parallel_diff/lexical_trap/macro_frame), each backed by 1-3 in-passage `support` coords. ZERO BC/AD years, ZERO Chinese characters, and ZERO inferred motives or cross-book theology inside observations (O/I purity firewall).\n"
            "- `layer_notes`: 2-3 concise structural/lexical layer notes (layer in cues/repeats/grammar/structure)."
        )
    else:
        lines.append(
            "只輸出單一合法 JSON 物件，包含 `segments`、`observations`、`layer_notes`：\n"
            f"- `segments`：level=1 必須連續完整覆蓋 v={v0}..{v1}（無缺口無重疊）。\n"
            "- `observations`：4–6 條純文本具體觀察（對比／重複／結構／文法／細節／留白），每條附 1–3 個本段 `support` 座標；嚴禁寫入主前／主後年份或經外歷史。\n"
            "- `layer_notes`：2–3 條精簡結構／詞彙層筆記。"
        )
    return "\n".join(lines)


def _check_segments_tiling(segs: list[Any], v0: int, v1: int) -> list[str]:
    """Verify level-1 segments continuously tile [v0..v1] with zero gaps or overlaps."""
    l1 = [s for s in segs if isinstance(s, dict) and int(s.get("level") or 0) == 1]
    if not l1:
        return ["segments must contain at least one level=1 segment"]
    l1.sort(key=lambda s: (int(s.get("v_start") or 0), int(s.get("v_end") or 0)))
    errs: list[str] = []
    if int(l1[0].get("v_start") or 0) != v0:
        errs.append(f"level 1 first segment starts at v{l1[0].get('v_start')} (expected v{v0})")
    prev_end = v0 - 1
    for s in l1:
        a, b = int(s.get("v_start") or 0), int(s.get("v_end") or 0)
        if a > b:
            errs.append(f"segment v_start {a} > v_end {b}")
        elif a != prev_end + 1:
            errs.append(f"segment gap/overlap between v{prev_end} and v{a}")
        prev_end = b
    if prev_end != v1:
        errs.append(f"level 1 last segment ends at v{prev_end} (expected v{v1})")
    return errs


def validate_stage1a_pure_o(
    obj: Any,
    bundle: dict[str, Any],
    *,
    lang: str = "en",
) -> tuple[bool, list[str], dict[str, Any] | None]:
    """Deterministically validate Stage 1a Pure Text-Only O output."""
    if not isinstance(obj, dict):
        return False, ["Stage 1a output must be a JSON object"], None
    g = bundle["group"]
    b, c, v0, v1 = int(g["b"]), int(g["c"]), int(g["v_start"]), int(g["v_end"])
    is_en = str(lang).lower().startswith("en")
    errs: list[str] = []

    # 1. Segments tiling
    segs = obj.get("segments")
    if not isinstance(segs, list) or not segs:
        errs.append("segments must be a non-empty list")
    else:
        t_errs = _check_segments_tiling(segs, v0, v1)
        errs.extend(t_errs[:3])

    # 2. Observations purity + in-passage support
    obs = obj.get("observations")
    if not isinstance(obs, list) or len(obs) < 3:
        errs.append("observations must contain at least 3 pure-text items")
    else:
        for i, item in enumerate(obs, 1):
            if not isinstance(item, dict):
                errs.append(f"observations[{i}] must be object")
                continue
            pt = str(item.get("point") or "").strip()
            if len(pt) < 12:
                errs.append(f"observations[{i}].point too short")
            if is_en and _CJK_RE.search(pt):
                errs.append(f"observations[{i}].point contains stray CJK")
            if _EXTERNAL_ERA_RE.search(pt):
                errs.append(f"observations[{i}].point leaks external BC/AD year into pure O")
            sup = item.get("support")
            if not isinstance(sup, list) or not sup:
                errs.append(f"observations[{i}] missing in-passage support")
            else:
                for ref in sup:
                    if not isinstance(ref, dict):
                        errs.append(f"observations[{i}] bad support item")
                        break
                    rb, rc, rv = ref.get("b"), ref.get("c"), ref.get("v")
                    if rb != b or rc != c or not isinstance(rv, int) or not (v0 <= rv <= v1):
                        errs.append(
                            f"observations[{i}] support ({rb},{rc},{rv}) outside passage b={b},c={c},v={v0}..{v1}"
                        )
                        break

    # 3. layer_notes
    ln = obj.get("layer_notes")
    if not isinstance(ln, list):
        errs.append("layer_notes must be a list")
    elif is_en:
        for i, item in enumerate(ln, 1):
            if isinstance(item, dict) and _CJK_RE.search(str(item.get("note") or "")):
                errs.append(f"layer_notes[{i}] contains stray CJK")

    if errs:
        return False, errs, None
    _valid_kinds = {"repeat", "contrast", "order", "actor", "place", "time", "grammar", "structure", "quote", "omission"}
    norm_obs = []
    for item in obs[:6]:
        it = dict(item)
        rk = str(it.get("kind") or "").strip().lower()
        if rk not in _valid_kinds:
            if any(w in rk for w in ("repeat", "repet", "recur", "lexical")):
                rk = "repeat"
            elif any(w in rk for w in ("contrast", "shift", "polar", "antith", "oppos")):
                rk = "contrast"
            elif any(w in rk for w in ("order", "sequen", "progress", "escalat")):
                rk = "order"
            elif any(w in rk for w in ("actor", "speaker", "addressee", "person", "character")):
                rk = "actor"
            elif any(w in rk for w in ("place", "spatial", "locat", "geo")):
                rk = "place"
            elif any(w in rk for w in ("time", "temp", "chron", "duration")):
                rk = "time"
            elif any(w in rk for w in ("gramm", "verb", "tense", "voice", "syntax", "morph")):
                rk = "grammar"
            elif any(w in rk for w in ("quote", "allu", "citat")):
                rk = "quote"
            elif any(w in rk for w in ("omit", "omiss", "silen", "absen", "gap")):
                rk = "omission"
            else:
                rk = "structure"
        it["kind"] = rk
        norm_obs.append(it)
    clean = {
        "segments": segs,
        "observations": norm_obs,
        "layer_notes": ln[:4],
    }
    return True, [], clean


def run_stage1a_pure_o(
    bundle: dict[str, Any],
    *,
    lang: str = "en",
    llm_call: Callable[..., str] | None = None,
    max_repairs: int = 1,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Execute Stage 1a Pure Text-Only Observation on local LLM with deterministic gate check."""
    t0 = time.time()
    caller = llm_call
    if caller is None:
        host_url = os.environ.get("BIBLEOME_GRAFT_URL", "http://127.0.0.1:11434/api/chat")
        host_model = os.environ.get("BIBLEOME_STAGE1A_MODEL", os.environ.get("BIBLEOME_GRAFT_MODEL", "gemma26-duet:latest"))
        if host_model == "gemma26-duet":
            host_model = "gemma26-duet:latest"
        caller = make_llm_caller(
            api_url=host_url,
            model=host_model,
            timeout=120,
            retries=1,
            think=False,
            json_mode=True,
            temperature=0.15,
            max_tokens=1800,
        )

    prompt = build_stage1a_pure_o_prompt(bundle, lang=lang)
    base_msgs = [
        {
            "role": "system",
            "content": (
                "You are a disciplined inductive Bible observer performing Stage 1a (Pure Text-Only O). "
                "Report ONLY facts directly visible in the passage text and original words. NEVER inject external dates or history. "
                "Output ONLY valid JSON with keys: segments, observations, layer_notes."
            ),
        },
        {"role": "user", "content": prompt},
    ]

    msgs = list(base_msgs)
    last_errs: list[str] = []
    repaired = False
    for attempt in range(max_repairs + 1):
        try:
            try:
                raw = caller(msgs, json_schema=PURE_O_SCHEMA)
            except TypeError:
                raw = caller(msgs)
            obj, perr = extract_json_object(raw)
        except Exception as exc:
            last_errs = [f"stage1a_exception: {exc!r}"[:160]]
            break
        if not isinstance(obj, dict):
            last_errs = [f"JSON parse failed: {perr}"]
            if attempt < max_repairs:
                repaired = True
                msgs = base_msgs + [
                    {"role": "assistant", "content": str(raw)[:1200]},
                    {"role": "user", "content": "Output ONLY valid JSON with keys segments, observations, layer_notes."},
                ]
                continue
            break

        ok, errs, clean = validate_stage1a_pure_o(obj, bundle, lang=lang)
        if ok and clean is not None:
            return clean, {
                "ok": True,
                "repaired": repaired,
                "obs_count": len(clean["observations"]),
                "seg_count": len(clean["segments"]),
                "elapsed_s": round(time.time() - t0, 2),
            }
        last_errs = errs
        if attempt < max_repairs:
            repaired = True
            err_txt = "\n".join(f"- {e}" for e in errs[:6])
            msgs = base_msgs + [
                {"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)[:2000]},
                {
                    "role": "user",
                    "content": (
                        f"Fix ALL validation issues in your Stage 1a Pure-O JSON:\n{err_txt}\n"
                        "Output ONLY the corrected JSON with keys segments, observations, layer_notes."
                    ),
                },
            ]

    return None, {
        "ok": False,
        "repaired": repaired,
        "errors": last_errs[:4],
        "elapsed_s": round(time.time() - t0, 2),
    }
