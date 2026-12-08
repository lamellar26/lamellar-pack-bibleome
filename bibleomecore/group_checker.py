"""Project 160 (GO2.1): Deterministic Group OIA 5-Section Schema & Zero-Hallucination Gates (0 GPU)."""

from __future__ import annotations

import re
from typing import Any

from bibleomecore.hashtags import validate_hashtags

_STRONG_RE = re.compile(r"\b[GH]\d{1,4}\b")
_CJK_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
# High-confidence Simplified-only characters that should NEVER appear in zh-HK output
_SIMPLIFIED_ONLY = set(
    "体国学说话对时来会这没过让还从经圣义语书观张结显补标检验审评试组层复杂总质观释读证节词"
)


def _walk_strings(obj: Any, skip_keys: set[str] | None = None):
    skip_keys = skip_keys or set()
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in skip_keys:
                continue
            yield from _walk_strings(v, skip_keys)
    elif isinstance(obj, list):
        for item in obj:
            yield from _walk_strings(item, skip_keys)


def _check_support_refs(
    refs: Any,
    where: str,
    allowed_refs: set[tuple[int, int, int]],
    min_count: int = 1,
) -> list[str]:
    errs: list[str] = []
    if not isinstance(refs, list) or len(refs) < min_count:
        errs.append(f"[gate2_refs] {where}: must cite at least {min_count} {{b,c,v}} ref(s)")
        return errs
    for idx, r in enumerate(refs):
        if not isinstance(r, dict) or not all(k in r for k in ("b", "c", "v")):
            errs.append(f"[gate2_refs] {where}[{idx}]: invalid ref format {str(r)[:40]}")
            continue
        try:
            key = (int(r["b"]), int(r["c"]), int(r["v"]))
        except Exception:
            errs.append(f"[gate2_refs] {where}[{idx}]: non-int b/c/v {str(r)[:40]}")
            continue
        if key not in allowed_refs:
            errs.append(f"[gate2_refs] {where}[{idx}]: ref {key} is NOT inside group member whitelist")
    return errs


def validate_group_oia(
    data: dict[str, Any],
    *,
    group_type: str,
    allowed_refs: set[tuple[int, int, int]],
    allowed_strongs: set[str],
    lang: str = "en",
) -> list[str]:
    """Run all 5 deterministic gates on a Group OIA JSON object. Returns list of errors (empty = PASS)."""
    errs: list[str] = []
    if not isinstance(data, dict):
        return ["[gate1_schema] root payload must be a JSON object"]

    # Gate 1: Required 5 core sections + meta + hashtags
    meta = data.get("meta")
    if not isinstance(meta, dict) or not str(meta.get("title") or "").strip() or not str(meta.get("synthesis_summary") or "").strip():
        errs.append("[gate1_schema] meta.title and meta.synthesis_summary are required")

    shared = data.get("shared_core")
    if not isinstance(shared, list) or len(shared) < 2:
        errs.append("[gate1_schema] shared_core must have at least 2 items")
    else:
        for i, item in enumerate(shared):
            if not isinstance(item, dict) or not str(item.get("point") or "").strip():
                errs.append(f"[gate1_schema] shared_core[{i}] missing point")
                continue
            errs.extend(_check_support_refs(item.get("support"), f"shared_core[{i}].support", allowed_refs, min_count=1))

    divs = data.get("key_divergences")
    if not isinstance(divs, list) or len(divs) < 2:
        errs.append("[gate1_schema] key_divergences must have at least 2 concrete cross-passage differences")
    else:
        for i, d in enumerate(divs):
            if not isinstance(d, dict) or not str(d.get("comparison") or "").strip() or not str(d.get("theological_significance") or "").strip():
                errs.append(f"[gate1_schema] key_divergences[{i}] missing comparison or theological_significance")
                continue
            errs.extend(_check_support_refs(d.get("support"), f"key_divergences[{i}].support", allowed_refs, min_count=1))

    recon = data.get("recontextualization")
    if group_type == "ot_in_nt":
        if not isinstance(recon, list) or len(recon) < 1:
            errs.append("[gate1_schema] ot_in_nt group must have at least 1 recontextualization entry")
    if isinstance(recon, list):
        for i, rc in enumerate(recon):
            if not isinstance(rc, dict) or not str(rc.get("shift_or_truncation") or "").strip():
                errs.append(f"[gate1_schema] recontextualization[{i}] missing shift_or_truncation")
                continue
            errs.extend(_check_support_refs(rc.get("support"), f"recontextualization[{i}].support", allowed_refs, min_count=1))

    # Gate 4: Group Tensions (balanced multi-position, no single-side dogma)
    tensions = data.get("group_tensions")
    if not isinstance(tensions, list) or len(tensions) < 1:
        errs.append("[gate4_tensions] group_tensions must have at least 1 cross-passage tension")
    else:
        for i, t in enumerate(tensions):
            if not isinstance(t, dict) or not str(t.get("issue") or "").strip():
                errs.append(f"[gate4_tensions] group_tensions[{i}] missing issue")
                continue
            pos = t.get("positions")
            if not isinstance(pos, list) or len(pos) < 2:
                errs.append(f"[gate4_tensions] group_tensions[{i}] must have >= 2 distinct positions")
                continue
            lens = []
            for j, p in enumerate(pos):
                if not isinstance(p, dict) or not str(p.get("tradition") or "").strip() or not str(p.get("reading") or "").strip():
                    errs.append(f"[gate4_tensions] group_tensions[{i}].positions[{j}] missing tradition/reading")
                    continue
                lens.append(len(str(p["reading"]).strip()))
                errs.extend(_check_support_refs(p.get("support"), f"group_tensions[{i}].positions[{j}].support", allowed_refs, min_count=1))
            if len(lens) >= 2 and max(lens) > 0 and (min(lens) / max(lens)) < 0.35:
                errs.append(f"[gate4_tensions] group_tensions[{i}] positions severely unbalanced ({lens})")

    ins = data.get("group_insight")
    if not isinstance(ins, dict) or not str(ins.get("headline") or "").strip() or not str(ins.get("body") or "").strip():
        errs.append("[gate1_schema] group_insight.headline and group_insight.body are required")
    else:
        errs.extend(_check_support_refs(ins.get("support"), "group_insight.support", allowed_refs, min_count=2))
        if not str(ins.get("why_cross_passage_only") or "").strip():
            errs.append("[gate1_schema] group_insight.why_cross_passage_only is required")
        # Group-only insight must read like human-facing theological prose, NOT a Strong's/diff code dump
        ins_prose = f"{ins.get('headline', '')} {ins.get('body', '')}"
        if _STRONG_RE.search(ins_prose):
            errs.append("[gate5_insight_prose] group_insight headline/body must NOT contain raw Strong's codes (Gxxxx/Hxxxx); explain the meaning in natural language")
        for bad_jargon in ("四向差分", "詞元", "視窗", "窗口", "python_diff", "four-way diff", "lemma overlap"):
            if bad_jargon.lower() in ins_prose.lower():
                errs.append(f"[gate5_insight_prose] group_insight contains technical jargon '{bad_jargon}'; rewrite in natural reader-facing language")
        if lang in ("zh-HK", "zh-TW"):
            why_txt = str(ins.get("why_cross_passage_only") or "")
            leaked_en = [
                w for w in re.findall(r"\b[A-Za-z]{4,}\b", f"{ins_prose} {why_txt}")
                if w.lower() not in ("strong", "lxx", "web", "kjv", "cuv")
            ]
            if leaked_en:
                errs.append(f"[gate5_insight_prose] zh-HK group_insight contains untranslated English word(s): {', '.join(leaked_en[:5])}")

    # Gate 3: Strong's zero-hallucination whitelist across entire JSON
    if allowed_strongs:
        found_strongs: set[str] = set()
        for s in _walk_strings(data, skip_keys={"slug", "category", "source"}):
            for tok in _STRONG_RE.findall(s):
                found_strongs.add(tok)
        for tok in sorted(found_strongs):
            if tok not in allowed_strongs:
                errs.append(f"[gate3_strongs] Strong's '{tok}' is NOT in group member whitelist")

    # Gate 5: Language purity + Hashtags vocabulary validation
    skip_meta = {"slug", "category", "source", "group_type", "strong", "strong_terms"}
    if lang.startswith("en"):
        for s in _walk_strings(data, skip_keys=skip_meta):
            if _CJK_RE.search(s):
                errs.append(f"[gate5_lang] EN payload contains unexpected CJK text: {s[:40]}")
                break
    elif lang in ("zh-HK", "zh-TW"):
        all_txt = " ".join(_walk_strings(data, skip_keys=skip_meta))
        if not _CJK_RE.search(all_txt):
            errs.append("[gate5_lang] zh-HK payload contains no Traditional Chinese characters")
        bad_sc = sorted({ch for ch in all_txt if ch in _SIMPLIFIED_ONLY})
        if bad_sc:
            errs.append(f"[gate5_lang] zh-HK payload contains Simplified Chinese chars: {''.join(bad_sc[:10])}")

    hts = data.get("hashtags")
    if isinstance(hts, list) and hts:
        ht_errs = validate_hashtags(hts, lang=lang)
        errs.extend(ht_errs)
    else:
        errs.append("[gate5_hashtags] hashtags must contain 2-4 situation tags")

    return errs
