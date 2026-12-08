"""Project 160 (GO2.2 & GO2.3): Two-Stage Isolated Grok Group OIA Pipeline (0% Local GPU).

Architecture:
  - Stage 1a (Blind Mining, Grok): Bare member verses + Python Group Diff ONLY (ZERO single-OIA conclusions).
  - Stage 1b (Enriched Synthesis + DO NOT REPEAT Insight, Grok): Stage 1a blind findings + slim single-OIA facts
    + single-OIA principles/insights placed in DO NOT REPEAT list + pure-CPU bge-m3 anti-repetition check.
  - Deterministic Gate 1-5 verification + targeted Grok repair loop (up to 2 repairs).
  - Stage 2 (Native N-Language Localization, Grok + Deterministic Structural Lock): Locks {b,c,v} support arrays,
    strong_terms, and canonical hashtag slugs/categories/sources from EN while translating prose naturally to zh-HK
    (or any target language).
"""

from __future__ import annotations

import json
import math
import time
import urllib.request
from typing import Any

from bibleomecore.grok_client import DEFAULT_GROK_MODEL, call_grok_json
from bibleomecore.group_brief import build_group_brief
from bibleomecore.group_checker import validate_group_oia
from bibleomecore.hashtags import (
    format_hashtag_vocab_for_prompt,
    get_hashtag_label,
    load_hashtag_vocab,
    normalize_hashtags_list,
)

CPU_EMBED_URL = "http://127.0.0.1:11436/api/embed"


def _embed_cpu(text: str) -> list[float] | None:
    if not text or not text.strip():
        return None
    try:
        req = urllib.request.Request(
            CPU_EMBED_URL,
            data=json.dumps({"model": "bge-m3", "input": text[:1500]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))["embeddings"][0]
    except Exception:
        return None


def _cos(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


def compute_insight_novelty(group_insight_body: str, do_not_repeat: list[dict[str, Any]]) -> dict[str, Any]:
    """Pure-CPU bge-m3 check ensuring group_insight does NOT just paraphrase a single-passage insight."""
    g_vec = _embed_cpu(group_insight_body)
    if not g_vec or not do_not_repeat:
        return {"max_cos_vs_single": 0.0, "novelty": 1.0, "checked_against": 0}
    max_sim = 0.0
    worst_ref = ""
    checked = 0
    for item in do_not_repeat:
        for field in ("single_insight_body", "single_principle"):
            txt = str(item.get(field) or "").strip()
            if not txt:
                continue
            vec = _embed_cpu(txt)
            if vec:
                sim = _cos(g_vec, vec)
                checked += 1
                if sim > max_sim:
                    max_sim = sim
                    worst_ref = f"{item.get('ref_en')}.{field}"
    return {
        "max_cos_vs_single": round(max_sim, 3),
        "novelty": round(1.0 - max_sim, 3),
        "most_similar_single": worst_ref,
        "checked_against": checked,
    }


def _normalize_hashtags(data: dict[str, Any], lang: str) -> None:
    vb = load_hashtag_vocab()
    data["hashtags"] = normalize_hashtags_list(
        data.get("hashtags") or [], lang=lang, drop_blacklisted=True, max_items=4, vocab=vb
    )


def _build_stage1a_prompt(stage1a_payload: dict[str, Any]) -> str:
    return (
        "You are performing **Group Stage 1a (BLIND Intertextual / Synoptic Observation)** for Bibleome.\n"
        "You see ONLY the primary biblical texts and Python-computed lexical/LXX diffs—NO commentary, NO single-passage summaries.\n"
        "STRICT ANTI-HARMONIZATION RULE: Do NOT blend passages into one homogenized story. Hunt specifically for:\n"
        "1. Concrete additions, omissions, and word substitutions between members (citing exact Strong's IDs ONLY from python_diff).\n"
        "2. For OT-in-NT: MT vs LXX wording shifts and deliberate mid-sentence truncations/unquoted OT verses.\n"
        "3. Genuine intertextual/theological tensions between authors (e.g., Paul vs James, Matthew vs Luke).\n"
        "4. Every support citation MUST be an exact `{b, c, v}` JSON object belonging to the member verses provided.\n\n"
        "Return ONLY valid JSON with keys:\n"
        "{\n"
        '  "blind_shared_core": [{"point": "...", "support": [{"b":40,"c":13,"v":4}]}],\n'
        '  "blind_divergences": [{"dimension": "...", "detail": "...", "strong_terms": ["G2429"], "support": [{"b":42,"c":8,"v":6}]}],\n'
        '  "blind_recontextualizations": [{"ot_context": "...", "nt_reuse": "...", "shift_or_truncation": "...", "support": [{"b":23,"c":61,"v":2}]}],\n'
        '  "blind_tensions": [{"issue": "...", "poles": ["...", "..."], "support": [{"b":45,"c":4,"v":3}]}],\n'
        '  "reverse_qa_candidate_observations": [{"passage_id": 17570, "ref": "Luke 8:6", "missed_risk_detail": "...", "strong_terms": ["G2429"]}]\n'
        "}\n\n"
        "PRIMARY DATA:\n" + json.dumps(stage1a_payload, ensure_ascii=False)
    )


def _build_stage1b_prompt(
    brief: dict[str, Any],
    stage1a_out: dict[str, Any],
) -> str:
    gtype = brief["group"]["group_type"]
    vocab_block = format_hashtag_vocab_for_prompt()
    return (
        "You are performing **Group Stage 1b (Final Verified English Group OIA Synthesis)** for Bibleome.\n"
        "You are given:\n"
        "- The Stage 1a BLIND cross-passage findings (preserve its sharp diff discoveries!)\n"
        "- Slim single-passage OIA context facts (segments, observations, tensions) to keep each book's native context accurate\n"
        "- A **DO NOT REPEAT** list of single-passage principles & insights: your `group_insight` MUST NOT paraphrase them—it must express a higher-order insight visible ONLY when these passages stand side by side!\n\n"
        f"{vocab_block}\n\n"
        "HARD CONSTRAINTS (verified deterministically):\n"
        f"1. Group type is `{gtype}`. Output English ONLY (zero CJK characters).\n"
        "2. EVERY `{b,c,v}` in every `support` array MUST come strictly from the member verses listed in `members` (zero outside verses!).\n"
        "3. EVERY Strong's number (`Gxxxx`/`Hxxxx`) mentioned anywhere MUST appear in `allowed_strongs_sample` / `python_diff` (NEVER invent Strong's numbers from memory).\n"
        "4. `shared_core`: 2–4 items. `key_divergences`: 3–5 sharp items (NO harmonization!).\n"
        "5. `recontextualization`: required >= 1 item for `ot_in_nt` (highlight MT↔LXX↔NT shifts & any deliberate stop/truncation); may be [] or 1 item for `synoptic`.\n"
        "6. `group_tensions`: 1–3 genuine cross-passage interpretive tensions, EACH with >= 2 balanced positions (similar prose length, steelmanned, zero partisan verdict).\n"
        "7. `group_insight`: `{headline, body, why_cross_passage_only, support}` (support >= 2 refs from DIFFERENT members).\n"
        "8. `hashtags`: 2–4 canonical situation slugs from the vocab above (`source` in `application`/`insight`/`both`, covering both insight and application).\n\n"
        "Return ONLY one valid JSON object matching:\n"
        "{\n"
        '  "meta": {"title": "...", "subtitle": "...", "group_type": "...", "synthesis_summary": "..."},\n'
        '  "shared_core": [{"point": "...", "support": [{"b": 40, "c": 13, "v": 4}]}],\n'
        '  "key_divergences": [{"dimension": "...", "comparison": "...", "theological_significance": "...", "strong_terms": ["G2429"], "support": [{"b": 42, "c": 8, "v": 6}]}],\n'
        '  "recontextualization": [{"ot_context": "...", "nt_reuse": "...", "shift_or_truncation": "...", "support": [{"b": 23, "c": 61, "v": 2}]}],\n'
        '  "group_tensions": [{"issue": "...", "positions": [{"tradition": "...", "reading": "...", "support": [{"b": 45, "c": 4, "v": 3}]}]}],\n'
        '  "group_insight": {"headline": "...", "body": "...", "why_cross_passage_only": "...", "support": [{"b": 40, "c": 13, "v": 6}, {"b": 42, "c": 8, "v": 6}]},\n'
        '  "hashtags": [{"slug": "...", "label": "...", "category": "...", "source": "both", "why": "..."}]\n'
        "}\n\n"
        "STAGE 1A BLIND FINDINGS:\n" + json.dumps(stage1a_out, ensure_ascii=False) + "\n\n"
        "MEMBER VERSE RANGES:\n" + json.dumps(
            [{"passage_id": m["passage_id"], "role": m["role"], "b": m["book_no"], "c": m["chapter"], "v_start": m["v_start"], "v_end": m["v_end"], "ref": m["ref_en"]} for m in brief["group"]["members"]],
            ensure_ascii=False,
        ) + "\n\n"
        "STAGE 1B SINGLE-OIA CONTEXT & DO-NOT-REPEAT LIST:\n" + json.dumps(brief["stage1b_addon"], ensure_ascii=False)
    )


def _build_stage15_insight_prompt(
    en_data: dict[str, Any],
    brief: dict[str, Any],
) -> str:
    members_meta = [
        {"ref": m["ref_en"], "role": m["role"], "b": m["book_no"], "c": m["chapter"], "v_start": m["v_start"], "v_end": m["v_end"]}
        for m in brief["group"]["members"]
    ]
    compact_evidence = {
        "group_type": brief["group"]["group_type"],
        "members": members_meta,
        "shared_core": en_data.get("shared_core"),
        "key_divergences": en_data.get("key_divergences"),
        "recontextualization": en_data.get("recontextualization"),
        "group_tensions": en_data.get("group_tensions"),
    }
    dnr = brief["stage1b_addon"].get("do_not_repeat_single_conclusions") or []
    vocab_block = format_hashtag_vocab_for_prompt()
    return (
        "You are performing **Group Stage 1.5 (Dedicated Cross-Passage-Only Aha-Moment + Situation Hashtags)** for Bibleome.\n"
        "Your mission is to craft:\n"
        "(A) ONE unforgettable, reader-facing `group_insight` that **ONLY exists because these passages are placed side by side**; AND\n"
        "(B) 2–4 concrete situation `hashtags` drawn from the canonical vocabulary below (matching how single-passage Stage 1.5 tags its insight).\n\n"
        f"{vocab_block}\n\n"
        "STRICT RULES:\n"
        "1. **Group-Only Test**: If a reader could have gotten this insight by reading just ONE passage alone, REJECT it and dig deeper! Focus on what suddenly lights up ONLY when these passages stand together.\n"
        "2. **NO Formulaic Clichés**: NEVER use tired stock formulas like 'refuses to merge', 'refuses a single...', 'refuses to accept the same...', or 'placed side by side, they refuse...'. Match the REAL textual relationship naturally—choose whichever angle truly fits:\n"
        "   - Editorial contrast (two authors diagnosing the same human reality from different angles)\n"
        "   - Mutual illumination / complementarity (each passage supplying what the other leaves implicit)\n"
        "   - Escalation / fulfillment (an earlier promise stretched or reshaped in a later crisis)\n"
        "   - Deliberate truncation / re-framing (what is cut off or relocated speaks louder than what is kept)\n"
        "   - Dramatic irony / role reversal (the same phrase changing speakers, targets, or stakes)\n"
        "3. **ZERO Strong's codes (`Gxxxx`/`Hxxxx`) & ZERO technical diff jargon** ('window', 'lemma overlap', 'four-way diff', 'token', 'python_diff') in `headline`, `body`, or `why_cross_passage_only`. Translate lexical contrasts into vivid, concrete human language.\n"
        "4. **Not a dry inventory**: Do NOT mechanically recite every verse diff. Distill the deeper theological, spiritual, or human meaning.\n"
        "5. **Do NOT repeat** any single-passage principle or insight listed below.\n"
        "6. `support`: 2 to 5 exact `{b, c, v}` objects drawn from AT LEAST 2 DIFFERENT member passages (strictly within the member ranges below).\n"
        "7. `hashtags`: 2–4 concrete canonical slugs from the vocabulary above (zero blacklisted fluff words; `source` set to `insight` or `both`, with a crisp 1-sentence `why` tying the cross-passage insight to real life).\n"
        "8. Output English ONLY (zero CJK).\n\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "group_insight": {\n'
        '    "headline": "Sharp, memorable 6–14 word cross-passage Aha-moment headline",\n'
        '    "body": "110–180 words of vivid, piercing, zero-jargon insight explaining what emerges ONLY when these passages stand together and what it exposes about God, Scripture, or the human heart.",\n'
        '    "why_cross_passage_only": "1–2 crisp sentences explaining concretely what single-passage reading misses and why reading them together unlocks it.",\n'
        '    "support": [{"b": 40, "c": 13, "v": 6}, {"b": 42, "c": 8, "v": 6}]\n'
        "  },\n"
        '  "hashtags": [\n'
        '    {"slug": "...", "label": "...", "category": "...", "source": "insight", "why": "..."}\n'
        "  ]\n"
        "}\n\n"
        "VERIFIED CROSS-PASSAGE EVIDENCE:\n" + json.dumps(compact_evidence, ensure_ascii=False) + "\n\n"
        "SINGLE-PASSAGE CONCLUSIONS (DO NOT REPEAT):\n" + json.dumps(dnr, ensure_ascii=False)
    )


def distill_group_stage15_insight(
    en_data: dict[str, Any],
    brief: dict[str, Any],
    *,
    model: str = DEFAULT_GROK_MODEL,
) -> dict[str, Any]:
    """Dedicated Stage 1.5 pass producing clean, zero-jargon, cross-passage-only group_insight + situation hashtags."""
    res = call_grok_json(_build_stage15_insight_prompt(en_data, brief), model=model, effort="low")
    gi = res.get("group_insight") if isinstance(res, dict) and isinstance(res.get("group_insight"), dict) else None
    if isinstance(gi, dict) and gi.get("headline") and gi.get("body"):
        en_data["group_insight"] = gi
    hts = res.get("hashtags") if isinstance(res, dict) and isinstance(res.get("hashtags"), list) else None
    if hts:
        en_data["hashtags"] = hts
        _normalize_hashtags(en_data, "en")
    return en_data


def _repair_group_oia(
    data: dict[str, Any],
    errors: list[str],
    brief: dict[str, Any],
    *,
    lang: str,
    model: str,
) -> dict[str, Any]:
    allowed_ranges = [
        {"ref": m["ref_en"], "b": m["book_no"], "c": m["chapter"], "v_start": m["v_start"], "v_end": m["v_end"]}
        for m in brief["group"]["members"]
    ]
    prompt = (
        f"Fix ALL deterministic validation errors below in this Bibleome Group OIA JSON (target language: {lang}).\n"
        "Do NOT invent any `{b,c,v}` outside the allowed member verse ranges or any Strong's ID outside the allowed list.\n"
        "If `lang == 'zh-HK'`, use 100% Hong Kong Traditional Chinese (ZERO Simplified Chinese).\n"
        "If `lang == 'en'`, use 100% English (ZERO CJK characters).\n\n"
        "ERRORS TO FIX:\n" + "\n".join(f"- {e}" for e in errors) + "\n\n"
        "ALLOWED MEMBER RANGES:\n" + json.dumps(allowed_ranges, ensure_ascii=False) + "\n\n"
        "CURRENT JSON:\n" + json.dumps(data, ensure_ascii=False) + "\n\n"
        "Return ONLY the corrected JSON object."
    )
    return call_grok_json(prompt, model=model, effort="low")


def lock_localized_structure(loc: dict[str, Any], en: dict[str, Any], target_lang: str) -> dict[str, Any]:
    """Deterministically lock {b,c,v} support arrays, strong_terms, and canonical hashtag slugs from verified EN."""
    out = dict(loc)
    if isinstance(out.get("meta"), dict) and isinstance(en.get("meta"), dict):
        out["meta"]["group_type"] = en["meta"].get("group_type")

    for list_key in ("shared_core", "key_divergences", "recontextualization"):
        en_list = en.get(list_key) or []
        loc_list = out.get(list_key) or []
        if isinstance(en_list, list) and isinstance(loc_list, list):
            for i in range(min(len(en_list), len(loc_list))):
                if isinstance(en_list[i], dict) and isinstance(loc_list[i], dict):
                    loc_list[i]["support"] = en_list[i].get("support", [])
                    if "strong_terms" in en_list[i]:
                        loc_list[i]["strong_terms"] = en_list[i]["strong_terms"]

    en_t = en.get("group_tensions") or []
    loc_t = out.get("group_tensions") or []
    for i in range(min(len(en_t), len(loc_t))):
        epos = en_t[i].get("positions") or []
        lpos = loc_t[i].get("positions") or []
        for j in range(min(len(epos), len(lpos))):
            lpos[j]["support"] = epos[j].get("support", [])

    if isinstance(out.get("group_insight"), dict) and isinstance(en.get("group_insight"), dict):
        out["group_insight"]["support"] = en["group_insight"].get("support", [])

    # Lock canonical hashtag slugs/categories/sources and map labels deterministically via vocab
    vb = load_hashtag_vocab()
    en_hts = en.get("hashtags") or []
    loc_hts = out.get("hashtags") or []
    locked_hts = []
    for i, eh in enumerate(en_hts):
        if not isinstance(eh, dict):
            continue
        slug = eh.get("slug", "")
        is_canon = bool(eh.get("is_canonical"))
        lh = loc_hts[i] if i < len(loc_hts) and isinstance(loc_hts[i], dict) else {}
        label = get_hashtag_label(slug, target_lang, vocab=vb) if is_canon else str(lh.get("label") or eh.get("label") or slug)
        locked_hts.append({
            "slug": slug,
            "label": label,
            "category": eh.get("category"),
            "is_canonical": is_canon,
            "source": eh.get("source"),
            "why": str(lh.get("why") or eh.get("why") or "")[:160],
        })
    out["hashtags"] = locked_hts
    return out


def localize_group_oia(
    en_data: dict[str, Any],
    brief: dict[str, Any],
    *,
    target_lang: str = "zh-HK",
    model: str = DEFAULT_GROK_MODEL,
) -> tuple[dict[str, Any], list[str]]:
    """Stage 2: Translate/localize verified EN Group OIA into target_lang via Grok + deterministic structural lock."""
    lang_desc = "Hong Kong Traditional Chinese (繁體中文 zh-HK, natural theological Hong Kong register, ZERO Simplified Chinese)" if target_lang == "zh-HK" else target_lang
    prompt = (
        f"Translate and naturally localize this verified Bibleome Group OIA JSON into {lang_desc}.\n"
        "RULES:\n"
        "1. Preserve the EXACT JSON structure, array lengths, every `{b,c,v}` support object, and Strong's IDs (`Gxxxx`/`Hxxxx`) in `key_divergences`/`recontextualization`/`group_tensions`.\n"
        "2. Translate all prose fields (`title`, `subtitle`, `synthesis_summary`, `point`, `dimension`, `comparison`, `theological_significance`, `ot_context`, `nt_reuse`, `shift_or_truncation`, `issue`, `tradition`, `reading`, `headline`, `body`, `why_cross_passage_only`, and `hashtags[].why`).\n"
        "3. In `group_insight` (`headline`, `body`, `why_cross_passage_only`), keep ZERO raw Strong's codes (`Gxxxx`/`Hxxxx`) and ZERO technical jargon (no 視窗/窗口/詞元/四向差分) — render it as sharp, natural Hong Kong Traditional Chinese.\n"
        "4. Keep `hashtags[].slug`, `category`, `source`, `is_canonical` unchanged.\n"
        "5. Use standard Chinese Union Version (和合本) book names and theological terminology where natural (e.g. 撒種的比喻、因信稱義、七十士譯本).\n"
        "6. Return ONLY the localized JSON object.\n\n"
        "EN GROUP OIA JSON:\n" + json.dumps(en_data, ensure_ascii=False)
    )
    loc = call_grok_json(prompt, model=model, effort="low")
    loc = lock_localized_structure(loc, en_data, target_lang)

    allowed_refs = {tuple(x) for x in brief["whitelists"]["allowed_refs"]}
    allowed_strongs = set(brief["whitelists"]["allowed_strongs"])
    errs = validate_group_oia(
        loc,
        group_type=brief["group"]["group_type"],
        allowed_refs=allowed_refs,
        allowed_strongs=allowed_strongs,
        lang=target_lang,
    )
    for _ in range(2):
        if not errs:
            break
        loc = _repair_group_oia(loc, errs, brief, lang=target_lang, model=model)
        loc = lock_localized_structure(loc, en_data, target_lang)
        errs = validate_group_oia(
            loc,
            group_type=brief["group"]["group_type"],
            allowed_refs=allowed_refs,
            allowed_strongs=allowed_strongs,
            lang=target_lang,
        )
    return loc, errs


def run_group_oia_pipeline(
    conn,
    group_id: int,
    *,
    target_langs: tuple[str, ...] = ("zh-HK",),
    model: str = DEFAULT_GROK_MODEL,
) -> dict[str, Any]:
    """Execute full 0-GPU Grok pipeline for one group: Brief -> Stage 1a (blind) -> Stage 1b (EN) -> Stage 2 (N langs)."""
    t0 = time.time()
    brief = build_group_brief(conn, group_id)
    allowed_refs = {tuple(x) for x in brief["whitelists"]["allowed_refs"]}
    allowed_strongs = set(brief["whitelists"]["allowed_strongs"])
    gtype = brief["group"]["group_type"]

    # Stage 1a: Blind mining (ZERO single-OIA conclusions)
    t1a = time.time()
    stage1a_out = call_grok_json(_build_stage1a_prompt(brief["stage1a_payload"]), model=model, effort="low")
    s1a_s = round(time.time() - t1a, 1)

    # Stage 1b: Synthesis + Stage 1.5 Dedicated Cross-Passage-Only Insight
    t1b = time.time()
    en_data = call_grok_json(_build_stage1b_prompt(brief, stage1a_out), model=model, effort="low")
    en_data = distill_group_stage15_insight(en_data, brief, model=model)
    _normalize_hashtags(en_data, "en")
    en_errs = validate_group_oia(
        en_data, group_type=gtype, allowed_refs=allowed_refs, allowed_strongs=allowed_strongs, lang="en"
    )
    for _ in range(2):
        if not en_errs:
            break
        en_data = _repair_group_oia(en_data, en_errs, brief, lang="en", model=model)
        _normalize_hashtags(en_data, "en")
        en_errs = validate_group_oia(
            en_data, group_type=gtype, allowed_refs=allowed_refs, allowed_strongs=allowed_strongs, lang="en"
        )

    # Pure-CPU bge-m3 novelty check vs single-passage insights
    novelty = compute_insight_novelty(
        str((en_data.get("group_insight") or {}).get("body") or ""),
        brief["stage1b_addon"].get("do_not_repeat_single_conclusions") or [],
    )
    s1b_s = round(time.time() - t1b, 1)

    localized: dict[str, dict[str, Any]] = {}
    for lg in target_langs:
        t2 = time.time()
        loc_data, loc_errs = localize_group_oia(en_data, brief, target_lang=lg, model=model)
        localized[lg] = {
            "content": loc_data,
            "passed": len(loc_errs) == 0,
            "errors": loc_errs,
            "elapsed_s": round(time.time() - t2, 1),
        }

    return {
        "group_id": group_id,
        "slug": brief["group"]["slug"],
        "group_type": gtype,
        "model": f"grok-0gpu ({model})",
        "token_stats": brief["token_stats"],
        "member_oia_versions": brief["member_oia_versions"],
        "stage1a_blind": stage1a_out,
        "en": {
            "content": en_data,
            "passed": len(en_errs) == 0,
            "errors": en_errs,
            "novelty": novelty,
            "elapsed_s": round(s1a_s + s1b_s, 1),
        },
        "localized": localized,
        "total_elapsed_s": round(time.time() - t0, 1),
    }
