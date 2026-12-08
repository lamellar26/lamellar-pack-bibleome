"""Project 160 (GO1.3): Slim Group Brief Builder + Single-OIA Fact Extractor (0 GPU).

Builds two clean, token-budgeted inputs for the two-stage Group OIA pipeline:
  - Stage 1a Blind Brief: bare member verses + Python Group Diff ONLY (ZERO single-OIA conclusions!)
  - Stage 1b Enrichment: slim single-OIA fact layer (~270 tokens/member: segments, observations,
    tensions issues, top glossary) + DO NOT REPEAT list (single-OIA principle & insight)
  - Hard token guardrail: targets <= 4,500 est. tokens for up to 4-passage groups.
"""

from __future__ import annotations

import json
from typing import Any

from bibleomecore.group_diff import (
    compute_group_diff,
    fetch_group_record,
    fetch_member_verses,
    fetch_member_words,
)


def estimate_tokens(obj: Any) -> int:
    s = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    # Mixed EN/CJK conservative estimate: ~3.5 chars/token for EN, ~1.5 for CJK
    cjk = sum(1 for ch in s if "\u3400" <= ch <= "\u9fff")
    other = len(s) - cjk
    return int(other / 3.8 + cjk / 1.5)


def fetch_member_single_oia(conn, passage_id: int) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Fetch latest active single-passage OIA (preferring EN, fallback zh-HK). Returns (parsed, version_meta)."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT lang, prompt_ver, model, content
            FROM passage_ai
            WHERE passage_id=%s AND kind='interpret' AND retired=0
            ORDER BY prompt_ver DESC, FIELD(lang, 'en', 'zh-HK')
            LIMIT 1
            """,
            (passage_id,),
        )
        row = cur.fetchone()
    if not row:
        return None, None
    lang, pver, model, content_raw = row
    parsed = json.loads(content_raw) if isinstance(content_raw, str) else content_raw
    if not isinstance(parsed, dict):
        return None, None
    return parsed, {"lang": lang, "prompt_ver": int(pver), "model": model or ""}


def extract_slim_single_oia(parsed: dict[str, Any] | None) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Split a single-passage OIA into (slim_facts_only, do_not_repeat_conclusions)."""
    if not isinstance(parsed, dict):
        return None, None

    segs = [
        {"v": f"{s.get('v_start')}-{s.get('v_end')}", "title": str(s.get("title") or "")[:70]}
        for s in (parsed.get("segments") or [])[:6]
        if isinstance(s, dict)
    ]
    obs = [
        {
            "kind": str(o.get("kind") or ""),
            "note": str(o.get("observation") or o.get("text") or o.get("detail") or "")[:130],
        }
        for o in (parsed.get("observations") or [])[:5]
        if isinstance(o, dict)
    ]
    tensions = [
        str(t.get("issue") or t.get("title") or "")[:100]
        for t in (parsed.get("tensions") or [])[:3]
        if isinstance(t, dict)
    ]
    glossary = [
        {
            "orig": str(g.get("orig") or ""),
            "strong": str(g.get("strong") or ""),
            "gloss": str(g.get("zh") or g.get("en") or g.get("gloss") or "")[:40],
        }
        for g in (parsed.get("glossary") or [])[:6]
        if isinstance(g, dict) and g.get("orig")
    ]
    slim_facts = {
        "segments": segs,
        "observations": obs,
        "tensions_issues": tensions,
        "glossary_top": glossary,
    }

    meta = parsed.get("meta") if isinstance(parsed.get("meta"), dict) else {}
    ins = parsed.get("insight") if isinstance(parsed.get("insight"), dict) else {}
    do_not_repeat = {
        "single_principle": str(meta.get("principle") or "")[:180],
        "single_insight_headline": str(ins.get("headline") or "")[:120],
        "single_insight_body": str(ins.get("body") or "")[:240],
    }
    return slim_facts, do_not_repeat


def collect_group_whitelists(conn, members: list[dict[str, Any]]) -> dict[str, Any]:
    """Build exact deterministic whitelist of {b,c,v}, Strong's, and original word forms across all members."""
    allowed_refs: set[tuple[int, int, int]] = set()
    allowed_strongs: set[str] = set()
    allowed_origs: set[str] = set()
    for m in members:
        for v in range(m["v_start"], m["v_end"] + 1):
            allowed_refs.add((int(m["book_no"]), int(m["chapter"]), int(v)))
        for w in fetch_member_words(conn, m):
            if w["strong"]:
                allowed_strongs.add(w["strong"])
            for tok in (w["surface"], w["lemma"], w["orig"]):
                if tok:
                    allowed_origs.add(tok)
    return {
        "allowed_refs": sorted(allowed_refs),
        "allowed_strongs": sorted(allowed_strongs),
        "allowed_origs": sorted(allowed_origs),
    }


def build_group_brief(conn, group_id: int, max_tokens: int = 4500) -> dict[str, Any]:
    """Build full deterministic brief packet for Stage 1a (blind) + Stage 1b (slim facts + DO NOT REPEAT)."""
    group = fetch_group_record(conn, group_id)
    members = group["members"]
    diff = compute_group_diff(conn, group)
    whitelists = collect_group_whitelists(conn, members)

    member_texts = []
    member_oia_versions: dict[str, Any] = {}
    stage1b_facts: list[dict[str, Any]] = []
    do_not_repeat_list: list[dict[str, Any]] = []

    for m in members:
        vmap = fetch_member_verses(conn, m, ("web",))
        member_texts.append({
            "passage_id": m["passage_id"],
            "role": m["role"],
            "book_no": m["book_no"],
            "chapter": m["chapter"],
            "ref_en": m["ref_en"],
            "ref_zh": m["ref_zh"],
            "verses_web": vmap.get("web", []),
        })
        parsed, vmeta = fetch_member_single_oia(conn, m["passage_id"])
        if vmeta:
            member_oia_versions[str(m["passage_id"])] = vmeta
        slim_facts, dnr = extract_slim_single_oia(parsed)
        if slim_facts:
            stage1b_facts.append({"passage_id": m["passage_id"], "ref_en": m["ref_en"], **slim_facts})
        if dnr and (dnr.get("single_principle") or dnr.get("single_insight_headline")):
            do_not_repeat_list.append({"passage_id": m["passage_id"], "ref_en": m["ref_en"], **dnr})

    # Trim verbose LXX raw verse text in ot_in_nt diff if needed to respect token guardrail
    slim_diff = dict(diff)
    if slim_diff.get("diff_mode") == "ot_in_nt":
        for ob in slim_diff.get("ot_sources") or []:
            if len(ob.get("lxx_verses") or []) > 6:
                ob["lxx_verses"] = ob["lxx_verses"][:6]

    stage1a_payload = {
        "group_id": group["group_id"],
        "slug": group["slug"],
        "group_type": group["group_type"],
        "labels": group["labels"],
        "members": member_texts,
        "python_diff": slim_diff,
    }
    stage1b_addon = {
        "single_oia_facts": stage1b_facts,
        "do_not_repeat_single_conclusions": do_not_repeat_list,
    }

    est_1a = estimate_tokens(stage1a_payload)
    est_total = est_1a + estimate_tokens(stage1b_addon)

    # Guardrail trimming if a 4-member long group exceeds max_tokens
    if est_total > max_tokens:
        if slim_diff.get("diff_mode") == "synoptic":
            slim_diff["shared_all_members"] = (slim_diff.get("shared_all_members") or [])[:10]
            slim_diff["shared_partial_with_omissions"] = (slim_diff.get("shared_partial_with_omissions") or [])[:8]
            for k in list((slim_diff.get("unique_content_words_by_member") or {}).keys()):
                slim_diff["unique_content_words_by_member"][k] = slim_diff["unique_content_words_by_member"][k][:6]
        else:
            for ob in slim_diff.get("ot_sources") or []:
                ob["key_hebrew_terms"] = (ob.get("key_hebrew_terms") or [])[:8]
                ob["lxx_verses"] = (ob.get("lxx_verses") or [])[:4]
            for nb in slim_diff.get("nt_quoters") or []:
                nb["key_greek_terms"] = (nb.get("key_greek_terms") or [])[:8]
            slim_diff["lxx_to_nt_greek_overlaps"] = (slim_diff.get("lxx_to_nt_greek_overlaps") or [])[:10]
            if isinstance(slim_diff.get("multi_nt_contrast"), dict):
                slim_diff["multi_nt_contrast"]["shared_between_nt"] = (slim_diff["multi_nt_contrast"].get("shared_between_nt") or [])[:5]
                for k in list((slim_diff["multi_nt_contrast"].get("unique_by_nt_author") or {}).keys()):
                    slim_diff["multi_nt_contrast"]["unique_by_nt_author"][k] = slim_diff["multi_nt_contrast"]["unique_by_nt_author"][k][:4]
        est_1a = estimate_tokens(stage1a_payload)
        est_total = est_1a + estimate_tokens(stage1b_addon)
        # Second-pass trim if still above budget (e.g. 35+ verse groups): drop verbose LXX prose & keep refs/overlaps
        if est_total > max_tokens and slim_diff.get("diff_mode") == "ot_in_nt":
            for ob in slim_diff.get("ot_sources") or []:
                ob["lxx_verses"] = (ob.get("lxx_verses") or [])[:2]
                for item in ob.get("key_hebrew_terms") or []:
                    item["def"] = str(item.get("def") or "")[:40]
            for nb in slim_diff.get("nt_quoters") or []:
                for item in nb.get("key_greek_terms") or []:
                    item["def"] = str(item.get("def") or "")[:40]
            slim_diff["confirmed_allusion_links"] = (slim_diff.get("confirmed_allusion_links") or [])[:6]
            est_1a = estimate_tokens(stage1a_payload)
            est_total = est_1a + estimate_tokens(stage1b_addon)

    return {
        "group": group,
        "stage1a_payload": stage1a_payload,
        "stage1b_addon": stage1b_addon,
        "member_oia_versions": member_oia_versions,
        "whitelists": whitelists,
        "token_stats": {
            "stage1a_est_tokens": est_1a,
            "stage1b_total_est_tokens": est_total,
            "max_budget": max_tokens,
        },
    }
