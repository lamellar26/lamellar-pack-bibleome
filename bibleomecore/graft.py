"""Append-Only Verified Graft (A+) Engine for Bibleome Stage 1 Ensemble.

Turns dual-model Stage 1 OIA generation from pure 2-pick-1 into true 1 + 1 > 2 synergy
with ZERO hallucination or regression risk:
  1. Per-item hard-gate filter on Donor B (B does NOT need to pass all 5 gates as a whole!).
  2. Lightweight index-only selector LLM (selects up to 3 truly exclusive item indices + optional
     insight upgrade; NEVER rewrites a single word).
  3. Pure-Python deterministic append + automatic glossary autofill/pruning.
  4. Per-item trial verification via full 5-gate `check_oia_json()` with instant rollback
     if any grafted item causes even 1 gate violation.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import datetime
import json
import os
import random
import re
import time
import unicodedata
from typing import Any, Callable

from .client import format_mesh_facts_for_prompt
from .checker import (
    LATIN_TOKEN_RE,
    LATIN_WHITELIST,
    ORIG_TOKEN_RE,
    _INSIGHT_BARE_TRANSLIT_RE,
    _INSIGHT_DIACRITIC_TRANSLIT_RE,
    _INSIGHT_JARGON_EN_RE,
    _INSIGHT_JARGON_ZH,
    _orig_token_valid,
    autofill_missing_glossary,
    build_repair_whitelist_hint,
    check_oia_json,
    collect_allowed_orig,
    collect_allowed_refs,
    extract_json_object,
    norm_orig,
)
from .gateway import (
    JUDGE_JSON_SCHEMA,
    _SUPPORT_ITEM_SCHEMA,
    _call_llm,
    prune_excess_uncited_glossary,
)
from .hashtags import (
    format_hashtag_vocab_for_prompt,
    normalize_hashtags_list,
    validate_hashtags,
)
from .lang_profiles import ZH_SIMPLIFIED_STRICT, get_profile
from .vocab import OBS_KIND, TRADITIONS

GRAFT_LIST_FIELDS: tuple[str, ...] = ("observations", "theses", "tensions", "applications")

# Soft upper caps so A+ stays razor-sharp and never bloats
GRAFT_FIELD_CAPS: dict[str, int] = {
    "observations": 6,
    "theses": 6,
    "tensions": 6,
    "applications": 5,
}

GRAFT_SELECTOR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "observations": {"type": "array", "items": {"type": "integer"}},
        "theses": {"type": "array", "items": {"type": "integer"}},
        "tensions": {"type": "array", "items": {"type": "integer"}},
        "applications": {"type": "array", "items": {"type": "integer"}},
        "use_b_insight": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["observations", "theses", "tensions", "applications", "use_b_insight", "reason"],
}

_HASHTAG_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "slug": {"type": "string"},
        "source": {"type": "string", "enum": ["application", "insight", "both"]},
        "why": {"type": "string"},
    },
    "required": ["slug", "source", "why"],
}

_APPLICATION_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "bridge": {"type": "string"},
        "for_whom": {"type": "string"},
        "principle": {"type": "string"},
        "question": {"type": "string"},
        "support": {"type": "array", "items": _SUPPORT_ITEM_SCHEMA},
    },
    "required": ["for_whom", "principle", "question", "support"],
}

INSIGHT_ONLY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "headline": {"type": "string"},
        "body": {"type": "string"},
        "support": {"type": "array", "items": _SUPPORT_ITEM_SCHEMA},
        "hashtags": {"type": "array", "items": _HASHTAG_ITEM_SCHEMA},
    },
    "required": ["headline", "body", "support", "hashtags"],
}

STAGE15_APPS_INSIGHT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "applications": {"type": "array", "items": _APPLICATION_ITEM_SCHEMA},
        "insight": {
            "type": "object",
            "properties": {
                "headline": {"type": "string"},
                "body": {"type": "string"},
                "support": {"type": "array", "items": _SUPPORT_ITEM_SCHEMA},
            },
            "required": ["headline", "body", "support"],
        },
        "hashtags": {"type": "array", "items": _HASHTAG_ITEM_SCHEMA},
    },
    "required": ["applications", "insight", "hashtags"],
}

STAGE13_DIVINE_BUCKETS: tuple[str, ...] = (
    "explicit_love_mercy",
    "protective_covenant",
    "holy_judgment_warning",
    "sovereign_wisdom",
    "human_focus_or_god_silent",
)

STAGE13_LOVE_BUCKETS: frozenset[str] = frozenset({"explicit_love_mercy", "protective_covenant"})

STAGE13_DIVINE_AUDIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "bucket": {"type": "string", "enum": list(STAGE13_DIVINE_BUCKETS)},
        "has_love_signal": {"type": "boolean"},
        "evidence_verses": {"type": "array", "items": {"type": "integer"}},
        "asymmetry_or_cost": {"type": "string"},
        "heart_summary": {"type": "string"},
        "anti_cliche_note": {"type": "string"},
    },
    "required": [
        "bucket",
        "has_love_signal",
        "evidence_verses",
        "asymmetry_or_cost",
        "heart_summary",
        "anti_cliche_note",
    ],
}

STAGE13B_HUMAN_BUCKETS: tuple[str, ...] = (
    "raw_vulnerability_pain",
    "inner_conflict_defense",
    "relational_rupture_longing",
    "joyful_gratitude_praise",
    "courageous_trust_or_worship",
    "relational_love_reconciliation",
    "structural_or_non_emotional",
)

STAGE13B_POSITIVE_BUCKETS: frozenset[str] = frozenset({
    "joyful_gratitude_praise",
    "courageous_trust_or_worship",
    "relational_love_reconciliation",
})

STAGE13B_SIGNAL_BUCKETS: frozenset[str] = frozenset({
    "raw_vulnerability_pain",
    "inner_conflict_defense",
    "relational_rupture_longing",
    "joyful_gratitude_praise",
    "courageous_trust_or_worship",
    "relational_love_reconciliation",
})

STAGE13B_HUMAN_AUDIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "bucket": {"type": "string", "enum": list(STAGE13B_HUMAN_BUCKETS)},
        "has_human_signal": {"type": "boolean"},
        "evidence_verses": {"type": "array", "items": {"type": "integer"}},
        "human_actor_and_cue": {"type": "string"},
        "inner_struggle_summary": {"type": "string"},
        "anti_psychologizing_note": {"type": "string"},
    },
    "required": [
        "bucket",
        "has_human_signal",
        "evidence_verses",
        "human_actor_and_cue",
        "inner_struggle_summary",
        "anti_psychologizing_note",
    ],
}

from bibleomecore.env_cfg import get_env as _graft_get_env
DEFAULT_STAGE13_AUDIT_LOG = _graft_get_env(
    "BIBLEOME_STAGE13_AUDIT_LOG",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "stage13_divine_audit.jsonl"),
)

STAGE15_APP_GRAFT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "pick_idx": {"type": "integer"},
        "reason": {"type": "string"},
    },
    "required": ["pick_idx", "reason"],
}

_CORPORATE_TEMPLATE_FOR_WHOM_RE = re.compile(
    r"(?:\b(?:team\s+lead(?:er)?s?|project\s+managers?|organizational\s+leaders?|workplace\s+supervisors?|"
    r"corporate\s+managers?|hr\s+managers?|performance\s+reviews?|stakeholders?)\b|"
    r"團隊主管|部門主管|職場主管|績效評估|項目經理|企業管理者)",
    re.I,
)

_DIVINE_HEART_PRIORITY_SLUGS: frozenset[str] = frozenset({
    "costly-divine-love",
    "father-adoption",
    "covenant-faithfulness",
    "restorative-discipline",
    "compassion-for-weak",
    "grace-vs-merit",
})

_HUMAN_HEART_PRIORITY_CATS: frozenset[str] = frozenset({
    "emotions-inner",
    "relationships-family",
})

_GENERIC_FOR_WHOM_EN: frozenset[str] = frozenset({
    "believers", "christians", "readers", "communities", "people", "everyone",
    "believers / communities", "modern believers", "church members", "all believers",
})
_GENERIC_FOR_WHOM_ZH: frozenset[str] = frozenset({
    "信徒", "現代信徒", "基督徒", "讀者", "群體", "所有人", "每個人", "教會信徒",
})


def _text_similarity(a: str, b: str, *, is_cjk: bool) -> float:
    """Fast lexical overlap score in [0, 1] to filter out near-duplicate donor items."""
    sa = (a or "").strip()
    sb = (b or "").strip()
    if not sa or not sb:
        return 0.0
    if is_cjk:
        ca = re.sub(r"[\s，。、；：！？「」『』（）()]+", "", sa)
        cb = re.sub(r"[\s，。、；：！？「」『』（）()]+", "", sb)
        if len(ca) < 4 or len(cb) < 4:
            return 1.0 if ca == cb else 0.0
        ga = {ca[i : i + 2] for i in range(len(ca) - 1)}
        gb = {cb[i : i + 2] for i in range(len(cb) - 1)}
    else:
        ga = set(re.findall(r"[a-z]{3,}", sa.lower()))
        gb = set(re.findall(r"[a-z]{3,}", sb.lower()))
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / min(len(ga), len(gb))


def _support_valid(sup: Any, allowed_refs: set[tuple[int, int, int]]) -> bool:
    if not isinstance(sup, list) or not sup:
        return False
    for r in sup:
        if not isinstance(r, dict) or not all(isinstance(r.get(k), int) for k in ("b", "c", "v")):
            return False
        if (r["b"], r["c"], r["v"]) not in allowed_refs:
            return False
    return True


def _prose_clean(
    txt: str,
    *,
    prof: Any,
    allowed_orig: set[str],
    orig_forms: list[tuple[str, str]],
    forbid_preachy: bool = False,
    forbid_verdict: bool = False,
    insight_strict: bool = False,
) -> bool:
    """Single-string deterministic cleanliness check mirroring Gates 3, 4, and 5."""
    s = unicodedata.normalize("NFC", (txt or "").strip())
    if not s:
        return False
    low = s.lower()
    for ch in s:
        if not prof.char_allowed(ch):
            return False
        if prof.forbid_simplified and ch in ZH_SIMPLIFIED_STRICT:
            return False
    if allowed_orig:
        for tok in ORIG_TOKEN_RE.findall(s):
            if not _orig_token_valid(tok, allowed_orig, orig_forms):
                return False
    if prof.ban_latin_in_prose:
        for ltok in LATIN_TOKEN_RE.findall(s):
            if re.fullmatch(r"[GHgh]\d{1,4}", ltok):
                continue
            if norm_orig(ltok) not in LATIN_WHITELIST:
                return False
    if forbid_preachy:
        for pat in prof.preachy_patterns:
            if pat in s or pat in low:
                return False
    if forbid_verdict:
        for vp in prof.verdict_patterns:
            if vp in s or vp in low:
                return False
    if insight_strict:
        if _INSIGHT_JARGON_EN_RE.search(s):
            return False
        for jz in _INSIGHT_JARGON_ZH:
            if jz in s:
                return False
        mt_d = _INSIGHT_DIACRITIC_TRANSLIT_RE.search(s)
        if mt_d and len(mt_d.group(0).strip("ʼʻʾʿ'")) >= 3:
            return False
        if _INSIGHT_BARE_TRANSLIT_RE.search(s):
            return False
    return True


def _item_summary_text(field: str, item: dict[str, Any]) -> str:
    if field == "observations":
        return str(item.get("point") or "")
    if field == "theses":
        return str(item.get("claim") or "")
    if field == "tensions":
        return str(item.get("issue") or "")
    if field == "applications":
        return f"{item.get('for_whom', '')} {item.get('principle', '')} {item.get('question', '')}"
    if field == "insight":
        return f"{item.get('headline', '')} {item.get('body', '')}"
    return ""


def filter_clean_donor_candidates(
    base_a: dict[str, Any],
    donor_b: dict[str, Any],
    bundle: dict[str, Any],
    *,
    lang: str | None = None,
) -> dict[str, Any]:
    """Step 1: Independently verify every Donor B candidate item across the 5 append-only fields.

    Donor B does NOT need to pass all 5 gates as a whole; invalid or near-duplicate items are
    deterministically discarded before the selector ever sees them.
    """
    prof = get_profile(lang or bundle.get("lang") or "zh-HK")
    is_cjk = prof.code.startswith(("zh", "ja", "ko"))
    allowed_refs = collect_allowed_refs(bundle)
    allowed_orig, orig_forms, _ = collect_allowed_orig(bundle)
    b_cur = int((bundle.get("group") or {}).get("b") or 0)
    min_rd = 18 if is_cjk else 30

    clean: dict[str, Any] = {f: [] for f in GRAFT_LIST_FIELDS}
    clean["insight"] = None

    # Pre-collect existing Base A texts per field for fast dedup
    base_texts: dict[str, list[str]] = {}
    for f in GRAFT_LIST_FIELDS:
        base_texts[f] = [
            _item_summary_text(f, x)
            for x in (base_a.get(f) or [])
            if isinstance(x, dict)
        ]

    # 1. observations
    for idx, item in enumerate(donor_b.get("observations") or []):
        if not isinstance(item, dict):
            continue
        if item.get("kind") not in OBS_KIND:
            continue
        pt = str(item.get("point") or "").strip()
        if len(pt) < (10 if is_cjk else 20):
            continue
        if not _support_valid(item.get("support"), allowed_refs):
            continue
        if not _prose_clean(pt, prof=prof, allowed_orig=allowed_orig, orig_forms=orig_forms):
            continue
        if any(_text_similarity(pt, bt, is_cjk=is_cjk) >= 0.72 for bt in base_texts["observations"]):
            continue
        clean["observations"].append((idx, item))

    # 2. theses
    for idx, item in enumerate(donor_b.get("theses") or []):
        if not isinstance(item, dict):
            continue
        cl = str(item.get("claim") or "").strip()
        if len(cl) < (12 if is_cjk else 25):
            continue
        if not _support_valid(item.get("support"), allowed_refs):
            continue
        if not _prose_clean(cl, prof=prof, allowed_orig=allowed_orig, orig_forms=orig_forms):
            continue
        if any(_text_similarity(cl, bt, is_cjk=is_cjk) >= 0.72 for bt in base_texts["theses"]):
            continue
        clean["theses"].append((idx, item))

    # 3. tensions
    for idx, item in enumerate(donor_b.get("tensions") or []):
        if not isinstance(item, dict):
            continue
        issue = str(item.get("issue") or "").strip()
        pos_list = item.get("positions")
        if not issue or not isinstance(pos_list, list) or len(pos_list) < 2:
            continue
        if not _prose_clean(issue, prof=prof, allowed_orig=allowed_orig, orig_forms=orig_forms):
            continue
        trads: list[str] = []
        ok_pos = True
        for p in pos_list:
            if not isinstance(p, dict):
                ok_pos = False
                break
            tr = p.get("tradition")
            if tr not in TRADITIONS or (b_cur <= 39 and tr == "new_perspective"):
                ok_pos = False
                break
            trads.append(tr)
            rd = str(p.get("reading") or "").strip()
            rd_len = len(re.sub(r"\s+", "", rd)) if is_cjk else len(rd)
            if rd_len < min_rd:
                ok_pos = False
                break
            if not _support_valid(p.get("support"), allowed_refs):
                ok_pos = False
                break
            if not _prose_clean(
                rd, prof=prof, allowed_orig=allowed_orig, orig_forms=orig_forms, forbid_verdict=True
            ):
                ok_pos = False
                break
            rd_low = rd.lower()
            for p1, p2 in prof.dual_stance_patterns:
                if (p2 in rd and p1 in rd.replace(p2, "")) or (p2 in rd_low and p1 in rd_low.replace(p2, "")):
                    ok_pos = False
                    break
            if not ok_pos:
                break
        if not ok_pos or len(set(trads)) < 2:
            continue
        if any(_text_similarity(issue, bt, is_cjk=is_cjk) >= 0.72 for bt in base_texts["tensions"]):
            continue
        clean["tensions"].append((idx, item))

    # 4. applications
    for idx, item in enumerate(donor_b.get("applications") or []):
        if not isinstance(item, dict):
            continue
        fw = str(item.get("for_whom") or "").strip()
        pr = str(item.get("principle") or "").strip()
        qq = str(item.get("question") or "").strip()
        if not fw or not pr or not qq or qq[-1] not in ("?", "？"):
            continue
        if not _support_valid(item.get("support"), allowed_refs):
            continue
        if not _prose_clean(fw, prof=prof, allowed_orig=allowed_orig, orig_forms=orig_forms):
            continue
        if not _prose_clean(pr, prof=prof, allowed_orig=allowed_orig, orig_forms=orig_forms, forbid_preachy=True):
            continue
        if not _prose_clean(qq, prof=prof, allowed_orig=allowed_orig, orig_forms=orig_forms, forbid_preachy=True):
            continue
        summary_app = _item_summary_text("applications", item)
        if any(_text_similarity(summary_app, bt, is_cjk=is_cjk) >= 0.72 for bt in base_texts["applications"]):
            continue
        clean["applications"].append((idx, item))

    # 5. insight (strict: vivid plain language, zero jargon, zero translit, non-duplicate of meta.principle)
    b_ins = donor_b.get("insight")
    if isinstance(b_ins, dict):
        hl = str(b_ins.get("headline") or "").strip()
        bd = str(b_ins.get("body") or "").strip()
        bd_len = len(re.sub(r"\s+", "", bd)) if is_cjk else len(bd)
        min_bd = 20 if is_cjk else 35
        if (
            hl
            and bd_len >= min_bd
            and _support_valid(b_ins.get("support"), allowed_refs)
            and _prose_clean(
                hl, prof=prof, allowed_orig=allowed_orig, orig_forms=orig_forms,
                forbid_preachy=True, forbid_verdict=True, insight_strict=True,
            )
            and _prose_clean(
                bd, prof=prof, allowed_orig=allowed_orig, orig_forms=orig_forms,
                forbid_preachy=True, forbid_verdict=True, insight_strict=True,
            )
        ):
            mp = str(((base_a.get("meta") or {}).get("principle")) or "").strip()
            a_ins = base_a.get("insight")
            a_ins_txt = _item_summary_text("insight", a_ins) if isinstance(a_ins, dict) else ""
            b_ins_txt = _item_summary_text("insight", b_ins)
            if (not mp or _text_similarity(mp, bd, is_cjk=is_cjk) < 0.72) and (
                not a_ins_txt or _text_similarity(a_ins_txt, b_ins_txt, is_cjk=is_cjk) < 0.78
            ):
                clean["insight"] = b_ins

    return clean


def select_exclusive_grafts(
    base_a: dict[str, Any],
    clean_candidates: dict[str, Any],
    bundle: dict[str, Any],
    *,
    selector_call: Callable[..., str],
    max_total_grafts: int = 3,
) -> dict[str, Any]:
    """Step 2: Lightweight index-only selector LLM. Never rewrites prose; returns only indices + bool."""
    has_any = any(clean_candidates.get(f) for f in GRAFT_LIST_FIELDS) or (clean_candidates.get("insight") is not None)
    empty_plan: dict[str, Any] = {
        "observations": [],
        "theses": [],
        "tensions": [],
        "applications": [],
        "use_b_insight": False,
        "reason": "no clean exclusive candidates",
    }
    if not has_any:
        return empty_plan

    g = bundle.get("group") or {}
    ref = g.get("ref") or f"pid={bundle.get('passage_id')}"

    base_view = {
        "observations": [str(x.get("point") or "")[:160] for x in (base_a.get("observations") or []) if isinstance(x, dict)],
        "theses": [str(x.get("claim") or "")[:200] for x in (base_a.get("theses") or []) if isinstance(x, dict)],
        "tensions": [str(x.get("issue") or "")[:160] for x in (base_a.get("tensions") or []) if isinstance(x, dict)],
        "applications": [
            f"[{x.get('for_whom','')}] {str(x.get('question') or '')[:140]}"
            for x in (base_a.get("applications") or [])
            if isinstance(x, dict)
        ],
        "insight": base_a.get("insight") if isinstance(base_a.get("insight"), dict) else None,
    }
    donor_view: dict[str, Any] = {}
    valid_indices: dict[str, set[int]] = {}
    for f in GRAFT_LIST_FIELDS:
        lst = clean_candidates.get(f) or []
        valid_indices[f] = {idx for idx, _ in lst}
        donor_view[f] = [
            {"idx": idx, "text": _item_summary_text(f, item)[:220]}
            for idx, item in lst
        ]
    donor_view["insight"] = (
        {
            "headline": clean_candidates["insight"].get("headline"),
            "body": clean_candidates["insight"].get("body"),
        }
        if isinstance(clean_candidates.get("insight"), dict)
        else None
    )

    prompt = (
        f"You are an ultra-selective Biblical exegesis editor for {ref}.\n"
        "We already selected **Base A** as the winning OIA study. **Donor B** is a second model's study "
        "whose pre-verified candidate items are listed below with integer `idx`.\n\n"
        "Your ONLY job is to pick **strictly EXCLUSIVE, high-value items from Donor B** that Base A completely missed:\n"
        f"- Pick AT MOST 1 index per list field (`observations`, `theses`, `tensions`, `applications`), and AT MOST {max_total_grafts} total indices across all 4 fields combined.\n"
        "- If Base A already covers the same point (even with different wording), do NOT pick it — return `[]`! Quality and sharpness beat length.\n"
        "- Set `use_b_insight: true` ONLY if Donor B's `insight` is clearly sharper, more counterintuitive, and more concrete/vivid than Base A's `insight` (or if Base A has no `insight`). NEVER reward pretentious academic jargon.\n"
        "- Return ONLY valid JSON with integer indices from Donor B's `idx` values — NEVER rewrite text.\n\n"
        "## Base A (Current Winner)\n" + json.dumps(base_view, ensure_ascii=False) + "\n\n"
        "## Donor B (Pre-Verified Candidates)\n" + json.dumps(donor_view, ensure_ascii=False) + "\n\n"
        'Output ONLY JSON: {"observations": [], "theses": [], "tensions": [], "applications": [], "use_b_insight": false, "reason": "..."}'
    )
    try:
        raw = _call_llm(
            selector_call,
            [
                {"role": "system", "content": "You are a strict, minimalist exegesis curator. Output ONLY valid JSON matching the index schema."},
                {"role": "user", "content": prompt},
            ],
            json_schema=GRAFT_SELECTOR_SCHEMA,
        )
        obj, _ = extract_json_object(raw)
    except Exception as exc:
        empty_plan["reason"] = f"selector_error: {exc!r}"[:160]
        return empty_plan

    if not isinstance(obj, dict):
        empty_plan["reason"] = "selector_parse_failed"
        return empty_plan

    plan: dict[str, Any] = {
        "observations": [],
        "theses": [],
        "tensions": [],
        "applications": [],
        "use_b_insight": bool(obj.get("use_b_insight")) and (clean_candidates.get("insight") is not None),
        "reason": str(obj.get("reason") or "").strip()[:240],
    }
    total_picked = 0
    # Priority order: theses -> tensions -> observations -> applications
    for f in ("theses", "tensions", "observations", "applications"):
        if total_picked >= max_total_grafts:
            break
        raw_idxs = obj.get(f)
        if not isinstance(raw_idxs, list):
            continue
        for x in raw_idxs:
            if isinstance(x, int) and x in valid_indices[f]:
                plan[f].append(x)
                total_picked += 1
                break  # strictly at most 1 per category
    return plan


def _preserve_optional_tacit_slots(cur: dict[str, Any], donor: dict[str, Any] | None) -> None:
    """0% GPU preserve optional Tacit/P166 slots from donor when winner omitted them."""
    if not isinstance(cur, dict) or not isinstance(donor, dict):
        return
    dm = donor.get("meta")
    cm = cur.get("meta")
    if isinstance(cm, dict) and isinstance(dm, dict):
        if not str(cm.get("genre_frame") or "").strip() and str(dm.get("genre_frame") or "").strip():
            cm["genre_frame"] = dm["genre_frame"]
    for key in ("reading_lens", "context_insight"):
        if not cur.get(key) and isinstance(donor.get(key), dict) and any(str(v or "").strip() for v in donor[key].values()):
            cur[key] = copy.deepcopy(donor[key])
    if not cur.get("parallel_comparison") and isinstance(donor.get("parallel_comparison"), list) and donor["parallel_comparison"]:
        cur["parallel_comparison"] = copy.deepcopy(donor["parallel_comparison"])


def graft_exclusive_from_donor(
    base_a: dict[str, Any],
    donor_b: dict[str, Any],
    bundle: dict[str, Any],
    *,
    lang: str | None = None,
    selector_call: Callable[..., str],
    require_insight: bool = True,
    require_applications: bool = True,
    graft_insight: bool = True,
    max_total_grafts: int = 3,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run all 4 steps of Append-Only Verified Graft (A+) with deterministic per-item rollback.

    Guarantees ZERO regression: if Base A passed all 5 gates, A+ MUST still pass all 5 gates with 0 errors;
    if any grafted item causes a violation, that item is rolled back cleanly.
    Set `graft_insight=False` when Stage 1.5 (`synthesize_post_graft_insight`) will generate a fresh
    post-graft insight after A+ is assembled.
    Set `require_applications=False` in Plan B (Stage 1b pure O+I; Stage 1.5 generates applications).
    """
    t0 = time.time()
    eff_lang = lang or bundle.get("lang") or "zh-HK"

    base_rep = check_oia_json(
        base_a,
        bundle,
        lang=eff_lang,
        strict_all_questions=True,
        require_glossary_coverage=True,
        require_insight=require_insight,
        require_applications=require_applications,
    )
    base_passed = bool(base_rep.get("passed"))
    base_errs = int(base_rep.get("error_count") or 0)

    # Step 1: Independently verify Donor B items (B need NOT pass full 5 gates!)
    clean_cands = filter_clean_donor_candidates(base_a, donor_b, bundle, lang=eff_lang)
    if not graft_insight:
        clean_cands["insight"] = None
    if not require_applications:
        clean_cands["applications"] = []
    avail_count = sum(len(clean_cands[f]) for f in GRAFT_LIST_FIELDS) + (1 if clean_cands["insight"] else 0)
    if avail_count == 0:
        out_base = copy.deepcopy(base_a)
        _preserve_optional_tacit_slots(out_base, donor_b)
        return out_base, {
            "grafted": False,
            "applied": [],
            "skipped": [],
            "replaced_insight": False,
            "available_clean": 0,
            "reason": "no clean exclusive donor items",
            "elapsed_s": round(time.time() - t0, 2),
        }

    # Step 2: Index-only selector LLM (never rewrites prose)
    plan = select_exclusive_grafts(
        base_a,
        clean_cands,
        bundle,
        selector_call=selector_call,
        max_total_grafts=max_total_grafts,
    )

    # Build quick lookup idx -> item
    cand_map: dict[str, dict[int, dict[str, Any]]] = {
        f: {idx: item for idx, item in clean_cands[f]} for f in GRAFT_LIST_FIELDS
    }

    # Steps 3 & 4: Pure-Python per-item trial append + glossary sync + 5-gate verify + rollback
    cur = copy.deepcopy(base_a)
    cur_passed = base_passed
    cur_errs = base_errs
    applied: list[str] = []
    applied_items: list[tuple[str, dict[str, Any]]] = []
    skipped: list[str] = []
    replaced_insight = False

    def _try_commit(trial: dict[str, Any], tag: str) -> bool:
        nonlocal cur, cur_passed, cur_errs
        autofill_missing_glossary(trial, bundle, lang=eff_lang)
        prune_excess_uncited_glossary(trial, bundle=bundle)
        rep = check_oia_json(
            trial,
            bundle,
            lang=eff_lang,
            strict_all_questions=True,
            require_glossary_coverage=True,
            require_insight=require_insight,
            require_applications=require_applications,
        )
        ok_pass = bool(rep.get("passed"))
        n_err = int(rep.get("error_count") or 0)
        acceptable = ok_pass if cur_passed else (ok_pass or n_err <= cur_errs)
        if acceptable:
            cur = trial
            cur_passed = ok_pass
            cur_errs = n_err
            applied.append(tag)
            return True
        first_err = (rep.get("errors") or ["unknown"])[0][:100]
        skipped.append(f"{tag} (rollback: {first_err})")
        return False

    active_fields = ("theses", "tensions", "observations", "applications") if require_applications else ("theses", "tensions", "observations")
    for f in active_fields:
        cap = GRAFT_FIELD_CAPS.get(f, 6)
        for idx in plan.get(f) or []:
            item = cand_map[f].get(idx)
            if not isinstance(item, dict):
                continue
            cur_list = cur.get(f)
            if not isinstance(cur_list, list) or len(cur_list) >= cap:
                skipped.append(f"{f}[{idx}] (cap={cap})")
                continue
            trial = copy.deepcopy(cur)
            trial[f].append(copy.deepcopy(item))
            if _try_commit(trial, f"{f}[{idx}]"):
                applied_items.append((f, copy.deepcopy(item)))

    if graft_insight and plan.get("use_b_insight") and isinstance(clean_cands.get("insight"), dict):
        trial = copy.deepcopy(cur)
        trial["insight"] = copy.deepcopy(clean_cands["insight"])
        if _try_commit(trial, "insight"):
            replaced_insight = True

    _preserve_optional_tacit_slots(cur, donor_b)
    return cur, {
        "grafted": len(applied) > 0,
        "applied": applied,
        "applied_items": applied_items,
        "skipped": skipped,
        "replaced_insight": replaced_insight,
        "available_clean": avail_count,
        "reason": plan.get("reason") or "",
        "elapsed_s": round(time.time() - t0, 2),
    }


def build_divine_character_audit_prompt(
    a_plus: dict[str, Any],
    bundle: dict[str, Any],
    *,
    lang: str = "en",
) -> str:
    """Stage 1.3 (Plan B): Neutral 5-bucket exegetical gatekeeper auditing divine character & costly love.

    Designed strictly to prevent BOTH errors:
      1. Never erase explicit Father's love / mercy / costly self-giving out of fear of 'Sunday-school clichés'.
      2. Never fabricate or force sentimental 'God loves you' eisegesis into genealogies, human crimes, or judgment-only texts.
    """
    g = bundle.get("group") or {}
    ref = g.get("ref") or f"pid={bundle.get('passage_id')}"
    b_no, c_no, v0, v1 = int(g.get("b") or 0), int(g.get("c") or 0), int(g.get("v_start") or 0), int(g.get("v_end") or 0)
    verses_txt = "\n".join(
        f"- v{v['v']}: {v.get('text', '')}"
        for v in (g.get("verses") or [])
        if isinstance(v, dict)
    )
    oi_view = {
        "meta": a_plus.get("meta") or {},
        "observations": [x.get("point") for x in (a_plus.get("observations") or []) if isinstance(x, dict)],
        "theses": [x.get("claim") for x in (a_plus.get("theses") or []) if isinstance(x, dict)],
        "glossary": a_plus.get("glossary") or [],
    }
    return (
        f"You are a skeptical, text-bound Biblical exegesis auditor reviewing **{ref}** (b={b_no}, c={c_no}, v={v0}..{v1}).\n"
        "Your ONLY job is to classify what THIS specific passage actually reveals about God's character and action — "
        "with ZERO wishful thinking and ZERO forced eisegesis.\n\n"
        "Classify the passage into EXACTLY ONE of these 5 EQUAL, equally valid buckets:\n"
        "1. `explicit_love_mercy` — This passage EXPLICITLY states or dramatizes God's love, mercy, compassion, forgiveness, "
        "fatherly welcome, or costly self-giving (e.g., loving a hostile world, not sparing His own Son, rich mercy toward the dead, "
        "running to embrace a returning child, forgiving sin, covenant kindness).\n"
        "2. `protective_covenant` — No explicit word 'love', YET concrete verbs/purpose clauses in THIS passage clearly show "
        "God defending the vulnerable, covering/substituting at cost, setting boundaries to restore the wayward, or keeping covenant "
        "faithfulness despite human failure.\n"
        "3. `holy_judgment_warning` — The primary divine action in THIS passage is holy judgment, indictment, or exposing hypocrisy/idolatry, "
        "without unfolding mercy here.\n"
        "4. `sovereign_wisdom` — The primary focus is God's sovereign order, creation rhythm, architectural/liturgical design, providence, "
        "or practical wisdom discernment.\n"
        "5. `human_focus_or_god_silent` — Primarily human action/sin, genealogy, census/specs, or conspicuous divine silence.\n\n"
        "## Strict Integrity Laws\n"
        "- **ANTI-EISEGESIS LAW**: Buckets 3, 4, and 5 are 100% honest, high-integrity outcomes! NEVER stretch or invent love in "
        "genealogies, tabernacle measurements, human crimes, or judgment-only passages. Choose bucket 1 or 2 ONLY when backed by "
        f"exact verse numbers (`v` inside {v0}..{v1}) and concrete verbs/cost/protective purpose visible in THIS text.\n"
        "- **ANTI-DODGE LAW**: Conversely, NEVER downgrade an explicit text of God's love, mercy, or costly self-giving merely because "
        "it feels familiar — measure it rationally via recipient-vs-cost asymmetry (WHO receives it vs WHAT God pays or initiates).\n"
        "- When bucket is 3, 4, or 5: set `has_love_signal: false`, `evidence_verses: []`, `asymmetry_or_cost: \"\"`, `heart_summary: \"\"`.\n\n"
        f"## 1. Passage Text ({ref})\n{verses_txt}\n\n"
        "## 2. Completed Stage 1b Pure O + I\n"
        + json.dumps(oi_view, ensure_ascii=False)
        + "\n\n"
        'Output ONLY one valid JSON object: {"bucket": "...", "has_love_signal": true/false, "evidence_verses": [int], '
        '"asymmetry_or_cost": "concise rational analysis of recipient vs divine cost/protection (empty if bucket 3/4/5)", '
        '"heart_summary": "1-2 unsentimental text-grounded sentences on what this reveals about the Father (empty if bucket 3/4/5)", '
        '"anti_cliche_note": "what shallow flattening or forced reading to avoid"}'
    )


def audit_divine_character(
    a_plus: dict[str, Any],
    bundle: dict[str, Any],
    *,
    lang: str = "en",
    caller: Callable[..., str],
) -> dict[str, Any]:
    """Run Stage 1.3 Neutral 5-Bucket Divine Character Audit with deterministic anti-eisegesis normalization."""
    t0 = time.time()
    g = bundle.get("group") or {}
    v0, v1 = int(g.get("v_start") or 0), int(g.get("v_end") or 0)
    fallback: dict[str, Any] = {
        "ok": False,
        "bucket": "sovereign_wisdom",
        "has_love_signal": False,
        "evidence_verses": [],
        "asymmetry_or_cost": "",
        "heart_summary": "",
        "anti_cliche_note": "",
        "elapsed_s": 0.0,
    }
    prompt = build_divine_character_audit_prompt(a_plus, bundle, lang=lang)
    msgs = [
        {
            "role": "system",
            "content": (
                "You are an impartial, evidence-first Biblical exegesis auditor. "
                "Never invent love where the text is silent, and never erase explicit divine love/mercy. Output ONLY valid JSON."
            ),
        },
        {"role": "user", "content": prompt},
    ]
    try:
        raw = _call_llm(caller, msgs, json_schema=STAGE13_DIVINE_AUDIT_SCHEMA)
        obj, perr = extract_json_object(raw)
    except Exception as exc:
        fallback["error"] = f"audit_exception: {exc!r}"[:160]
        fallback["elapsed_s"] = round(time.time() - t0, 2)
        return fallback

    if not isinstance(obj, dict):
        fallback["error"] = f"audit_parse_failed: {perr}"[:160]
        fallback["elapsed_s"] = round(time.time() - t0, 2)
        return fallback

    bucket = str(obj.get("bucket") or "").strip()
    if bucket not in STAGE13_DIVINE_BUCKETS:
        bucket = "sovereign_wisdom"

    ev_verses: list[int] = []
    for v in (obj.get("evidence_verses") or []):
        try:
            vi = int(v)
        except Exception:
            continue
        if v0 <= vi <= v1 and vi not in ev_verses:
            ev_verses.append(vi)

    asymmetry = str(obj.get("asymmetry_or_cost") or "").strip()[:360]
    heart_sum = str(obj.get("heart_summary") or "").strip()[:360]
    anti_cliche = str(obj.get("anti_cliche_note") or "").strip()[:240]

    # Deterministic anti-eisegesis guard: love buckets REQUIRE concrete in-passage verse proof + summary
    if bucket in STAGE13_LOVE_BUCKETS:
        if not ev_verses or not (asymmetry or heart_sum):
            bucket = "sovereign_wisdom"
            has_love = False
            ev_verses = []
            asymmetry = ""
            heart_sum = ""
        else:
            has_love = True
    else:
        has_love = False
        ev_verses = []
        asymmetry = ""
        heart_sum = ""

    return {
        "ok": True,
        "bucket": bucket,
        "has_love_signal": has_love,
        "evidence_verses": ev_verses,
        "asymmetry_or_cost": asymmetry,
        "heart_summary": heart_sum,
        "anti_cliche_note": anti_cliche,
        "elapsed_s": round(time.time() - t0, 2),
    }


def build_human_struggle_audit_prompt(
    a_plus: dict[str, Any],
    bundle: dict[str, Any],
    *,
    lang: str = "en",
) -> str:
    """Stage 1.3b (Plan B-D1): Neutral 5-bucket gatekeeper auditing human emotion, vulnerability & inner struggle.

    Prevents BOTH errors:
      1. Flattening raw human fear, shame, loneliness, or defensive self-deception into cold corporate/HR tropes.
      2. Fabricating fake psychological drama into pure tabernacle specs, genealogies, or administrative lists.
    """
    g = bundle.get("group") or {}
    ref = g.get("ref") or f"pid={bundle.get('passage_id')}"
    b_no, c_no, v0, v1 = int(g.get("b") or 0), int(g.get("c") or 0), int(g.get("v_start") or 0), int(g.get("v_end") or 0)
    verses_txt = "\n".join(
        f"- v{v['v']}: {v.get('text', '')}"
        for v in (g.get("verses") or [])
        if isinstance(v, dict)
    )
    oi_view = {
        "meta": a_plus.get("meta") or {},
        "observations": [x.get("point") for x in (a_plus.get("observations") or []) if isinstance(x, dict)],
        "theses": [x.get("claim") for x in (a_plus.get("theses") or []) if isinstance(x, dict)],
        "glossary": a_plus.get("glossary") or [],
    }
    return (
        f"You are a skeptical, text-bound Biblical exegesis auditor reviewing **{ref}** (b={b_no}, c={c_no}, v={v0}..{v1}).\n"
        "Your ONLY job is to audit what THIS specific passage actually shows about **human emotions and heart responses** — "
        "covering BOTH painful struggles (fear, shame, conflict, rupture) AND genuine positive responses (gratitude, praise, joy, faith, awe, willing surrender) — "
        "with ZERO pop-psychology speculation.\n\n"
        "Classify the passage into EXACTLY ONE of these 7 EQUAL, mirrored, equally valid buckets (3 tension/pain, 3 positive heart response, 1 neutral):\n"
        "1. `raw_vulnerability_pain` — Text visibly shows raw human fear, shame, grief, loneliness, feeling unloved/abandoned, "
        "exhaustion, desperation, or lament (e.g., Leah naming sons to beg for love, Moses refusing to go alone, prodigal starving in shame, psalmist weeping).\n"
        "2. `inner_conflict_defense` — Text visibly exposes human inner division, panic under crowd pressure, face-saving lies, "
        "passive-voice blame-shifting, resentment over lost control, or self-deception (e.g., Aaron's 'out came this calf', Peter's denial, Jonah sulking).\n"
        "3. `relational_rupture_longing` — Text centers on interpersonal or God-human relational hurt, jealousy, betrayal, "
        "false accusation, boundary tension, or deep longing to be truly known and reconciled.\n"
        "4. `joyful_gratitude_praise` — Text visibly shows concrete gratitude, thanksgiving, praise, celebration, relief, peace, "
        "or joyful delight in God's goodness (e.g., Miriam's victory song, David's thanksgiving psalms, Mary's Magnificat, healed leper returning to give thanks, Paul's joy in Christ).\n"
        "5. `courageous_trust_or_worship` — Text visibly depicts steadfast faith, trembling awe/reverence, honest repentance, "
        "costly obedience/surrender, or willing-hearted generosity (e.g., Israel's willing tabernacle offerings, Caleb's faith, Abraham trusting God's promise, people falling down in awe).\n"
        "6. `relational_love_reconciliation` — Text centers on concrete human loyalty, sacrificial love, warm welcome, forgiveness, "
        "tenderness, hospitality, or restored fellowship (e.g., Ruth's loyalty to Naomi, Jonathan & David, Joseph weeping and forgiving his brothers, father running to embrace the prodigal).\n"
        "7. `structural_or_non_emotional` — Primarily architectural/liturgical/garment specifications, census, genealogy, legal statutes, "
        "or impersonal narrative with NO visible human inner-emotion cue.\n\n"
        "## Strict Integrity Laws\n"
        "- **ANTI-PSYCHOLOGIZING LAW**: Bucket 7 (`structural_or_non_emotional`) is a 100% honest, high-integrity verdict! "
        "NEVER invent hidden anxiety for craftsmen sewing tabernacle curtains or for bare genealogies. Select buckets 1-6 ONLY "
        f"when backed by exact verse numbers (`v` inside {v0}..{v1}) and concrete human speech, gesture, silence, or emotional cue in THIS text.\n"
        "- **ANTI-COLDNESS LAW**: Conversely, when a passage visibly depicts genuine human heart response — whether panic, shame, longing, "
        "defensiveness, or weeping (buckets 1-3), OR joyful gratitude, praise, steadfast faith, awe, willing generosity, loyalty, or forgiveness (buckets 4-6) — "
        "DO NOT flatten it into abstract organizational mechanics — name the exact human actor, textual cue, and real felt heart response.\n"
        "- When bucket is 7 (`structural_or_non_emotional`): set `has_human_signal: false`, `evidence_verses: []`, "
        "`human_actor_and_cue: \"\"`, `inner_struggle_summary: \"\"`.\n\n"
        f"## 1. Passage Text ({ref})\n{verses_txt}\n\n"
        "## 2. Completed Stage 1b Pure O + I\n"
        + json.dumps(oi_view, ensure_ascii=False)
        + "\n\n"
        'Output ONLY one valid JSON object: {"bucket": "...", "has_human_signal": true/false, "evidence_verses": [int], '
        '"human_actor_and_cue": "exact human actor + visible speech/action/silence cue in text (empty if bucket 7)", '
        '"inner_struggle_summary": "1-2 unsentimental text-grounded sentences naming the real felt emotion, inner struggle, or positive heart response (gratitude/praise/joy/faith/awe) (empty if bucket 7)", '
        '"anti_psychologizing_note": "what fake pop-psychology or cold corporate flattening to avoid"}'
    )


def audit_human_struggle(
    a_plus: dict[str, Any],
    bundle: dict[str, Any],
    *,
    lang: str = "en",
    caller: Callable[..., str],
) -> dict[str, Any]:
    """Run Stage 1.3b Neutral 5-Bucket Human Heart & Struggle Audit with deterministic anti-psychologizing guard."""
    t0 = time.time()
    g = bundle.get("group") or {}
    v0, v1 = int(g.get("v_start") or 0), int(g.get("v_end") or 0)
    fallback: dict[str, Any] = {
        "ok": False,
        "bucket": "structural_or_non_emotional",
        "has_human_signal": False,
        "evidence_verses": [],
        "human_actor_and_cue": "",
        "inner_struggle_summary": "",
        "anti_psychologizing_note": "",
        "elapsed_s": 0.0,
    }
    prompt = build_human_struggle_audit_prompt(a_plus, bundle, lang=lang)
    msgs = [
        {
            "role": "system",
            "content": (
                "You are an impartial, evidence-first Biblical exegesis auditor. "
                "Never invent fake emotions in pure specs/genealogies, and never ignore explicit human fear, grief, shame, longing, or defense. Output ONLY valid JSON."
            ),
        },
        {"role": "user", "content": prompt},
    ]
    try:
        raw = _call_llm(caller, msgs, json_schema=STAGE13B_HUMAN_AUDIT_SCHEMA)
        obj, perr = extract_json_object(raw)
    except Exception as exc:
        fallback["error"] = f"human_audit_exception: {exc!r}"[:160]
        fallback["elapsed_s"] = round(time.time() - t0, 2)
        return fallback

    if not isinstance(obj, dict):
        fallback["error"] = f"human_audit_parse_failed: {perr}"[:160]
        fallback["elapsed_s"] = round(time.time() - t0, 2)
        return fallback

    bucket = str(obj.get("bucket") or "").strip()
    if bucket not in STAGE13B_HUMAN_BUCKETS:
        bucket = "structural_or_non_emotional"

    ev_verses: list[int] = []
    for v in (obj.get("evidence_verses") or []):
        try:
            vi = int(v)
        except Exception:
            continue
        if v0 <= vi <= v1 and vi not in ev_verses:
            ev_verses.append(vi)

    actor_cue = str(obj.get("human_actor_and_cue") or "").strip()[:360]
    inner_sum = str(obj.get("inner_struggle_summary") or "").strip()[:360]
    anti_psy = str(obj.get("anti_psychologizing_note") or "").strip()[:240]

    # Deterministic anti-psychologizing guard: signal buckets REQUIRE concrete in-passage verse proof + textual cue
    if bucket in STAGE13B_SIGNAL_BUCKETS:
        if not ev_verses or not (actor_cue or inner_sum):
            bucket = "structural_or_non_emotional"
            has_sig = False
            ev_verses = []
            actor_cue = ""
            inner_sum = ""
        else:
            has_sig = True
    else:
        has_sig = False
        ev_verses = []
        actor_cue = ""
        inner_sum = ""

    return {
        "ok": True,
        "bucket": bucket,
        "has_human_signal": has_sig,
        "evidence_verses": ev_verses,
        "human_actor_and_cue": actor_cue,
        "inner_struggle_summary": inner_sum,
        "anti_psychologizing_note": anti_psy,
        "elapsed_s": round(time.time() - t0, 2),
    }


def _judge_audit_disagreement(
    axis_label: str,
    host_res: dict[str, Any],
    peer_res: dict[str, Any],
    bundle: dict[str, Any],
    *,
    judge_call: Callable[..., str],
    rng: random.Random | None = None,
) -> tuple[str, str]:
    """Anonymized blind tie-breaker when Host and Peer disagree on a Stage 1.3a/1.3b bucket."""
    r = rng or random.Random()
    swap = r.choice([False, True])
    slim_keys = (
        "bucket", "has_love_signal", "has_human_signal", "evidence_verses",
        "asymmetry_or_cost", "heart_summary", "human_actor_and_cue", "inner_struggle_summary",
    )
    h_view = {k: host_res[k] for k in slim_keys if k in host_res}
    p_view = {k: peer_res[k] for k in slim_keys if k in peer_res}
    cand_a = p_view if swap else h_view
    cand_b = h_view if swap else p_view
    map_slot = {"A": "peer" if swap else "host", "B": "host" if swap else "peer"}

    g = bundle.get("group") or {}
    ref = g.get("ref") or f"pid={bundle.get('passage_id')}"
    verses_snip = "\n".join(f"- v{v['v']}: {v.get('text', '')}" for v in (g.get("verses") or [])[:12])
    prompt = (
        f"Two independent Biblical auditors disagreed on the **{axis_label}** classification for **{ref}**.\n"
        "Pick the candidate that is MORE FAITHFUL TO THE EXACT VERSES BELOW:\n"
        "1. PENALIZE forced eisegesis / pop-psychology (inventing love or emotions in specs, genealogies, or silent texts).\n"
        "2. PENALIZE dodging explicit textual reality (ignoring clear divine mercy/cost OR ignoring visible human fear, shame, grief, longing, or defensiveness).\n"
        "3. Prefer exact, concrete verse-level textual evidence over vague generalities.\n\n"
        f"## Passage ({ref})\n{verses_snip}\n\n"
        "## Candidate A\n" + json.dumps(cand_a, ensure_ascii=False) + "\n\n"
        "## Candidate B\n" + json.dumps(cand_b, ensure_ascii=False) + "\n\n"
        'Output ONLY JSON: {"winner": "A" or "B", "reason": "one concise sentence"}'
    )
    try:
        raw = _call_llm(
            judge_call,
            [
                {"role": "system", "content": 'You are a strict, evidence-first tie-breaker judge. Output ONLY JSON: {"winner": "A" or "B", "reason": "..."}.'},
                {"role": "user", "content": prompt},
            ],
            json_schema=JUDGE_JSON_SCHEMA,
        )
        obj, _ = extract_json_object(raw)
        if isinstance(obj, dict):
            w = str(obj.get("winner") or "").strip().upper()
            if w in ("A", "B"):
                return map_slot[w], str(obj.get("reason") or "").strip()[:200]
    except Exception as exc:
        return "host", f"audit_judge_fallback_host: {exc!r}"[:140]
    return "host", "audit_judge_parse_fallback_host"


def _run_audit_duet(
    axis_label: str,
    single_fn: Callable[..., dict[str, Any]],
    a_plus: dict[str, Any],
    bundle: dict[str, Any],
    *,
    lang: str = "en",
    host_call: Callable[..., str],
    peer_call: Callable[..., str] | None = None,
    judge_call: Callable[..., str] | None = None,
    summary_field: str,
    detail_field: str = "",
    note_field: str = "",
) -> dict[str, Any]:
    """Run Host + Peer in parallel on a 5-bucket audit; unanimous fast-path (with lightweight A+ peer_note merge) or blind tie-breaker."""
    t0 = time.time()
    if peer_call is None:
        res = single_fn(a_plus, bundle, lang=lang, caller=host_call)
        res.update({
            "duet_mode": "single_host",
            "agreed": True,
            "host_bucket": res.get("bucket"),
            "peer_bucket": None,
            "peer_note": "",
            "peer_note_grafted": False,
        })
        return res

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_host = pool.submit(single_fn, a_plus, bundle, lang=lang, caller=host_call)
        f_peer = pool.submit(single_fn, a_plus, bundle, lang=lang, caller=peer_call)
        r_host = f_host.result()
        r_peer = f_peer.result()

    h_ok, p_ok = bool(r_host.get("ok")), bool(r_peer.get("ok"))
    hb, pb = r_host.get("bucket"), r_peer.get("bucket")

    if h_ok and not p_ok:
        win = copy.deepcopy(r_host)
        win.update({"duet_mode": "host_only", "agreed": False, "host_bucket": hb, "peer_bucket": None, "peer_note": "", "peer_note_grafted": False, "elapsed_s": round(time.time() - t0, 2)})
        return win
    if p_ok and not h_ok:
        win = copy.deepcopy(r_peer)
        win.update({"duet_mode": "peer_only", "agreed": False, "host_bucket": None, "peer_bucket": pb, "peer_note": "", "peer_note_grafted": False, "elapsed_s": round(time.time() - t0, 2)})
        return win
    if not h_ok and not p_ok:
        win = copy.deepcopy(r_host)
        win.update({"duet_mode": "both_failed", "agreed": False, "host_bucket": None, "peer_bucket": None, "peer_note": "", "peer_note_grafted": False, "elapsed_s": round(time.time() - t0, 2)})
        return win

    # Both passed! Check unanimous agreement fast-path (0 judge calls) + Lightweight A+ consensus cue merge
    if hb == pb:
        # Prefer host (think=True) summary when substantive, else peer; merge verified evidence verses + complementary peer cue
        pick_host = len(str(r_host.get(summary_field) or "")) >= len(str(r_peer.get(summary_field) or "")) * 0.7
        win = copy.deepcopy(r_host if pick_host else r_peer)
        other = r_peer if pick_host else r_host
        has_signal = bool(win.get("has_love_signal") or win.get("has_human_signal"))
        merged_ev = sorted(set((r_host.get("evidence_verses") or []) + (r_peer.get("evidence_verses") or [])))
        if has_signal and merged_ev:
            win["evidence_verses"] = merged_ev

        peer_note = ""
        if has_signal:
            win_txt = f"{win.get(detail_field, '') if detail_field else ''} {win.get(summary_field, '')}".strip()
            cands = []
            if detail_field:
                d_txt = str(other.get(detail_field) or "").strip()
                if d_txt:
                    cands.append(d_txt)
            s_txt = str(other.get(summary_field) or "").strip()
            if s_txt:
                cands.append(s_txt)
            for cand in cands:
                is_cjk_txt = bool(re.search(r"[\u4e00-\u9fff]", f"{win_txt} {cand}"))
                if len(cand) >= 12 and _text_similarity(win_txt, cand, is_cjk=is_cjk_txt) < 0.55:
                    peer_note = cand[:280]
                    break
        if note_field and not str(win.get(note_field) or "").strip():
            other_note = str(other.get(note_field) or "").strip()
            if other_note:
                win[note_field] = other_note[:240]

        win.update({
            "duet_mode": "agree+pn" if peer_note else "agree",
            "agreed": True,
            "host_bucket": hb,
            "peer_bucket": pb,
            "peer_note": peer_note,
            "peer_note_grafted": bool(peer_note),
            "elapsed_s": round(time.time() - t0, 2),
        })
        return win

    # Disagreement -> anonymized blind tie-breaker (~5s); NEVER mix mutually exclusive buckets
    winner, jreason = _judge_audit_disagreement(
        axis_label, r_host, r_peer, bundle, judge_call=judge_call or host_call
    )
    win = copy.deepcopy(r_host if winner == "host" else r_peer)
    win.update({
        "duet_mode": f"judge_{winner}",
        "agreed": False,
        "host_bucket": hb,
        "peer_bucket": pb,
        "peer_note": "",
        "peer_note_grafted": False,
        "judge_reason": jreason,
        "elapsed_s": round(time.time() - t0, 2),
    })
    return win


def audit_divine_character_duet(
    a_plus: dict[str, Any],
    bundle: dict[str, Any],
    *,
    lang: str = "en",
    host_call: Callable[..., str],
    peer_call: Callable[..., str] | None = None,
    judge_call: Callable[..., str] | None = None,
) -> dict[str, Any]:
    """Stage 1.3a (D1): True Dual-Machine Duet for 5-Bucket Divine Character Audit (+ consensus lightweight A+)."""
    return _run_audit_duet(
        "Stage 1.3a Divine Character & Love",
        audit_divine_character,
        a_plus,
        bundle,
        lang=lang,
        host_call=host_call,
        peer_call=peer_call,
        judge_call=judge_call,
        summary_field="heart_summary",
        detail_field="asymmetry_or_cost",
        note_field="anti_cliche_note",
    )


def audit_human_struggle_duet(
    a_plus: dict[str, Any],
    bundle: dict[str, Any],
    *,
    lang: str = "en",
    host_call: Callable[..., str],
    peer_call: Callable[..., str] | None = None,
    judge_call: Callable[..., str] | None = None,
) -> dict[str, Any]:
    """Stage 1.3b (D1): True Dual-Machine Duet for 5-Bucket Human Heart & Struggle Audit (+ consensus lightweight A+)."""
    return _run_audit_duet(
        "Stage 1.3b Human Emotion & Inner Struggle",
        audit_human_struggle,
        a_plus,
        bundle,
        lang=lang,
        host_call=host_call,
        peer_call=peer_call,
        judge_call=judge_call,
        summary_field="inner_struggle_summary",
        detail_field="human_actor_and_cue",
        note_field="anti_psychologizing_note",
    )


def append_stage13_audit_log(entry: dict[str, Any], log_path: str = DEFAULT_STAGE13_AUDIT_LOG) -> None:
    """Append one JSONL record of Stage 1.3 + Stage 1.5 outcome for morning review (never raises)."""
    try:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        rec = {"ts": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), **entry}
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _extract_stage15_parts(
    obj: dict[str, Any],
    *,
    generate_applications: bool,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]] | None, Any]:
    """Parse Stage 1.5 JSON robustly (accepts nested `insight` dict OR flat fallback)."""
    raw_ht = obj.get("hashtags")
    raw_apps = obj.get("applications") if generate_applications else None
    ins_sub = obj.get("insight")
    if isinstance(ins_sub, dict) and ("headline" in ins_sub or "body" in ins_sub):
        clean_ins = {
            "headline": ins_sub.get("headline", ""),
            "body": ins_sub.get("body", ""),
            "support": copy.deepcopy(ins_sub.get("support") or []),
        }
    elif "headline" in obj or "body" in obj:
        clean_ins = {
            "headline": obj.get("headline", ""),
            "body": obj.get("body", ""),
            "support": copy.deepcopy(obj.get("support") or []),
        }
    else:
        clean_ins = None
    clean_apps = raw_apps if isinstance(raw_apps, list) else None
    return clean_ins, clean_apps, raw_ht


def _baseline_errors_without_insight(
    a_plus: dict[str, Any],
    bundle: dict[str, Any],
    *,
    lang: str,
    require_applications: bool = True,
) -> set[str]:
    """Compute pre-existing checker errors on a_plus (before Stage 1.5) so Stage 1.5 never blames itself for them."""
    base = copy.deepcopy(a_plus)
    base.pop("insight", None)
    if not require_applications:
        base.pop("applications", None)
    autofill_missing_glossary(base, bundle, lang=lang)
    prune_excess_uncited_glossary(base, bundle=bundle)
    rep = check_oia_json(
        base,
        bundle,
        lang=lang,
        strict_all_questions=True,
        require_glossary_coverage=True,
        require_insight=False,
        require_applications=require_applications,
    )
    return set(rep.get("errors") or [])


def _validate_candidate_insight(
    ins_obj: Any,
    a_plus: dict[str, Any],
    bundle: dict[str, Any],
    *,
    lang: str,
    base_errors: set[str] | None = None,
    generate_applications: bool = False,
) -> tuple[bool, list[str], dict[str, Any] | None]:
    """Deterministically validate Stage 1.5 candidate (`insight` + `hashtags` [+ `applications` in Plan B]).

    Bug B fix: ignore pre-existing Stage 1b errors already present on `a_plus` (e.g. a glossary
    error in `observations`), rejecting ONLY on Stage 1.5-owned errors or NEW errors introduced here.
    """
    if not isinstance(ins_obj, dict):
        expected = "applications, insight, hashtags" if generate_applications else "headline, body, support, hashtags"
        return False, [f"Stage 1.5 output must be a JSON object with {expected}"], None
    pre_errs = (
        base_errors
        if base_errors is not None
        else _baseline_errors_without_insight(a_plus, bundle, lang=lang, require_applications=not generate_applications)
    )
    clean_ins, clean_apps, raw_ht = _extract_stage15_parts(ins_obj, generate_applications=generate_applications)
    if clean_ins is None:
        return False, ["missing insight object with headline, body, support"], None

    extra_errs: list[str] = []
    trial = copy.deepcopy(a_plus)
    trial["insight"] = clean_ins
    if generate_applications:
        if not isinstance(clean_apps, list) or len(clean_apps) < 2:
            return False, [f"applications must be a list of 2-4 items (got {len(clean_apps) if isinstance(clean_apps, list) else 0})"], None
        if len(clean_apps) > 4:
            clean_apps = clean_apps[:4]
        is_cjk = not str(lang).lower().startswith("en")
        for idx, ap in enumerate(clean_apps):
            if not isinstance(ap, dict):
                extra_errs.append(f"applications[{idx}] must be an object")
                continue
            fw = str(ap.get("for_whom") or "").strip()
            fw_low = fw.lower()
            if (is_cjk and fw in _GENERIC_FOR_WHOM_ZH) or (not is_cjk and fw_low in _GENERIC_FOR_WHOM_EN):
                extra_errs.append(
                    f"applications[{idx}].for_whom='{fw}' is too generic; name a concrete lived human situation/role"
                )
        trial["applications"] = copy.deepcopy(clean_apps)

    norm_ht = normalize_hashtags_list(raw_ht, lang=lang, drop_blacklisted=True) if isinstance(raw_ht, list) else []
    if norm_ht:
        trial["hashtags"] = norm_ht
    autofill_missing_glossary(trial, bundle, lang=lang)
    prune_excess_uncited_glossary(trial, bundle=bundle)
    rep = check_oia_json(
        trial,
        bundle,
        lang=lang,
        strict_all_questions=True,
        require_glossary_coverage=True,
        require_insight=True,
        require_hashtags=bool(raw_ht is not None),
        require_applications=True,
    )
    ins_errs = list(extra_errs) + [
        e for e in (rep.get("errors") or [])
        if ("insight" in e.lower())
        or ("hashtag" in e.lower())
        or (generate_applications and "application" in e.lower())
        or (e not in pre_errs)
    ]
    if not ins_errs:
        return True, [], trial
    return False, ins_errs, None


def reapply_a_plus_after_bounce(
    bounced_obj: dict[str, Any],
    bundle: dict[str, Any],
    *,
    lang: str,
    cached_grafted_items: list[tuple[str, dict[str, Any]]] | None = None,
    cached_insight: dict[str, Any] | None = None,
    cached_hashtags: list[dict[str, Any]] | None = None,
    cached_applications: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bug A fix: Re-attach cached A+ grafted items and verified Stage 1.5 outputs after a before_delivery bounce.

    When host repairs a minor error on bounce >= 1, it re-emits a lean Stage 1b JSON without grafted items
    or Stage 1.5 `applications`/`insight`/`hashtags`. This helper deterministically restores all of them
    without regressing any checker gate.
    """
    cur = copy.deepcopy(bounced_obj)
    has_cached_apps = isinstance(cached_applications, list) and len(cached_applications) >= 2
    autofill_missing_glossary(cur, bundle, lang=lang)
    prune_excess_uncited_glossary(cur, bundle=bundle)
    base_rep = check_oia_json(
        cur,
        bundle,
        lang=lang,
        strict_all_questions=True,
        require_glossary_coverage=True,
        require_insight=False,
        require_applications=not has_cached_apps,
    )
    cur_errs = int(base_rep.get("error_count") or 0)
    cur_passed = bool(base_rep.get("passed"))

    restored_grafts: list[str] = []
    for f, item in (cached_grafted_items or []):
        cap = GRAFT_FIELD_CAPS.get(f, 6)
        cur_list = cur.get(f)
        if not isinstance(cur_list, list) or len(cur_list) >= cap:
            continue
        item_txt = _item_summary_text(f, item)
        existing_txts = [_item_summary_text(f, x) for x in cur_list if isinstance(x, dict)]
        is_cjk = not str(lang).lower().startswith("en")
        if any(_text_similarity(item_txt, et, is_cjk=is_cjk) >= 0.45 for et in existing_txts):
            continue
        trial = copy.deepcopy(cur)
        trial[f].append(copy.deepcopy(item))
        autofill_missing_glossary(trial, bundle, lang=lang)
        prune_excess_uncited_glossary(trial, bundle=bundle)
        rep = check_oia_json(
            trial,
            bundle,
            lang=lang,
            strict_all_questions=True,
            require_glossary_coverage=True,
            require_insight=False,
            require_applications=not has_cached_apps,
        )
        n_err = int(rep.get("error_count") or 0)
        ok_pass = bool(rep.get("passed"))
        if (cur_passed and ok_pass and n_err == 0) or (not cur_passed and n_err <= cur_errs):
            cur = trial
            cur_errs = n_err
            cur_passed = ok_pass
            restored_grafts.append(f)

    restored_applications = False
    has_existing_apps = isinstance(cur.get("applications"), list) and len(cur.get("applications") or []) >= 2
    if not has_existing_apps and has_cached_apps:
        trial_apps = copy.deepcopy(cur)
        trial_apps["applications"] = copy.deepcopy(cached_applications)
        autofill_missing_glossary(trial_apps, bundle, lang=lang)
        prune_excess_uncited_glossary(trial_apps, bundle=bundle)
        pre_no_app = _baseline_errors_without_insight(cur, bundle, lang=lang, require_applications=False)
        rep_apps = check_oia_json(
            trial_apps,
            bundle,
            lang=lang,
            strict_all_questions=True,
            require_glossary_coverage=True,
            require_insight=False,
            require_applications=True,
        )
        app_errs = [e for e in (rep_apps.get("errors") or []) if ("application" in e.lower()) or (e not in pre_no_app)]
        if not app_errs:
            cur = trial_apps
            restored_applications = True

    restored_insight = False
    has_existing_ins = isinstance(cur.get("insight"), dict) and bool(str(cur["insight"].get("body") or "").strip())
    if not has_existing_ins and isinstance(cached_insight, dict):
        ok_ins, _, trial_ins = _validate_candidate_insight(
            cached_insight, cur, bundle, lang=lang, generate_applications=False
        )
        if ok_ins and trial_ins is not None:
            cur = trial_ins
            restored_insight = True

    restored_hashtags = False
    has_existing_ht = isinstance(cur.get("hashtags"), list) and len(cur.get("hashtags") or []) >= 2
    if not has_existing_ht and isinstance(cached_hashtags, list) and cached_hashtags:
        norm_ht = normalize_hashtags_list(cached_hashtags, lang=lang, drop_blacklisted=True)
        if not validate_hashtags(norm_ht, lang=lang, require=True):
            cur["hashtags"] = norm_ht
            restored_hashtags = True

    return cur, {
        "restored_grafts": restored_grafts,
        "restored_applications": restored_applications,
        "restored_insight": restored_insight,
        "restored_hashtags": restored_hashtags,
    }


def _format_divine_audit_directive(divine_audit: dict[str, Any] | None, *, is_en: bool) -> str:
    """Format Stage 1.3 neutral audit output into an anti-dodge + anti-eisegesis directive for Stage 1.5."""
    if not isinstance(divine_audit, dict) or not divine_audit.get("bucket"):
        return ""
    bucket = str(divine_audit.get("bucket") or "sovereign_wisdom")
    ev = divine_audit.get("evidence_verses") or []
    ev_str = ", ".join(f"v{v}" for v in ev) if ev else "none"
    asym = str(divine_audit.get("asymmetry_or_cost") or "").strip()
    hsum = str(divine_audit.get("heart_summary") or "").strip()
    ac = str(divine_audit.get("anti_cliche_note") or "").strip()
    pnote = str(divine_audit.get("peer_note") or "").strip()

    if is_en:
        if bucket == "explicit_love_mercy":
            return (
                "## 2b. Stage 1.3 Verified Divine Character Audit -> `explicit_love_mercy` (CENTER-OF-GRAVITY LAW)\n"
                f"- Verified textual evidence in `{ev_str}`: {hsum}\n"
                f"- Recipient-vs-Cost Asymmetry: {asym}\n"
                + (f"- Complementary second-auditor observation (consensus A+): {pnote}\n" if pnote else "")
                + (f"- Cliché/Flattening to avoid: {ac}\n" if ac else "")
                + "- **INSIGHT LAW**: Do NOT dodge this passage's explicit Father's love / costly mercy merely to chase a peripheral side-detail! "
                "Instead, expose the **rational, counterintuitive shock inside that love** (who God loves vs what cost God bears in the exact text) "
                "in vivid, unsentimental plain English — zero hollow Sunday-school slogans.\n"
                "- **APPLICATIONS LAW**: Ground your 2-3 applications in **Indicative-before-Imperative** (how being met by this specific costly love/mercy "
                "reframes concrete human struggles), ending every `question` with `?` and zero preachy commands.\n"
            )
        if bucket == "protective_covenant":
            return (
                "## 2b. Stage 1.3 Verified Divine Character Audit -> `protective_covenant`\n"
                f"- Verified protective/restorative evidence in `{ev_str}`: {hsum}\n"
                f"- Concrete mechanism/cost: {asym}\n"
                + (f"- Complementary second-auditor observation (consensus A+): {pnote}\n" if pnote else "")
                + (f"- Avoid: {ac}\n" if ac else "")
                + "- **INSIGHT & APPLICATIONS LAW**: Either illuminate the protective/restorative grace hidden inside this boundary, law, or discipline "
                "OR pair it with the passage's sharpest structural reversal — strictly grounded in the text (never sentimental). "
                "Include at least 1 application connecting this protective/covenant care to real human vulnerability or restoration.\n"
            )
        return (
            f"## 2b. Stage 1.3 Verified Divine Character Audit -> `{bucket}` (STRICT ANTI-EISEGESIS LOCK)\n"
            "- No explicit divine-love claim was verified in these verses. "
            + (f"Note: {ac}\n" if ac else "\n")
            + "- **ANTI-EISEGESIS LAW**: Do NOT fabricate or shoehorn sentimental 'God loves you' clichés into `insight` or `applications`! "
            "Deliver the sharpest, most honest counterintuitive textual insight and 2-3 concrete lived-tension applications faithful strictly to what THIS passage says.\n"
        )

    if bucket == "explicit_love_mercy":
        return (
            "## 2b. Stage 1.3 神性核查結論 -> `explicit_love_mercy`（主樑法則）\n"
            f"- 經文直接證據（{ev_str}）：{hsum}\n"
            f"- 對象不配 × 代價反差：{asym}\n"
            + (f"- 第二核查機補充細節（共識輕量 A+）：{pnote}\n" if pnote else "")
            + "- 【洞見鐵律】本段明確顯露天父嘅重價之愛與憐憫，嚴禁為咗顯得冷門而閃開主樑！請用具體原文反差與代價結構，寫出理性得來令人震撼嘅洞見（禁空洞口號）。\n"
            "- 【應用鐵律】2–3 條應用須貫徹「先恩典、後回應」，直指具體人生處境，以開放式問號結尾且零說教。\n"
        )
    if bucket == "protective_covenant":
        return (
            "## 2b. Stage 1.3 神性核查結論 -> `protective_covenant`\n"
            f"- 經文保護／挽回證據（{ev_str}）：{hsum}\n"
            + (f"- 第二核查機補充細節（共識輕量 A+）：{pnote}\n" if pnote else "")
            + "- 【洞見與應用】可緊扣律法／界線／管教背後嘅保護與挽回目的，或結合最犀利結構反轉；至少 1 條應用扣連神嘅保護與信實，嚴禁空洞說教。\n"
        )
    return (
        f"## 2b. Stage 1.3a 神性核查結論 -> `{bucket}`（嚴防穿鑿附會鎖）\n"
        "- 本段經文並無直接著墨天父慈愛，**嚴禁硬塞「神愛你」雞湯**！請100%忠於本段原文結構，寫出最犀利嘅反直覺洞見與 2–3 條真實人生張力應用。\n"
    )


def _format_human_audit_directive(
    human_audit: dict[str, Any] | None,
    divine_audit: dict[str, Any] | None = None,
    *,
    is_en: bool,
) -> str:
    """Format Stage 1.3b neutral human-struggle audit into a Stage 1.5 directive (with Gospel Collision + anti-psychologizing)."""
    if not isinstance(human_audit, dict) or not human_audit.get("bucket"):
        return ""
    hb = str(human_audit.get("bucket") or "structural_or_non_emotional")
    ev = human_audit.get("evidence_verses") or []
    ev_str = ", ".join(f"v{v}" for v in ev) if ev else "none"
    cue = str(human_audit.get("human_actor_and_cue") or "").strip()
    hsum = str(human_audit.get("inner_struggle_summary") or "").strip()
    ap = str(human_audit.get("anti_psychologizing_note") or "").strip()
    pnote = str(human_audit.get("peer_note") or "").strip()
    both_active = bool(human_audit.get("has_human_signal")) and bool((divine_audit or {}).get("has_love_signal"))
    is_positive = (hb in STAGE13B_POSITIVE_BUCKETS)

    if is_en:
        if human_audit.get("has_human_signal"):
            if is_positive:
                collision = (
                    "- **GOSPEL COLLISION (BOTH 1.3a + 1.3b ACTIVE)**: Show directly how God's concrete love/mercy/faithfulness "
                    "from Stage 1.3a sparks, anchors, and sustains this EXACT human gratitude, praise, joy, or trust — "
                    "turning theology into a living encounter without hollow clichés!\n"
                    if both_active
                    else ""
                )
                depth_law = (
                    "- **HUMAN DEPTH LAW (POSITIVE HEART RESPONSE)**: Let `insight` and `applications` honestly honor this real human "
                    "gratitude, praise, joy, faith, awe, or willing generosity visible in the text! Do NOT artificially twist joyful worship "
                    "or thanksgiving into forced anxiety or shame, and NEVER flatten living faith into cold corporate/HR clichés or empty slogans.\n"
                )
                _pos_labels_en = {
                    "joyful_gratitude_praise": "Real felt gratitude, praise, joy, or peace",
                    "courageous_trust_or_worship": "Real felt faith, awe, repentance, or willing surrender",
                    "relational_love_reconciliation": "Real felt loyalty, love, forgiveness, or reconciliation",
                }
                feel_lbl = _pos_labels_en.get(hb, "Real felt positive heart response")
            else:
                collision = (
                    "- **GOSPEL COLLISION (BOTH 1.3a + 1.3b ACTIVE)**: Show directly how God's concrete love/mercy/protection "
                    "from Stage 1.3a meets, disarms, or answers this EXACT human fear, shame, longing, or inner conflict — "
                    "turning theology into a living encounter without sentimentality!\n"
                    if both_active
                    else ""
                )
                depth_law = (
                    "- **HUMAN DEPTH LAW**: Let `insight` and `applications` honestly name this real human fear, shame, longing, "
                    "grief, or defense mechanism visible in the text! NEVER flatten raw human struggle into cold corporate/HR clichés "
                    "(NO 'resource mismanagement', 'stakeholder appeasement', 'performance review', or 'diagnostic breakthrough').\n"
                )
                feel_lbl = "Real felt emotion / inner conflict"
            return (
                f"## 2c. Stage 1.3b Verified Human Heart & Struggle Audit -> `{hb}`\n"
                f"- Visible textual cue in `{ev_str}`: {cue}\n"
                f"- {feel_lbl}: {hsum}\n"
                + (f"- Complementary second-auditor textual cue (consensus A+): {pnote}\n" if pnote else "")
                + (f"- Avoid: {ap}\n" if ap else "")
                + depth_law
                + collision
            )
        return (
            f"## 2c. Stage 1.3b Verified Human Heart & Struggle Audit -> `{hb}` (ANTI-PSYCHOLOGIZING LOCK)\n"
            "- No explicit inner-emotion narrative was verified in these verses. "
            + (f"Note: {ap}\n" if ap else "\n")
            + "- **ANTI-PSYCHOLOGIZING LAW**: Do NOT invent fake psychological trauma for craftsmen, priests, or genealogies — "
            "and do NOT fall back on lazy repetitive 'team lead / parent' templates either; name concrete, honest lived tensions grounded in the text.\n"
        )

    if human_audit.get("has_human_signal"):
        if is_positive:
            collision_zh = (
                "- 【神人相遇焦點（1.3a＋1.3b 同時亮燈）】請點出 Stage 1.3a 天父具體嘅愛、恩典與信實，點樣自然激發並托住呢份真實嘅感恩、讚美、喜樂或信靠，有血有肉而唔落空泛雞湯。\n"
                if both_active
                else ""
            )
            depth_zh = "- 【人性深度鐵律（正面心靈回應）】請誠實呈現文本中真實嘅感恩、讚美、喜樂、信心、敬畏或甘心擺上，切勿強行將正面敬拜或感恩拗成焦慮或羞恥，亦嚴禁降格為冰冷企業術語或空洞口號。\n"
            _pos_labels_zh = {
                "joyful_gratitude_praise": "真實正面心靈回應（感恩／讚美／喜樂／平安）",
                "courageous_trust_or_worship": "真實正面心靈回應（信心／敬畏／悔改／甘心擺上）",
                "relational_love_reconciliation": "真實正面心靈回應（忠誠／愛心／饒恕／復和）",
            }
            feel_zh = _pos_labels_zh.get(hb, "真實正面心靈回應")
        else:
            collision_zh = (
                "- 【神人相遇焦點（1.3a＋1.3b 同時亮燈）】請點出 Stage 1.3a 天父具體嘅愛與保護，點樣正面接住或拆解呢份赤裸嘅人性掙扎，唔落雞湯但有血有肉。\n"
                if both_active
                else ""
            )
            depth_zh = "- 【人性深度鐵律】請直面文本中真實嘅恐懼、羞恥、孤單、防衛或渴望，嚴禁將血肉掙扎降格為冰冷嘅企業管理／績效評估術語。\n"
            feel_zh = "真實內心感受／掙扎"
        return (
            f"## 2c. Stage 1.3b 人性情感與心靈回應核查 -> `{hb}`\n"
            f"- 經文實證線索（{ev_str}）：{cue}\n"
            f"- {feel_zh}：{hsum}\n"
            + (f"- 第二核查機補充線索（共識輕量 A+）：{pnote}\n" if pnote else "")
            + depth_zh
            + collision_zh
        )
    return (
        f"## 2c. Stage 1.3b 人性情感與掙扎核查 -> `{hb}`（嚴防過度心理腦補鎖）\n"
        "- 本段並無直接人物心理戲，切勿硬拗假焦慮或假創傷，亦切忌機械重複「團隊主管／父母」套路。\n"
    )


def build_post_graft_insight_prompt(
    a_plus: dict[str, Any],
    bundle: dict[str, Any],
    *,
    lang: str = "en",
    divine_audit: dict[str, Any] | None = None,
    human_audit: dict[str, Any] | None = None,
    generate_applications: bool = False,
) -> str:
    """Build Stage 1.5 prompt after A+ grafting and Stage 1.3 Divine Character Audit."""
    g = bundle.get("group") or {}
    ref = g.get("ref") or f"pid={bundle.get('passage_id')}"
    b_no, c_no, v0, v1 = int(g.get("b") or 0), int(g.get("c") or 0), int(g.get("v_start") or 0), int(g.get("v_end") or 0)
    verses_txt = "\n".join(
        f"- {{b:{b_no}, c:{c_no}, v:{v['v']}}} {v.get('text', '')}"
        for v in (g.get("verses") or [])
        if isinstance(v, dict)
    )
    a_plus_view: dict[str, Any] = {
        "observations": [x.get("point") for x in (a_plus.get("observations") or []) if isinstance(x, dict)],
        "theses": [x.get("claim") for x in (a_plus.get("theses") or []) if isinstance(x, dict)],
        "tensions": [
            {"issue": t.get("issue"), "readings": [p.get("reading") for p in (t.get("positions") or []) if isinstance(p, dict)]}
            for t in (a_plus.get("tensions") or [])
            if isinstance(t, dict)
        ],
        "glossary": a_plus.get("glossary") or [],
    }
    if not generate_applications and a_plus.get("applications"):
        a_plus_view["applications"] = [
            {"for_whom": a.get("for_whom"), "question": a.get("question")}
            for a in (a_plus.get("applications") or [])
            if isinstance(a, dict)
        ]
    meta_principle = str(((a_plus.get("meta") or {}).get("principle")) or "").strip()
    wl_hint = build_repair_whitelist_hint(bundle, max_items=35)
    mesh_hint = format_mesh_facts_for_prompt(bundle.get("mesh_facts"), lang=lang, max_events=0, max_contemp=3, max_history=2)
    mesh_block = f"\n\n{mesh_hint}" if mesh_hint else ""
    audit_block = _format_divine_audit_directive(divine_audit, is_en=str(lang).lower().startswith("en"))
    human_block = _format_human_audit_directive(human_audit, divine_audit, is_en=str(lang).lower().startswith("en"))
    audit_section = "".join(f"\n\n{blk}" for blk in (audit_block, human_block) if blk)
    ht_vocab = format_hashtag_vocab_for_prompt()
    is_en = str(lang).lower().startswith("en")
    p165_s15_block = ""
    try:
        from bibleomecore.p165_craft_bridge import build_p165_stage15_block
        p165_s15_block = build_p165_stage15_block(max(1, int(v1) - int(v0) + 1), is_en=is_en, pid=int((bundle.get("group") or {}).get("passage_id") or 0) or None)
    except Exception:
        p165_s15_block = ""

    if is_en:
        if generate_applications:
            return (
                f"You have completed Stage 1b Pure O+I (A+), Stage 1.3a Divine Character Audit, and Stage 1.3b Human Struggle Audit for **{ref}** "
                f"(coordinates: b={b_no}, c={c_no}, v={v0}..{v1}).\n"
                "Now synthesize THREE tightly unified sections in ONE JSON response:\n"
                "(A) **`applications` (2-3 items)**: grounded in the completed O+I AND both Stage 1.3a/1.3b audits below. "
                "Each item MUST have: `for_whom` (specific lived inner state or concrete life dilemma — NEVER generic 'Believers'/'Christians'/'Communities', "
                "AND **ANTI-CORPORATE-TEMPLATE LAW**: do NOT reflexively write 'A team lead / manager / organizational leader / performance review / parent raising a child' "
                "UNLESS this passage explicitly addresses leadership authority or parenting; define `for_whom` primarily through real inner human tension, fear, shame, longing, or faith dilemma, with AT MOST ONE workplace/parent lens only if truly anchored in the text!), "
                "`principle` (transferable biblical principle), `question` (searching personal reflection ending with `?`, ZERO imperative preachiness like 'you should'/'we must'/'you must'), "
                "and `support` (1-3 exact `(b, c, v)` objects from this passage).\n"
                "(B) **`insight`**: the SINGLE MOST ILLUMINATING, VIVID EXEGETICAL INSIGHT from the passage — honoring BOTH Stage 1.3a (Divine Heart) and Stage 1.3b (Human Struggle) directives below.\n"
                "(C) **`hashtags` (2-5 items)**: concrete situation hashtags covering BOTH your `applications` and `insight`.\n\n"
                f"## 1. Passage Text ({ref})\n{verses_txt}\n\n"
                "## 2. Completed Stage 1b Pure O + I (A+)\n"
                + json.dumps(a_plus_view, ensure_ascii=False)
                + mesh_block
                + audit_section
                + f"\n## 3. Existing meta.principle (DO NOT copy-paste verbatim — deepen and dramatize the concrete textual contrast/cost!)\n{meta_principle}\n\n"
                f"{wl_hint}\n\n"
                "## 4. Three Non-Negotiable Quality Laws\n"
                "1. **Sharp Surface-vs-Depth Contrast + Honest Center**: expose what a casual reader misses vs. what the actual wording, cost asymmetry, structural reversal, or deliberate silence reveals. NEVER merely summarize the plot, NEVER copy-paste `meta.principle`, and NEVER write hollow Sunday-school slogans or preachy imperatives ('we should', 'you must', 'you should', 'we must').\n"
                "2. **Vivid, Concrete, Plain English (ZERO academic bloat)**: write so an attentive everyday reader immediately feels the text's force. FORBIDDEN words in `insight`: `ontological`, `epistemic`, `epistemological`, `somatic`, `soteriological`, `typology`, `vertical-horizontal`, `rhetorical vehicle`.\n"
                "3. **ZERO romanized transliterations in `insight` & 100% Verified Grounding**: NEVER write Latin transliterations in `insight` (NO `hebel`, `chesed`, `etsah`, `heser`, `agape`, etc. — use plain English or an exact Hebrew/Greek script glyph from the whitelist above). All `support` arrays must cite ONLY exact `(b, c, v)` objects from this passage."
                + p165_s15_block
                + f"\n\n## 5. Situation Hashtags Rules (`hashtags`: 2-5 items)\n{ht_vocab}\n"
                "- Prefer canonical slugs above (max 2 open kebab-case slugs if genuinely distinct). NEVER use generic fluff tags.\n"
                "- Mark `source` as `application`, `insight`, or `both`, and write a crisp 1-line `why`.\n\n"
                'Output ONLY one valid JSON object: {"applications": [{"bridge": "concise human-mechanism & ancient-to-modern institutional bridge", "for_whom": "...", "principle": "...", "question": "...?", '
                f'"support": [{{"b": {b_no}, "c": {c_no}, "v": {v0}}}]}}, ...], '
                '"insight": {"headline": "6-14 vivid plain-language words", "body": "45-100 concrete words", '
                f'"support": [{{"b": {b_no}, "c": {c_no}, "v": {v0}}}]}}, '
                '"hashtags": [{"slug": "canonical-slug", "source": "both", "why": "concise reason"}]}'
            )
        return (
            f"You have just completed a full dual-model inductive O/I/A study (A+) of **{ref}** "
            f"(coordinates: b={b_no}, c={c_no}, v={v0}..{v1}).\n"
            "Now do TWO things in one JSON response:\n"
            "(A) Distill the **SINGLE JUICIEST, MOST ILLUMINATING EXEGETICAL INSIGHT** from the entire passage "
            "(you may synthesize across two discoveries in A+ below or connect a sharp historical/place-memory reversal!).\n"
            "(B) Assign **2 to 5 concrete situation `hashtags`** covering BOTH the `applications` above and your new `insight`, "
            "so readers or situation-analysis search can instantly find this passage when facing real-life struggles or tensions.\n\n"
            f"## 1. Passage Text ({ref})\n{verses_txt}\n\n"
            "## 2. Completed A+ O/I/A Study (Combined Discoveries)\n"
            + json.dumps(a_plus_view, ensure_ascii=False)
            + mesh_block
            + audit_section
            + f"\n\n## 3. Already-Used Principle (DO NOT REPEAT OR PARAPHRASE THIS!)\n{meta_principle}\n\n"
            f"{wl_hint}\n\n"
            "## 4. Three Non-Negotiable Juice Laws\n"
            "1. **Counterintuitive Surface-vs-Depth Gap**: expose what a casual reader assumes vs. what the actual wording, structural reversal, contrast, or deliberate silence reveals. NEVER summarize the plot, NEVER repeat the principle above, and NEVER write Sunday-school clichés or preachy imperatives ('we should', 'you must').\n"
            "2. **Vivid, Concrete, Plain English (ZERO academic bloat)**: write so an attentive everyday reader immediately thinks 'Whoa, I never noticed that!' FORBIDDEN words: `ontological`, `epistemic`, `epistemological`, `somatic`, `soteriological`, `typology`, `vertical-horizontal`, `rhetorical vehicle`.\n"
            "3. **ZERO romanized transliterations & 100% Verified Grounding**: NEVER write Latin transliterations (NO `hebel`, `chesed`, `etsah`, `heser`, `ʻabar`, `dôwr`, `ṭôwb`, etc. — use plain English or an exact Hebrew/Greek script glyph from the whitelist above). `support` must cite 1-3 exact `(b, c, v)` objects from this passage.\n\n"
            f"## 5. Situation Hashtags Rules (`hashtags`: 2-5 items)\n{ht_vocab}\n"
            "- Prefer canonical slugs above (max 2 open kebab-case slugs if genuinely distinct). NEVER use generic fluff tags.\n"
            "- Mark `source` as `application`, `insight`, or `both`, and write a crisp 1-line `why`.\n\n"
            'Output ONLY one valid JSON object: {"headline": "6-14 vivid plain-language words", "body": "45-100 concrete words", "support": [{"b": '
            f'{b_no}, "c": {c_no}, "v": {v0}}}], "hashtags": [{{"slug": "canonical-slug", "source": "both", "why": "concise reason connecting application/insight"}}]}}'
        )
    if generate_applications:
        return (
            f"你剛剛完成咗 **{ref}**（座標 b={b_no}, c={c_no}, v={v0}..{v1}）嘅純 O+I 歸納研經（A+）與 Stage 1.3a 神性＋1.3b 人性雙軸核查。\n"
            "請喺單一 JSON 內統一完成三件事：\n"
            "（A）**`applications`（2–3 條）**：結合 O+I 同 1.3a/1.3b 結論寫具體應用（`for_whom` 優先寫真實內心感受與人生掙扎，禁『現代信徒』，**非必要嚴禁機械套用「團隊主管／績效評估／父母湊仔」職場模板**；`question` 以問號結尾且零說教）；\n"
            "（B）**`insight`**：提煉全段最有力、有畫面嘅核心洞見（嚴格遵守 1.3a 主樑＋1.3b 人性深度法則）；\n"
            "（C）**`hashtags`（2–5 個）**：涵蓋 `applications` 同 `insight` 嘅具體處境標籤。\n\n"
            f"## 1. 本段經文\n{verses_txt}\n\n"
            "## 2. 已完成之純 O+I 材料（A+）\n"
            + json.dumps(a_plus_view, ensure_ascii=False)
            + mesh_block
            + audit_section
            + f"\n## 3. 已有主旨原則（切勿照抄，請深化張力與代價）\n{meta_principle}\n\n"
            f"{wl_hint}\n\n"
            "## 4. 三條硬規\n"
            "1. **反差與誠實主樑**：點出表面讀易忽略嘅原文反差或代價結構，嚴禁復述劇情、照抄主旨或說教指令句。\n"
            "2. **講人話、有畫面（禁學院黑話）**：嚴禁「本體論」「認識論」「類型學」「修辭載體」。\n"
            "3. **禁拉丁音譯＋精準座標**：嚴禁拉丁音譯；所有 `support` 只引本段精準 `(b, c, v)`。\n\n"
            f"## 5. 處境標籤規則（`hashtags`：2–5 個）\n{ht_vocab}\n\n"
            '只輸出單一合法 JSON：{"applications": [{"for_whom": "...", "principle": "...", "question": "...？", '
            f'"support": [{{"b": {b_no}, "c": {c_no}, "v": {v0}}}]}}, ...], '
            '"insight": {"headline": "12-34字有畫面標題", "body": "60-180字直白洞見", '
            f'"support": [{{"b": {b_no}, "c": {c_no}, "v": {v0}}}]}}, '
            '"hashtags": [{"slug": "canonical-slug", "source": "both", "why": "簡短繁體原因"}]}'
        )
    return (
        f"你剛剛完成咗 **{ref}**（座標 b={b_no}, c={c_no}, v={v0}..{v1}）嘅雙機合體 O/I/A 歸納研經（A+）。\n"
        "請喺單一 JSON 內同時完成兩件事：\n"
        "（A）提煉全段**最「有汁」、最令人拍案叫絕、表面讀最容易睇漏嘅一點洞見**；\n"
        "（B）為已完成嘅 `applications` 同你新寫嘅 `insight` 配上 **2 至 5 個具體人生處境 `hashtags`**，方便用戶及處境分析搜尋。\n\n"
        f"## 1. 本段經文\n{verses_txt}\n\n"
        "## 2. 已完成之 A+ O/I/A 材料\n"
        + json.dumps(a_plus_view, ensure_ascii=False)
        + mesh_block
        + audit_section
        + f"\n\n## 3. 已有主旨原則（嚴禁重覆或改寫！）\n{meta_principle}\n\n"
        f"{wl_hint}\n\n"
        "## 4. 三條硬規\n"
        "1. **反直覺落差**：必須點出「表面讀會以為 A，但細睇原文／結構／留白其實係 B」，嚴禁復述劇情、重覆上面主旨或說教。\n"
        "2. **講人話、有畫面（禁學院黑話）**：嚴禁「本體論」「認識論」「身體解剖」「類型學」「社會病理學」「縱向與橫向」「修辭載體」。\n"
        "3. **禁拉丁音譯＋精準座標**：嚴禁 `hebel`/`chesed` 等拉丁音譯，只准用純繁體中文或白名單內原文詞；`support` 只引本段精準 `(b, c, v)`。\n\n"
        f"## 5. 處境標籤規則（`hashtags`：2–5 個）\n{ht_vocab}\n"
        "- `slug` 必須係小寫英文 kebab-case（優先選用上述標準詞表，最多 2 個自訂開放詞，嚴禁空泛萬能詞）；`source` 填 `application`/`insight`/`both`，`why` 用簡短繁體說明關聯。\n\n"
        '只輸出單一合法 JSON：{"headline": "12-34字有畫面標題", "body": "60-180字直白洞見", "support": [{"b": '
        f'{b_no}, "c": {c_no}, "v": {v0}}}], "hashtags": [{{"slug": "canonical-slug", "source": "both", "why": "簡短繁體原因"}}]}}'
    )


def _generate_one_insight_side(
    side: str,
    caller: Callable[..., str],
    base_messages: list[dict[str, str]],
    a_plus: dict[str, Any],
    bundle: dict[str, Any],
    *,
    lang: str,
    max_repairs: int = 2,
    base_errors: set[str] | None = None,
    generate_applications: bool = False,
) -> dict[str, Any]:
    """Generate and micro-repair one Stage 1.5 candidate on a single model endpoint."""
    t0 = time.time()
    best_ins: dict[str, Any] | None = None
    best_trial: dict[str, Any] | None = None
    best_errs: list[str] = ["no output"]
    repaired = False
    msgs = list(base_messages)
    schema = STAGE15_APPS_INSIGHT_SCHEMA if generate_applications else INSIGHT_ONLY_SCHEMA
    shape_hint = (
        '{"applications": [{"for_whom": "...", "principle": "...", "question": "...?", "support": [{"b":int,"c":int,"v":int}]}], '
        '"insight": {"headline": "...", "body": "...", "support": [{"b":int,"c":int,"v":int}]}, '
        '"hashtags": [{"slug": "...", "source": "both", "why": "..."}]}'
        if generate_applications
        else '{"headline": "...", "body": "...", "support": [{"b":int,"c":int,"v":int}], "hashtags": [{"slug": "...", "source": "both", "why": "..."}]}'
    )

    for attempt in range(max_repairs + 1):
        try:
            raw = _call_llm(caller, msgs, json_schema=schema)
            obj, perr = extract_json_object(raw)
        except Exception as exc:
            best_errs = [f"{side}_exception: {exc!r}"[:160]]
            break
        if not isinstance(obj, dict):
            best_errs = [f"JSON parse failed: {perr}"]
            if attempt < max_repairs:
                repaired = True
                msgs = base_messages + [
                    {"role": "assistant", "content": str(raw)[:1200]},
                    {"role": "user", "content": f"Invalid JSON. Output ONLY {shape_hint}."},
                ]
                continue
            break

        ok, errs, trial = _validate_candidate_insight(
            obj,
            a_plus,
            bundle,
            lang=lang,
            base_errors=base_errors,
            generate_applications=generate_applications,
        )
        if ok and trial is not None:
            return {
                "side": side,
                "passed": True,
                "error_count": 0,
                "errors": [],
                "repaired": repaired,
                "insight": copy.deepcopy(trial.get("insight")),
                "applications": copy.deepcopy(trial.get("applications")) if generate_applications else None,
                "hashtags": copy.deepcopy(trial.get("hashtags")),
                "trial": trial,
                "elapsed_s": round(time.time() - t0, 2),
            }
        if best_ins is None or len(errs) <= len(best_errs):
            best_ins = obj
            best_errs = errs
        if attempt < max_repairs:
            repaired = True
            err_lines = "\n".join(f"- {e}" for e in errs[:6])
            msgs = base_messages + [
                {"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)[:1800]},
                {
                    "role": "user",
                    "content": (
                        f"Your Stage 1.5 JSON failed validation:\n{err_lines}\n"
                        "Fix ALL issues above (concrete `for_whom`, open `?` questions with zero preachiness, "
                        "vivid plain language in `insight`, zero jargon, zero transliterations, exact passage coordinates) "
                        f"and output ONLY the corrected JSON object matching {shape_hint}."
                    ),
                },
            ]

    raw_apps_fallback = None
    raw_ht_fallback = None
    if isinstance(best_ins, dict):
        _, raw_apps_fallback, raw_ht_fallback = _extract_stage15_parts(
            best_ins, generate_applications=generate_applications
        )
    return {
        "side": side,
        "passed": False,
        "error_count": len(best_errs),
        "errors": best_errs,
        "repaired": repaired,
        "insight": best_ins,
        "applications": None,
        "raw_applications": copy.deepcopy(raw_apps_fallback) if isinstance(raw_apps_fallback, list) else None,
        "raw_hashtags": copy.deepcopy(raw_ht_fallback) if isinstance(raw_ht_fallback, list) else None,
        "trial": best_trial,
        "elapsed_s": round(time.time() - t0, 2),
    }


def graft_stage15_lightweight(
    win_trial: dict[str, Any],
    donor_apps: list[dict[str, Any]] | None,
    donor_hashtags: list[dict[str, Any]] | None,
    bundle: dict[str, Any],
    *,
    lang: str,
    base_errors: set[str] | None = None,
    selector_call: Callable[..., str] | None = None,
    divine_audit: dict[str, Any] | None = None,
    human_audit: dict[str, Any] | None = None,
    max_apps: int = 4,
    max_hashtags: int = 5,
    enable_app_graft: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Stage 1.5 Lightweight Append-Only A+ Graft (0-regression rollback guarantee).

    After the blind judge picks the winning Stage 1.5 package (`insight` + `applications` + `hashtags`):
      1. Deterministically pre-filter the losing side's `applications` (clean gates, non-generic &
         anti-corporate-template `for_whom`, lexically distinct from winner's existing applications).
      2. If winner has < `max_apps` and clean exclusive donor app(s) exist, ask a tiny index-only
         selector (`pick_idx` in {-1} U valid indices; NEVER rewrites prose) whether AT MOST 1 donor
         application adds a truly complementary lived-tension / 1.3a-1.3b angle.
      3. Trial-append + glossary sync + full 5-gate `check_oia_json()` verify with instant rollback.
      4. Pure-Python (0 GPU) complementary canonical hashtag graft: if winner has < `max_hashtags`,
         trial-append AT MOST 1 non-duplicate canonical (89-vocab) hashtag from the donor, prioritizing
         active 1.3a Father's-heart or 1.3b human-struggle categories, with full gate verify & rollback.
    """
    t0 = time.time()
    cur = copy.deepcopy(win_trial)
    prof = get_profile(lang)
    is_cjk = prof.code.startswith(("zh", "ja", "ko"))
    is_en = prof.code.lower().startswith("en")
    allowed_refs = collect_allowed_refs(bundle)
    allowed_orig, orig_forms, _ = collect_allowed_orig(bundle)
    pre_errs = (
        base_errors
        if base_errors is not None
        else _baseline_errors_without_insight(cur, bundle, lang=lang, require_applications=False)
    )

    meta: dict[str, Any] = {
        "app_grafted": False,
        "app_graft_idx": None,
        "app_graft_reason": "",
        "app_graft_skipped": "",
        "available_donor_apps": 0,
        "hashtag_grafted": None,
        "elapsed_s": 0.0,
    }

    # --- Part 1: Lightweight Append-Only Applications Graft (at most +1, cap=max_apps) ---
    win_apps = cur.get("applications")
    if (
        enable_app_graft
        and isinstance(win_apps, list)
        and len(win_apps) < max_apps
        and isinstance(donor_apps, list)
        and donor_apps
    ):
        win_full_txts = [_item_summary_text("applications", x) for x in win_apps if isinstance(x, dict)]
        win_fw_txts = [str(x.get("for_whom") or "").strip() for x in win_apps if isinstance(x, dict)]

        clean_donor_apps: list[tuple[int, dict[str, Any]]] = []
        for idx, item in enumerate(donor_apps):
            if not isinstance(item, dict):
                continue
            fw = str(item.get("for_whom") or "").strip()
            pr = str(item.get("principle") or "").strip()
            qq = str(item.get("question") or "").strip()
            if not fw or not pr or not qq or qq[-1] not in ("?", "？"):
                continue
            if (is_cjk and fw in _GENERIC_FOR_WHOM_ZH) or (not is_cjk and fw.lower() in _GENERIC_FOR_WHOM_EN):
                continue
            if _CORPORATE_TEMPLATE_FOR_WHOM_RE.search(fw):
                continue
            if not _support_valid(item.get("support"), allowed_refs):
                continue
            if not _prose_clean(fw, prof=prof, allowed_orig=allowed_orig, orig_forms=orig_forms):
                continue
            if not _prose_clean(pr, prof=prof, allowed_orig=allowed_orig, orig_forms=orig_forms, forbid_preachy=True):
                continue
            if not _prose_clean(qq, prof=prof, allowed_orig=allowed_orig, orig_forms=orig_forms, forbid_preachy=True):
                continue
            full_txt = _item_summary_text("applications", item)
            if any(_text_similarity(full_txt, wt, is_cjk=is_cjk) >= 0.45 for wt in win_full_txts):
                continue
            if any(_text_similarity(fw, wf, is_cjk=is_cjk) >= 0.50 for wf in win_fw_txts):
                continue
            clean_donor_apps.append((idx, item))

        meta["available_donor_apps"] = len(clean_donor_apps)
        picked_pair: tuple[int, dict[str, Any]] | None = None
        if clean_donor_apps and selector_call is not None:
            g = bundle.get("group") or {}
            ref = g.get("ref") or f"pid={bundle.get('passage_id')}"
            win_view = [
                {"for_whom": x.get("for_whom"), "principle": x.get("principle"), "question": x.get("question")}
                for x in win_apps
                if isinstance(x, dict)
            ]
            cand_view = [
                {
                    "idx": idx,
                    "for_whom": it.get("for_whom"),
                    "principle": it.get("principle"),
                    "question": it.get("question"),
                }
                for idx, it in clean_donor_apps
            ]
            axis_bits: list[str] = []
            if isinstance(divine_audit, dict) and divine_audit.get("has_love_signal"):
                axis_bits.append(f"Stage 1.3a Divine Heart: {divine_audit.get('bucket')} — {divine_audit.get('heart_summary', '')[:160]}")
            if isinstance(human_audit, dict) and human_audit.get("has_human_signal"):
                axis_bits.append(f"Stage 1.3b Human Struggle: {human_audit.get('bucket')} — {human_audit.get('inner_struggle_summary', '')[:160]}")
            axis_line = ("\n".join(axis_bits) + "\n\n") if axis_bits else ""
            sel_prompt = (
                f"Passage: {ref}\n{axis_line}"
                "Winner's existing applications:\n"
                + json.dumps(win_view, ensure_ascii=False)
                + "\n\nDonor candidate applications (from second model):\n"
                + json.dumps(cand_view, ensure_ascii=False)
                + "\n\nTask: Pick AT MOST ONE donor `idx` to append ONLY IF it adds a genuinely DISTINCT, "
                "non-redundant lived-tension angle (especially covering an active Stage 1.3a divine-heart or 1.3b human-struggle angle "
                "not yet covered by the winner). Reject anything semantically overlapping or bland. "
                'If none clearly improves the set, return {"pick_idx": -1, "reason": "no distinct complementary angle"}.'
            )
            try:
                raw_sel = _call_llm(
                    selector_call,
                    [
                        {
                            "role": "system",
                            "content": 'You are a strict append-only editor. Output ONLY JSON: {"pick_idx": int, "reason": "..."}. Return -1 unless one donor application is genuinely distinct and complementary.',
                        },
                        {"role": "user", "content": sel_prompt},
                    ],
                    json_schema=STAGE15_APP_GRAFT_SCHEMA,
                )
                sel_obj, _ = extract_json_object(raw_sel)
                if isinstance(sel_obj, dict):
                    pidx = sel_obj.get("pick_idx")
                    meta["app_graft_reason"] = str(sel_obj.get("reason") or "").strip()[:180]
                    if isinstance(pidx, int):
                        cand_by_idx = {idx: it for idx, it in clean_donor_apps}
                        if pidx in cand_by_idx:
                            picked_pair = (pidx, cand_by_idx[pidx])
            except Exception as exc:
                meta["app_graft_skipped"] = f"selector_err: {exc!r}"[:120]

        if picked_pair is not None:
            pidx, cand_item = picked_pair
            trial = copy.deepcopy(cur)
            trial["applications"].append(copy.deepcopy(cand_item))
            autofill_missing_glossary(trial, bundle, lang=lang)
            prune_excess_uncited_glossary(trial, bundle=bundle)
            rep = check_oia_json(
                trial,
                bundle,
                lang=lang,
                strict_all_questions=True,
                require_glossary_coverage=True,
                require_insight=True,
                require_hashtags=bool(trial.get("hashtags")),
                require_applications=True,
            )
            new_errs = [
                e for e in (rep.get("errors") or [])
                if ("application" in e.lower())
                or ("insight" in e.lower())
                or ("hashtag" in e.lower())
                or (e not in pre_errs)
            ]
            if not new_errs:
                cur = trial
                meta["app_grafted"] = True
                meta["app_graft_idx"] = pidx
            else:
                meta["app_graft_skipped"] = f"rollback: {new_errs[0][:100]}"

    # --- Part 2: Pure-Python Complementary Canonical Hashtag Graft (0 GPU, at most +1, cap=max_hashtags) ---
    win_ht = cur.get("hashtags")
    if (
        isinstance(win_ht, list)
        and len(win_ht) < max_hashtags
        and isinstance(donor_hashtags, list)
        and donor_hashtags
    ):
        existing_slugs = {str(h.get("slug") or "") for h in win_ht if isinstance(h, dict)}
        norm_donor_ht = normalize_hashtags_list(donor_hashtags, lang=lang, drop_blacklisted=True)
        min_why = 12 if is_en else 6
        canon_cands = [
            h for h in norm_donor_ht
            if h.get("is_canonical")
            and h.get("slug") not in existing_slugs
            and len(str(h.get("why") or "").strip()) >= min_why
        ]
        if canon_cands:
            has_divine = bool((divine_audit or {}).get("has_love_signal"))
            has_human = bool((human_audit or {}).get("has_human_signal"))
            win_has_divine_tag = any(s in _DIVINE_HEART_PRIORITY_SLUGS for s in existing_slugs)

            def _tag_priority(h: dict[str, Any]) -> tuple[int, int]:
                score = 0
                if has_divine and not win_has_divine_tag and h["slug"] in _DIVINE_HEART_PRIORITY_SLUGS:
                    score += 4
                if has_human and h.get("category") in _HUMAN_HEART_PRIORITY_CATS:
                    score += 3
                if h.get("source") in ("application", "both"):
                    score += 1
                return (-score, 0)

            canon_cands.sort(key=_tag_priority)
            for cand_ht in canon_cands:
                trial_ht_list = copy.deepcopy(win_ht) + [copy.deepcopy(cand_ht)]
                if validate_hashtags(trial_ht_list, lang=lang, require=True):
                    continue
                trial = copy.deepcopy(cur)
                trial["hashtags"] = trial_ht_list
                rep_ht = check_oia_json(
                    trial,
                    bundle,
                    lang=lang,
                    strict_all_questions=True,
                    require_glossary_coverage=True,
                    require_insight=True,
                    require_hashtags=True,
                    require_applications=isinstance(trial.get("applications"), list),
                )
                ht_errs = [
                    e for e in (rep_ht.get("errors") or [])
                    if ("hashtag" in e.lower()) or (e not in pre_errs)
                ]
                if not ht_errs:
                    cur = trial
                    meta["hashtag_grafted"] = cand_ht["slug"]
                    break

    meta["elapsed_s"] = round(time.time() - t0, 2)
    return cur, meta


def judge_insight_pair(
    cand_host: dict[str, Any],
    cand_peer: dict[str, Any],
    a_plus: dict[str, Any],
    bundle: dict[str, Any],
    *,
    judge_call: Callable[..., str],
    rng: random.Random | None = None,
    cand_host_apps: list[dict[str, Any]] | None = None,
    cand_peer_apps: list[dict[str, Any]] | None = None,
    divine_audit: dict[str, Any] | None = None,
    human_audit: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Anonymized blind pairwise judge picking the sharper, text-faithful Stage 1.5 candidate."""
    r = rng or random.Random()
    swap = r.choice([False, True])
    host_pack = {"insight": cand_host, "applications": cand_host_apps} if cand_host_apps is not None else cand_host
    peer_pack = {"insight": cand_peer, "applications": cand_peer_apps} if cand_peer_apps is not None else cand_peer
    cand_a = peer_pack if swap else host_pack
    cand_b = host_pack if swap else peer_pack
    map_slot = {"A": "peer" if swap else "host", "B": "host" if swap else "peer"}

    g = bundle.get("group") or {}
    ref = g.get("ref") or f"pid={bundle.get('passage_id')}"
    verses_snip = "\n".join(f"- v{v['v']}: {v.get('text', '')}" for v in (g.get("verses") or [])[:10])
    mp = str(((a_plus.get("meta") or {}).get("principle")) or "")

    audit_ctx = ""
    if isinstance(divine_audit, dict) and divine_audit.get("bucket"):
        bkt = divine_audit["bucket"]
        if bkt == "explicit_love_mercy":
            audit_ctx = (
                f"## Stage 1.3 Audit: `{bkt}` ({divine_audit.get('heart_summary', '')})\n"
                "JUDGING RULE: PENALIZE dodging the passage's explicit Father's love/mercy for a minor side-detail, "
                "AND PENALIZE hollow Sunday-school slogans. REWARD exposing the rational, text-grounded cost/asymmetry of that love!\n\n"
            )
        elif bkt == "protective_covenant":
            audit_ctx = (
                f"## Stage 1.3 Audit: `{bkt}` ({divine_audit.get('heart_summary', '')})\n"
                "JUDGING RULE: Reward connecting protective/restorative covenant purpose without sentimentality.\n\n"
            )
        else:
            audit_ctx = (
                f"## Stage 1.3a Divine Audit: `{bkt}` (no explicit divine-love claim in these verses)\n"
                "JUDGING RULE: HEAVILY PENALIZE forcing sentimental 'God loves you' clichés onto this text; "
                "REWARD sharp, text-faithful counterintuitive insight and honest lived-tension applications.\n\n"
            )
    if isinstance(human_audit, dict) and human_audit.get("bucket"):
        hb = human_audit["bucket"]
        if human_audit.get("has_human_signal"):
            audit_ctx += (
                f"## Stage 1.3b Human Struggle Audit: `{hb}` ({human_audit.get('inner_struggle_summary', '')})\n"
                "HUMAN DEPTH RULE: REWARD naming real inner human fear, shame, longing, or defense visible in the text. "
                "HEAVILY PENALIZE flattening human pain into cold corporate/HR/parenting templates ('team lead', 'performance review', 'stakeholders', 'resource mismanagement')!\n\n"
            )
        else:
            audit_ctx += (
                f"## Stage 1.3b Human Struggle Audit: `{hb}` (structural/non-emotional passage)\n"
                "ANTI-PSYCHOLOGIZING RULE: PENALIZE fabricating fake emotional drama OR lazy repetitive 'team lead / parent' templates.\n\n"
            )

    apps_rule = (
        "4. **Unified, Human-Grounded Applications**: which set of `applications` defines `for_whom` through real inner human tension/lived dilemmas "
        "(PENALIZE gratuitous corporate 'team lead / manager / performance review' or 'parent' templates when the passage isn't about leadership/parenting!), "
        "asks sharper inner-tension questions (`?`), and aligns cleanly with BOTH Stage 1.3a and 1.3b audits?\n\n"
        if cand_host_apps is not None
        else "\n"
    )
    prompt = (
        f"You are an impartial blind judge choosing the STRONGER, MORE ILLUMINATING Biblical Stage 1.5 study for **{ref}**.\n"
        "Both Candidate A and Candidate B already passed all citation, grammar, and anti-jargon gates. Choose strictly on:\n"
        "1. **Textual Center-of-Gravity + Rational Depth**: which insight uncovers a sharper surface-vs-depth contrast, cost asymmetry, reversal, or silence WITHOUT dodging the passage's main beam or merely echoing meta.principle?\n"
        "2. **Vivid, Concrete Plain Language**: which headline + body reads with sharper imagery and clarity for an attentive everyday reader? (HEAVILY PENALIZE academic buzzwords or hollow slogans.)\n"
        "3. **Textual Precision**: which one is more tightly anchored in the actual verses below without over-claiming?\n"
        + apps_rule
        + audit_ctx
        + f"## Passage ({ref})\n{verses_snip}\n\n"
        + f"## Existing meta.principle (penalize verbatim echoing)\n{mp}\n\n"
        + "## Candidate A\n" + json.dumps(cand_a, ensure_ascii=False) + "\n\n"
        + "## Candidate B\n" + json.dumps(cand_b, ensure_ascii=False) + "\n\n"
        + 'Output ONLY JSON: {"winner": "A" or "B", "reason": "one crisp sentence explaining why"}'
    )
    try:
        raw = _call_llm(
            judge_call,
            [
                {"role": "system", "content": 'You are a blind exegetical editor. Output ONLY JSON: {"winner": "A" or "B", "reason": "..."}.'},
                {"role": "user", "content": prompt},
            ],
            json_schema=JUDGE_JSON_SCHEMA,
        )
        obj, _ = extract_json_object(raw)
        if isinstance(obj, dict):
            w = str(obj.get("winner") or "").strip().upper()
            if w in ("A", "B"):
                return map_slot[w], str(obj.get("reason") or "").strip()[:240]
    except Exception as exc:
        return "host", f"judge_fallback_host: {exc!r}"[:160]
    return "host", "judge_parse_fallback_host"


def synthesize_post_graft_insight(
    a_plus: dict[str, Any],
    bundle: dict[str, Any],
    *,
    lang: str | None = None,
    host_call: Callable[..., str],
    peer_call: Callable[..., str] | None = None,
    judge_call: Callable[..., str] | None = None,
    max_repairs: int = 2,
    divine_audit: dict[str, Any] | None = None,
    human_audit: dict[str, Any] | None = None,
    generate_applications: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Stage 1.5: Dual-machine parallel synthesis + hard gates + blind judge.

    In Plan B-D1 (`generate_applications=True`), consumes BOTH Stage 1.3a `divine_audit` and
    Stage 1.3b `human_audit` to synthesize unified `applications` + `insight` + `hashtags`.
    """
    t0 = time.time()
    eff_lang = lang or bundle.get("lang") or "en"
    base_errs = _baseline_errors_without_insight(
        a_plus, bundle, lang=eff_lang, require_applications=not generate_applications
    )
    prompt = build_post_graft_insight_prompt(
        a_plus,
        bundle,
        lang=eff_lang,
        divine_audit=divine_audit,
        human_audit=human_audit,
        generate_applications=generate_applications,
    )
    sys_msg = (
        "You are a master Biblical exegete synthesizing 2-3 concrete, non-preachy `applications`, "
        "one illuminating plain-language `insight`, and 2-5 concrete situation `hashtags` from a completed pure O+I study "
        "and Stage 1.3 divine-character audit. Output ONLY valid JSON: "
        '{"applications": [{"bridge": "...", "for_whom": "...", "principle": "...", "question": "...?", "support": [{"b": int, "c": int, "v": int}]}], '
        '"insight": {"headline": "...", "body": "...", "support": [{"b": int, "c": int, "v": int}]}, '
        '"hashtags": [{"slug": "...", "source": "application|insight|both", "why": "..."}]}.'
        if generate_applications
        else (
            "You are a master Biblical exegete distilling the single most illuminating, non-obvious "
            "insight plus 2-5 concrete situation hashtags from a completed inductive O/I/A study. Output ONLY valid JSON: "
            '{"headline": "...", "body": "...", "support": [{"b": int, "c": int, "v": int}], "hashtags": [{"slug": "...", "source": "application|insight|both", "why": "..."}]}.'
        )
    )
    base_messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": prompt},
    ]

    if peer_call is None:
        r_host = _generate_one_insight_side(
            "host",
            host_call,
            base_messages,
            a_plus,
            bundle,
            lang=eff_lang,
            max_repairs=max_repairs,
            base_errors=base_errs,
            generate_applications=generate_applications,
        )
        if r_host["passed"] and r_host["trial"] is not None:
            return r_host["trial"], {
                "ok": True,
                "mode": "single_host",
                "winner": "host",
                "decision": "single_host_pass",
                "reason": "single host passed all Stage 1.5 gates",
                "headline": (r_host["insight"] or {}).get("headline", ""),
                "insight": copy.deepcopy(r_host["insight"]),
                "applications": copy.deepcopy(r_host.get("applications")),
                "hashtags": copy.deepcopy(r_host.get("hashtags")),
                "host": {"passed": True, "repaired": r_host["repaired"], "elapsed_s": r_host["elapsed_s"]},
                "elapsed_s": round(time.time() - t0, 2),
            }
        return copy.deepcopy(a_plus), {
            "ok": False,
            "mode": "single_host",
            "winner": "none",
            "decision": "single_host_failed",
            "reason": "; ".join(r_host["errors"][:2]),
            "host": {"passed": False, "errors": r_host["errors"][:3], "elapsed_s": r_host["elapsed_s"]},
            "elapsed_s": round(time.time() - t0, 2),
        }

    # Dual-machine parallel synthesis (Host Gemma + Peer Qwen)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_host = pool.submit(
            _generate_one_insight_side,
            "host",
            host_call,
            base_messages,
            a_plus,
            bundle,
            lang=eff_lang,
            max_repairs=max_repairs,
            base_errors=base_errs,
            generate_applications=generate_applications,
        )
        f_peer = pool.submit(
            _generate_one_insight_side,
            "peer",
            peer_call,
            base_messages,
            a_plus,
            bundle,
            lang=eff_lang,
            max_repairs=max_repairs,
            base_errors=base_errs,
            generate_applications=generate_applications,
        )
        r_host = f_host.result()
        r_peer = f_peer.result()

    h_ok = bool(r_host["passed"] and r_host["trial"] is not None)
    p_ok = bool(r_peer["passed"] and r_peer["trial"] is not None)

    if h_ok and not p_ok:
        winner, decision, reason = "host", "gate_only_host", f"peer failed ({r_peer['error_count']} errs)"
        win_res, lose_res = r_host, r_peer
    elif p_ok and not h_ok:
        winner, decision, reason = "peer", "gate_only_peer", f"host failed ({r_host['error_count']} errs)"
        win_res, lose_res = r_peer, r_host
    elif h_ok and p_ok:
        winner, reason = judge_insight_pair(
            r_host["insight"],
            r_peer["insight"],
            a_plus,
            bundle,
            judge_call=judge_call or host_call,
            cand_host_apps=r_host.get("applications") if generate_applications else None,
            cand_peer_apps=r_peer.get("applications") if generate_applications else None,
            divine_audit=divine_audit,
            human_audit=human_audit,
        )
        decision = f"judge_{winner}"
        win_res, lose_res = (r_host, r_peer) if winner == "host" else (r_peer, r_host)
    else:
        return copy.deepcopy(a_plus), {
            "ok": False,
            "mode": "dual_option_b",
            "winner": "none",
            "decision": "both_failed",
            "reason": f"host={r_host['errors'][:1]} peer={r_peer['errors'][:1]}",
            "host": {"passed": False, "errors": r_host["errors"][:3], "elapsed_s": r_host["elapsed_s"]},
            "peer": {"passed": False, "errors": r_peer["errors"][:3], "elapsed_s": r_peer["elapsed_s"]},
            "elapsed_s": round(time.time() - t0, 2),
        }

    final_trial = win_res["trial"]
    s15_graft_meta: dict[str, Any] = {
        "app_grafted": False,
        "app_graft_idx": None,
        "app_graft_reason": "",
        "app_graft_skipped": "",
        "available_donor_apps": 0,
        "hashtag_grafted": None,
        "elapsed_s": 0.0,
    }
    donor_apps = lose_res.get("applications") if lose_res.get("passed") else lose_res.get("raw_applications")
    donor_ht = lose_res.get("hashtags") if lose_res.get("passed") else lose_res.get("raw_hashtags")
    if donor_apps or donor_ht:
        try:
            final_trial, s15_graft_meta = graft_stage15_lightweight(
                final_trial,
                donor_apps if generate_applications else None,
                donor_ht,
                bundle,
                lang=eff_lang,
                base_errors=base_errs,
                selector_call=judge_call or host_call,
                divine_audit=divine_audit,
                human_audit=human_audit,
                enable_app_graft=generate_applications,
            )
        except Exception as gexc:
            s15_graft_meta["app_graft_skipped"] = f"exception: {gexc!r}"[:120]

    return final_trial, {
        "ok": True,
        "mode": "dual_option_b",
        "winner": winner,
        "decision": decision,
        "reason": reason,
        "headline": (final_trial.get("insight") or win_res["insight"] or {}).get("headline", ""),
        "insight": copy.deepcopy(final_trial.get("insight") or win_res["insight"]),
        "applications": copy.deepcopy(final_trial.get("applications")) if generate_applications else None,
        "hashtags": copy.deepcopy(final_trial.get("hashtags")),
        "app_grafted": bool(s15_graft_meta.get("app_grafted")),
        "app_graft_reason": str(s15_graft_meta.get("app_graft_reason") or ""),
        "hashtag_grafted": s15_graft_meta.get("hashtag_grafted"),
        "stage15_graft": s15_graft_meta,
        "host": {"passed": h_ok, "repaired": r_host["repaired"], "elapsed_s": r_host["elapsed_s"], "errors": r_host["errors"][:2]},
        "peer": {"passed": p_ok, "repaired": r_peer["repaired"], "elapsed_s": r_peer["elapsed_s"], "errors": r_peer["errors"][:2]},
        "elapsed_s": round(time.time() - t0, 2),
    }
