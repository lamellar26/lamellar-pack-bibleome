"""Lamellar pack entry point for lamellar-pack-bibleome."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import copy
from bibleomecore.checker import autofill_missing_glossary, check_oia_json, format_bounce_feedback
from bibleomecore.gateway import prune_excess_uncited_glossary
from bibleomecore.client import BibleomeClient, build_o_layer_prompt
from bibleomecore.lang_profiles import get_profile
from bibleomecore.staging import StagingStore

PID_RE = re.compile(r"(?:passage_id\s*[=:]\s*|/api/group/|bibleome\s+pid[=:]?\s*)(\d+)", re.I)

# ── Tool specifications ──────────────────────────────────────────────────────
BO_PASSAGE_SPEC = {
    "type": "function",
    "function": {
        "name": "bo_passage",
        "description": "Fetch sanitized Bibleome passage mechanical layers (verses, cues, repeats, anchors, questions, xt_verses) with SQLite cache. Existing AI answers are always stripped.",
        "parameters": {
            "type": "object",
            "properties": {
                "passage_id": {"type": "integer", "description": "Bibleome passage_id, e.g. 17956 for Romans 8:1-11"}
            },
            "required": ["passage_id"],
        },
    },
}

BO_VERSE_SPEC = {
    "type": "function",
    "function": {
        "name": "bo_verse",
        "description": "Fetch SQLite-cached Bibleome verse details including Greek/Hebrew words (surface, lemma, strong, morph, definition) and cross_refs.",
        "parameters": {
            "type": "object",
            "properties": {
                "book": {"type": "string", "description": "Book slug (e.g. 'rom') or book number (e.g. '45')"},
                "chapter": {"type": "integer"},
                "verse": {"type": "integer"},
            },
            "required": ["book", "chapter", "verse"],
        },
    },
}

BO_XREFS_SPEC = {
    "type": "function",
    "function": {
        "name": "bo_xrefs",
        "description": "Fetch SQLite-cached cross-references for a Bibleome passage_id (sanitized of AI notes).",
        "parameters": {
            "type": "object",
            "properties": {
                "passage_id": {"type": "integer"}
            },
            "required": ["passage_id"],
        },
    },
}

BO_ALLUSIONS_SPEC = {
    "type": "function",
    "function": {
        "name": "bo_allusions",
        "description": "Fetch SQLite-cached OT/NT allusions (confirmed, strong, candidate) for a Bibleome passage_id (sanitized of AI notes).",
        "parameters": {
            "type": "object",
            "properties": {
                "passage_id": {"type": "integer"}
            },
            "required": ["passage_id"],
        },
    },
}


def _opts(cfg: dict[str, Any] | None) -> dict[str, Any]:
    raw = (cfg or {}).get("bibleome") or {}
    return {
        "api_base": raw.get("api_base") or os.environ.get("BIBLEOME_API_BASE") or "https://bibleome.com",
        "cache_db": raw.get("cache_db") or os.path.join(HERE, "data", "cache.db"),
        "staging_db": raw.get("staging_db") or os.path.join(HERE, "data", "staging.db"),
        "lang": raw.get("lang") or os.environ.get("BIBLEOME_LANG") or "zh-HK",
        "max_bounces": int(raw.get("max_bounces", 2)),
        "strict_all_questions": bool(raw.get("strict_all_questions", True)),
        "require_glossary_coverage": bool(raw.get("require_glossary_coverage", True)),
    }


def _read_rule(filename: str, lang: str = "zh-HK") -> str:
    """Load rules/{subdir}/{filename} with fallback to rules/{filename}."""
    prof = get_profile(lang)
    base_name = os.path.basename(filename)
    candidates = [
        os.path.join(HERE, "rules", prof.rules_subdir, base_name),
        os.path.join(HERE, filename),
        os.path.join(HERE, "rules", base_name),
    ]
    for p in candidates:
        try:
            if os.path.isfile(p):
                with open(p, encoding="utf-8") as f:
                    return f.read().strip()
        except OSError:
            continue
    return ""


def _get_client(ctx: dict[str, Any]) -> BibleomeClient:
    st = ctx.setdefault("_bibleome", {})
    if "client" not in st:
        o = _opts(ctx.get("cfg"))
        st["client"] = BibleomeClient(api_base=o["api_base"], cache_db=o["cache_db"])
    return st["client"]


def _get_staging(ctx: dict[str, Any]) -> StagingStore:
    st = ctx.setdefault("_bibleome", {})
    if "staging" not in st:
        o = _opts(ctx.get("cfg"))
        st["staging"] = StagingStore(db_path=o["staging_db"])
    return st["staging"]


def _ensure_bundle(ctx: dict[str, Any], pid: int) -> dict[str, Any]:
    st = ctx.setdefault("_bibleome", {})
    o = _opts(ctx.get("cfg"))
    if st.get("passage_id") == int(pid) and "bundle" in st:
        return st["bundle"]
    bundle = _get_client(ctx).get_passage_bundle(int(pid), include_verses=True, lang=o["lang"])
    st["passage_id"] = int(pid)
    st["bundle"] = bundle
    return bundle


# ── Tool handlers ────────────────────────────────────────────────────────────
def tool_bo_passage(ctx: dict[str, Any], passage_id: int) -> tuple[bool, str]:
    try:
        data = _get_client(ctx).get_passage(int(passage_id))
        ctx.setdefault("_bibleome", {})["passage_id"] = int(passage_id)
        return True, json.dumps(data, ensure_ascii=False)
    except Exception as e:
        return False, f"bo_passage error: {e}"


def tool_bo_verse(ctx: dict[str, Any], book: str | int, chapter: int, verse: int) -> tuple[bool, str]:
    try:
        data = _get_client(ctx).get_verse(book, int(chapter), int(verse))
        return True, json.dumps(data, ensure_ascii=False)
    except Exception as e:
        return False, f"bo_verse error: {e}"


def tool_bo_xrefs(ctx: dict[str, Any], passage_id: int) -> tuple[bool, str]:
    try:
        data = _get_client(ctx).get_xrefs(int(passage_id))
        return True, json.dumps(data, ensure_ascii=False)
    except Exception as e:
        return False, f"bo_xrefs error: {e}"


def tool_bo_allusions(ctx: dict[str, Any], passage_id: int) -> tuple[bool, str]:
    try:
        data = _get_client(ctx).get_allusions(int(passage_id))
        return True, json.dumps(data, ensure_ascii=False)
    except Exception as e:
        return False, f"bo_allusions error: {e}"


# ── Lifecycle hooks ──────────────────────────────────────────────────────────
def before_task(task: str, ctx: dict[str, Any]) -> str | None:
    st = ctx.setdefault("_bibleome", {})
    st["started_at"] = time.time()
    st["bounces"] = 0
    m = PID_RE.search(task or "")
    if not m:
        return None
    pid = int(m.group(1))
    st["passage_id"] = pid
    try:
        _ensure_bundle(ctx, pid)
    except Exception as e:
        sys.stderr.write(f"[bibleome] before_task prefetch warning (pid={pid}): {e}\n")
    # Inject rules & lessons only if the task doesn't already include them
    if "Bibleome 歸納式研經（O/I/A）" in (task or "") or "Bibleome Inductive Study (O/I/A)" in (task or ""):
        return None
    o = _opts(ctx.get("cfg"))
    oia_rules = _read_rule("oia_rules.md", lang=o["lang"])
    lessons = _read_rule("lessons.md", lang=o["lang"])
    parts = [p for p in (oia_rules, lessons) if p]
    return "\n\n".join(parts) if parts else None


def before_delivery(answer: str, ctx: dict[str, Any]) -> str | None:
    st = ctx.get("_bibleome") or {}
    pid = st.get("passage_id")
    if not pid:
        return None
    o = _opts(ctx.get("cfg"))
    try:
        bundle = _ensure_bundle(ctx, pid)
    except Exception as e:
        sys.stderr.write(f"[bibleome] before_delivery bundle error: {e}\n")
        return None

    report = check_oia_json(
        answer,
        bundle,
        lang=o["lang"],
        strict_all_questions=o["strict_all_questions"],
        require_glossary_coverage=o["require_glossary_coverage"],
    )
    st["last_report"] = report
    if report["passed"]:
        return None

    # Avoid costly LLM bounces when 100% of remaining errors are deterministically
    # fixable by autofill_missing_glossary (e.g., Arabic-letter drift in Hebrew glossary orig).
    if isinstance(report.get("parsed"), dict):
        trial = copy.deepcopy(report["parsed"])
        _did_fix = bool(autofill_missing_glossary(trial, bundle, lang=o["lang"]))
        _did_prune = bool(prune_excess_uncited_glossary(trial, bundle=bundle))
        if _did_fix or _did_prune:
            rep2 = check_oia_json(
                trial,
                bundle,
                lang=o["lang"],
                strict_all_questions=o["strict_all_questions"],
                require_glossary_coverage=o["require_glossary_coverage"],
            )
            if rep2["passed"]:
                st["last_report"] = rep2
                return None

    bounces = int(st.get("bounces", 0))
    if bounces >= o["max_bounces"]:
        # Reached bounce cap: stop bouncing so after_delivery can log the failed_gates draft
        return None
    st["bounces"] = bounces + 1
    return format_bounce_feedback(report, bundle=bundle)


def after_delivery(answer: str, ctx: dict[str, Any], checks: Any = None) -> None:
    st = ctx.get("_bibleome") or {}
    pid = st.get("passage_id")
    if not pid:
        return
    try:
        bundle = _ensure_bundle(ctx, pid)
        o = _opts(ctx.get("cfg"))
        report = st.get("last_report") or check_oia_json(
            answer,
            bundle,
            lang=o["lang"],
            strict_all_questions=o["strict_all_questions"],
            require_glossary_coverage=o["require_glossary_coverage"],
        )
        cfg = ctx.get("cfg") or {}
        model = str(cfg.get("model") or "unknown")
        if os.environ.get("LAMELLAR_DUET"):
            model = f"{model}+duet:{os.environ['LAMELLAR_DUET']}"
        elapsed = time.time() - float(st.get("started_at") or time.time())
        ref = bundle["group"].get("ref") or f"pid:{pid}"
        draft_id = _get_staging(ctx).save_draft(
            passage_id=pid,
            ref=ref,
            model=model,
            raw_json=report.get("parsed") if report.get("parsed") is not None else answer,
            check_report={k: v for k, v in report.items() if k != "parsed"},
            bounces=int(st.get("bounces", 0)),
            elapsed_s=round(elapsed, 2),
            session_id=str(ctx.get("session") or ""),
        )
        st["draft_id"] = draft_id
    except Exception as e:
        sys.stderr.write(f"[bibleome] after_delivery staging error: {e}\n")


# ── CLI subcommand: lamellar bibleome <cache|prompt|check|staging> ───────────
def command(args: list[str], cfg: dict[str, Any]) -> int:
    o = _opts(cfg)
    client = BibleomeClient(api_base=o["api_base"], cache_db=o["cache_db"])
    staging = StagingStore(db_path=o["staging_db"])
    if not args or args[0] in ("-h", "--help", "help"):
        print(
            "Usage:\n"
            "  lamellar bibleome cache <pid> [pid ...]    Prefetch & cache sanitized O-layer bundle\n"
            "  lamellar bibleome prompt <pid>             Print full sanitized Round 1 prompt\n"
            "  lamellar bibleome check <pid> <json_file>  Run 5-gate deterministic check\n"
            "  lamellar bibleome staging [pid]            List saved Staging SQLite drafts"
        )
        return 0

    sub = args[0]
    if sub == "cache":
        for raw_pid in args[1:]:
            pid = int(raw_pid)
            t0 = time.time()
            bundle = client.get_passage_bundle(pid, include_verses=True)
            print(
                f"cached pid={pid} ({bundle['group'].get('ref')}) "
                f"verses={len(bundle['verses_detail'])} elapsed={time.time()-t0:.2f}s"
            )
        return 0

    if sub == "prompt":
        pid = int(args[1])
        bundle = client.get_passage_bundle(pid, include_verses=True)
        print(build_o_layer_prompt(bundle, _read_rule("rules/oia_rules.md"), _read_rule("rules/lessons.md")))
        return 0

    if sub == "check":
        pid = int(args[1])
        with open(args[2], encoding="utf-8") as f:
            txt = f.read()
        bundle = client.get_passage_bundle(pid, include_verses=True)
        rep = check_oia_json(txt, bundle)
        print(json.dumps({k: v for k, v in rep.items() if k != "parsed"}, ensure_ascii=False, indent=2))
        return 0 if rep["passed"] else 1

    if sub == "staging":
        pid = int(args[1]) if len(args) > 1 else None
        rows = staging.list_drafts(passage_id=pid)
        for r in rows:
            print(
                f"#{r['draft_id']} pid={r['passage_id']} ({r['ref']}) "
                f"status={r['status']} passed={r['check_passed']} bounces={r['bounces']} "
                f"model={r['model']} elapsed={r['elapsed_s']}s"
            )
        return 0

    print(f"Unknown subcommand: {sub}", file=sys.stderr)
    return 2


def register(api: Any) -> None:
    api.add_tool(BO_PASSAGE_SPEC, tool_bo_passage)
    api.add_tool(BO_VERSE_SPEC, tool_bo_verse)
    api.add_tool(BO_XREFS_SPEC, tool_bo_xrefs)
    api.add_tool(BO_ALLUSIONS_SPEC, tool_bo_allusions)
    api.on("before_task", before_task)
    api.on("before_delivery", before_delivery)
    api.on("after_delivery", after_delivery)
    api.add_command("bibleome", command, "Bibleome O/I/A study plate: cache, prompt, check, staging")


def get_duet_arbitrator(cfg: dict[str, Any] | None = None) -> Any:
    """Optional Duet pack hook: returns Bibleome OIA arbitrator without coupling duet -> bibleome."""
    from bibleomecore.duet_arbitrator import BibleomeDuetArbitrator
    return BibleomeDuetArbitrator(cfg)


def ensemble_verify(
    task: str,
    host_ans: str,
    peer_ans: str,
    cfg: dict[str, Any] | None = None,
    bundle: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Deterministic duet `ensemble_verify` hook: scores host vs peer OIA JSON via the 5 gates."""
    m = PID_RE.search(task or "")
    if not m and bundle is None:
        return None
    o = _opts(cfg)
    if bundle is None:
        pid = int(m.group(1))
        try:
            client = BibleomeClient(api_base=o["api_base"], cache_db=o["cache_db"])
            bundle = client.get_passage_bundle(pid, include_verses=True, lang=o["lang"])
        except Exception:
            return None

    h_rep = check_oia_json(
        host_ans,
        bundle,
        lang=o["lang"],
        strict_all_questions=o["strict_all_questions"],
        require_glossary_coverage=o["require_glossary_coverage"],
    )
    p_rep = check_oia_json(
        peer_ans,
        bundle,
        lang=o["lang"],
        strict_all_questions=o["strict_all_questions"],
        require_glossary_coverage=o["require_glossary_coverage"],
    )

    if h_rep["passed"] and not p_rep["passed"]:
        return {"pick": "host", "how": "bibleome:5gates"}
    if p_rep["passed"] and not h_rep["passed"]:
        return {"pick": "peer", "how": "bibleome:5gates"}

    h_score = (int(h_rep["passed"]), -len(h_rep.get("errors") or []), -len(h_rep.get("warnings") or []))
    p_score = (int(p_rep["passed"]), -len(p_rep.get("errors") or []), -len(p_rep.get("warnings") or []))
    if h_score > p_score:
        return {"pick": "host", "how": "bibleome:5gates_score"}
    if p_score > h_score:
        return {"pick": "peer", "how": "bibleome:5gates_score"}

    return {
        "pick": "judge",
        "rubric": (
            "Both OIA JSON candidates tied on the 5 deterministic Bibleome gates. "
            "Pick the candidate with deeper original-language grounding, sharper non-dogmatic "
            "multi-tradition tensions, and stricter adherence to passage evidence."
        ),
        "how": "bibleome:5gates_tie",
    }


def register(api: Any) -> None:
    api.add_tool(BO_PASSAGE_SPEC, tool_bo_passage)
    api.add_tool(BO_VERSE_SPEC, tool_bo_verse)
    api.add_tool(BO_XREFS_SPEC, tool_bo_xrefs)
    api.add_tool(BO_ALLUSIONS_SPEC, tool_bo_allusions)
    api.on("before_task", before_task)
    api.on("before_delivery", before_delivery)
    api.on("after_delivery", after_delivery)
    api.on("ensemble_verify", ensemble_verify)
    api.add_command("bibleome", command, "Bibleome O/I/A study plate: cache, prompt, check, staging")
