"""OPT7 + OPT11: High-juice OIA -> Pure-CPU Hybrid RAG KAL flywheel.

Design principles (anti-collapse & zero-peek):
1. WRITE GATE: Only verified OIA JSON that passed all 5 gates + API import + quality filter
   (non-empty theses, observations, tensions, glossary) may enter `bibleome_oia.db`.
2. DISTILLED BONES (not dogmatic verdicts): Store ref, meta title/principle, key theses,
   key original-word roots/glossary, and unresolved tensions (issues + competing traditions)
   as two layers (`summary` + `chunk`), keyed by `bibleome:pid:{pid}` with idempotent upsert.
3. SELF-EXCLUSION GUARD: When recalling prior OIA insights for `pid`, ALWAYS exclude
   `bibleome:pid:{pid}` (and any overlapping verse range in the same chapter) so blind v9
   reruns NEVER peek at their own prior v8 card!
4. RETRIEVED-ONLY PRECISION RECALL: Primary recall matches coordinates from the passage's
   already-retrieved `anchors` / `allusions` / `xrefs`; optional pure-CPU Hybrid RAG
   semantic recall fills remaining slots (max 3 concise prior insights total).
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Any

# Locate sibling packs/kal cleanly regardless of cwd (optional dependency)
_PACKS_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _cand in (
    os.path.join(_PACKS_DIR, "kal"),
    os.path.join(_PACKS_DIR, "lamellar-pack-kal"),
    os.environ.get("LAMELLAR_KAL_DIR", ""),
):
    if _cand and os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.insert(0, _cand)

try:
    from kalcore import embedder as kembed  # type: ignore  # noqa: E402
    from kalcore import store as kstore  # type: ignore  # noqa: E402
except ImportError:
    kembed = None  # type: ignore
    kstore = None  # type: ignore

DEFAULT_OIA_KAL_DB = os.environ.get(
    "BIBLEOME_OIA_KAL_DB",
    os.path.join(os.path.expanduser("~"), ".lamellar", "bibleome", "bibleome_oia.db"),
)


def is_high_juice_oia(data: dict[str, Any]) -> tuple[bool, str]:
    """Deterministic quality filter preventing thin/generic drafts from polluting KAL."""
    if not isinstance(data, dict):
        return False, "not a dict"
    meta = data.get("meta") or {}
    if not (meta.get("title") and meta.get("principle")):
        return False, "missing meta title/principle"
    obs = data.get("observations") or []
    theses = data.get("theses") or []
    tensions = data.get("tensions") or []
    glossary = data.get("glossary") or []
    if len(obs) < 2:
        return False, "too few observations (<2)"
    if len(theses) < 1:
        return False, "no theses"
    if len(glossary) < 2:
        return False, "thin original-language engagement (glossary < 2)"
    # At least one substantive thesis or tension
    if not tensions and len(theses) < 2:
        return False, "insufficient exegetical depth"
    return True, "ok"


def distill_oia_card(
    pid: int,
    ref: str,
    b: int,
    c: int,
    v_start: int,
    v_end: int,
    data: dict[str, Any],
    model: str = "",
    prompt_ver: int = 8,
) -> tuple[str, str, list[str], dict[str, Any]]:
    """Convert verified OIA JSON into (title, summary_text, detail_chunks, metadata)."""
    meta_obj = data.get("meta") or {}
    title = f"{ref}｜{str(meta_obj.get('title') or '').strip()}"

    theses_lines = [
        f"- {str(t.get('claim') or '').strip()[:140]}"
        for t in (data.get("theses") or [])[:3]
        if isinstance(t, dict) and t.get("claim")
    ]
    gloss_items = [
        f"{g.get('orig','')}({g.get('strong','')}:{g.get('zh','')})"
        for g in (data.get("glossary") or [])[:8]
        if isinstance(g, dict) and g.get("orig") and g.get("zh")
    ]
    tension_lines = []
    for tn in (data.get("tensions") or [])[:3]:
        if not isinstance(tn, dict) or not tn.get("issue"):
            continue
        trads = [str(p.get("tradition") or "") for p in (tn.get("positions") or []) if isinstance(p, dict) and p.get("tradition")]
        tension_lines.append(f"- 張力：{str(tn['issue']).strip()[:120]}（{' vs '.join(trads[:3])}）")

    sum_parts = [f"段落：{ref}（b={b}, c={c}, v={v_start}-{v_end}, pid={pid}）"]
    if meta_obj.get("principle"):
        sum_parts.append(f"核心原則：{str(meta_obj['principle']).strip()[:160]}")
    if theses_lines:
        sum_parts.append("主旨：\n" + "\n".join(theses_lines))
    if gloss_items:
        sum_parts.append("關鍵原文：" + "、".join(gloss_items))
    if tension_lines:
        sum_parts.append("文本張力（多傳統）：\n" + "\n".join(tension_lines))
    summary_text = "\n".join(sum_parts)

    # Detail chunk: key observations + allusion_notes (text bones only)
    det_parts: list[str] = []
    obs_lines = [
        f"- [{o.get('kind','')}] {str(o.get('point') or '').strip()[:140]}"
        for o in (data.get("observations") or [])[:5]
        if isinstance(o, dict) and o.get("point")
    ]
    if obs_lines:
        det_parts.append(f"[{ref}] 關鍵觀察：\n" + "\n".join(obs_lines))
    al_lines = [
        f"- {a.get('ref')}：{str(a.get('note') or '').strip()[:120]}"
        for a in (data.get("allusion_notes") or [])[:4]
        if isinstance(a, dict) and a.get("note")
    ]
    if al_lines:
        det_parts.append(f"[{ref}] 舊約／互文迴響：\n" + "\n".join(al_lines))

    meta = {
        "passage_id": int(pid),
        "ref": ref,
        "b": int(b),
        "c": int(c),
        "v_start": int(v_start),
        "v_end": int(v_end),
        "model": model,
        "prompt_ver": int(prompt_ver),
    }
    return title, summary_text, det_parts, meta


def upsert_oia_to_kal(
    pid: int,
    ref: str,
    b: int,
    c: int,
    v_start: int,
    v_end: int,
    data: dict[str, Any],
    db_path: str = DEFAULT_OIA_KAL_DB,
    model: str = "",
    prompt_ver: int = 8,
    embedder: kembed.PureCPUEmbedder | None = None,
    bypass_filter: bool = False,
) -> dict[str, Any]:
    """Idempotently upsert one verified OIA passage card into pure-CPU Hybrid RAG KAL."""
    if not bypass_filter:
        ok, reason = is_high_juice_oia(data)
        if not ok:
            return {"ok": False, "skipped": True, "reason": reason, "passage_id": int(pid)}

    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    emb = embedder or kembed.make_embedder({"embedder": "auto"})
    title, summary_text, det_parts, meta = distill_oia_card(
        pid, ref, b, c, v_start, v_end, data, model=model, prompt_ver=prompt_ver
    )
    conn = kstore.connect(db_path)
    try:
        res = kstore.upsert_doc(
            conn,
            doc_key=f"bibleome:pid:{int(pid)}",
            title=title,
            summary_text=summary_text,
            detail_chunks=det_parts,
            meta=meta,
            embedder=emb,
        )
    finally:
        conn.close()
    return {"ok": True, "passage_id": int(pid), "embedder": emb.backend, **res}


def recall_cross_passage_insights(
    bundle: dict[str, Any],
    db_path: str = DEFAULT_OIA_KAL_DB,
    max_items: int = 3,
    embedder: kembed.PureCPUEmbedder | None = None,
    allow_semantic_fallback: bool = True,
) -> list[dict[str, Any]]:
    """Recall prior verified OIA insights from OTHER passages ONLY (strict self-exclusion!).

    Strategy:
      1. Coordinate-exact match against the passage's already-retrieved anchors / allusions / xrefs.
      2. Optional pure-CPU Hybrid RAG fallback (summary layer only, high min_cos=0.58) if < max_items.
      3. HARD GUARD: ALWAYS exclude current `passage_id` AND any card overlapping current (b, c, v0..v1).
    """
    if not db_path or not os.path.isfile(db_path):
        return []
    g = bundle.get("group") or {}
    cur_pid = int(bundle.get("passage_id") or g.get("passage_id") or 0)
    cur_b = int(g.get("b") or 0)
    cur_c = int(g.get("c") or 0)
    cur_v0 = int(g.get("v_start") or 0)
    cur_v1 = int(g.get("v_end") or 0)

    # Collect external coordinate targets from retrieved anchors / allusions / xrefs / outgoing cross_refs
    target_coords: dict[tuple[int, int, int], str] = {}
    for a in (g.get("anchors") or []):
        if a.get("b") is not None:
            target_coords.setdefault((int(a["b"]), int(a["c"]), int(a["v"])), "anchor")
    al = bundle.get("allusions") or {}
    if isinstance(al, dict):
        for bucket in ("confirmed", "strong", "candidate"):
            for it in (al.get(bucket) or []):
                if it.get("b") is not None:
                    target_coords.setdefault((int(it["b"]), int(it["c"]), int(it["v"])), f"allusion:{bucket}")
    xr = bundle.get("xrefs") or {}
    if isinstance(xr, dict):
        for bucket in ("top", "items"):
            for it in (xr.get(bucket) or [])[:25]:
                if it.get("b") is not None:
                    target_coords.setdefault((int(it["b"]), int(it["c"]), int(it["v"])), "xref")
    for vd in (bundle.get("verses_detail") or {}).values():
        for it in (vd.get("cross_refs") or []):
            if isinstance(it, dict) and it.get("b") is not None:
                target_coords.setdefault((int(it["b"]), int(it["c"]), int(it["v"])), "outgoing_xref")

    def _is_self(meta: dict[str, Any], dk: str) -> bool:
        if cur_pid and (dk == f"bibleome:pid:{cur_pid}" or int(meta.get("passage_id") or 0) == cur_pid):
            return True
        if cur_b and int(meta.get("b") or 0) == cur_b and int(meta.get("c") or 0) == cur_c:
            mv0, mv1 = int(meta.get("v_start") or 0), int(meta.get("v_end") or 0)
            if mv0 <= cur_v1 and mv1 >= cur_v0:
                return True
        return False

    conn = kstore.connect(db_path)
    results: list[dict[str, Any]] = []
    seen_dk: set[str] = set()
    exclude_keys: set[str] = {f"bibleome:pid:{cur_pid}"} if cur_pid else set()
    try:
        # 1. Exact coordinate match over active summary cards
        rows = conn.execute(
            "SELECT doc_key, ref, text, meta FROM chunk WHERE active=1 AND layer='summary'"
        ).fetchall()
        coord_hits: list[tuple[int, dict[str, Any]]] = []
        for dk, ref, text, meta_raw in rows:
            try:
                meta = json.loads(meta_raw) if meta_raw else {}
            except Exception:
                meta = {}
            if _is_self(meta, dk):
                exclude_keys.add(dk)
                continue
            mb, mc = int(meta.get("b") or 0), int(meta.get("c") or 0)
            mv0, mv1 = int(meta.get("v_start") or 0), int(meta.get("v_end") or 0)
            matched_via = None
            prio = 0
            for (tb, tc, tv), via in target_coords.items():
                if tb == mb and tc == mc and mv0 <= tv <= mv1:
                    matched_via = via
                    prio = 3 if via.startswith("allusion:confirmed") else (2 if via in ("anchor", "allusion:strong") else 1)
                    break
            if matched_via:
                coord_hits.append((prio, {
                    "doc_key": dk, "passage_id": meta.get("passage_id"), "ref": meta.get("ref") or ref,
                    "b": mb, "c": mc, "v_start": mv0, "v_end": mv1,
                    "via": matched_via, "text": text[:520],
                }))
        coord_hits.sort(key=lambda x: -x[0])
        for _, item in coord_hits[:max_items]:
            seen_dk.add(item["doc_key"])
            results.append(item)

        # 2. Optional pure-CPU Hybrid RAG semantic fallback (high precision threshold min_cos=0.58)
        if allow_semantic_fallback and len(results) < max_items and rows:
            emb = embedder or kembed.make_embedder({"embedder": "auto"})
            if emb.available():
                q_parts = [str(g.get("ref") or "")]
                for v in (g.get("verses") or [])[:4]:
                    q_parts.append(str(v.get("text") or ""))
                q_text = " ".join(q_parts)[:600]
                hits = kstore.search(
                    conn,
                    q_text,
                    k=max_items + 2,
                    min_rel=0.55,
                    min_cos=0.58,
                    rel_gap=0.12,
                    embedder=emb,
                    exclude_keys=exclude_keys | seen_dk,
                    layers={"summary"},
                )
                for h in hits:
                    if len(results) >= max_items:
                        break
                    dk = h.get("doc_key") or ""
                    meta = h.get("meta") or {}
                    if dk in seen_dk or _is_self(meta, dk):
                        continue
                    seen_dk.add(dk)
                    results.append({
                        "doc_key": dk,
                        "passage_id": meta.get("passage_id"),
                        "ref": meta.get("ref") or h.get("ref"),
                        "b": int(meta.get("b") or 0),
                        "c": int(meta.get("c") or 0),
                        "v_start": int(meta.get("v_start") or 0),
                        "v_end": int(meta.get("v_end") or 0),
                        "via": f"kal_rag(cos={h.get('cos')})",
                        "text": (h.get("text") or "")[:520],
                    })
    finally:
        conn.close()
    return results


_GLOSS_ITEM_RE = re.compile(r"([\u0370-\u03ff\u1f00-\u1fff\u0590-\u05ff]+)\(([GH]\d{1,5}):([^\)]+)\)")
_FOREIGN_SCRIPT_STRIP_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff\u0590-\u05ff]+|\b[GH]\d{1,5}\b")


def format_kal_card_for_prompt(
    kh: dict[str, Any],
    cur_strongs: set[str] | None = None,
    max_chars: int = 380,
) -> str:
    """Format a recalled KAL summary cleanly for prompt injection.

    Preserves & highlights any original word + Strong's root shared with the current passage
    (`cur_strongs`), while converting non-shared foreign glossary items cleanly into target glosses
    (eliminating empty `(:gloss)` / `()` artifacts) and appending verified peer coordinates.
    """
    raw = str(kh.get("text") or "")
    shared_set = {s.upper() for s in (cur_strongs or set()) if s}
    shared_hits: list[str] = []
    seen_st: set[str] = set()

    def _repl_gloss(m: re.Match[str]) -> str:
        orig, st, gloss = m.group(1), m.group(2).upper(), m.group(3).strip()
        if st in shared_set:
            if st not in seen_st:
                seen_st.add(st)
                shared_hits.append(f"{orig}({st}:{gloss})")
            return f"__KEEP_{st}__"
        return gloss

    step1 = _GLOSS_ITEM_RE.sub(_repl_gloss, raw)
    step2 = _FOREIGN_SCRIPT_STRIP_RE.sub("", step1)
    for item in shared_hits:
        st_m = re.search(r"\(([GH]\d{1,5}):", item)
        if st_m:
            step2 = step2.replace(f"__KEEP_{st_m.group(1)}__", item)
    step2 = re.sub(r"\(\s*[:：]?\s*\)|（\s*[:：]?\s*）", "", step2)
    step2 = re.sub(r"\s{2,}", " ", step2).strip()
    prefix = f"★跨卷共同詞根：{'、'.join(shared_hits[:4])}｜" if shared_hits else ""
    coord = ""
    if kh.get("b") and kh.get("c") and kh.get("v_start"):
        coord = f" [可用座標 b={kh['b']}, c={kh['c']}, v={kh['v_start']}..{kh.get('v_end') or kh['v_start']}]"
    return f"{prefix}{step2[:max_chars]}{coord}"
