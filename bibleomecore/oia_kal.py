"""OPT7 + OPT11 + 3-Slot Synergy: High-juice OIA -> Pure-CPU Hybrid RAG KAL flywheel.

Clean architectural boundary:
- Generic `lamellar-pack-kal` (`kalcore`) stays 100% domain-agnostic (zero Bibleome code inside KAL).
- All Bibleome-specific recall curation lives strictly inside this adapter (`oia_kal.py`):
  1. WRITE GATE: Only verified OIA JSON that passed all 5 gates + quality filter enters KAL.
  2. DISTILLED BONES: Stores ref, genre, title/principle, key theses, original-word glossary,
     and multi-tradition tensions as `summary` + `chunk` layers keyed by `bibleome:pid:{pid}`.
  3. STRICT SELF-EXCLUSION: ALWAYS excludes current `passage_id` and any overlapping `(b, c, v0..v1)`.
  4. DEDICATED 3-SLOT RECALL (for true compounding synergy):
     - Slot 1 (`prev_context`): Closest preceding verified OIA in the SAME book (context continuity).
     - Slot 2 (`coord`): Highest-value intertextual match via `allusions`/`anchors`/`xrefs` with
       shared Strong's root boost & OT anti-anachronism guard (no NT epistles hijacking OT exegesis).
     - Slot 3 (`kal_rag:same_genre`): Pure-CPU Hybrid RAG semantic resonance prioritizing SAME literary
       genre (`law`, `narrative`, `poetry_wisdom`, `prophecy`, `apocalyptic`, `gospel_acts`, `epistle`).
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Any

# Locate sibling packs/kal cleanly regardless of cwd (optional: works standalone without kal)
_PACKS_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_KAL_PACK_DIR = os.path.join(_PACKS_DIR, "kal")
if os.path.isdir(_KAL_PACK_DIR) and _KAL_PACK_DIR not in sys.path:
    sys.path.append(_KAL_PACK_DIR)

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

# Canonical 66-book literary genre buckets (kept strictly in Bibleome vertical adapter, never in generic KAL)
BOOK_GENRE_MAP: dict[int, str] = {
    1: "narrative", 2: "narrative", 3: "law", 4: "narrative", 5: "law",
    6: "narrative", 7: "narrative", 8: "narrative", 9: "narrative", 10: "narrative",
    11: "narrative", 12: "narrative", 13: "narrative", 14: "narrative",
    15: "narrative", 16: "narrative", 17: "narrative",
    18: "poetry_wisdom", 19: "poetry_wisdom", 20: "poetry_wisdom",
    21: "poetry_wisdom", 22: "poetry_wisdom", 25: "poetry_wisdom",
    23: "prophecy", 24: "prophecy", 26: "prophecy", 27: "apocalyptic",
    28: "prophecy", 29: "prophecy", 30: "prophecy", 31: "prophecy",
    32: "narrative", 33: "prophecy", 34: "prophecy", 35: "prophecy",
    36: "prophecy", 37: "prophecy", 38: "prophecy", 39: "prophecy",
    40: "gospel_acts", 41: "gospel_acts", 42: "gospel_acts", 43: "gospel_acts", 44: "gospel_acts",
    66: "apocalyptic",
}
for _ep_b in range(45, 66):
    BOOK_GENRE_MAP[_ep_b] = "epistle"


def book_genre(book_no: int | None) -> str:
    """Return canonical literary genre bucket for a 1..66 Bible book number."""
    return BOOK_GENRE_MAP.get(int(book_no or 0), "general")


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
    genre: str | None = None,
) -> tuple[str, str, list[str], dict[str, Any]]:
    """Convert verified OIA JSON into (title, summary_text, detail_chunks, metadata)."""
    meta_obj = data.get("meta") or {}
    title = f"{ref}｜{str(meta_obj.get('title') or '').strip()}"
    resolved_genre = (genre or "").strip() or book_genre(b)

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
        trads = [
            str(p.get("tradition") or "")
            for p in (tn.get("positions") or [])
            if isinstance(p, dict) and p.get("tradition")
        ]
        tension_lines.append(f"- 張力：{str(tn['issue']).strip()[:120]}（{' vs '.join(trads[:3])}）")

    sum_parts = [f"段落：{ref}（b={b}, c={c}, v={v_start}-{v_end}, pid={pid}, genre={resolved_genre}）"]
    if meta_obj.get("principle"):
        sum_parts.append(f"核心原則：{str(meta_obj['principle']).strip()[:160]}")
    if theses_lines:
        sum_parts.append("主旨：\n" + "\n".join(theses_lines))
    if gloss_items:
        sum_parts.append("關鍵原文：" + "、".join(gloss_items))
    if tension_lines:
        sum_parts.append("文本張力（多傳統）：\n" + "\n".join(tension_lines))
    summary_text = "\n".join(sum_parts)

    det_parts: list[str] = []
    obs_lines = [
        f"- [{o.get('kind','')}] {str(o.get('point') or '').strip()[:140]}"
        for o in (data.get("observations") or [])[:5]
        if isinstance(o, dict) and o.get("point")
    ]
    if obs_lines:
        det_parts.append(f"[{ref}] 關鍵觀察：\n" + "\n".join(obs_lines))
    allu_lines = [
        f"- {a.get('ref','') or ''}：{str(a.get('note') or '').strip()[:130]}"
        for a in (data.get("allusion_notes") or [])[:4]
        if isinstance(a, dict) and a.get("note")
    ]
    if allu_lines:
        det_parts.append(f"[{ref}] 舊約／互文迴響：\n" + "\n".join(allu_lines))

    meta = {
        "passage_id": int(pid),
        "ref": ref,
        "b": int(b),
        "c": int(c),
        "v_start": int(v_start),
        "v_end": int(v_end),
        "genre": resolved_genre,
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
    model: str = "",
    prompt_ver: int = 8,
    db_path: str = DEFAULT_OIA_KAL_DB,
    embedder: Any = None,
    genre: str | None = None,
) -> dict[str, Any]:
    """Idempotently upsert one verified OIA passage card into generic KAL SQLite."""
    if kstore is None:
        return {"ok": False, "skipped": True, "reason": "kalcore not installed"}
    ok, reason = is_high_juice_oia(data)
    if not ok:
        return {"ok": False, "skipped": True, "reason": reason}

    title, summary_text, detail_chunks, meta = distill_oia_card(
        pid=pid, ref=ref, b=b, c=c, v_start=v_start, v_end=v_end,
        data=data, model=model, prompt_ver=prompt_ver, genre=genre,
    )
    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    emb = embedder or (kembed.make_embedder({"embedder": "auto"}) if kembed is not None else None)
    conn = kstore.connect(db_path)
    try:
        res = kstore.upsert_doc(
            conn,
            doc_key=f"bibleome:pid:{int(pid)}",
            title=title,
            summary_text=summary_text,
            detail_chunks=detail_chunks,
            meta=meta,
            embedder=emb,
        )
    finally:
        conn.close()
    return {"ok": True, **res}


_STRONG_EXTRACT_RE = re.compile(r"\b([GH]\d{1,5})\b")


def _is_ot_anachronism(cur_b: int, cand_b: int, via: str = "") -> bool:
    """Prevent NT epistles/apocalyptic cards from hijacking OT exegesis unless explicitly confirmed allusion."""
    if 1 <= cur_b <= 39 and cand_b >= 40:
        return not via.startswith("allusion:confirmed")
    return False


def recall_cross_passage_insights(
    bundle: dict[str, Any],
    db_path: str = DEFAULT_OIA_KAL_DB,
    max_items: int = 3,
    embedder: Any = None,
    allow_semantic_fallback: bool = True,
) -> list[dict[str, Any]]:
    """Dedicated 3-slot recall from OTHER verified OIA cards (strict self-exclusion).

    Slot 1 (`prev_context`): Closest preceding verified OIA in the SAME book (`b == cur_b`).
    Slot 2 (`coord`): Highest-priority intertextual match (`allusions`/`anchors`/`xrefs`)
                      boosted by shared Strong's overlap, guarded against OT<-NT anachronism.
    Slot 3 (`kal_rag:same_genre`): Pure-CPU Hybrid RAG semantic resonance prioritizing
                                   the SAME literary genre (via generic `kstore.search`).
    Remaining slots (if any dedicated slot is empty) backfill gracefully from next-best candidates.
    """
    if kstore is None or not os.path.isfile(db_path):
        return []

    g = bundle.get("group") or {}
    cur_pid = int(g.get("passage_id") or g.get("pid") or bundle.get("passage_id") or 0)
    cur_b = int(g.get("b") or 0)
    cur_c = int(g.get("c") or 0)
    cur_v0 = int(g.get("v_start") or 0)
    cur_v1 = int(g.get("v_end") or 0)
    cur_genre = book_genre(cur_b)

    cur_strongs: set[str] = set()
    for vd in (bundle.get("verses_detail") or {}).values():
        for w in (vd.get("words") or []):
            st = str(w.get("strong") or "").strip().upper()
            if st:
                cur_strongs.add(st)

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

    def _shared_root_count(txt: str) -> int:
        if not cur_strongs or not txt:
            return 0
        return len(cur_strongs & set(_STRONG_EXTRACT_RE.findall(txt)))

    conn = kstore.connect(db_path)
    results: list[dict[str, Any]] = []
    seen_dk: set[str] = set()
    exclude_keys: set[str] = {f"bibleome:pid:{cur_pid}"} if cur_pid else set()
    try:
        rows = conn.execute(
            "SELECT doc_key, ref, text, meta FROM chunk WHERE active=1 AND layer='summary'"
        ).fetchall()

        prev_candidates: list[tuple[tuple[int, int], dict[str, Any]]] = []
        coord_hits: list[tuple[tuple[int, int, int], dict[str, Any]]] = []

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
            mgenre = str(meta.get("genre") or book_genre(mb))
            card_obj = {
                "doc_key": dk,
                "passage_id": meta.get("passage_id"),
                "ref": meta.get("ref") or ref,
                "b": mb,
                "c": mc,
                "v_start": mv0,
                "v_end": mv1,
                "genre": mgenre,
                "text": (text or "")[:520],
            }

            # Slot 1 pool: preceding verified OIA in the SAME book
            if cur_b and mb == cur_b and (mc < cur_c or (mc == cur_c and mv1 < cur_v0)):
                prev_candidates.append(((mc, mv1), {**card_obj, "via": "prev_context"}))

            # Slot 2 pool: coordinate match (guarded against OT<-NT anachronism)
            matched_via = None
            prio = 0
            for (tb, tc, tv), via in target_coords.items():
                if tb == mb and tc == mc and mv0 <= tv <= mv1:
                    if _is_ot_anachronism(cur_b, mb, via):
                        continue
                    matched_via = via
                    prio = 3 if via.startswith("allusion:confirmed") else (2 if via in ("anchor", "allusion:strong") else 1)
                    break
            if matched_via:
                sh = _shared_root_count(text or "")
                same_g = 1 if mgenre == cur_genre else 0
                coord_hits.append(((prio, sh, same_g), {**card_obj, "via": matched_via}))

        # ── SLOT 1: Closest preceding OIA in SAME book (前文後理專槽) ──
        if prev_candidates and len(results) < max_items:
            prev_candidates.sort(key=lambda x: x[0], reverse=True)
            best_prev = prev_candidates[0][1]
            seen_dk.add(best_prev["doc_key"])
            results.append(best_prev)

        # ── SLOT 2: Best intertextual coordinate match (相近內容／互文專槽) ──
        coord_hits.sort(key=lambda x: x[0], reverse=True)
        for _, item in coord_hits:
            if len(results) >= min(2, max_items):
                break
            if item["doc_key"] in seen_dk:
                continue
            seen_dk.add(item["doc_key"])
            results.append(item)

        # ── SLOT 3: Same-genre semantic resonance via generic Hybrid RAG (相同體裁＋語義共振專槽) ──
        rag_ranked: list[tuple[tuple[int, int, float], dict[str, Any]]] = []
        if allow_semantic_fallback and len(results) < max_items and rows and kembed is not None:
            emb = embedder or kembed.make_embedder({"embedder": "auto"})
            if emb.available():
                q_parts = [str(g.get("ref") or "")]
                for v in (g.get("verses") or [])[:4]:
                    q_parts.append(str(v.get("text") or ""))
                q_text = " ".join(q_parts)[:600]
                hits = kstore.search(
                    conn,
                    q_text,
                    k=max(8, max_items * 3),
                    min_rel=0.52,
                    min_cos=0.56,
                    rel_gap=0.14,
                    embedder=emb,
                    exclude_keys=exclude_keys | seen_dk,
                    layers={"summary"},
                )
                for h in hits:
                    dk = h.get("doc_key") or ""
                    meta = h.get("meta") or {}
                    if dk in seen_dk or _is_self(meta, dk):
                        continue
                    mb = int(meta.get("b") or 0)
                    if _is_ot_anachronism(cur_b, mb, "kal_rag"):
                        continue
                    mgenre = str(meta.get("genre") or book_genre(mb))
                    same_g = 1 if mgenre == cur_genre else 0
                    sh = _shared_root_count(h.get("text") or "")
                    cos_v = float(h.get("cos") or 0.0)
                    via_lbl = f"kal_rag:same_genre(cos={h.get('cos')})" if same_g else f"kal_rag(cos={h.get('cos')})"
                    rag_ranked.append(((same_g, 1 if sh > 0 else 0, cos_v), {
                        "doc_key": dk,
                        "passage_id": meta.get("passage_id"),
                        "ref": meta.get("ref") or h.get("ref"),
                        "b": mb,
                        "c": int(meta.get("c") or 0),
                        "v_start": int(meta.get("v_start") or 0),
                        "v_end": int(meta.get("v_end") or 0),
                        "genre": mgenre,
                        "via": via_lbl,
                        "text": (h.get("text") or "")[:520],
                    }))
                rag_ranked.sort(key=lambda x: x[0], reverse=True)
                for _, item in rag_ranked:
                    if len(results) >= max_items:
                        break
                    if item["doc_key"] in seen_dk:
                        continue
                    seen_dk.add(item["doc_key"])
                    results.append(item)

        # ── Graceful Backfill: if still < max_items (e.g., no prev_context or embedder offline), fill from remaining coord_hits ──
        if len(results) < max_items:
            for _, item in coord_hits:
                if len(results) >= max_items:
                    break
                if item["doc_key"] in seen_dk:
                    continue
                seen_dk.add(item["doc_key"])
                results.append(item)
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
