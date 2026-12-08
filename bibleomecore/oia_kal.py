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
    kg_entities: list[str] | None = None,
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
    ins_obj = data.get("insight")
    if isinstance(ins_obj, dict) and (ins_obj.get("headline") or ins_obj.get("body")):
        ih = str(ins_obj.get("headline") or "").strip()[:100]
        ib = str(ins_obj.get("body") or "").strip()[:200]
        sum_parts.append(f"核心洞見：{ih} — {ib}" if ih and ib else f"核心洞見：{ih or ib}")
    elif isinstance(ins_obj, str) and ins_obj.strip():
        sum_parts.append(f"核心洞見：{ins_obj.strip()[:220]}")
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
        "kg_entities": sorted({str(x).strip() for x in (kg_entities or []) if str(x).strip()})[:16],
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
    kg_entities: list[str] | None = None,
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
        kg_entities=kg_entities,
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

# High-frequency Hebrew/Greek grammatical stopwords & generic words excluded from shared-root ranking/highlights
# so KAL only highlights genuine theological / lexical roots (e.g. H2617 chesed, H1285 berit, G26 agape).
STOPWORD_STRONGS: frozenset[str] = frozenset({
    # Hebrew particles, prepositions, pronouns, ultra-high-freq generic verbs/nouns
    "H853", "H3605", "H3808", "H834", "H413", "H5921", "H4480", "H1961", "H3588",
    "H1571", "H518", "H3651", "H559", "H6213", "H935", "H1980", "H3947", "H5414",
    "H7200", "H8085", "H1696", "H3068", "H430", "H1121", "H376", "H776", "H3117",
    "H3478", "H1004", "H5971", "H3027", "H4428", "H1697", "H1931", "H589", "H859",
    "H2088", "H259", "H5973", "H3318", "H7725", "H5437", "H6965", "H3427", "H6440",
    "H5869", "H8034", "H2009", "H6258", "H3820", "H1", "H3045", "H5375", "H7971",
    "H4191", "H398", "H7121", "H5975", "H7760", "H6680", "H3205", "H5704", "H996",
    "H8478", "H310", "H6435", "H389", "H7535", "H176", "H4100", "H4310",
    # Greek articles, conjunctions, prepositions, pronouns, ultra-high-freq generic verbs/nouns
    "G3588", "G2532", "G1161", "G1063", "G1722", "G1519", "G1537", "G575", "G4314",
    "G1223", "G2596", "G3326", "G5228", "G4012", "G1909", "G5259", "G3844", "G4862",
    "G3756", "G3361", "G3767", "G686", "G3568", "G2443", "G3754", "G1487", "G1437",
    "G235", "G2228", "G5613", "G3739", "G846", "G1473", "G4771", "G2249", "G5210",
    "G3778", "G1565", "G5100", "G5101", "G3956", "G1510", "G1096", "G2192", "G3303",
    "G1211", "G2531", "G3752", "G3753", "G2089", "G2235", "G5119", "G5620", "G1360",
    "G1893", "G2400", "G3004", "G2316", "G2962", "G444", "G4160", "G2064", "G191",
    "G1492", "G1325", "G2983", "G3708", "G2424", "G5547",
})

# Overly broad biblical entity IDs excluded from KG entity-match KAL recall so only distinctive
# figures/places (Abraham, David, Ruth, Moses, Bethlehem, Sinai, etc.) trigger cross-testament recall.
UBIQUITOUS_KG_IDS: frozenset[str] = frozenset({
    "tipnr:LORD@Gen.1.1-Rev",
    "tipnr:God@Gen.1.1-Rev",
    "tipnr:Israel@Gen.25.26-Rev",
    "tipnr:Judah@Gen.29.35-Rev",
    "tipnr:Jerusalem@Gen.14.18-Rev",
    "tipnr:Egypt@Gen.12.10-Rev",
    "tipnr:Jesus@Isa.7.14-Rev",
})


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

    # Project 154: Unified cross-testament disambiguated KG entity IDs (e.g. H85 & G11 -> tipnr:Abraham@Gen.11.26-1Pe)
    cur_kg_map: dict[str, str] = {}
    for ent in ((bundle.get("kg_facts") or {}).get("entities") or []):
        if isinstance(ent, dict):
            nid = str(ent.get("node_id") or "").strip()
            nm = str(ent.get("name") or "").strip()
            if nid and nid not in UBIQUITOUS_KG_IDS:
                cur_kg_map[nid] = nm or nid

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
        meaningful_cur = cur_strongs - STOPWORD_STRONGS
        if not meaningful_cur:
            return 0
        return len(meaningful_cur & (set(_STRONG_EXTRACT_RE.findall(txt)) - STOPWORD_STRONGS))

    conn = kstore.connect(db_path)
    results: list[dict[str, Any]] = []
    seen_dk: set[str] = set()
    exclude_keys: set[str] = {f"bibleome:pid:{cur_pid}"} if cur_pid else set()
    try:
        rows = conn.execute(
            "SELECT doc_key, ref, text, meta FROM chunk WHERE active=1 AND layer='summary'"
        ).fetchall()

        prev_candidates: list[tuple[tuple[int, int], dict[str, Any]]] = []
        coord_hits: list[tuple[tuple[int, int, int, int], dict[str, Any]]] = []
        kg_entity_hits: list[tuple[tuple[int, int, int], dict[str, Any]]] = []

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
            meta_kg = [str(x) for x in (meta.get("kg_entities") or []) if x]
            shared_kg_names = [cur_kg_map[nid] for nid in meta_kg if nid in cur_kg_map]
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
                "shared_kg_names": shared_kg_names[:3],
            }

            # Slot 1 pool: preceding verified OIA in the SAME book
            if cur_b and mb == cur_b and (mc < cur_c or (mc == cur_c and mv1 < cur_v0)):
                prev_candidates.append(((mc, mv1), {**card_obj, "via": "prev_context"}))

            # Slot 2 pool: coordinate match (guarded against OT<-NT anachronism, boosted by shared Strong's & KG entities)
            matched_via = None
            prio = 0
            for (tb, tc, tv), via in target_coords.items():
                if tb == mb and tc == mc and mv0 <= tv <= mv1:
                    if _is_ot_anachronism(cur_b, mb, via):
                        continue
                    matched_via = via
                    prio = 3 if via.startswith("allusion:confirmed") else (2 if via in ("anchor", "allusion:strong") else 1)
                    break
            sh = _shared_root_count(text or "")
            same_g = 1 if mgenre == cur_genre else 0
            if matched_via:
                coord_hits.append(((prio, len(shared_kg_names), sh, same_g), {**card_obj, "via": matched_via}))
            elif shared_kg_names and not _is_ot_anachronism(cur_b, mb, "kg_entity"):
                # Cross-testament unified entity recall (e.g. OT H85 Abraham <-> NT G11 Abraham)
                cross_t = 1 if ((cur_b >= 40 and mb <= 39) or (cur_b <= 39 and mb != cur_b)) else 0
                kg_entity_hits.append((
                    (len(shared_kg_names), cross_t, sh + same_g),
                    {**card_obj, "via": "kg_entity:" + ",".join(shared_kg_names[:2])},
                ))

        # ── SLOT 1: Closest preceding OIA in SAME book (前文後理專槽) ──
        if prev_candidates and len(results) < max_items:
            prev_candidates.sort(key=lambda x: x[0], reverse=True)
            best_prev = prev_candidates[0][1]
            seen_dk.add(best_prev["doc_key"])
            results.append(best_prev)

        # ── SLOT 2: Best intertextual coordinate match (or unified KG entity cross-testament match) ──
        coord_hits.sort(key=lambda x: x[0], reverse=True)
        for _, item in coord_hits:
            if len(results) >= min(2, max_items):
                break
            if item["doc_key"] in seen_dk:
                continue
            seen_dk.add(item["doc_key"])
            results.append(item)

        kg_entity_hits.sort(key=lambda x: x[0], reverse=True)
        if len(results) < min(2, max_items):
            for _, item in kg_entity_hits:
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

        # ── Graceful Backfill: remaining coord_hits, then unified KG entity matches ──
        if len(results) < max_items:
            for _, item in coord_hits:
                if len(results) >= max_items:
                    break
                if item["doc_key"] in seen_dk:
                    continue
                seen_dk.add(item["doc_key"])
                results.append(item)
        if len(results) < max_items:
            for _, item in kg_entity_hits:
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
    max_chars: int = 340,
) -> str:
    """Format a recalled KAL summary cleanly for prompt injection.

    1. Places verified peer coordinates `[可用座標 ...]` FIRST so they are NEVER truncated.
    2. Highlights only meaningful theological/lexical shared Strong's roots (filtering STOPWORD_STRONGS).
    3. Distills the card to high-signal bones (principle + 1 thesis + 1 tension) without broken mid-sentence cuts.
    """
    raw = str(kh.get("text") or "")
    shared_set = {s.upper() for s in (cur_strongs or set()) if s} - STOPWORD_STRONGS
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

    # Distill structured lines (principle + first thesis + first tension) so nothing truncates mid-bracket
    distilled_parts: list[str] = []
    title_line = ""
    principle_line = ""
    first_thesis = ""
    first_tension = ""
    in_theses = False
    in_tensions = False
    for raw_line in step2.splitlines():
        ln = re.sub(r"\s{2,}", " ", raw_line).strip()
        if not ln:
            continue
        if ln.startswith("# "):
            title_line = ln[2:].strip()
        elif ln.startswith("核心原則："):
            principle_line = ln
            in_theses = in_tensions = False
        elif ln.startswith("主旨："):
            in_theses, in_tensions = True, False
        elif ln.startswith("文本張力"):
            in_theses, in_tensions = False, True
        elif ln.startswith(("段落：", "關鍵原文：")):
            in_theses = in_tensions = False
        elif in_theses and ln.startswith("- ") and not first_thesis:
            first_thesis = "主旨：" + ln[2:].strip()[:120]
        elif in_tensions and ln.startswith("- ") and not first_tension:
            first_tension = ln[2:].strip()[:120]

    if title_line:
        distilled_parts.append(title_line)
    if principle_line:
        distilled_parts.append(principle_line[:150])
    if first_thesis:
        distilled_parts.append(first_thesis)
    if first_tension:
        distilled_parts.append(first_tension)

    body = "｜".join(distilled_parts) if distilled_parts else re.sub(r"\s{2,}", " ", step2).strip()
    if len(body) > max_chars:
        body = body[: max_chars - 1].rstrip("｜（( ") + "…"

    header_bits: list[str] = []
    if kh.get("b") and kh.get("c") and kh.get("v_start"):
        header_bits.append(f"[可用座標 b={kh['b']}, c={kh['c']}, v={kh['v_start']}..{kh.get('v_end') or kh['v_start']}]")
    if shared_hits:
        header_bits.append(f"★共同神學詞根：{'、'.join(shared_hits[:4])}")
    if kh.get("shared_kg_names"):
        header_bits.append(f"★同一消歧實體：{'、'.join(kh['shared_kg_names'][:3])}")
    prefix = (" ".join(header_bits) + "｜") if header_bits else ""
    return f"{prefix}{body}"
