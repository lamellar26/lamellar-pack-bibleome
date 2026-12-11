"""0% GPU Deterministic I-Layer Contextual Bridge (Geo · Kinship · Chrono/Calendar).

STRICT HERMENEUTICAL BOUNDARY (4 Objectivity Guardrails):
  1. I-Layer ONLY (NEVER enters Stage 1a Pure O / `observations[]`):
     Imported ONLY by Stage 1b (`p165_craft_bridge.py`) after Pure-Text O is locked.
  2. Fact vs. Psychologizing Firewall:
     Emits verified scripture-cited kinship edges & homonym disambiguation ONLY;
     explicitly forbids fabricating unstated psychological motives.
  3. High-Confidence Threshold & Competing-Candidate Neutrality:
     - Geography (`kg_nodes`): distance & compass bearing computed ONLY for
       `geo_confidence >= 300`; lower-confidence sites flagged as disputed/unlocated.
     - Kinship (`kg_edges`): ONLY `status='active'` TIPNR biblical edges with
       exact `node_id` joins and `evidence_verses` citations (1-hop + verified 2-hop).
     - Chronology (`chrono_anchors`, `chrono_events`) & Calendar (`biblical_calendar`):
       precision anchors (`precision_years <= 1`) + competing scholarly dates
       (e.g., AD 30 vs AD 33) displayed side-by-side; Hebrew months & festivals
       triggered only on exact verse refs or explicit festival/month terms.
  4. Text-Primary Restraint:
     Returns empty string "" when no qualifying signals trigger (zero prompt noise).
     Compact <= 850-char rendering; 0% GPU; strictly read-only.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from collections import defaultdict
from typing import Any

try:
    import pymysql
except ImportError:
    pymysql = None  # type: ignore[assignment]

from bibleomecore.env_cfg import get_db_cfg

# Standard Protestant 66-book English abbreviations (1-indexed)
_BOOK_ABBR: dict[int, str] = {
    1: "Gen", 2: "Exod", 3: "Lev", 4: "Num", 5: "Deut", 6: "Josh", 7: "Judg", 8: "Ruth",
    9: "1Sam", 10: "2Sam", 11: "1Kgs", 12: "2Kgs", 13: "1Chr", 14: "2Chr", 15: "Ezra", 16: "Neh",
    17: "Esth", 18: "Job", 19: "Ps", 20: "Prov", 21: "Eccl", 22: "Song", 23: "Isa", 24: "Jer",
    25: "Lam", 26: "Ezek", 27: "Dan", 28: "Hos", 29: "Joel", 30: "Amos", 31: "Obad", 32: "Jonah",
    33: "Mic", 34: "Nah", 35: "Hab", 36: "Zeph", 37: "Hag", 38: "Zech", 39: "Mal",
    40: "Matt", 41: "Mark", 42: "Luke", 43: "John", 44: "Acts", 45: "Rom", 46: "1Cor", 47: "2Cor",
    48: "Gal", 49: "Eph", 50: "Phil", 51: "Col", 52: "1Thess", 53: "2Thess", 54: "1Tim", 55: "2Tim",
    56: "Titus", 57: "Phlm", 58: "Heb", 59: "Jas", 60: "1Pet", 61: "2Pet", 62: "1John", 63: "2John",
    64: "3John", 65: "Jude", 66: "Rev",
}

_KINSHIP_RELS = ("FATHER_OF", "MOTHER_OF", "PARENT_OF", "SPOUSE_OF", "SIBLING_OF", "ANCESTOR_OF")
_REL_VERB: dict[str, str] = {
    "FATHER_OF": "father of",
    "MOTHER_OF": "mother of",
    "PARENT_OF": "parent of",
    "SPOUSE_OF": "spouse of",
    "SIBLING_OF": "sibling of",
    "ANCESTOR_OF": "ancestor of",
}

GEO_CONF_MIN = 300

# Text-trigger regexes for Hebrew months & biblical feasts (matched against WEB passage text)
_MONTH_PATTERNS: list[tuple[int, re.Pattern[str]]] = [
    (1, re.compile(r"\b(nisan|abib)\b", re.I)),
    (2, re.compile(r"\b(iyyar|ziv)\b", re.I)),
    (3, re.compile(r"\bsivan\b", re.I)),
    (4, re.compile(r"\btammuz\b", re.I)),
    (5, re.compile(r"\b(fifth month)\b", re.I)),
    (6, re.compile(r"\belul\b", re.I)),
    (7, re.compile(r"\b(tishri|ethanim)\b", re.I)),
    (8, re.compile(r"\b(heshvan|bul)\b", re.I)),
    (9, re.compile(r"\b(kislev|chislev)\b", re.I)),
    (10, re.compile(r"\b(tebeth|tevet)\b", re.I)),
    (11, re.compile(r"\b(shebat|shevat)\b", re.I)),
    (12, re.compile(r"\badar\b", re.I)),
]

_FEAST_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("passover", re.compile(r"\bpassover\b", re.I)),
    ("unleavened_bread", re.compile(r"\bunleavened bread\b", re.I)),
    ("firstfruits", re.compile(r"\bfirst\s*fruits\b", re.I)),
    ("pentecost", re.compile(r"\b(pentecost|feast of weeks|festival of weeks)\b", re.I)),
    ("trumpets", re.compile(r"\b(feast of trumpets|blowing of trumpets|rosh hashanah)\b", re.I)),
    ("atonement", re.compile(r"\bday of atonement\b", re.I)),
    ("tabernacles", re.compile(r"\b(tabernacles|feast of booths|festival of booths|sukkot|shelters)\b", re.I)),
    ("dedication", re.compile(r"\b(feast of the dedication|feast of dedication|hanukkah)\b", re.I)),
    ("purim", re.compile(r"\bpurim\b", re.I)),
]

_CAL_CACHE: dict[str, Any] | None = None
_REALIA_CACHE: list[dict[str, Any]] | None = None


def infer_passage_era(b: int, c: int = 1) -> str:
    """Map canonical book_no (1-66) and chapter to historical_realia era tag."""
    if b == 1:
        return "primeval" if c <= 11 else "patriarchs"
    if b in (2, 3, 4, 5):
        return "exodus_wilderness"
    if b in (6, 7, 8):
        return "conquest_judges"
    if b in (9, 10, 11, 12, 13, 14):
        return "monarchy"
    if b in (15, 16, 17, 37, 38, 39):
        return "post_exilic"
    if b in (18, 19, 20, 21, 22):
        return "wisdom"
    if b in (23, 28, 29, 30, 31, 32, 33, 34, 35, 36):
        return "monarchy"
    if b in (24, 25, 26, 27):
        return "exile"
    if 40 <= b <= 43:
        return "gospels"
    if 44 <= b <= 65:
        return "acts_epistles"
    return "revelation"


def _load_historical_realia_cached(conn: Any) -> list[dict[str, Any]]:
    """Load active bibleome.historical_realia rows once per process (0% GPU)."""
    global _REALIA_CACHE
    if _REALIA_CACHE is not None:
        return _REALIA_CACHE
    rows: list[dict[str, Any]] = []
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT atom_id, category, culture_sphere, title_en, title_zh,
                          triggers_json, priority, material_fact_en, material_fact_zh,
                          shared_vs_contrast_en, shared_vs_contrast_zh,
                          modern_misreading_trap_en, modern_misreading_trap_zh,
                          social_mechanism_en, social_mechanism_zh,
                          consensus_tier, provenance_json, image_url, image_credit
                   FROM historical_realia
                   WHERE status='active'"""
            )
            for r in cur.fetchall():
                try:
                    trig = json.loads(r[5]) if isinstance(r[5], str) else (r[5] or {})
                except Exception:
                    trig = {}
                try:
                    prov = json.loads(r[16]) if isinstance(r[16], str) else (r[16] or {})
                except Exception:
                    prov = {}
                rows.append({
                    "atom_id": str(r[0]),
                    "category": str(r[1]),
                    "culture_sphere": str(r[2]),
                    "title_en": str(r[3]),
                    "title_zh": str(r[4]),
                    "triggers": trig,
                    "priority": int(r[6] or 50),
                    "material_fact_en": str(r[7]),
                    "material_fact_zh": str(r[8]),
                    "shared_vs_contrast_en": str(r[9] or ""),
                    "shared_vs_contrast_zh": str(r[10] or ""),
                    "modern_misreading_trap_en": str(r[11]),
                    "modern_misreading_trap_zh": str(r[12]),
                    "social_mechanism_en": str(r[13]),
                    "social_mechanism_zh": str(r[14]),
                    "consensus_tier": str(r[15]),
                    "provenance": prov,
                    "image_url": r[17],
                    "image_credit": r[18],
                })
    except Exception:
        return []
    _REALIA_CACHE = rows
    return _REALIA_CACHE


def match_historical_realia(
    b: int,
    c: int,
    vs: int,
    ve: int,
    passage_strongs: set[str],
    conn: Any,
    max_items: int = 2,
) -> list[dict[str, Any]]:
    """0% GPU deterministic matcher over bibleome.historical_realia (refs > strongs*era > book)."""
    atoms = _load_historical_realia_cached(conn)
    if not atoms:
        return []
    era = infer_passage_era(b, c)
    scored: list[tuple[int, dict[str, Any]]] = []
    for a in atoms:
        trig = a["triggers"] or {}
        refs = trig.get("refs") or []
        strongs = set(trig.get("strongs") or [])
        eras = set(trig.get("eras") or [])
        books = set(int(x) for x in (trig.get("books") or []))

        ref_hit = False
        for rf in refs:
            if int(rf.get("b") or 0) == b and int(rf.get("c") or 0) == c:
                r_vs = int(rf.get("v_start") or 1)
                r_ve = int(rf.get("v_end") or r_vs)
                if r_vs <= ve and r_ve >= vs:
                    ref_hit = True
                    break

        strong_hit = False
        if strongs and (passage_strongs & strongs):
            era_ok = (not eras) or (era in eras)
            book_ok = (not books) or (b in books)
            if era_ok and book_ok:
                strong_hit = True

        # Book-only dossier trigger only when no refs/strongs restrict it, OR explicitly matches book when refs don't match
        book_only_hit = bool(books and (b in books) and not strongs and not refs)

        if not (ref_hit or strong_hit or book_only_hit):
            continue

        spec_score = (120 if ref_hit else 0) + (50 if strong_hit else 0) + (15 if book_only_hit else 0)
        # Anti-myth guard on target verses gets top priority boost
        if a["category"] == "anti_myth" and ref_hit:
            spec_score += 40
        total_score = spec_score + int(a["priority"])
        scored.append((total_score, a))

    scored.sort(key=lambda x: (-x[0], x[1]["atom_id"]))
    return [item for _, item in scored[:max_items]]


def _load_biblical_calendar() -> dict[str, Any]:
    """Load HEBREW_MONTHS / BIBLICAL_FEASTS / JESUS_MINISTRY_CALENDAR from bibleome API if present."""
    global _CAL_CACHE
    if _CAL_CACHE is not None:
        return _CAL_CACHE
    api_dir = os.environ.get("BIBLEOME_API_DIR", "")
    if api_dir and os.path.isdir(api_dir) and api_dir not in sys.path:
        sys.path.insert(0, api_dir)
    try:
        import biblical_calendar as bc  # type: ignore[import-not-found]
        _CAL_CACHE = {
            "months": list(getattr(bc, "HEBREW_MONTHS", []) or []),
            "feasts": list(getattr(bc, "BIBLICAL_FEASTS", []) or []),
            "jesus_cal": list(getattr(bc, "JESUS_MINISTRY_CALENDAR", []) or []),
        }
    except Exception:
        _CAL_CACHE = {"months": [], "feasts": [], "jesus_cal": []}
    return _CAL_CACHE


def _haversine_km_bearing(lat1: float, lng1: float, lat2: float, lng2: float) -> tuple[float, str]:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    dist = 2 * r * math.asin(min(1.0, math.sqrt(a)))
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    brng = (math.degrees(math.atan2(y, x)) + 360.0) % 360.0
    dirs = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
    compass = dirs[int((brng + 22.5) // 45) % 8]
    return round(dist, 0), compass


def _fmt_year(yr: int) -> str:
    if yr < 0:
        return f"{abs(yr)} BC"
    return f"AD {yr}"


def _fmt_refs(refs_raw: Any, limit: int = 2) -> str:
    if isinstance(refs_raw, str):
        try:
            refs_raw = json.loads(refs_raw)
        except Exception:
            return ""
    if not isinstance(refs_raw, list):
        return ""
    out: list[str] = []
    for item in refs_raw[:limit]:
        if isinstance(item, dict) and item.get("b") and item.get("c") and item.get("v"):
            bk = _BOOK_ABBR.get(int(item["b"]), f"B{item['b']}")
            out.append(f"{bk} {item['c']}:{item['v']}")
    return ", ".join(out)


def _connect():
    if pymysql is None:
        return None
    cfg = get_db_cfg()
    return pymysql.connect(**cfg)


def compute_i_layer_context(pid: int) -> dict[str, Any]:
    """Compute 0% GPU I-layer geo/kinship/chronology/calendar context for a passage."""
    res: dict[str, Any] = {
        "pid": pid,
        "geo_legs": [],
        "geo_disputed": [],
        "kinship_1hop": [],
        "kinship_2hop": [],
        "homonym_disambig": [],
        "chrono_anchors": [],
        "chrono_events": [],
        "calendar_notes": [],
        "realia_atoms": [],
    }
    conn = None
    try:
        conn = _connect()
        if conn is None:
            return res
        with conn.cursor() as cur:
            cur.execute(
                "SELECT book_no, chapter, v_start, v_end FROM passages WHERE passage_id=%s LIMIT 1",
                (pid,),
            )
            prow = cur.fetchone()
            if not prow:
                return res
            b, c, vs, ve = int(prow[0]), int(prow[1]), int(prow[2]), int(prow[3])
            res["ref_tuple"] = (b, c, vs, ve)

            # ── ENGINE 1: High-Confidence GPS Spatial Pairs (kg_nodes.geo_confidence >= 300) ──
            cur.execute(
                """SELECT m.v, n.node_id, n.canonical_en, n.lat, n.lng, n.geo_confidence
                   FROM kg_mentions m
                   JOIN kg_nodes n ON m.node_id = n.node_id
                   WHERE m.b=%s AND m.c=%s AND m.v BETWEEN %s AND %s
                     AND n.kind='place' AND n.status='active'
                   ORDER BY m.v, m.mention_id""",
                (b, c, vs, ve),
            )
            hi_places: list[dict[str, Any]] = []
            seen_hi: set[str] = set()
            disputed: list[str] = []
            seen_disp: set[str] = set()
            for vno, nid, cen, lat, lng, gconf in cur.fetchall():
                name = str(cen or "").strip()
                if not name:
                    continue
                conf = int(gconf) if gconf is not None else 0
                if lat is not None and lng is not None and conf >= GEO_CONF_MIN:
                    if nid not in seen_hi:
                        seen_hi.add(nid)
                        hi_places.append({
                            "v": int(vno),
                            "node_id": nid,
                            "name": name,
                            "lat": float(lat),
                            "lng": float(lng),
                            "conf": conf,
                        })
                else:
                    if name not in seen_disp and name not in {p["name"] for p in hi_places}:
                        seen_disp.add(name)
                        disputed.append(name)

            # Compute consecutive spatial legs when >= 2 distinct high-confidence places appear
            if len(hi_places) >= 2:
                legs: list[dict[str, Any]] = []
                for i in range(len(hi_places) - 1):
                    p1, p2 = hi_places[i], hi_places[i + 1]
                    dist_km, compass = _haversine_km_bearing(p1["lat"], p1["lng"], p2["lat"], p2["lng"])
                    if dist_km < 3:
                        continue  # skip co-located/identical sites
                    legs.append({
                        "from": p1["name"],
                        "to": p2["name"],
                        "km": int(dist_km),
                        "dir": compass,
                        "v_span": f"v{p1['v']}->v{p2['v']}" if p1["v"] != p2["v"] else f"v{p1['v']}",
                    })
                    if len(legs) >= 3:
                        break
                res["geo_legs"] = legs
                res["geo_disputed"] = disputed[:3]
            elif hi_places and disputed:
                # Only report disputed sites when paired with a known site (e.g., Joppa/Nineveh vs Tarshish)
                res["geo_disputed"] = disputed[:2]

            # ── ENGINE 2: Verified Biblical Kinship (kg_edges) & Homonym Disambiguation ──
            cur.execute(
                """SELECT DISTINCT n.node_id, n.canonical_en, n.era_en, n.brief_en
                   FROM kg_mentions m
                   JOIN kg_nodes n ON m.node_id = n.node_id
                   WHERE m.b=%s AND m.c=%s AND m.v BETWEEN %s AND %s
                     AND n.kind='person' AND n.status='active'""",
                (b, c, vs, ve),
            )
            persons: dict[str, dict[str, str]] = {}
            for nid, cen, era, brief in cur.fetchall():
                if not cen:
                    continue
                persons[str(nid)] = {
                    "name": str(cen).strip(),
                    "era": str(era or "").strip(),
                    "brief": str(brief or "").strip(),
                }

            p_ids = list(persons.keys())
            if len(p_ids) >= 2:
                ph = ",".join(["%s"] * len(p_ids))
                rph = ",".join(["%s"] * len(_KINSHIP_RELS))
                # 1-hop direct verified biblical edges between co-occurring passage persons
                cur.execute(
                    f"""SELECT from_id, to_id, rel_type, evidence_verses
                        FROM kg_edges
                        WHERE status='active' AND rel_type IN ({rph})
                          AND from_id IN ({ph}) AND to_id IN ({ph})""",
                    (*_KINSHIP_RELS, *p_ids, *p_ids),
                )
                seen_pairs: set[tuple[str, str]] = set()
                direct_pairs: set[frozenset[str]] = set()
                for fid, tid, rtype, ev in cur.fetchall():
                    if fid == tid:
                        continue
                    pair_key = (fid, tid) if rtype not in ("SPOUSE_OF", "SIBLING_OF") else tuple(sorted((fid, tid)))
                    if pair_key in seen_pairs:
                        continue
                    seen_pairs.add(pair_key)
                    direct_pairs.add(frozenset((fid, tid)))
                    cite = _fmt_refs(ev, limit=2)
                    res["kinship_1hop"].append({
                        "from": persons[fid]["name"],
                        "rel": _REL_VERB.get(rtype, rtype.lower()),
                        "to": persons[tid]["name"],
                        "cite": cite,
                    })
                    if len(res["kinship_1hop"]) >= 4:
                        break

                # 2-hop verified kinship bridge (e.g., uncle/nephew like David <-> Zeruiah -> Joab)
                # Only if we still have budget and <= 12 persons to keep query ultra-fast (<5ms)
                if len(p_ids) <= 12 and len(res["kinship_1hop"]) < 4:
                    strict_2hop = ("FATHER_OF", "MOTHER_OF", "SIBLING_OF", "SPOUSE_OF")
                    s2ph = ",".join(["%s"] * len(strict_2hop))
                    cur.execute(
                        f"""SELECT from_id, to_id, rel_type, evidence_verses
                            FROM kg_edges
                            WHERE status='active' AND rel_type IN ({s2ph})
                              AND (from_id IN ({ph}) OR to_id IN ({ph}))""",
                        (*strict_2hop, *p_ids, *p_ids),
                    )
                    # Build adjacency: node -> list of (neighbor, label, cite)
                    adj: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
                    p_set = set(p_ids)
                    mid_ids: set[str] = set()
                    for fid, tid, rtype, ev in cur.fetchall():
                        cite = _fmt_refs(ev, limit=1)
                        if fid in p_set and tid not in p_set:
                            adj[fid].append((tid, _REL_VERB[rtype], cite))
                            mid_ids.add(tid)
                        elif tid in p_set and fid not in p_set:
                            inv = {
                                "FATHER_OF": "child of",
                                "MOTHER_OF": "child of",
                                "SIBLING_OF": "sibling of",
                                "SPOUSE_OF": "spouse of",
                            }[rtype]
                            adj[tid].append((fid, inv, cite))
                            mid_ids.add(fid)

                    # Find shared intermediary X connecting two passage persons A and B not directly linked
                    by_mid: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
                    for pid_a, nbrs in adj.items():
                        for mid, lbl, cite in nbrs:
                            by_mid[mid].append((pid_a, lbl, cite))

                    cand_mids = [m for m, lst in by_mid.items() if len({x[0] for x in lst}) >= 2]
                    if cand_mids:
                        mph = ",".join(["%s"] * len(cand_mids))
                        cur.execute(
                            f"SELECT node_id, canonical_en FROM kg_nodes WHERE node_id IN ({mph})",
                            tuple(cand_mids),
                        )
                        mid_names = {str(r[0]): str(r[1]) for r in cur.fetchall()}
                        seen_2hop: set[frozenset[str]] = set()
                        for mid in cand_mids:
                            mname = mid_names.get(mid)
                            if not mname:
                                continue
                            items = by_mid[mid]
                            # pick first distinct pair (A, B)
                            uniq_items: list[tuple[str, str, str]] = []
                            seen_a: set[str] = set()
                            for a_id, lbl, cite in items:
                                if a_id not in seen_a:
                                    seen_a.add(a_id)
                                    uniq_items.append((a_id, lbl, cite))
                            for i in range(len(uniq_items)):
                                for j in range(i + 1, len(uniq_items)):
                                    a_id, lbl_a, cite_a = uniq_items[i]
                                    b_id, lbl_b, cite_b = uniq_items[j]
                                    pk = frozenset((a_id, b_id))
                                    if pk in direct_pairs or pk in seen_2hop:
                                        continue
                                    seen_2hop.add(pk)
                                    cites = ", ".join(x for x in (cite_a, cite_b) if x)
                                    res["kinship_2hop"].append({
                                        "desc": f"{persons[a_id]['name']} ({lbl_a} {mname}) & {persons[b_id]['name']} ({lbl_b} {mname})",
                                        "cite": cites,
                                    })
                                    if len(res["kinship_2hop"]) >= 2:
                                        break
                                if len(res["kinship_2hop"]) >= 2:
                                    break
                            if len(res["kinship_2hop"]) >= 2:
                                break

            # Homonym disambiguation: flag passage persons whose short name has >= 3 distinct active homonyms in DB
            if p_ids:
                short_names = list({p["name"] for p in persons.values() if p["name"]})
                nph = ",".join(["%s"] * len(short_names))
                cur.execute(
                    f"""SELECT canonical_en, COUNT(*) FROM kg_nodes
                        WHERE kind='person' AND status='active' AND canonical_en IN ({nph})
                        GROUP BY canonical_en HAVING COUNT(*) >= 3""",
                    tuple(short_names),
                )
                homonym_names = {str(r[0]) for r in cur.fetchall()}
                for nid, info in persons.items():
                    if info["name"] in homonym_names and info["brief"]:
                        br = info["brief"].split(";")[0].strip()[:85]
                        low_br = br.lower()
                        if br and "tribe" not in low_br and "province" not in low_br:
                            res["homonym_disambig"].append(f"{info['name']} [{br}]")
                    if len(res["homonym_disambig"]) >= 2:
                        break

            # ── ENGINE 3a: Precision Historical Anchors (chrono_anchors, precision_years <= 1) ──
            cur.execute(
                """SELECT anchor_id, year_num, precision_years, title_en, source_en, scripture_refs
                   FROM chrono_anchors
                   WHERE precision_years <= 1"""
            )
            matched_anchors: list[dict[str, Any]] = []
            for aid, yr, prec, ttl, src, srefs_raw in cur.fetchall():
                try:
                    srefs = json.loads(srefs_raw) if isinstance(srefs_raw, str) else (srefs_raw or [])
                except Exception:
                    srefs = []
                hit = False
                for sr in srefs:
                    if isinstance(sr, dict) and int(sr.get("b") or 0) == b and int(sr.get("c") or 0) == c:
                        sv = int(sr.get("v") or 0)
                        if vs <= sv <= ve:
                            hit = True
                            break
                if hit:
                    matched_anchors.append({
                        "anchor_id": str(aid),
                        "year": _fmt_year(int(yr)),
                        "title": str(ttl or "").strip(),
                        "source": str(src or "").strip()[:95],
                    })
            res["chrono_anchors"] = matched_anchors[:3]

            # ── ENGINE 3b: Direct Passage Chronology Events (chrono_events) ──
            cur.execute(
                """SELECT event_id, year_start, year_end, is_approx, uncertainty_years, track, title_en
                   FROM chrono_events
                   WHERE passage_id=%s
                      OR (b=%s AND c=%s AND v_start IS NOT NULL AND v_start <= %s AND COALESCE(v_end, v_start) >= %s)
                   ORDER BY is_anchor DESC, importance DESC
                   LIMIT 3""",
                (pid, b, c, ve, vs),
            )
            for eid, ys, ye, approx, unc, track, ttl in cur.fetchall():
                y_str = _fmt_year(int(ys))
                if ye and int(ye) != int(ys):
                    y_str += f"-{_fmt_year(int(ye))}"
                if approx or (unc and int(unc) > 1):
                    y_str = f"c. {y_str}" + (f" (±{int(unc)}y)" if unc and int(unc) > 1 else "")
                res["chrono_events"].append({
                    "year": y_str,
                    "track": str(track or ""),
                    "title": str(ttl or "").strip(),
                })

            # ── ENGINE 3c: Hebrew Lunisolar Calendar & Seven Festivals (biblical_calendar.py) ──
            cal = _load_biblical_calendar()
            cal_notes: list[str] = []
            seen_cal: set[str] = set()

            # Check exact verse refs in HEBREW_MONTHS & BIBLICAL_FEASTS & JESUS_MINISTRY_CALENDAR
            for m in cal.get("months") or []:
                for sr in (m.get("refs") or []):
                    if int(sr.get("b") or 0) == b and int(sr.get("c") or 0) == c and vs <= int(sr.get("v") or 0) <= ve:
                        k = f"m:{m.get('month_no')}"
                        if k not in seen_cal:
                            seen_cal.add(k)
                            feasts = ", ".join(m.get("feasts_en") or [])
                            ftxt = f"; feasts: {feasts}" if feasts else ""
                            cal_notes.append(
                                f"Hebrew Month {m.get('month_no')} {m.get('name_en')} ({m.get('gregorian_en')}, {m.get('season_en')}{ftxt})"
                            )

            for f in cal.get("feasts") or []:
                for sr in (f.get("refs") or []):
                    if int(sr.get("b") or 0) == b and int(sr.get("c") or 0) == c and vs <= int(sr.get("v") or 0) <= ve:
                        k = f"f:{f.get('feast_id')}"
                        if k not in seen_cal:
                            seen_cal.add(k)
                            cal_notes.append(
                                f"{f.get('name_en')} ({f.get('day_spec_en')}; {f.get('season_en') or f.get('group')})"
                            )

            # Textual fallback match on WEB passage text for explicit month/feast terms
            if len(cal_notes) < 2 and (cal.get("months") or cal.get("feasts")):
                cur.execute(
                    """SELECT text FROM verses
                       WHERE translation='web' AND book_no=%s AND chapter=%s AND verse BETWEEN %s AND %s""",
                    (b, c, vs, ve),
                )
                web_txt = " ".join(str(r[0] or "") for r in cur.fetchall())
                if web_txt:
                    feast_by_id = {str(f.get("feast_id")): f for f in (cal.get("feasts") or [])}
                    month_by_no = {int(m.get("month_no")): m for m in (cal.get("months") or []) if m.get("month_no")}
                    for fid, pat in _FEAST_PATTERNS:
                        if pat.search(web_txt) and f"f:{fid}" not in seen_cal and fid in feast_by_id:
                            seen_cal.add(f"f:{fid}")
                            f = feast_by_id[fid]
                            day_sp = f.get("day_spec_en") or ""
                            ag = f.get("agriculture_en") or f.get("season_en") or f.get("group") or ""
                            cal_notes.append(f"{f.get('name_en')} ({day_sp}" + (f"; {ag})" if ag else ")"))
                            if len(cal_notes) >= 2:
                                break
                    if len(cal_notes) < 2:
                        for mno, pat in _MONTH_PATTERNS:
                            if pat.search(web_txt) and f"m:{mno}" not in seen_cal and mno in month_by_no:
                                seen_cal.add(f"m:{mno}")
                                m = month_by_no[mno]
                                cal_notes.append(
                                    f"Hebrew Month {mno} {m.get('name_en')} ({m.get('gregorian_en')}, {m.get('season_en')})"
                                )
                                if len(cal_notes) >= 2:
                                    break

            res["calendar_notes"] = cal_notes[:2]

            # ── ENGINE 4: Project 166 Historical Realia & 6-Culture Codes (0% GPU) ──
            cur.execute(
                """SELECT DISTINCT strong_no FROM words
                   WHERE book_no=%s AND chapter=%s AND verse BETWEEN %s AND %s
                     AND strong_no IS NOT NULL AND strong_no != ''""",
                (b, c, vs, ve),
            )
            p_strongs = {str(r[0]).strip() for r in cur.fetchall() if r and r[0]}
            res["realia_atoms"] = match_historical_realia(b, c, vs, ve, p_strongs, conn, max_items=2)
    except Exception:
        return res
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    return res


def render_i_layer_context_block(ctx: dict[str, Any], max_chars: int = 1450) -> str:
    """Render compact, strictly I-layer-only contextual block. Returns '' if nothing triggered."""
    if not isinstance(ctx, dict):
        return ""
    body_lines: list[str] = []

    # 1. Precision Historical Anchors & Chronology (highest priority — never truncate competing dates)
    anchors = ctx.get("chrono_anchors") or []
    events = ctx.get("chrono_events") or []
    if anchors:
        competing = len(anchors) >= 2
        a_bits = [f"{a['year']} {a['title']} [{a['source']}]" for a in anchors]
        note = " (COMPETING CANDIDATES — present both neutrally)" if competing else ""
        body_lines.append(f"- Historical Anchor{note}: " + " || ".join(a_bits))
    elif events:
        e_bits = [f"{e['year']} {e['title']} ({e['track']})" for e in events[:2]]
        body_lines.append("- Chronology: " + "; ".join(e_bits))

    # 2. Hebrew Calendar / Festivals (deduplicated)
    cnotes = ctx.get("calendar_notes") or []
    if cnotes:
        dedup_cal: list[str] = []
        for cn in cnotes:
            if not any(cn.split("(")[0].strip().lower() in prev.lower() for prev in dedup_cal):
                dedup_cal.append(cn)
        body_lines.append("- Hebrew Calendar/Feast: " + "; ".join(dedup_cal[:2]))

    # 3. Project 166 Historical Realia, Inscriptions, Anti-Myth & 6-Culture Codes (I-Layer ONLY)
    for ra in (ctx.get("realia_atoms") or [])[:2]:
        cat = str(ra.get("category") or "realia")
        sph = str(ra.get("culture_sphere") or "general")
        tier = str(ra.get("consensus_tier") or "tier_1")
        tier_note = " | TIER-2 HYPOTHESIS/LATER PARALLEL (present neutrally, do NOT assert as proven fact)" if tier == "tier_2" else ""
        prov = ra.get("provenance") or {}
        src_list = prov.get("primary_sources") or []
        src_tag = f" [Source: {'; '.join(str(x) for x in src_list[:2])}]" if src_list else ""
        fact = str(ra.get("material_fact_en") or "").strip()
        trap = str(ra.get("modern_misreading_trap_en") or "").strip()
        svc = str(ra.get("shared_vs_contrast_en") or "").strip()
        if cat == "anti_myth":
            body_lines.append(f"- [ANTI-MYTH GUARD] {ra.get('title_en')}: {fact} | {trap}{src_tag}")
        elif cat == "cultural_code":
            svc_part = f" | {svc}" if svc else ""
            body_lines.append(f"- [CULTURE/{sph}{tier_note}] {ra.get('title_en')}: {fact}{svc_part} | Avoid: {trap}{src_tag}")
        else:
            body_lines.append(f"- [REALIA/{cat}/{sph}{tier_note}] {ra.get('title_en')}: {fact} | Avoid: {trap}{src_tag}")

    # 4. High-Confidence GPS Geography
    geo_legs = ctx.get("geo_legs") or []
    geo_disp = ctx.get("geo_disputed") or []
    if geo_legs:
        leg_str = "; ".join(f"{l['from']} -> {l['to']} (~{l['km']} km {l['dir']}, {l['v_span']})" for l in geo_legs)
        if geo_disp:
            leg_str += f" | Disputed site (do not assert location): {', '.join(geo_disp)}"
        body_lines.append(f"- GPS Geography (OpenBible conf>={GEO_CONF_MIN}): {leg_str}")
    elif geo_disp:
        body_lines.append(f"- Geography Caution: {', '.join(geo_disp)} has disputed site ID — do not assert exact location.")

    # 5. Verified Biblical Kinship (scripture-cited, anti-psychologizing)
    k1 = ctx.get("kinship_1hop") or []
    k2 = ctx.get("kinship_2hop") or []
    hdis = ctx.get("homonym_disambig") or []
    kin_parts: list[str] = []
    for e in k1:
        c_tag = f" ({e['cite']})" if e.get("cite") else ""
        kin_parts.append(f"{e['from']} = {e['rel']} {e['to']}{c_tag}")
    for e in k2:
        c_tag = f" ({e['cite']})" if e.get("cite") else ""
        kin_parts.append(f"{e['desc']}{c_tag}")
    if kin_parts:
        body_lines.append("- Verified Kinship (TIPNR, facts only; NEVER speculate motives): " + "; ".join(kin_parts))
    if hdis:
        body_lines.append("- Homonym Disambig (TIPNR): " + "; ".join(hdis))

    if not body_lines:
        return ""

    header = (
        "[I-LAYER CONTEXTUAL BRIDGE · GEO · KINSHIP · CHRONO/CALENDAR · REALIA & 6 CULTURES (0-GPU)]\n"
        "FIREWALL: Use ONLY in Interpretation (`theses`/`answers`/`tensions`/`insight`/`layer_notes`) — NEVER in `observations[]`. "
        "Cite source/verse; NEVER invent unstated motives or folk myths; present competing dates/sites/tier-2 hypotheses neutrally; keep text primary."
    )
    out = header + "\n" + "\n".join(body_lines)
    if len(out) > max_chars:
        out = out[: max_chars - 3].rstrip() + "..."
    return out


def render_stage15_realia_bridge_hint(pid: int | None, max_items: int = 2) -> str:
    """Return ONLY ancient social_mechanism functional equivalents for Stage 1.5 applications[].bridge (0% GPU)."""
    if not pid:
        return ""
    conn = None
    try:
        conn = _connect()
        if conn is None:
            return ""
        with conn.cursor() as cur:
            cur.execute(
                "SELECT book_no, chapter, v_start, v_end FROM passages WHERE passage_id=%s LIMIT 1",
                (int(pid),),
            )
            prow = cur.fetchone()
            if not prow:
                return ""
            b, c, vs, ve = int(prow[0]), int(prow[1]), int(prow[2]), int(prow[3])
            cur.execute(
                """SELECT DISTINCT strong_no FROM words
                   WHERE book_no=%s AND chapter=%s AND verse BETWEEN %s AND %s
                     AND strong_no IS NOT NULL AND strong_no != ''""",
                (b, c, vs, ve),
            )
            p_strongs = {str(r[0]).strip() for r in cur.fetchall() if r and r[0]}
            matched = match_historical_realia(b, c, vs, ve, p_strongs, conn, max_items=max_items)
            if not matched:
                return ""
            bits = [
                f"{m['title_en'].split('(')[0].strip()}: {m['social_mechanism_en']}"
                for m in matched
                if m.get("social_mechanism_en")
            ]
            if not bits:
                return ""
            return (
                "4. **Ancient-to-Modern Social Mechanism Bridge (Project 166 Realia/Culture Context)**: "
                "When writing `applications[].bridge`, translate the ancient institution/culture functionally (NEVER copy ancient customs literally): "
                + " | ".join(bits)
                + "\n"
            )
    except Exception:
        return ""
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
