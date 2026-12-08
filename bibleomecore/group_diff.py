"""Project 160 (GO1.1 & GO1.2): Deterministic Python Group Diff Builder (0 GPU).

Computes zero-hallucination structural diffs directly from Bibleome MySQL:
  - Synoptic parallels: shared content Strong's, Gospel-unique content Strong's, verse-length delta
  - OT-in-NT intertextuality: MT (WLC) <-> LXX <-> NT (SBLGNT) lexical alignment, confirmed allusions,
    and deliberate truncation / unquoted trailing OT verses (e.g., Isa 61:2b-3 in Luke 4:18-19)
"""

from __future__ import annotations

from collections import defaultdict
import os
import re
import unicodedata
from typing import Any

try:
    import pymysql
except ImportError:
    pymysql = None  # type: ignore[assignment]

from bibleomecore.env_cfg import get_db_cfg
DB_CFG = get_db_cfg()

# High-frequency grammatical stop Strong's (articles, conjunctions, copulas, basic pronouns/prepositions)
STOP_STRONGS: set[str] = {
    # Greek function words
    "G3588", "G2532", "G1161", "G846", "G1722", "G1519", "G1537", "G1909",
    "G4314", "G3326", "G575", "G1223", "G3754", "G3739", "G3756", "G3361",
    "G1063", "G235", "G1510", "G1473", "G4771", "G3778", "G5100", "G5101",
    "G5613", "G1487", "G2443", "G3767", "G5037", "G3844", "G5259", "G4012",
    "G3956", "G3004", "G2036", "G1096", "G2192", "G4160", "G2064", "G1325",
    "G2596", "G2087", "G243", "G4314", "G3779", "G3708", "G191", "G1831",
    "G4198", "G3753", "G3568", "G1563", "G1565", "G4183", "G3173", "G1520",
    # Hebrew function words / particles
    "H853", "H3588", "H413", "H5921", "H4480", "H834", "H3808", "H1931",
    "H589", "H859", "H2088", "H3605", "H1961", "H559", "H518", "H1571",
    "H3541", "H5704", "H996", "H854", "H5973", "H1697", "H3068", "H430",
}

_GREEK_WORD_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]+")
_GREEK_STOP_WORDS = {
    "και", "δε", "το", "του", "τω", "τον", "τη", "της", "την", "οι", "αι", "τα", "των",
    "τοις", "ταις", "τους", "τας", "ο", "η", "εν", "εις", "εκ", "εξ", "επι", "προς",
    "απο", "δια", "μετα", "κατα", "υπο", "περι", "παρα", "οτι", "ως", "ει", "ου", "ουκ",
    "ουχ", "μη", "γαρ", "αλλα", "αλλ", "ουν", "αυτου", "αυτω", "αυτον", "αυτων", "αυτοις",
    "αυτους", "αυτος", "αυτη", "αυτο", "μου", "μοι", "με", "σου", "σοι", "σε", "εγω",
    "συ", "ημων", "υμιν", "υμων", "υμας", "εστιν", "εισιν", "ην", "ειπεν", "λεγει",
}


def strip_greek_diacritics(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text or "")
    stripped = "".join(ch for ch in nfd if not unicodedata.combining(ch))
    return stripped.lower().replace("ς", "σ")


def get_conn():
    return pymysql.connect(**DB_CFG)


def fetch_group_record(conn, group_id: int) -> dict[str, Any]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT group_id, slug, group_type, is_pilot, canonical_order, meta_json FROM oia_groups WHERE group_id=%s",
            (group_id,),
        )
        row = cur.fetchone()
        if not row:
            raise KeyError(f"oia_groups.group_id={group_id} not found")
        gid, slug, gtype, is_pilot, corder, meta_raw = row

        cur.execute("SELECT lang, title, subtitle FROM oia_group_labels WHERE group_id=%s", (gid,))
        labels = {lg: {"title": t, "subtitle": s} for lg, t, s in cur.fetchall()}

        cur.execute(
            """
            SELECT m.passage_id, m.member_role, m.sort_order,
                   p.book_no, b.name_en, b.name_zh, p.chapter, p.v_start, p.v_end
            FROM oia_group_members m
            JOIN passages p ON p.passage_id = m.passage_id
            JOIN books b ON b.book_no = p.book_no
            WHERE m.group_id = %s
            ORDER BY m.sort_order, p.book_no, p.chapter, p.v_start
            """,
            (gid,),
        )
        members = []
        for pid, role, sorder, bno, ben, bzh, ch, vs, ve in cur.fetchall():
            members.append({
                "passage_id": int(pid),
                "role": role,
                "sort_order": int(sorder),
                "book_no": int(bno),
                "book_en": ben,
                "book_zh": bzh,
                "chapter": int(ch),
                "v_start": int(vs),
                "v_end": int(ve),
                "ref_en": f"{ben} {ch}:{vs}-{ve}",
                "ref_zh": f"{bzh} {ch}:{vs}-{ve}",
            })

    return {
        "group_id": int(gid),
        "slug": slug,
        "group_type": gtype,
        "is_pilot": int(is_pilot),
        "canonical_order": int(corder),
        "meta": json.loads(meta_raw) if isinstance(meta_raw, str) else (meta_raw or {}),
        "labels": labels,
        "members": members,
    }


def fetch_member_verses(conn, member: dict[str, Any], translations: tuple[str, ...] = ("web", "cut")) -> dict[str, list[dict[str, Any]]]:
    b, ch, vs, ve = member["book_no"], member["chapter"], member["v_start"], member["v_end"]
    ph = ",".join(["%s"] * len(translations))
    out: dict[str, list[dict[str, Any]]] = {t: [] for t in translations}
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT translation, verse, text
            FROM verses
            WHERE book_no=%s AND chapter=%s AND verse BETWEEN %s AND %s
              AND translation IN ({ph})
            ORDER BY translation, verse
            """,
            (b, ch, vs, ve, *translations),
        )
        for tr, v, txt in cur.fetchall():
            clean_txt = re.sub(r"\s+", " ", (txt or "").strip())
            if tr == "cut":
                clean_txt = re.sub(r"\s+", "", clean_txt)
            out[tr].append({"v": int(v), "text": clean_txt})
    return out


def fetch_member_words(conn, member: dict[str, Any]) -> list[dict[str, Any]]:
    b, ch, vs, ve = member["book_no"], member["chapter"], member["v_start"], member["v_end"]
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT w.verse, w.position, w.surface, w.lemma, w.translit, w.strong_no,
                   COALESCE(l.original, w.lemma, w.surface) AS lex_orig,
                   COALESCE(l.translit, w.translit, '') AS lex_translit,
                   COALESCE(l.definition, '') AS lex_def
            FROM words w
            LEFT JOIN lexicon l ON l.strong_no = w.strong_no
            WHERE w.book_no=%s AND w.chapter=%s AND w.verse BETWEEN %s AND %s
            ORDER BY w.verse, w.position
            """,
            (b, ch, vs, ve),
        )
        rows = []
        for v, pos, surf, lem, tr, sn, lo, ltr, ldef in cur.fetchall():
            rows.append({
                "v": int(v),
                "pos": int(pos),
                "surface": surf or "",
                "lemma": lem or "",
                "translit": ltr or tr or "",
                "strong": (sn or "").strip(),
                "orig": lo or lem or surf or "",
                "def": (ldef or "")[:90],
            })
    return rows


def compute_synoptic_diff(conn, members: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute shared vs Gospel-unique Strong's content words across parallel members."""
    member_words: dict[int, list[dict[str, Any]]] = {}
    strong_meta: dict[str, dict[str, Any]] = {}
    strong_presence: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    all_allowed_strongs: set[str] = set()
    all_allowed_origs: set[str] = set()

    for m in members:
        pid = m["passage_id"]
        ws = fetch_member_words(conn, m)
        member_words[pid] = ws
        for w in ws:
            sn = w["strong"]
            if sn:
                all_allowed_strongs.add(sn)
            for cand in (w["surface"], w["lemma"], w["orig"]):
                if cand:
                    all_allowed_origs.add(cand)
            if not sn or sn in STOP_STRONGS:
                continue
            if sn not in strong_meta:
                strong_meta[sn] = {"strong": sn, "orig": w["orig"], "translit": w["translit"], "def": w["def"]}
            if w["v"] not in strong_presence[sn][pid]:
                strong_presence[sn][pid].append(w["v"])

    ref_by_pid = {m["passage_id"]: m["ref_en"] for m in members}
    n_members = len(members)

    shared_all: list[dict[str, Any]] = []
    shared_partial: list[dict[str, Any]] = []
    unique_by_member: dict[str, list[dict[str, Any]]] = {m["ref_en"]: [] for m in members}

    for sn, pmap in strong_presence.items():
        meta = strong_meta[sn]
        entry = {
            "strong": sn,
            "orig": meta["orig"],
            "translit": meta["translit"],
            "def": meta["def"],
            "in": {ref_by_pid[pid]: sorted(vs) for pid, vs in pmap.items()},
        }
        if len(pmap) == n_members and n_members >= 2:
            shared_all.append(entry)
        elif len(pmap) >= 2:
            missing = [m["ref_en"] for m in members if m["passage_id"] not in pmap]
            entry["omitted_in"] = missing
            shared_partial.append(entry)
        else:
            only_pid = next(iter(pmap.keys()))
            unique_by_member[ref_by_pid[only_pid]].append({
                "strong": sn,
                "orig": meta["orig"],
                "translit": meta["translit"],
                "def": meta["def"],
                "verses": sorted(pmap[only_pid]),
            })

    # Rank shared by occurrence count; rank unique words by biblical rarity (strong_df asc -> sharper theological/lexical contrast)
    df_map: dict[str, int] = {}
    all_unique_sns = {x["strong"] for lst in unique_by_member.values() for x in lst}
    if all_unique_sns:
        ph = ",".join(["%s"] * len(all_unique_sns))
        with conn.cursor() as cur:
            cur.execute(f"SELECT strong_no, df FROM strong_df WHERE strong_no IN ({ph})", tuple(all_unique_sns))
            df_map = {sn: int(df or 99999) for sn, df in cur.fetchall()}

    shared_all.sort(key=lambda x: (-sum(len(v) for v in x["in"].values()), x["strong"]))
    shared_partial.sort(key=lambda x: (-len(x["in"]), -sum(len(v) for v in x["in"].values()), x["strong"]))
    for ref_k in unique_by_member:
        unique_by_member[ref_k].sort(key=lambda x: (df_map.get(x["strong"], 99999), -len(x["verses"]), x["strong"]))
        unique_by_member[ref_k] = unique_by_member[ref_k][:12]

    return {
        "diff_mode": "synoptic",
        "verse_counts": {m["ref_en"]: (m["v_end"] - m["v_start"] + 1) for m in members},
        "shared_all_members": shared_all[:16],
        "shared_partial_with_omissions": shared_partial[:14],
        "unique_content_words_by_member": unique_by_member,
        "whitelist_strongs_count": len(all_allowed_strongs),
    }


def compute_ot_in_nt_diff(conn, members: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute MT (WLC) <-> LXX <-> NT (SBLGNT) comparison, confirmed allusions, and unquoted OT verses."""
    ot_members = [m for m in members if m["book_no"] <= 39]
    nt_members = [m for m in members if m["book_no"] >= 40]

    ot_blocks = []
    lxx_token_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ot_verse_set: set[tuple[int, int, int]] = set()

    for m in ot_members:
        vmap = fetch_member_verses(conn, m, ("wlc", "lxx", "web"))
        words = fetch_member_words(conn, m)
        key_heb = []
        seen_sn: set[str] = set()
        for w in words:
            sn = w["strong"]
            if sn and sn not in STOP_STRONGS and sn not in seen_sn:
                seen_sn.add(sn)
                key_heb.append({"strong": sn, "orig": w["orig"], "translit": w["translit"], "def": w["def"], "v": w["v"]})
        for v in range(m["v_start"], m["v_end"] + 1):
            ot_verse_set.add((m["book_no"], m["chapter"], v))
        for lv in vmap.get("lxx", []):
            for tok in _GREEK_WORD_RE.findall(lv["text"]):
                norm = strip_greek_diacritics(tok)
                if len(norm) >= 4 and norm not in _GREEK_STOP_WORDS:
                    lxx_token_map[norm[:6]].append({"ref": f"{m['book_en']} {m['chapter']}:{lv['v']}", "lxx_word": tok})
        ot_blocks.append({
            "ref_en": m["ref_en"],
            "lxx_verses": vmap.get("lxx", []),
            "key_hebrew_terms": key_heb[:14],
        })

    nt_blocks = []
    lxx_nt_overlaps: list[dict[str, Any]] = []
    seen_overlap: set[tuple[str, str]] = set()

    for m in nt_members:
        vmap = fetch_member_verses(conn, m, ("sblgnt", "web"))
        words = fetch_member_words(conn, m)
        key_gk = []
        seen_sn: set[str] = set()
        for w in words:
            sn = w["strong"]
            if sn and sn not in STOP_STRONGS and sn not in seen_sn:
                seen_sn.add(sn)
                key_gk.append({"strong": sn, "orig": w["orig"], "translit": w["translit"], "def": w["def"], "v": w["v"]})
            if sn in STOP_STRONGS:
                continue
            for cand in (w["lemma"], w["surface"]):
                norm = strip_greek_diacritics(cand)
                if len(norm) >= 4 and norm not in _GREEK_STOP_WORDS and norm[:6] in lxx_token_map:
                    key_pair = (m["ref_en"], norm[:6])
                    if key_pair not in seen_overlap:
                        seen_overlap.add(key_pair)
                        # Deduplicate by OT verse ref so one repeated token doesn't inflate count
                        seen_vref: set[str] = set()
                        lxx_hits = []
                        for h in lxx_token_map[norm[:6]]:
                            if h["ref"] not in seen_vref:
                                seen_vref.add(h["ref"])
                                lxx_hits.append(h)
                            if len(lxx_hits) >= 2:
                                break
                        lxx_nt_overlaps.append({
                            "nt_ref": f"{m['book_en']} {m['chapter']}:{w['v']}",
                            "nt_word": w["orig"],
                            "strong": w["strong"],
                            "def": w["def"],
                            "lxx_matches": lxx_hits,
                        })
        nt_blocks.append({
            "ref_en": m["ref_en"],
            "key_greek_terms": key_gk[:14],
        })

    # Confirmed allusions linking these exact OT & NT members
    quoted_ot_verses: set[tuple[int, int, int]] = set()
    allusion_links: list[dict[str, Any]] = []
    if ot_members and nt_members:
        with conn.cursor() as cur:
            for om in ot_members:
                for nm in nt_members:
                    cur.execute(
                        """
                        SELECT nt_book, nt_ch, nt_v, ot_book, ot_ch, ot_v, cos, confirmed
                        FROM allusions
                        WHERE nt_book=%s AND nt_ch=%s AND nt_v BETWEEN %s AND %s
                          AND ot_book=%s AND ot_ch=%s AND ot_v BETWEEN %s AND %s
                        ORDER BY confirmed DESC, cos DESC
                        LIMIT 15
                        """,
                        (
                            nm["book_no"], nm["chapter"], nm["v_start"], nm["v_end"],
                            om["book_no"], om["chapter"], om["v_start"], om["v_end"],
                        ),
                    )
                    for nb, nc, nv, ob, oc, ov, cos_val, conf in cur.fetchall():
                        if conf == 1 or (cos_val and float(cos_val) >= 0.45):
                            quoted_ot_verses.add((int(ob), int(oc), int(ov)))
                        allusion_links.append({
                            "nt": f"{nm['book_en']} {nc}:{nv}",
                            "ot": f"{om['book_en']} {oc}:{ov}",
                            "confirmed": int(conf),
                            "cos": round(float(cos_val or 0.0), 3),
                        })

    # Detect OT verses with NO confirmed allusion (or <2 LXX-NT lexical overlaps when no confirmed links exist)
    lxx_hit_counts: dict[str, int] = defaultdict(int)
    for ov in lxx_nt_overlaps:
        for h in ov["lxx_matches"]:
            lxx_hit_counts[h["ref"]] += 1
    confirmed_ot_verses = {
        (om["book_no"], om["chapter"], int(al["ot"].split(":")[-1]))
        for al in allusion_links if al["confirmed"] == 1
        for om in ot_members if al["ot"].startswith(f"{om['book_en']} {om['chapter']}:")
    }
    unquoted_ot_verses = []
    for om in ot_members:
        for v in range(om["v_start"], om["v_end"] + 1):
            ref_str = f"{om['book_en']} {om['chapter']}:{v}"
            key = (om["book_no"], om["chapter"], v)
            if confirmed_ot_verses:
                if key not in confirmed_ot_verses and lxx_hit_counts.get(ref_str, 0) < 2:
                    unquoted_ot_verses.append(ref_str)
            elif key not in quoted_ot_verses and lxx_hit_counts.get(ref_str, 0) < 2:
                unquoted_ot_verses.append(ref_str)

    # Multi-NT divergence if >= 2 NT members quote the same OT passage (e.g. Rom 4 vs Jas 2 on Gen 15:6)
    nt_contrast = compute_synoptic_diff(conn, nt_members) if len(nt_members) >= 2 else None

    return {
        "diff_mode": "ot_in_nt",
        "ot_sources": ot_blocks,
        "nt_quoters": nt_blocks,
        "confirmed_allusion_links": allusion_links[:12],
        "lxx_to_nt_greek_overlaps": lxx_nt_overlaps[:16],
        "unquoted_or_truncated_ot_verses": unquoted_ot_verses,
        "multi_nt_contrast": (
            {
                "shared_between_nt": nt_contrast["shared_all_members"][:8],
                "unique_by_nt_author": {k: v[:8] for k, v in nt_contrast["unique_content_words_by_member"].items()},
            }
            if nt_contrast
            else None
        ),
    }


def compute_group_diff(conn, group: dict[str, Any]) -> dict[str, Any]:
    members = group["members"]
    gtype = group["group_type"]
    if gtype == "ot_in_nt" and any(m["book_no"] <= 39 for m in members) and any(m["book_no"] >= 40 for m in members):
        return compute_ot_in_nt_diff(conn, members)
    return compute_synoptic_diff(conn, members)


import json  # noqa: E402
