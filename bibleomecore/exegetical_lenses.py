"""0% GPU Deterministic Exegetical Lenses Engine (Project 165 v0.3.0 — OC3 + 《讀經的藝術》擴充).

Pre-computes 6 universal + genre-specific objective, database-grounded "microscope slides"
from bibleome MySQL (words, strong_df, lexicon, cross_refs, kg_mentions, verses) so local 35B
models receive highlighted textual structures rather than scanning blindly via prompt alone:

  Universal Slides (OC3):
    1. verb_voice_shift_table    — per-verse stem/voice/person shifts & divine-speech audit
    2. leitwort_pivot_cards      — exact DB counts + first-verse vs last-verse juxtaposition
    3. spatial_zoom_arc          — ordered places/actors/body-architectural scale trajectory
    4. rare_lexical_spotlight    — low-df rare words (from strong_df + lexicon)
    5. parallel_three_column_diff — high-vote same-testament parallel diff (Law + Synoptic Gospels)
    6. list_anomaly_detector     — structural outlier verse detector for repetitive lists/itineraries

  Genre-Specific & Book-Distilled Slides (v0.3.0, provenance: 《讀經的藝術》Fee & Stuart):
    7. descriptive_vs_imperative_ratio — detects pure descriptive narrative (Impv == 0)
    8. law_clause_syntax_lens          — apodictic vs casuistic counts + Deut covenant panel
    9. wisdom_speaker_and_frame_guard  — Job speaker authority (42:7), Proverbs maxim, Eccl 12:13-14, Song lyric
   10. psalm_form_lookup               — Psalms 1-150 form, acrostic, imprecatory, 5-book metadata
   11. prophetic_oracle_boundary_and_form_lens — messenger formulas, rib/hoy/promise/war, era, covenant sanctions
   12. acts_progression_anchor         — Luke's 6-panel progression (Acts 6:7/9:31/12:24/16:5/19:20)
   13. parable_metadata_signal         — parable detection, "Kingdom of God is like" formula flag
   14. epistle_structure_and_skew_lens — 6-element markers, peri de topic shifts, 1p/2p ratio
   15. rev_symbol_and_thlipsis_lens    — dramatic panel, self-decoded symbols, G2347 vs G3709/G2372
   16. ancient_units_and_waw_guard     — ancient currency/measure ratios + Hebrew narrative wayhi guard

Strictly read-only, zero LLM calls, 0% GPU, compact <= 350-token prompt renderer.
"""
from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from typing import Any

try:
    import pymysql
except ImportError:
    pymysql = None  # type: ignore[assignment]

from bibleomecore.env_cfg import get_db_cfg

# Ultra-high-frequency grammatical particles/prepositions excluded from Leitwort & diff noise
STOP_STRONGS: frozenset[str] = frozenset({
    # Hebrew function words
    "H853", "H834", "H3588", "H3808", "H5921", "H413", "H4480", "H3605",
    "H2088", "H1931", "H1992", "H1961", "H518", "H1571", "H3651", "H6258",
    "H3541", "H8033", "H5704", "H996", "H5973", "H854", "H6440", "H310",
    "H2009", "H2005", "H408", "H369", "H1115", "H3282", "H4616", "H8478",
    "H1121", "H589", "H859", "H587", "H4310", "H4100", "H2063", "H428",
    # Greek function words
    "G3588", "G2532", "G1161", "G1722", "G1519", "G1537", "G1909", "G4314",
    "G846", "G3754", "G3756", "G3361", "G1063", "G3767", "G235", "G5613",
    "G1510", "G3739", "G5100", "G3778", "G1473", "G4771", "G1487", "G2443",
})

DIVINE_STRONGS: frozenset[str] = frozenset({"H3068", "H430", "H410", "H136", "H7706", "G2316", "G2962"})
SPEECH_STRONGS: frozenset[str] = frozenset({"H559", "H1696", "H7121", "H6680", "G3004", "G2980", "G2036"})

# Cosmic / body / architectural scale anchors for spatial_zoom_arc
SCALE_ANCHORS: dict[str, tuple[str, str]] = {
    "H8064": ("cosmic", "天/heaven"),
    "H776": ("cosmic/land", "地/earth-land"),
    "H3220": ("geo", "海/sea"),
    "H4057": ("geo", "曠野/wilderness"),
    "H4264": ("camp", "營/camp"),
    "H168": ("sacred", "帳幕/tent"),
    "H5892": ("civic", "城/city"),
    "H8179": ("civic", "城門/gate"),
    "H1004": ("domestic", "家/house"),
    "H4201": ("domestic", "門框/doorpost"),
    "H1870": ("path", "路/way"),
    "H3027": ("body", "手/hand"),
    "H5869": ("body", "眼/eye"),
    "H3824": ("inner", "心/heart"),
    "H3820": ("inner", "心/heart"),
    "H5315": ("inner", "魂/soul"),
    "H6310": ("body", "口/mouth"),
}

_HEB_STEM = {
    "q": "Qal", "N": "Niphal(pass/refl)", "p": "Piel(intens)", "P": "Pual(pass)",
    "h": "Hiphil(caus)", "H": "Hophal(caus-pass)", "t": "Hithpael(refl)",
    "o": "Polel", "O": "Polal", "r": "Hithpolel",
}
_HEB_CONJ = {
    "p": "Perf", "q": "Weqatal", "i": "Impf", "w": "Wayyiqtol",
    "v": "Impv", "r": "Part", "s": "PassPart", "a": "InfAbs", "c": "InfConst",
}
_GRK_VOICE = {"A": "Act", "M": "Mid", "P": "Pass", "E": "Mid/Pass", "D": "MidDep", "O": "PassDep"}
_GRK_MOOD = {"I": "Ind", "S": "Subj", "O": "Opt", "M": "Impv", "N": "Inf", "P": "Part"}

# ── Static Canonical Lookup Tables (0% GPU, Provenance: 《讀經的藝術》) ──

# Job speaker chapters (Ch.12)
JOB_REFUTED_COMFORTERS: dict[int, str] = {
    4: "Eliphaz", 5: "Eliphaz", 15: "Eliphaz", 22: "Eliphaz",
    8: "Bildad", 18: "Bildad", 25: "Bildad",
    11: "Zophar", 20: "Zophar",
}
JOB_ELIHU_CHAPTERS: frozenset[int] = frozenset({32, 33, 34, 35, 36, 37})
JOB_YHWH_CHAPTERS: frozenset[int] = frozenset({38, 39, 40, 41})

# Psalms metadata sets (Ch.11 — classic form-critical classifications, noted as traditional/scholarly)
PSALM_IMPRECATORY: frozenset[int] = frozenset({3, 5, 10, 17, 35, 52, 55, 58, 59, 69, 79, 83, 94, 109, 137, 139, 140})
PSALM_ACROSTIC: frozenset[int] = frozenset({9, 10, 25, 34, 37, 111, 112, 119, 145})
PSALM_ROYAL_ENTHRONEMENT: frozenset[int] = frozenset({2, 18, 20, 21, 45, 47, 72, 89, 93, 95, 96, 97, 98, 99, 101, 110, 132, 144})
PSALM_SALVATION_HISTORY: frozenset[int] = frozenset({78, 105, 106, 135, 136})
PSALM_WISDOM: frozenset[int] = frozenset({1, 19, 36, 37, 49, 73, 112, 127, 128, 133})
PSALM_TRUST: frozenset[int] = frozenset({11, 16, 23, 27, 62, 63, 91, 121, 125, 131})
PSALM_THANKSGIVING: frozenset[int] = frozenset({18, 30, 32, 34, 40, 65, 66, 67, 75, 92, 107, 116, 118, 124, 129, 138})
PSALM_HYMN: frozenset[int] = frozenset({8, 19, 29, 33, 66, 100, 103, 104, 111, 113, 114, 117, 135, 136, 145, 146, 147, 148, 149, 150})
PSALM_LAMENT_COMMUNAL: frozenset[int] = frozenset({12, 44, 58, 60, 74, 79, 80, 83, 85, 90, 94, 123, 126, 137})

# Prophetic book historical era labels (Ch.10)
PROPHET_ERA_MAP: dict[int, str] = {
    23: "Assyrian/Babylonian/Restoration horizon (8th-6th c. BCE)",
    24: "Late Judah / Babylonian Crisis & Fall of Jerusalem (627-586 BCE)",
    25: "Post-586 BCE Destruction of Jerusalem Lament",
    26: "Babylonian Exile (593-571 BCE)",
    27: "Babylonian-Persian Exile / Apocalyptic Court & Visions",
    28: "Northern Kingdom Pre-722 BCE (Assyrian Threat)",
    29: "Judah Covenant Crisis / Day of the LORD",
    30: "Northern Kingdom Prosperity Pre-722 BCE (Assyrian Threat)",
    31: "Post-586 BCE Edom Oracle",
    32: "Assyrian Era Narrative-Prophetic Satire (Nineveh)",
    33: "8th c. BCE Judah & Samaria (Assyrian Crisis)",
    34: "Pre-612 BCE Fall of Nineveh Oracle",
    35: "Late 7th c. BCE Rising Babylon Crisis",
    36: "Josiah Era Pre-586 BCE Judah",
    37: "Post-Exilic Second Temple Rebuilding (520 BCE)",
    38: "Post-Exilic Restoration & Night Visions (520-518 BCE)",
    39: "Post-Exilic Persian Period Judah (5th c. BCE)",
}

# Canonical major Gospel parable ranges (book_no, ch, v_start, v_end, label) (Ch.8)
GOSPEL_PARABLE_RANGES: tuple[tuple[int, int, int, int, str], ...] = (
    (40, 13, 1, 52, "Kingdom Parables Discourse"),
    (40, 18, 10, 35, "Lost Sheep / Unforgiving Servant"),
    (40, 20, 1, 16, "Workers in the Vineyard"),
    (40, 21, 28, 46, "Two Sons / Wicked Tenants"),
    (40, 22, 1, 14, "Wedding Banquet"),
    (40, 25, 1, 30, "Ten Virgins / Talents"),
    (41, 4, 1, 34, "Sower / Growing Seed / Mustard Seed"),
    (41, 12, 1, 12, "Wicked Tenants"),
    (42, 7, 40, 43, "Two Debtors"),
    (42, 10, 25, 37, "Good Samaritan"),
    (42, 12, 13, 21, "Rich Fool"),
    (42, 13, 6, 9, "Barren Fig Tree"),
    (42, 13, 18, 21, "Mustard Seed & Yeast"),
    (42, 14, 7, 24, "Great Banquet"),
    (42, 15, 1, 32, "Lost Sheep / Coin / Two Sons"),
    (42, 16, 1, 31, "Shrewd Manager / Rich Man & Lazarus"),
    (42, 18, 1, 14, "Persistent Widow / Pharisee & Tax Collector"),
    (42, 19, 11, 27, "Ten Minas"),
)

# Ancient weights/measures/currency ratio anchors (Ch.2)
ANCIENT_UNIT_STRONGS: dict[str, str] = {
    "H3603": "talent (~34 kg / huge royal sum)",
    "H8255": "shekel (~11.4 g standard weight)",
    "H374": "ephah (~22 L dry measure; 1/10 homer)",
    "H2563": "homer (~220 L = 10 ephahs)",
    "H1324": "bath (~22 L liquid; 1/10 homer)",
    "H6016": "omer (~2.2 L = 1/10 ephah)",
    "G1220": "denarius (~1 day's laborer wage)",
    "G5007": "talent (~6,000 denarii ≈ 15-20 years' wages)",
    "G3414": "mina (~100 denarii ≈ 3-4 months' wages)",
    "G1406": "drachma (~1 day's wage)",
}

# Prophetic covenant sanction / Decalogue cluster roots (Ch.10)
DECALOGUE_SANCTION_STRONGS: dict[str, str] = {
    "H7523": "murder", "H5003": "adultery", "H1589": "steal",
    "H8267": "falsehood", "H423": "curse/oath", "H7379": "lawsuit(rib)",
    "H1945": "woe(hoy)", "H7782": "shofar(war-alarm)", "H1285": "covenant",
}

# Revelation self-decoded symbols (Ch.13)
REV_SELF_DECODED: tuple[tuple[set[str], str], ...] = (
    ({"G3087", "G792"}, "Rev 1:20: lampstands=7 churches, stars=angels of 7 churches"),
    ({"G1404", "G3789"}, "Rev 12:9: great dragon/ancient serpent=Satan"),
    ({"G2776", "G3735"}, "Rev 17:9: 7 heads=7 hills & 7 kings"),
    ({"G4204", "G4172"}, "Rev 17:18: woman=great city ruling over kings of earth"),
    ({"G5204"}, "Rev 17:15: waters=peoples/multitudes/nations/languages"),
)


def _norm_strong(st: str | None) -> str:
    m = re.fullmatch(r"([HGhg])0*(\d+)", (st or "").strip())
    return f"{m.group(1).upper()}{int(m.group(2))}" if m else (st or "").strip().upper()


def _short_gloss(defn: str | None, max_len: int = 42) -> str:
    if not defn:
        return ""
    s = re.sub(r"\s+", " ", defn).strip()
    m = re.search(r"1\)\s*([^;]+)", s)
    if m:
        s = m.group(1).strip()
    else:
        s = s.split(";")[0].strip()
    return s[:max_len]


def _parse_verb_morph(source: str, morph: str) -> dict[str, Any] | None:
    if not morph:
        return None
    if source == "wlc":
        parts = morph.split("/")
        vpart = next((p for p in parts if p.startswith(("HV", "V"))), None)
        if not vpart:
            return None
        core = vpart[2:] if vpart.startswith("HV") else vpart[1:]
        if len(core) < 2:
            return None
        stem = _HEB_STEM.get(core[0], core[0])
        conj = _HEB_CONJ.get(core[1], core[1])
        pgn = core[2:] if len(core) > 2 else ""
        return {"stem": stem, "conj": conj, "pgn": pgn, "non_default": core[0] in ("N", "P", "h", "H", "t")}
    if morph.startswith("V-"):
        segs = morph.split("-")
        code = segs[1] if len(segs) > 1 else ""
        pgn = segs[2] if len(segs) > 2 else ""
        if len(code) >= 3:
            voice = _GRK_VOICE.get(code[1], code[1])
            mood = _GRK_MOOD.get(code[2], code[2])
            return {"stem": voice, "conj": mood, "pgn": pgn, "non_default": code[1] in ("M", "P", "E")}
    return None


def _compute_genre_lenses(
    b: int,
    c: int,
    vs: int,
    ve: int,
    by_verse_words: dict[int, list[dict[str, Any]]],
    all_strongs: set[str],
    total_verbs: int,
    impv_count: int,
    df_map: dict[str, int] | None = None,
    lex_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compute 0% GPU genre-specific microscope signals distilled from 《讀經的藝術》."""
    gl: dict[str, Any] = {}

    # 7. Descriptive vs Imperative ratio (Ch.5-6)
    is_narrative_book = b in (1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 44)
    gl["descriptive_vs_imperative"] = {
        "total_verbs": total_verbs,
        "imperative_count": impv_count,
        "pure_descriptive_narrative": bool(is_narrative_book and total_verbs >= 3 and impv_count == 0),
    }

    # 8. Law clause syntax lens (Ch.9: Apodictic vs Casuistic + Deut covenant panel)
    if b in (2, 3, 4, 5):
        casuistic_v: list[int] = []
        apodictic_v: list[int] = []
        p2s = p2p = p3 = 0
        for vno in range(vs, ve + 1):
            wlist = by_verse_words.get(vno, [])
            v_sts = [w["strong"] for w in wlist]
            if any(st in ("H3588", "H518") for st in v_sts[:4]):
                casuistic_v.append(vno)
            has_lo = "H3808" in v_sts or "H408" in v_sts
            has_impv_or_2p_impf = False
            for w in wlist:
                vm = _parse_verb_morph(w["source"], w["morph"])
                if not vm:
                    continue
                if vm["pgn"].startswith("2") and "s" in vm["pgn"]:
                    p2s += 1
                elif vm["pgn"].startswith("2") and "p" in vm["pgn"]:
                    p2p += 1
                elif vm["pgn"].startswith("3"):
                    p3 += 1
                if vm["conj"] == "Impv" or (has_lo and vm["conj"] == "Impf" and vm["pgn"].startswith("2")):
                    has_impv_or_2p_impf = True
            if has_impv_or_2p_impf:
                apodictic_v.append(vno)
        deut_panel = None
        if b == 5:
            if c <= 4:
                deut_panel = "Covenant Preamble & Historical Prologue (Deut 1-4)"
            elif c <= 11:
                deut_panel = "Core Covenant Stipulations & Heart Loyalty (Deut 5-11)"
            elif c <= 26:
                deut_panel = "Detailed Paradigmatic Case & Cultic Stipulations (Deut 12-26)"
            elif c <= 30:
                deut_panel = "Covenant Blessings, Curses & Renewal Oath (Deut 27-30)"
            else:
                deut_panel = "Covenant Deposition, Witnesses & Succession (Deut 31-34)"
        gl["law_clause_syntax_lens"] = {
            "casuistic_candidate_verses": casuistic_v[:6],
            "apodictic_candidate_verses": apodictic_v[:6],
            "verb_person_counts": {"2ms": p2s, "2mp": p2p, "3p": p3},
            "covenant_panel": deut_panel,
        }

    # 9. Wisdom speaker & frame guard (Ch.12)
    if b == 18:  # Job
        if c in JOB_REFUTED_COMFORTERS:
            spk = JOB_REFUTED_COMFORTERS[c]
            gl["wisdom_speaker_and_frame_guard"] = {
                "subgenre": "job_dialogue",
                "speaker": spk,
                "authority_status": "REFUTED_COMFORTER",
                "warning": f"Speaker={spk} (Job 42:7 explicitly rebukes the three friends' claims — NEVER cite as endorsed divine truth!)",
            }
        elif c in JOB_ELIHU_CHAPTERS:
            gl["wisdom_speaker_and_frame_guard"] = {
                "subgenre": "job_dialogue",
                "speaker": "Elihu",
                "authority_status": "DISPUTED_INTERLOCUTOR",
                "warning": "Speaker=Elihu (unmentioned in Job 42:7; traditions divide on whether he prepares YHWH's speech or echoes the friends — steelman both).",
            }
        elif c in JOB_YHWH_CHAPTERS and not (c == 40 and vs <= 5 and ve <= 5):
            gl["wisdom_speaker_and_frame_guard"] = {
                "subgenre": "job_theophany",
                "speaker": "YHWH",
                "authority_status": "DIVINE_SPEECH",
            }
        else:
            gl["wisdom_speaker_and_frame_guard"] = {
                "subgenre": "job_frame_or_lament",
                "speaker": "Narrator/Job",
                "authority_status": "NARRATIVE_OR_LAMENT",
            }
    elif b == 20:  # Proverbs
        gl["wisdom_speaker_and_frame_guard"] = {
            "subgenre": "proverb_maxim",
            "warning": "Proverbs are memorable prudential maxims/principles (meshallim), NOT unconditional legal guarantees; translate ancient cultural vehicles.",
        }
    elif b == 21:  # Ecclesiastes
        has_hebel = "H1892" in all_strongs
        has_sun = "H8121" in all_strongs
        gl["wisdom_speaker_and_frame_guard"] = {
            "subgenre": "ecclesiastes_reflection",
            "has_hebel_H1892": has_hebel,
            "has_sun_H8121": has_sun,
            "warning": "Read finite 'under the sun' observations in tension with whole-book frame & epilogue (Eccl 12:13-14); do not isolate cynical verses.",
        }
    elif b == 22:  # Song of Songs
        gl["wisdom_speaker_and_frame_guard"] = {
            "subgenre": "song_marital_lyric",
            "warning": "Read impressionistic ANE love hyperbole at its primary marital-lyric level first; place canonical/allegorical traditions in `tensions` without totality transfer.",
        }

    # 10. Psalms static form lookup (Ch.11)
    if b == 19:
        forms = []
        if c in PSALM_HYMN:
            forms.append("Hymn/Praise")
        if c in PSALM_THANKSGIVING:
            forms.append("Thanksgiving(5-part)")
        if c in PSALM_ROYAL_ENTHRONEMENT:
            forms.append("Royal/Enthronement")
        if c in PSALM_SALVATION_HISTORY:
            forms.append("Salvation-History")
        if c in PSALM_WISDOM:
            forms.append("Wisdom")
        if c in PSALM_TRUST:
            forms.append("Trust")
        if c in PSALM_LAMENT_COMMUNAL:
            forms.append("Communal-Lament(6-part)")
        if not forms:
            forms.append("Individual-Lament/Prayer(6-part)")
        ps_book = (
            "Book I (1-41)" if c <= 41 else
            "Book II (42-72)" if c <= 72 else
            "Book III (73-89)" if c <= 89 else
            "Book IV (90-106)" if c <= 106 else
            "Book V (107-150)"
        )
        gl["psalm_form_lookup"] = {
            "psalm_book": ps_book,
            "classic_forms": forms,
            "is_acrostic": c in PSALM_ACROSTIC,
            "has_imprecatory_elements": c in PSALM_IMPRECATORY,
        }

    # 11. Prophetic oracle boundary & form lens (Ch.10)
    if 23 <= b <= 39:
        messenger_v = []
        form_hits = []
        sanction_hits = [f"{st}({lbl})" for st, lbl in DECALOGUE_SANCTION_STRONGS.items() if st in all_strongs]
        for vno in range(vs, ve + 1):
            v_sts = {w["strong"] for w in by_verse_words.get(vno, [])}
            if "H5002" in v_sts or ("H3541" in v_sts and "H559" in v_sts):
                messenger_v.append(vno)
        if "H7379" in all_strongs:
            form_hits.append("Covenant-Lawsuit(rib)")
        if "H1945" in all_strongs:
            form_hits.append("Woe-Oracle(hoy)")
        if "H7782" in all_strongs:
            form_hits.append("War-Alarm-Oracle")
        if "H3117" in all_strongs and "H1931" in all_strongs:
            form_hits.append("Promise/Day-of-LORD('in that day')")
        gl["prophetic_oracle_boundary_and_form_lens"] = {
            "historical_era": PROPHET_ERA_MAP.get(b, "OT Prophetic Horizon"),
            "messenger_formula_verses": messenger_v[:5],
            "multi_oracle_boundary_alert": len(messenger_v) >= 2,
            "speech_form_signals": form_hits,
            "covenant_sanction_roots": sanction_hits[:5],
        }

    # 12. Acts 6-panel progression anchor (Ch.6)
    if b == 44:
        if (c, vs) <= (6, 7):
            panel = "Panel 1 (Acts 1:1-6:7): Jerusalem Jewish Church Core"
        elif (c, vs) <= (9, 31):
            panel = "Panel 2 (Acts 6:8-9:31): Hellenist Expansion to Judea & Samaria"
        elif (c, vs) <= (12, 24):
            panel = "Panel 3 (Acts 9:32-12:24): First Gentile Breakthrough & Antioch"
        elif (c, vs) <= (16, 5):
            panel = "Panel 4 (Acts 12:25-16:5): Asia Minor Mission & Jerusalem Council"
        elif (c, vs) <= (19, 20):
            panel = "Panel 5 (Acts 16:6-19:20): Aegean & European Mission"
        else:
            panel = "Panel 6 (Acts 19:21-28:31): Witness to Rome"
        gl["acts_progression_anchor"] = {
            "luke_panel": panel,
            "note": "Ask 'Why did Luke place this turning point here?' Separate primary authorial intent from incidental historical detail.",
        }

    # 13. Gospel parable metadata signal (Ch.7-8)
    if 40 <= b <= 43:
        matched_parable = None
        for pb, pc, pvs, pve, plbl in GOSPEL_PARABLE_RANGES:
            if b == pb and c == pc and not (ve < pvs or vs > pve):
                matched_parable = plbl
                break
        has_parable_word = "G3850" in all_strongs
        has_kingdom_like = ("G932" in all_strongs) and bool({"G3664", "G3666"} & all_strongs)
        is_parable = bool(matched_parable or has_parable_word or has_kingdom_like)
        has_mark_euthys = (b == 41 and "G2112" in all_strongs)
        gl["parable_metadata_signal"] = {
            "is_parable": is_parable,
            "parable_label": matched_parable or ("Parable marker G3850" if has_parable_word else None),
            "kingdom_is_like_formula": has_kingdom_like,
            "mark_euthys_G2112": has_mark_euthys,
        }

    # 14. Epistle structure & occasion cues (Ch.3)
    if 45 <= b <= 65:
        has_peri_de = ("G4012" in all_strongs and "G1161" in all_strongs)
        has_vocative_brothers = "G80" in all_strongs
        p1 = p2 = 0
        for vno in range(vs, ve + 1):
            for w in by_verse_words.get(vno, []):
                if w["strong"] in ("G1473", "G2249"):
                    p1 += 1
                elif w["strong"] in ("G4771", "G5210"):
                    p2 += 1
        gl["epistle_structure_and_skew_lens"] = {
            "is_opening_chapter": c == 1 and vs <= 10,
            "has_peri_de_topic_shift": has_peri_de,
            "has_brothers_vocative_G80": has_vocative_brothers,
            "pronoun_1p_vs_2p": f"1p={p1}/2p={p2}",
        }

    # 15. Revelation hybrid-genre, self-decoded symbols & thlipsis vs orge (Ch.13)
    if b == 66:
        rev_panel = (
            "Act 1 (Rev 1-3): Seven Churches Epistle & Christ Vision" if c <= 3 else
            "Act 2 (Rev 4-5): Heavenly Throne Room & Lamb" if c <= 5 else
            "Act 3 (Rev 6-8:1): Seven Seals & Chapter 7 Interlude" if c <= 7 or (c == 8 and vs == 1) else
            "Act 4 (Rev 8:2-11:19): Seven Trumpets & Ch.10-11 Interlude" if c <= 11 else
            "Act 5 (Rev 12-14): Cosmic Conflict Core (Woman, Dragon, Beasts, Lamb)" if c <= 14 else
            "Act 6 (Rev 15-16): Seven Bowls of Final Judgment" if c <= 16 else
            "Act 7 (Rev 17-19:10): Babylon the Great & Fall Lament" if c <= 18 or (c == 19 and ve <= 10) else
            "Act 8 (Rev 19:11-22:21): Final Victory & New Jerusalem"
        )
        decoded_hits = [note for req_set, note in REV_SELF_DECODED if req_set & all_strongs]
        gl["rev_symbol_and_thlipsis_lens"] = {
            "dramatic_panel": rev_panel,
            "self_decoded_anchors": decoded_hits[:3],
            "has_thlipsis_G2347_or_witness_G3141": bool({"G2347", "G3141"} & all_strongs),
            "has_wrath_G3709_G2372": bool({"G3709", "G2372"} & all_strongs),
        }

    # 16. Ancient weights/currency ratio + Hebrew wayhi narrative transition guard (Ch.2)
    unit_hits = [f"{st}:{desc}" for st, desc in ANCIENT_UNIT_STRONGS.items() if st in all_strongs]
    wayhi_v = []
    if b <= 39:
        for vno in range(vs, ve + 1):
            wlist = by_verse_words.get(vno, [])[:2]
            if any(w["strong"] == "H1961" and "w" in w["morph"] for w in wlist):
                wayhi_v.append(vno)
    if unit_hits or wayhi_v:
        gl["ancient_units_and_waw_guard"] = {
            "ancient_units": unit_hits[:3],
            "hebrew_wayhi_transition_verses": wayhi_v[:4],
        }

    # 17. Precision Exegetical Trap Signals (v0.4.0, Provenance: Cheung Cheung-chi, What Does It Say)
    bias_notes: list[str] = []
    if "H5315" in all_strongs and ("H7725" in all_strongs or b == 19):
        bias_notes.append("H5315(nephesh=whole life/person, NOT disembodied Greek soul; check chain-mistranslation with H7725 shub)")
    if b == 19 and c == 46 and "H7503" in all_strongs:
        bias_notes.append("H7503(raphah=drop weapons/cease striving, NOT soft devotional rest; check unstated plural imperative addressee)")
    if "G509" in all_strongs and b == 43:
        bias_notes.append("G509(anothen=deliberate double-entendre 'again' AND 'from above'; preserve both poles)")
    if b == 43 and c == 2 and "G1453" in all_strongs:
        bias_notes.append("G1453(egeiro=deliberate double-entendre 'rebuild' AND 'raise from dead')")
    if b == 43 and c == 4 and "G4151" in all_strongs and "G225" in all_strongs:
        bias_notes.append("G4151+G225(en pneumati kai aletheia: single-preposition hendiadys candidate; check John's intra-book usage of pneuma)")
    if b == 2 and c == 3 and "H1961" in all_strongs:
        bias_notes.append("Exod 3:14 H1961(hayah dynamic covenantal presence vs LXX ho on static ontology — steelman both)")
    if b == 20 and c == 10 and "H6089" in all_strongs:
        bias_notes.append("Prov 10:22 H6089(etseb=toil/pain; verify feminine antecedent berakah & dual subject/object syntax)")
    if ("H6918" in all_strongs or "H6942" in all_strongs) and b == 3:
        bias_notes.append("qadosh(consecrated/set-apart) != tahor(ritually clean); observe interleaved domestic/social/cultic ethics")
    if "H8392" in all_strongs:
        bias_notes.append("Rare cross-book lemma H8392(tebah) links ONLY Noah's ark (Gen 6-9) and Moses' basket (Exod 2)")
    if b == 23 and c == 45 and "H7451" in all_strongs:
        bias_notes.append("Isa 45:7 H7451(ra spans disaster/calamity AND moral evil — do not smooth away bipolar sovereignty tension)")

    corp_notes: list[str] = []
    has_2pl = bool({"G5210", "G5216", "G5213"} & all_strongs)
    has_corp_marker = bool({"G240", "G4983", "G1577"} & all_strongs)
    has_indiv_risk = bool({"G1515", "G1381", "G3485"} & all_strongs)
    if b >= 45 and has_2pl and (has_corp_marker or has_indiv_risk):
        corp_notes.append("2nd-person plural corporate frame (do NOT shrink communal arbitration/order into private inner feeling)")
    if (b, c) in ((46, 6), (46, 8), (46, 10)):
        corp_notes.append("Recognized Corinthian unquoted-slogan chapter (check contradiction + 'but' qualifier + paired rebuttal)")
    if (b, c) in ((42, 15), (47, 6), (47, 7), (46, 11), (50, 3), (51, 3), (19, 42), (19, 43), (19, 90)):
        corp_notes.append("High-risk liturgical/memory-verse truncation or cross-chapter seam — bracket from both sides & check polarity")

    neg_cnt = sum(
        1 for vno in range(vs, ve + 1)
        for w in by_verse_words.get(vno, [])
        if w["strong"] in ("G3756", "G3361", "H3808")
    )
    macro_notes: list[str] = []
    if neg_cnt >= 6 and (ve - vs + 1) <= 10:
        macro_notes.append(f"High-density negation cluster ({neg_cnt} negations -> check negative mirror of audience flaws)")
    if (b == 1 and c == 1) or (b == 2 and 25 <= c <= 40) or (b == 19 and c == 90) or (b == 46 and c == 13):
        macro_notes.append("Macro-structure anchor (check chiasm center pivot, A-B-A' sandwich polarity, or Creation microcosm echo)")

    realia_notes: list[str] = []
    if b == 66 and c == 3 and vs <= 20 and ve >= 14:
        realia_notes.append("Laodicea realia: Hierapolis hot springs + Colossae cold water + lukewarm mineral pipe (anti-'half-hearted' cliché) + church addressee")
    if b == 11 and c == 19:
        realia_notes.append("1 Kgs 19 ANE theophany baseline (wind/quake/fire) vs Baal storm-god polemic (sheer silence = polemical reversal, not universal formula)")
    if "H8577" in all_strongs:
        realia_notes.append("H8577(tannin=chaos sea-monster/dragon motif, check Creation vs De-creation framing)")
    if b == 4 and c == 20 and vs <= 13:
        realia_notes.append("Num 20 book-cycle pattern-break audit (prior Num 11-17 rebellions drew judgment; here YHWH commands mercy without judgment)")

    term_notes: list[str] = []
    if "G166" in all_strongs and "G2222" in all_strongs:
        term_notes.append("zoe aionios(eternal life): prioritize author's self-definition verses & qualitative/relational + duration dual axis")
    if "G2078" in all_strongs and "G2250" in all_strongs:
        term_notes.append("Last days: anchor via nearby deictics/imperatives; distinguish eschatos/telos/last day")
    if "H7676" in all_strongs:
        term_notes.append("Sabbath institution: trace Creation shalom prototype + canonical prohibited vs permitted/obligated matrix")
    if (b == 40 and c == 1 and vs <= 23 <= ve) or (b == 23 and c == 7 and vs <= 16 and ve >= 14) or (b == 1 and c == 4):
        term_notes.append("OT-NT horizon guard: keep OT immediate timeline & deliberate silences prior to NT pattern-reapplication")

    meta_notes: list[str] = []
    if "H5162" in all_strongs:
        meta_notes.append("H5162(nacham divine relenting/repentance): preserve canonical tension — steelman classical anthropopathism & relational responsiveness")
    if (b, c) in ((55, 3), (1, 1), (1, 22), (7, 13), (7, 14), (7, 15), (7, 16), (19, 82), (23, 45), (2, 15), (2, 20)):
        meta_notes.append("Meta-theology & dual-track guard: separate native problem domain from later systematic debates; track divine initiative vs human accountability separately")

    gl["bb004_precision_signals"] = {
        "has_translation_bias_or_pun": bool(bias_notes),
        "has_corporate_or_truncation_signal": bool(corp_notes),
        "has_macro_structure_or_negation_signal": bool(macro_notes),
        "has_realia_polemic_or_cycle_signal": bool(realia_notes),
        "has_theological_term_or_ot_citation": bool(term_notes),
        "has_meta_theology_tension": bool(meta_notes),
        "notes": (bias_notes + corp_notes + macro_notes + realia_notes + term_notes + meta_notes)[:3],
    }

    # 18. Inductive OIPA / Multi-Method Signals (v0.5.0, Provenance: BB001/BB003/BB005)
    ind_notes: list[str] = []
    has_cond_particle = bool({"H518", "H3588", "G1487", "G1437"} & all_strongs)
    is_discourse_book = b in (3, 5, 20, 21, 23, 24, 26, 28, 29, 30, 33, 39) or (45 <= b <= 65)
    has_discourse_syntax = bool(is_discourse_book and has_cond_particle and (ve - vs + 1) >= 4)
    if has_discourse_syntax:
        ind_notes.append("Discourse+Conditional syntax detected: strip modifiers to Head Word & check contrapositive/condition sufficiency")

    # Homonym / multi-emotion narrative signal (Zechariah, Judas, Mary, James, Simon/Peter)
    HOMONYM_STRONGS = {"H2148", "G2197", "H3063", "G2455", "G3137", "G2385", "G4613"}
    EMOTION_STRONGS = {"H2734", "H8055", "H3372", "H6087", "H1058", "G5463", "G5399", "G3709", "G3076", "G2799"}
    has_char_emo = bool((not is_discourse_book) and bool((HOMONYM_STRONGS | EMOTION_STRONGS) & all_strongs))
    if HOMONYM_STRONGS & all_strongs:
        ind_notes.append("High-collision biblical name present: verify entity disambiguation & speaker-source reputation")

    has_cond_promise = bool(has_cond_particle and bool({"H1288", "H2421", "H7965", "G1860", "G4982"} & all_strongs))
    if has_cond_promise:
        ind_notes.append("Conditional promise/blessing syntax: audit prerequisite conditions before abstracting mid-level principle")

    gl["inductive_oipa_signals"] = {
        "track": "discourse" if is_discourse_book else "narrative",
        "has_discourse_syntax_or_conditional": has_discourse_syntax,
        "has_character_or_emotion_signal": has_char_emo,
        "has_principle_or_promise_signal": has_cond_promise,
        "has_oi_purity_or_q_signal": bool((ve - vs + 1) >= 6),
        "notes": ind_notes[:2],
    }

    # 19. Canonical Paratext, Poetic Mimetics, Ultra-Rare & Epistolary Pragmatics (v0.6.0, Provenance: BE008/BE015)
    df_map = df_map or {}
    lex_map = lex_map or {}
    cp_notes: list[str] = []

    dual_canon_books = {6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 25, 27} | set(range(28, 40))
    psalm_dox_chapters = {41, 72, 89, 106}
    has_dual_canon = bool(
        (b == 19 and c in psalm_dox_chapters and ve >= 12)
        or (b in dual_canon_books and c == 1 and vs <= 5)
    )
    if b == 19 and c in psalm_dox_chapters and ve >= 12:
        cp_notes.append(f"Ps {c} closes a Psalter Book with a macro doxology — separate book-closing doxology from single-psalm body")
    elif has_dual_canon:
        cp_notes.append("MT vs LXX canonical placement diverges for this book — compare Hebrew Tanakh neighborhood & unified-scroll frame")

    has_internal_seam = bool(
        ("H8435" in all_strongs and b == 1)
        or (b, c) in {(1, 1), (1, 2), (10, 24), (11, 1), (11, 22), (12, 1), (42, 24), (44, 1), (43, 3)}
        or (b, c) in {(5, 28), (5, 29), (5, 30), (6, 23), (6, 24), (9, 12), (11, 8), (12, 17)}
        or (b == 40 and c in (7, 10, 13, 18, 26))
        or (b == 44 and c in (2, 5, 6, 9, 16, 19))
    )
    if "H8435" in all_strongs and b == 1:
        cp_notes.append("Genesis toledot header (H8435) present — verify forward-looking native structural seam")

    acrostic_pairs = {
        (19, 9), (19, 10), (19, 25), (19, 34), (19, 37), (19, 111), (19, 112), (19, 119), (19, 145),
        (20, 31), (25, 1), (25, 2), (25, 3), (25, 4), (34, 1),
    }
    has_word_order_acrostic = bool((b, c) in acrostic_pairs or (b, c) in {(19, 13), (19, 23), (19, 137)})
    if (b, c) in acrostic_pairs:
        cp_notes.append("Acrostic poem detected — check alphabetic line-constraint vs logical jump and heightened density")
    elif (b, c) in {(19, 23), (19, 137)}:
        cp_notes.append("Check Hebrew word-order suspense (avoid spoiler fronting) and deliberate broken syntax/aposiopesis mimetics")

    ultra_rare = sorted(
        [(st, df_map[st]) for st in all_strongs if st not in STOP_STRONGS and 1 <= df_map.get(st, 9999) <= 3],
        key=lambda x: (x[1], x[0]),
    )[:3]
    has_ultra_rare_speaking = bool(ultra_rare or b == 8 or (b == 1 and c <= 3) or (b == 30 and c in (1, 7)))
    if ultra_rare:
        ur_str = ", ".join(f"{st}(df={d}{'/HAPAX' if d == 1 else ''}:{lex_map.get(st,'')[:16]})" for st, d in ultra_rare)
        cp_notes.append(f"Ultra-rare/hapax lemma(s): {ur_str} — check exhaustive canonical occurrences & cognate limits")
    elif b == 8:
        cp_notes.append("Ruth speaking-names/toponyms (Elimelech, Bethlehem, Naomi/Mara) — audit standard-etymology irony")

    has_entrapment_series = bool(
        (b == 30 and c in (1, 2, 3, 7, 8, 9))
        or (b, c) in {(10, 12), (45, 1), (45, 2)}
        or (b == 2 and 7 <= c <= 12)
        or (b == 66 and c in (6, 7, 8, 9, 15, 16))
    )
    if b == 30 and c in (7, 8, 9):
        cp_notes.append("Amos 7-9 vision series: track dual curve of escalating judgment vs contracting mediator intercession")

    has_action_two_horizon = bool(
        (b == 43 and c in (2, 4, 5, 6, 8, 9, 11, 12, 13))
        or (b == 41 and c in (1, 4, 8, 9))
    )
    if b == 43 and c in (2, 6, 8, 9, 12, 13):
        cp_notes.append("John sign+discourse / retrospective horizon: pair deed with flanking exposition & separate event-time vs composition-time")

    has_ep_paratext_hymn = bool(
        (45 <= b <= 65 and (c == 1 and vs <= 10))
        or (b, c) in {(50, 2), (51, 1), (51, 2), (51, 4), (54, 1), (54, 3), (55, 2), (57, 1), (58, 1), (48, 6), (45, 16)}
    )
    if (b, c) in {(50, 2), (51, 1), (51, 2), (54, 3)}:
        cp_notes.append("Embedded NT creed/hymn candidate — map stanza-to-stanza symmetry & flanking prose polemical anchor")

    has_ind_mirror_root = bool(
        ("G3570" in all_strongs)
        or (b, c) in {(45, 3), (45, 5), (45, 6), (45, 8), (45, 12), (46, 7), (46, 8), (46, 11), (46, 12), (46, 13), (46, 14), (48, 1), (48, 2), (48, 3), (49, 4), (51, 3)}
    )
    if (b, c) == (46, 13):
        cp_notes.append("1 Cor 13 sits between chs. 12 & 14 as root theological answer, not a lyrical digression")

    has_spiral_hookword = bool(b in (58, 59, 62) or (b == 66 and c <= 3))
    if b in (59, 62):
        cp_notes.append("Non-linear spiral/overture epistle — map themes back to Ch.1 programmatic seeds rather than linear syllogisms")
    elif b == 58:
        cp_notes.append("Hebrews interleaved Exposition<->Exhortation rhythm & boundary hook-words (mot-crochet)")

    has_pragmatic_tension = bool(
        (b, c) in {(58, 6), (58, 10), (59, 2), (45, 3), (45, 4), (48, 1), (48, 2), (52, 4), (53, 3), (44, 15), (44, 21)}
    )
    if (b, c) in {(58, 6), (59, 2)}:
        cp_notes.append("Cross-book pragmatic tension zone — classify pastoral warning/mobilization mode vs systematic exposition")

    gl["canon_paratext_and_pragmatic_signals"] = {
        "has_dual_canon_or_paratext_signal": has_dual_canon,
        "has_internal_seam_or_pericope_signal": has_internal_seam,
        "has_word_order_or_acrostic_signal": has_word_order_acrostic,
        "has_ultra_rare_or_speaking_name_signal": has_ultra_rare_speaking,
        "has_entrapment_or_series_curve_signal": has_entrapment_series,
        "has_action_discourse_or_two_horizon_signal": has_action_two_horizon,
        "has_epistolary_paratext_or_hymn_signal": has_ep_paratext_hymn,
        "has_indicative_mirror_or_root_axis_signal": has_ind_mirror_root,
        "has_spiral_or_hookword_signal": has_spiral_hookword,
        "has_pragmatic_tension_or_cross_genre_signal": has_pragmatic_tension,
        "notes": cp_notes[:2],
    }

    # 20. Advanced Prophetic Literature & Narrative-Criticism Signals (v0.7.0, Provenance: BE004/BE026)
    pn_notes: list[str] = []

    has_proph_report = bool(
        (b == 23 and c in (6, 20, 36, 37, 38, 39))
        or (b == 24 and c in (1, 13, 16, 18, 19, 26, 27, 28, 32, 37, 38, 39, 40, 41, 42, 43, 44))
        or (b == 26 and c in (1, 2, 3, 4, 5, 12, 16, 20, 23, 24, 37))
        or (b == 28 and c in (1, 3))
        or (b == 38 and c in (7, 8))
        or (b in (11, 12) and ("H376" in all_strongs and "H430" in all_strongs))
    )
    if (b, c) in {(23, 20), (24, 13), (26, 4), (26, 5), (26, 12), (26, 24)}:
        pn_notes.append("Prophetic Sign-Act Report (mofet): check doom-without-indictment asymmetry & indirect addressee mismatch")

    has_proph_speech_lament = bool(
        (b == 23 and c in (40, 41, 43, 44, 50, 54, 58, 65, 66))
        or (b == 24 and c in (11, 12, 14, 15, 17, 18, 20))
        or (b == 26 and c in (18, 19, 27, 32))
        or (b == 29 and c in (1, 2))
        or (b == 35)
        or (b == 39)
    )
    if (b, c) in {(23, 65), (23, 66)}:
        pn_notes.append("Divided-audience Hybrid Salvation-Judgment Oracle: track 'my servants vs you' antithetic split")
    elif b == 24 and c in (11, 12, 15, 17, 18, 20):
        pn_notes.append("Jeremiah Confession arc: track cultic lament subversion & dialogue (chs.11-15) -> divine silence (chs.17-20)")

    has_proph_poetics_persona = bool(
        (b == 23 and c in (5, 14, 24, 47, 49, 54, 60, 62))
        or (b == 24 and c in (4, 6, 50))
        or (b == 26 and c in (38, 39, 48))
        or (b == 28 and c in (5, 6, 11, 13))
        or (b == 34 and c == 1)
    )
    if (b, c) in {(23, 49), (23, 54), (23, 62), (26, 48)}:
        pn_notes.append("Place-to-Person Metamorphosis & City-Renaming arc: trace city shifting to speaking persona surviving ruin")

    has_proph_macro_edition = bool(
        (b == 23 and c in (1, 12, 33, 34, 35, 65, 66))
        or (b == 24 and c in (10, 12, 25, 33, 51, 52))
        or (b == 28 and c in (13, 14))
        or (b == 29 and c == 3)
        or (b in (31, 32, 34, 36, 37))
    )
    if (b, c) in {(24, 10), (24, 25), (24, 51)}:
        pn_notes.append("MT vs LXX Macro-Edition witness variance: compare macro-placement, plus/minus rhetoric & tone neutrally")
    elif b in (32, 34):
        pn_notes.append("Book of the Twelve paired counterpoint: read Jonah (mercy) <-> Nahum (doom) on Nineveh in dialogue")

    has_oan_role = bool(
        (b == 23 and (c == 7 or 10 <= c <= 23 or c == 47 or c == 56))
        or (b == 24 and (c == 28 or 46 <= c <= 51))
        or (b == 26 and (25 <= c <= 33))
        or (b == 11 and c == 22)
        or ({"H2374", "H7203", "H4853"} & all_strongs)
    )
    if (b, c) in {(23, 10), (23, 47), (24, 50), (24, 51)}:
        pn_notes.append("OAN Excessive-Instrument Paradox: foreign empire deployed as rod, then judged for hubris/overreach")

    has_misund_irony = bool(
        (b == 43 and c in (2, 3, 4, 6, 7, 8, 11, 12, 18, 19))
        or (b == 17 and c == 6)
        or (b == 4 and c in (22, 23, 24))
    )
    if b == 43 and c in (3, 4, 6, 7, 8, 11, 19):
        pn_notes.append("Narrative Misunderstanding Engine & Dramatic Irony: track literalist misreading -> escalation & unwitting truth")

    has_narr_aside_gap = bool(
        (b == 43 and c in (2, 6, 7, 12, 13, 14, 16, 19, 20, 21))
        or (b == 42 and c == 24)
        or (b == 1 and c == 42)
    )
    if (b, c) in {(43, 20), (43, 21)}:
        pn_notes.append("Intratextual Gap Resolution: resolve locally under-motivated recognition via same-book earlier metaphor (e.g., John 10)")

    has_div_arc_foil = bool(
        (b == 43 and c in (3, 4, 5, 9, 12, 20, 21))
        or (b == 2 and 5 <= c <= 12)
        or (b == 9 and 18 <= c <= 31)
    )
    if (b, c) in {(43, 4), (43, 9)}:
        pn_notes.append("Divergent Epistemic Arcs & Vocative Ladder: track ascending title recognition vs descending opponent hardening")

    has_threshold_sym = bool(
        (b == 43 and c in (3, 4, 5, 6, 7, 8, 10, 13, 18, 19))
        or (b == 41 and c == 3)
        or (b == 44 and 24 <= c <= 26)
    )
    if b == 43 and c in (18, 19):
        pn_notes.append("Inside/Outside Spatial Shuttle & Judicial Role-Reversal: track threshold crossings & defendant trying judge")

    has_farewell_closure = bool(
        (b == 43 and c in (13, 14, 15, 16, 17, 20, 21))
        or (b == 1 and c == 49)
        or (b == 5 and c in (31, 32, 33))
        or (b == 6 and c in (23, 24))
        or (b == 44 and c == 20)
        or (b == 7 and 17 <= c <= 21)
        or (b == 21 and c == 12)
    )
    if b == 43 and c in (13, 14, 15, 16, 17):
        pn_notes.append("4-Stage Farewell Testament architecture: intimate departure -> consolation/ethic -> crisis warning -> closing prayer")
    elif (b, c) in {(43, 20), (43, 21)}:
        pn_notes.append("Dual-Stage Narrative Closure & Fourth-Wall Reader Inclusion: separate primary ending from functional epilogue")

    gl["prophetic_and_narrative_craft_signals"] = {
        "has_prophetic_report_or_sign_act_signal": has_proph_report,
        "has_prophetic_speech_or_lament_arc_signal": has_proph_speech_lament,
        "has_prophetic_poetics_or_persona_signal": has_proph_poetics_persona,
        "has_prophetic_macro_seam_or_edition_signal": has_proph_macro_edition,
        "has_oan_or_prophetic_role_signal": has_oan_role,
        "has_misunderstanding_or_dramatic_irony_signal": has_misund_irony,
        "has_narrator_aside_or_intratextual_gap_signal": has_narr_aside_gap,
        "has_divergent_arc_or_foil_matrix_signal": has_div_arc_foil,
        "has_threshold_staging_or_symbolic_time_signal": has_threshold_sym,
        "has_farewell_or_dual_closure_signal": has_farewell_closure,
        "notes": pn_notes[:2],
    }

    # 21. Parable Logic, Social Shock & First-Century Legal/Botanical Realia (v0.8.0, Provenance: BE025/BE007/BE009)
    pr_notes: list[str] = []
    is_synoptic = b in (40, 41, 42)

    has_contrast_antihero = bool(
        is_synoptic and (
            ("G4214" in all_strongs and "G3123" in all_strongs)
            or "G335" in all_strongs
            or (b == 42 and ((c == 11 and vs <= 13 and ve >= 5) or (c == 16 and vs <= 9) or (c == 18 and vs <= 8)))
            or (b == 40 and c == 7 and vs <= 11 and ve >= 7)
        )
    )
    if has_contrast_antihero:
        pr_notes.append("Contrast/A-Fortiori Parable (poso mallon / antihero): build human-vs-God Dissimilarity Ledger & quarantine single praised trait")

    has_cluster_two_line = bool(
        is_synoptic and (
            (b == 40 and c in (13, 20))
            or (b == 42 and c in (8, 11, 14, 15, 16) and (c == 15 or (c == 16 and ve >= 19) or (c == 14 and ve >= 25) or ("G3088" in all_strongs)))
            or (b == 41 and c == 13 and ve >= 28)
        )
    )
    if (b, c) == (42, 16) and ve >= 19:
        pr_notes.append("Two-Line Folklore Subversion (Lk 16:19-31): Line 1 (vv.19-23) sets folk reversal; true thesis is Line 2 (vv.24-31 living brothers)")

    has_defam_fault = bool(
        is_synoptic and (
            ("G5330" in all_strongs and "G5057" in all_strongs)
            or (b == 42 and ((c == 15 and ve >= 25) or (c == 18 and vs <= 14 and ve >= 9)))
            or (b == 40 and ((c == 25 and vs <= 13) or (c == 20 and vs <= 16)))
        )
    )
    if has_defam_fault:
        pr_notes.append("Defamiliarization & Fault-Isolation: restore 1st-c prestige baseline, block cross-chapter smears & strip shared behaviors")

    CURR_STRONGS = {"G5007", "G1220", "G1406", "G3414"}
    curr_hits = sorted(CURR_STRONGS & all_strongs)
    has_ben_eben = bool(is_synoptic and "G5207" in all_strongs and "G3037" in all_strongs)
    has_legal_econ = bool(
        is_synoptic and (
            bool(curr_hits)
            or has_ben_eben
            or ({"G3407", "G3411"} & all_strongs)
            or (b == 40 and c in (18, 20, 21, 22, 25))
            or (b == 41 and c == 12 and vs <= 12)
            or (b == 42 and c in (7, 10, 15, 19))
        )
    )
    if curr_hits:
        pr_notes.append(f"1st-c Currency ({','.join(curr_hits)}): normalize to daily-wage ratios (denarius/drachma=1d, mina=100d, talent=6000d)")
    if has_ben_eben:
        pr_notes.append("Hidden Semitic wordplay beneath Greek huios/lithos: Aramaic/Hebrew ben (son) <-> eben (stone)")

    BOT_STRONGS = {"G2215", "G4615", "G4808", "G2219", "G4522"}
    bot_hits = sorted(BOT_STRONGS & all_strongs)
    has_bot_allegory = bool(
        is_synoptic and (
            bool(bot_hits)
            or (b == 40 and c == 25 and vs <= 13)
            or (b == 42 and c == 13 and vs <= 9 and ve >= 6)
        )
    )
    if bot_hits:
        pr_notes.append(f"Levantine Botanical/Agrarian Realia ({','.join(bot_hits)}): audit differential species phenology & run allegorical reductio test")

    gl["parable_and_first_century_realia_signals"] = {
        "has_contrast_parable_or_antihero_signal": has_contrast_antihero,
        "has_parable_cluster_or_two_line_signal": has_cluster_two_line,
        "has_defamiliarization_or_fault_isolation_signal": has_defam_fault,
        "has_first_century_legal_or_economic_realia_signal": has_legal_econ,
        "has_botanical_realia_or_allegory_trap_signal": has_bot_allegory,
        "notes": pr_notes[:2],
    }

    return gl


def compute_exegetical_lenses(pid: int, conn: Any | None = None) -> dict[str, Any]:
    """Compute all deterministic Exegetical Lenses (universal + genre-specific) for passage `pid` (0% GPU)."""
    own = conn is None
    if own:
        if pymysql is None:
            raise RuntimeError("pymysql is required")
        conn = pymysql.connect(**get_db_cfg())
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT p.book_no, b.name_zh, b.name_en, p.chapter, p.v_start, p.v_end
                   FROM passages p JOIN books b ON p.book_no=b.book_no
                   WHERE p.passage_id=%s""",
                (pid,),
            )
            prow = cur.fetchone()
            if not prow:
                raise ValueError(f"passage_id not found: {pid}")
            b, bzh, ben, c, vs, ve = int(prow[0]), prow[1], prow[2], int(prow[3]), int(prow[4]), int(prow[5])
            n_verses = ve - vs + 1
            ref_zh = f"{bzh} {c}:{vs}-{ve}" if vs != ve else f"{bzh} {c}:{vs}"
            ref_en = f"{ben} {c}:{vs}-{ve}" if vs != ve else f"{ben} {c}:{vs}"

            # Load verses (cut + web)
            cur.execute(
                """SELECT translation, verse, text FROM verses
                   WHERE book_no=%s AND chapter=%s AND verse BETWEEN %s AND %s
                     AND translation IN ('cut', 'chiunl', 'web')
                   ORDER BY verse""",
                (b, c, vs, ve),
            )
            verses_zh: dict[int, str] = {}
            verses_en: dict[int, str] = {}
            for tr, vno, txt in cur.fetchall():
                if tr == "cut" or (tr == "chiunl" and int(vno) not in verses_zh):
                    verses_zh[int(vno)] = txt.replace(" ", "")
                elif tr == "web":
                    verses_en[int(vno)] = txt

            # Load all words in passage
            cur.execute(
                """SELECT source, verse, position, surface, strong_no, morph
                   FROM words
                   WHERE book_no=%s AND chapter=%s AND verse BETWEEN %s AND %s
                   ORDER BY verse, position""",
                (b, c, vs, ve),
            )
            words_rows = cur.fetchall()
            all_strongs: set[str] = set()
            by_verse_words: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for src, vno, pos, surf, st, morph in words_rows:
                nst = _norm_strong(st)
                if nst:
                    all_strongs.add(nst)
                by_verse_words[int(vno)].append({
                    "source": src, "v": int(vno), "pos": int(pos),
                    "surface": surf, "strong": nst, "morph": morph or "",
                })

            # Batch-load strong_df + lexicon for all Strong's in passage
            df_map: dict[str, int] = {}
            lex_map: dict[str, str] = {}
            if all_strongs:
                ph = ",".join(["%s"] * len(all_strongs))
                st_list = sorted(all_strongs)
                cur.execute(f"SELECT strong_no, df FROM strong_df WHERE strong_no IN ({ph})", st_list)
                for st, df in cur.fetchall():
                    df_map[_norm_strong(st)] = int(df)
                cur.execute(f"SELECT strong_no, definition FROM lexicon WHERE strong_no IN ({ph})", st_list)
                for st, defn in cur.fetchall():
                    lex_map[_norm_strong(st)] = _short_gloss(defn)

            # ── LENS 1: Verb Subject / Stem / Voice & Divine-Speech Audit ──
            verb_shifts: list[dict[str, Any]] = []
            divine_verses: list[int] = []
            divine_speech_verses: list[int] = []
            second_person_impv_verses: list[int] = []
            total_verbs = 0
            impv_count = 0
            for vno in range(vs, ve + 1):
                wlist = by_verse_words.get(vno, [])
                v_sts = {w["strong"] for w in wlist if w["strong"]}
                has_div = bool(v_sts & DIVINE_STRONGS)
                has_sp = bool(v_sts & SPEECH_STRONGS)
                if has_div:
                    divine_verses.append(vno)
                if has_div and has_sp:
                    divine_speech_verses.append(vno)
                non_def_verbs = []
                has_2p_impv = False
                for w in wlist:
                    vm = _parse_verb_morph(w["source"], w["morph"])
                    if not vm:
                        continue
                    total_verbs += 1
                    if vm["conj"] == "Impv":
                        impv_count += 1
                        if vm["pgn"].startswith("2"):
                            has_2p_impv = True
                    if vm["non_default"] or vm["conj"] in ("Impv", "InfAbs"):
                        non_def_verbs.append({
                            "strong": w["strong"],
                            "stem": vm["stem"],
                            "conj": vm["conj"],
                            "pgn": vm["pgn"],
                            "gloss": lex_map.get(w["strong"], ""),
                        })
                if has_2p_impv:
                    second_person_impv_verses.append(vno)
                if non_def_verbs:
                    verb_shifts.append({"v": vno, "notable_verbs": non_def_verbs[:4]})

            absence_signals = {
                "divine_name_verses": divine_verses,
                "divine_speech_candidate_verses": divine_speech_verses,
                "divine_absent_completely": len(divine_verses) == 0,
                "no_direct_divine_speech_detected": len(divine_speech_verses) == 0,
                "second_person_imperative_verses": second_person_impv_verses,
                "impv_drops_mid_passage": (
                    bool(second_person_impv_verses)
                    and max(second_person_impv_verses) < ve - 1
                    and n_verses >= 4
                ),
            }

            # ── LENS 2: Leitwort Head-to-Tail Pivot Cards ──
            st_verses: dict[str, list[int]] = defaultdict(list)
            for vno in range(vs, ve + 1):
                for w in by_verse_words.get(vno, []):
                    st = w["strong"]
                    if st and st not in STOP_STRONGS:
                        st_verses[st].append(vno)
            leitwort_cards: list[dict[str, Any]] = []
            ranked_lw = sorted(
                [(st, vs_list) for st, vs_list in st_verses.items() if len(vs_list) >= 2],
                key=lambda kv: (len(set(kv[1])), len(kv[1]), -df_map.get(kv[0], 9999)),
                reverse=True,
            )
            for st, v_occ in ranked_lw[:4]:
                uniq_v = sorted(set(v_occ))
                v_first, v_last = uniq_v[0], uniq_v[-1]
                leitwort_cards.append({
                    "strong": st,
                    "gloss": lex_map.get(st, ""),
                    "exact_count": len(v_occ),
                    "verses": uniq_v,
                    "first_verse": {"v": v_first, "zh": verses_zh.get(v_first, "")[:48]},
                    "last_verse": {"v": v_last, "zh": verses_zh.get(v_last, "")[:48]},
                })

            # ── LENS 3: Spatial / Entity Zoom Arc ──
            cur.execute(
                """SELECT m.v, n.kind, n.canonical_zh, n.canonical_en
                   FROM kg_mentions m JOIN kg_nodes n ON m.node_id=n.node_id
                   WHERE m.b=%s AND m.c=%s AND m.v BETWEEN %s AND %s
                     AND n.kind IN ('place','person','group')
                   ORDER BY m.v, m.mention_id""",
                (b, c, vs, ve),
            )
            arc_by_v: dict[int, list[str]] = defaultdict(list)
            seen_per_v: dict[int, set[str]] = defaultdict(set)
            for vno, kind, czh, cen in cur.fetchall():
                lbl = f"{czh or cen}({kind})"
                if lbl not in seen_per_v[int(vno)]:
                    seen_per_v[int(vno)].add(lbl)
                    arc_by_v[int(vno)].append(lbl)
            for vno in range(vs, ve + 1):
                for w in by_verse_words.get(vno, []):
                    if w["strong"] in SCALE_ANCHORS:
                        sc, nm = SCALE_ANCHORS[w["strong"]]
                        lbl = f"{nm}[{sc}]"
                        if lbl not in seen_per_v[vno]:
                            seen_per_v[vno].add(lbl)
                            arc_by_v[vno].append(lbl)
            spatial_zoom_arc = [
                {"v": vno, "loci": arc_by_v[vno][:5]}
                for vno in sorted(arc_by_v.keys())
            ]

            # ── LENS 4: Rare Lexical Spotlight (strong_df) ──
            rare_thresh = 35 if b <= 39 else 15
            rare_cands = []
            for st in sorted(all_strongs):
                if st in STOP_STRONGS:
                    continue
                df = df_map.get(st)
                if df is not None and 1 <= df <= rare_thresh:
                    vlist = sorted(set(st_verses.get(st, [])))
                    rare_cands.append({
                        "strong": st,
                        "df": df,
                        "verses": vlist,
                        "gloss": lex_map.get(st, ""),
                    })
            rare_cands.sort(key=lambda x: (x["df"], x["strong"]))
            rare_spotlight = rare_cands[:4]

            # ── LENS 5: Parallel-Passage 3-Column Diff (same-testament cross_refs votes >= 12) ──
            tb_lo, tb_hi = (1, 39) if b <= 39 else (40, 66)
            cur.execute(
                """SELECT from_v, to_book, to_ch, to_v, COALESCE(to_v_end, to_v), votes
                   FROM cross_refs
                   WHERE from_book=%s AND from_ch=%s AND from_v BETWEEN %s AND %s
                     AND to_book BETWEEN %s AND %s
                     AND votes >= 12 AND NOT (to_book=%s AND to_ch=%s)
                   ORDER BY votes DESC LIMIT 20""",
                (b, c, vs, ve, tb_lo, tb_hi, b, c),
            )
            xref_rows = cur.fetchall()
            parallel_diff: dict[str, Any] | None = None
            if xref_rows:
                grp: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
                for fv, tb, tc, tv1, tv2, votes in xref_rows:
                    grp[(int(tb), int(tc))].append((int(tv1), int(tv2), int(votes)))
                best_key, best_spans = max(grp.items(), key=lambda kv: sum(x[2] for x in kv[1]))
                tb, tc = best_key
                tv_lo = min(x[0] for x in best_spans)
                tv_hi = max(x[1] for x in best_spans)
                if tv_hi - tv_lo <= 15:
                    cur.execute("SELECT name_zh, name_en FROM books WHERE book_no=%s", (tb,))
                    tb_zh, tb_en = cur.fetchone()
                    cur.execute(
                        """SELECT DISTINCT strong_no FROM words
                           WHERE book_no=%s AND chapter=%s AND verse BETWEEN %s AND %s AND strong_no IS NOT NULL""",
                        (tb, tc, tv_lo, tv_hi),
                    )
                    par_sts = {_norm_strong(r[0]) for r in cur.fetchall() if _norm_strong(r[0]) not in STOP_STRONGS}
                    cur_sts = {st for st in all_strongs if st not in STOP_STRONGS}
                    only_par = sorted(par_sts - cur_sts)
                    only_cur = sorted(cur_sts - par_sts)
                    shared = sorted(par_sts & cur_sts)
                    missing_g = [st for st in only_par if st not in lex_map]
                    if missing_g:
                        ph2 = ",".join(["%s"] * len(missing_g))
                        cur.execute(f"SELECT strong_no, definition FROM lexicon WHERE strong_no IN ({ph2})", missing_g)
                        for st, defn in cur.fetchall():
                            lex_map[_norm_strong(st)] = _short_gloss(defn)
                    only_cur_top = sorted(only_cur, key=lambda s: df_map.get(s, 5000))[:6]
                    only_par_top = only_par[:6]
                    if len(shared) >= 5:
                        parallel_diff = {
                            "parallel_ref_zh": f"{tb_zh} {tc}:{tv_lo}-{tv_hi}" if tv_lo != tv_hi else f"{tb_zh} {tc}:{tv_lo}",
                            "parallel_ref_en": f"{tb_en} {tc}:{tv_lo}-{tv_hi}" if tv_lo != tv_hi else f"{tb_en} {tc}:{tv_lo}",
                            "votes_sum": sum(x[2] for x in best_spans),
                            "shared_roots_count": len(shared),
                            "only_in_current": [f"{s}({lex_map.get(s,'')})" for s in only_cur_top],
                            "only_in_parallel": [f"{s}({lex_map.get(s,'')})" for s in only_par_top],
                        }

            # ── LENS 6: Repetitive List Anomaly Detector ──
            list_anomalies: list[dict[str, Any]] = []
            if n_verses >= 5:
                v_sets = {
                    vno: {w["strong"] for w in by_verse_words.get(vno, []) if w["strong"]}
                    for vno in range(vs, ve + 1)
                }
                v_lens = [len(by_verse_words.get(vno, [])) for vno in range(vs, ve + 1)]
                med_len = statistics.median(v_lens) if v_lens else 0
                avg_sims: dict[int, float] = {}
                for v1 in range(vs, ve + 1):
                    s1 = v_sets[v1]
                    sims = []
                    for v2 in range(vs, ve + 1):
                        if v1 == v2:
                            continue
                        s2 = v_sets[v2]
                        u = len(s1 | s2)
                        sims.append(len(s1 & s2) / u if u else 0.0)
                    avg_sims[v1] = statistics.mean(sims) if sims else 0.0
                overall_sim = statistics.mean(avg_sims.values()) if avg_sims else 0.0
                for vno in range(vs, ve + 1):
                    vlen = len(by_verse_words.get(vno, []))
                    reasons = []
                    if overall_sim >= 0.25 and avg_sims[vno] < overall_sim * 0.65:
                        reasons.append(f"breaks_formula(sim={avg_sims[vno]:.2f} vs avg {overall_sim:.2f})")
                    if med_len >= 4 and vlen >= med_len * 1.75:
                        reasons.append(f"length_spike({vlen}w vs med {med_len:.0f}w)")
                    if reasons:
                        list_anomalies.append({
                            "v": vno,
                            "reasons": reasons,
                            "zh": verses_zh.get(vno, "")[:60],
                        })

            # ── LENSES 7-16: Genre-Specific Book-Distilled Lenses ──
            genre_lenses = _compute_genre_lenses(
                b, c, vs, ve, by_verse_words, all_strongs, total_verbs, impv_count,
                df_map=df_map, lex_map=lex_map,
            )

        return {
            "pid": pid,
            "book_no": b,
            "chapter": c,
            "v_start": vs,
            "v_end": ve,
            "ref_zh": ref_zh,
            "ref_en": ref_en,
            "n_verses": n_verses,
            "verb_voice_shift_table": verb_shifts[:6],
            "absence_signals": absence_signals,
            "leitwort_pivot_cards": leitwort_cards,
            "spatial_zoom_arc": spatial_zoom_arc[:8],
            "rare_lexical_spotlight": rare_spotlight,
            "parallel_three_column_diff": parallel_diff,
            "list_anomaly_detector": list_anomalies[:3],
            "genre_lenses": genre_lenses,
        }
    finally:
        if own and conn is not None:
            conn.close()


def render_lenses_prompt_block(lenses: dict[str, Any], *, max_chars: int = 1350) -> str:
    """Render compact <=350-token deterministic microscope slide for Stage 1 prompt injection."""
    lines = [f"[EXEGETICAL LENSES · {lenses['ref_en']} ({lenses['n_verses']}v · 0-GPU verified DB signals)]"]

    gl = lenses.get("genre_lenses") or {}

    # Genre-specific priority signals first (high leverage, compact)
    wguard = gl.get("wisdom_speaker_and_frame_guard")
    if wguard and wguard.get("warning"):
        lines.append(f"- Wisdom Guard ({wguard.get('subgenre')}): {wguard['warning']}")

    law_l = gl.get("law_clause_syntax_lens")
    if law_l:
        pc = law_l.get("verb_person_counts") or {}
        parts = []
        if law_l.get("covenant_panel"):
            parts.append(law_l["covenant_panel"])
        parts.append(
            f"casuistic_v={law_l.get('casuistic_candidate_verses', [])}, "
            f"apodictic_v={law_l.get('apodictic_candidate_verses', [])}, "
            f"person(2ms={pc.get('2ms',0)},2mp={pc.get('2mp',0)},3p={pc.get('3p',0)})"
        )
        lines.append("- Law Syntax: " + " | ".join(parts))

    ps_l = gl.get("psalm_form_lookup")
    if ps_l:
        flags = []
        if ps_l.get("is_acrostic"):
            flags.append("ACROSTIC")
        if ps_l.get("has_imprecatory_elements"):
            flags.append("IMPRECATORY-ELEMENTS")
        fstr = f" [{','.join(flags)}]" if flags else ""
        lines.append(f"- Psalm Form: {ps_l['psalm_book']} · {'/'.join(ps_l['classic_forms'])}{fstr}")

    pr_l = gl.get("prophetic_oracle_boundary_and_form_lens")
    if pr_l:
        p_parts = [pr_l["historical_era"]]
        if pr_l.get("speech_form_signals"):
            p_parts.append("forms=" + "/".join(pr_l["speech_form_signals"]))
        if pr_l.get("messenger_formula_verses"):
            p_parts.append(f"messenger_v={pr_l['messenger_formula_verses']}")
        if pr_l.get("covenant_sanction_roots"):
            p_parts.append("sanctions=" + ",".join(pr_l["covenant_sanction_roots"][:4]))
        lines.append("- Prophetic Lens: " + " | ".join(p_parts))

    acts_l = gl.get("acts_progression_anchor")
    if acts_l:
        lines.append(f"- Acts Progression: {acts_l['luke_panel']}")

    par_l = gl.get("parable_metadata_signal")
    if par_l and par_l.get("is_parable"):
        pnote = par_l.get("parable_label") or "Parable"
        if par_l.get("kingdom_is_like_formula"):
            pnote += " ['Kingdom is like' = WHOLE scenario, not just first noun]"
        lines.append(f"- Parable Signal: {pnote}")

    ep_l = gl.get("epistle_structure_and_skew_lens")
    if ep_l:
        eflags = [ep_l["pronoun_1p_vs_2p"]]
        if ep_l.get("has_peri_de_topic_shift"):
            eflags.append("peri_de topic-shift")
        if ep_l.get("has_brothers_vocative_G80"):
            eflags.append("vocative brothers(G80)")
        if ep_l.get("is_opening_chapter"):
            eflags.append("letter-opening")
        lines.append("- Epistle Cues: " + ", ".join(eflags))

    rev_l = gl.get("rev_symbol_and_thlipsis_lens")
    if rev_l:
        r_parts = [rev_l["dramatic_panel"]]
        if rev_l.get("self_decoded_anchors"):
            r_parts.append("Self-decoded: " + "; ".join(rev_l["self_decoded_anchors"][:2]))
        if rev_l.get("has_thlipsis_G2347_or_witness_G3141") or rev_l.get("has_wrath_G3709_G2372"):
            r_parts.append(
                f"thlipsis/witness={rev_l['has_thlipsis_G2347_or_witness_G3141']} vs wrath(orge/thymos)={rev_l['has_wrath_G3709_G2372']}"
            )
        lines.append("- Revelation Lens: " + " | ".join(r_parts))

    dvi = gl.get("descriptive_vs_imperative") or {}
    if dvi.get("pure_descriptive_narrative"):
        lines.append(f"- Mood Audit: Pure descriptive narrative ({dvi['total_verbs']} verbs, 0 imperatives — description != automatic universal mandate)")

    au = gl.get("ancient_units_and_waw_guard")
    if au:
        u_parts = []
        if au.get("ancient_units"):
            u_parts.append("Units: " + "; ".join(au["ancient_units"][:2]))
        if au.get("hebrew_wayhi_transition_verses"):
            u_parts.append(f"wayhi(v{au['hebrew_wayhi_transition_verses']}=standard narrative opener, do not over-interpret)")
        if u_parts:
            lines.append("- Lexical/Unit Guard: " + " | ".join(u_parts))

    bb4 = gl.get("bb004_precision_signals") or {}
    if bb4.get("notes"):
        lines.append("- Precision Trap Guard: " + " | ".join(bb4["notes"][:2]))

    ind = gl.get("inductive_oipa_signals") or {}
    if ind.get("notes"):
        lines.append(f"- Inductive Track ({ind.get('track','mixed')}): " + " | ".join(ind["notes"][:2]))

    cp = gl.get("canon_paratext_and_pragmatic_signals") or {}
    if cp.get("notes"):
        lines.append("- Canon/Pragmatic Cue: " + " | ".join(cp["notes"][:2]))

    pn = gl.get("prophetic_and_narrative_craft_signals") or {}
    if pn.get("notes"):
        lines.append("- Prophetic/Narrative Cue: " + " | ".join(pn["notes"][:2]))

    pr = gl.get("parable_and_first_century_realia_signals") or {}
    if pr.get("notes"):
        lines.append("- Parable/1st-c Realia Cue: " + " | ".join(pr["notes"][:2]))

    # 1. Absence / voice highlights
    ab = lenses.get("absence_signals") or {}
    ab_notes = []
    if ab.get("divine_absent_completely"):
        ab_notes.append("God/YHWH not named in passage")
    elif ab.get("no_direct_divine_speech_detected"):
        ab_notes.append(f"God named in v{ab['divine_name_verses']} but NO direct divine speech detected")
    if ab.get("impv_drops_mid_passage"):
        ab_notes.append(f"2p imperatives appear in v{ab['second_person_imperative_verses']} then drop off")
    if ab_notes:
        lines.append("- Voice/Silence: " + "; ".join(ab_notes))

    vshifts = lenses.get("verb_voice_shift_table") or []
    if vshifts:
        vs_txt = []
        for item in vshifts[:4]:
            vtags = ", ".join(f"{vb['strong']}({vb['stem']}/{vb['conj']})" for vb in item["notable_verbs"][:2])
            vs_txt.append(f"v{item['v']}:{vtags}")
        lines.append("- Notable Verbs: " + " | ".join(vs_txt))

    # 2. Leitwort pivot cards
    lws = lenses.get("leitwort_pivot_cards") or []
    if lws:
        lw_txt = [
            f"{lw['strong']}({lw['gloss'][:18]}, exact={lw['exact_count']}x, v{lw['verses'][0]}->v{lw['verses'][-1]})"
            for lw in lws[:3]
        ]
        lines.append("- Leitwort Pivots (exact DB counts): " + "; ".join(lw_txt))

    # 3. Spatial zoom arc
    arc = lenses.get("spatial_zoom_arc") or []
    if arc:
        a_txt = [f"v{x['v']}:{'/'.join(x['loci'][:3])}" for x in arc[:5]]
        lines.append("- Spatial/Scale Arc: " + " -> ".join(a_txt))

    # 4. Rare words
    rares = lenses.get("rare_lexical_spotlight") or []
    if rares:
        r_txt = [f"{r['strong']}(v{r['verses']}, df={r['df']}, {r['gloss'][:22]})" for r in rares[:3]]
        lines.append("- Rare Roots: " + "; ".join(r_txt))

    # 5. Parallel 3-column diff
    pd = lenses.get("parallel_three_column_diff")
    if pd:
        lines.append(
            f"- Parallel Diff vs {pd['parallel_ref_en']} (votes={pd['votes_sum']}, shared={pd['shared_roots_count']}): "
            f"ONLY HERE={', '.join(pd['only_in_current'][:4])} | ONLY PARALLEL={', '.join(pd['only_in_parallel'][:4])}"
        )

    # 6. List anomalies
    anoms = lenses.get("list_anomaly_detector") or []
    if anoms:
        an_txt = [f"v{a['v']}({','.join(a['reasons'])})" for a in anoms[:2]]
        lines.append("- List Anomaly: " + "; ".join(an_txt))

    out = "\n".join(lines)
    return out[:max_chars]
