#!/usr/bin/env python3
"""Automated Editorial & Objectivity Validator for Project 166 (bibleome.historical_realia).

Enforces all 6 objectivity firewalls before any atom can enter MySQL:
  1. Complete bilingual schema & non-empty triggers/facts/traps/social_mechanism.
  2. Valid category & 6-culture-sphere enums + consensus_tier in {tier_1, tier_2}.
  3. Anti-Parallelomania: category='cultural_code' MUST provide shared_vs_contrast_en/zh.
  4. Anti-Anachronism: late Rabbinic sources (Mishnah/Talmud/Midrash/Tosefta) without
     1st-c. corroboration (Josephus/Philo/Qumran/DSS/archaeology/inscription/NT) CANNOT be tier_1.
  5. Anti-Apologetic-Hype: bans apologetic triumphalism & preachiness.
  6. Optional DB Strong's verification: checks all trigger Strong's numbers exist in bibleome.words/lexicon.
"""
from __future__ import annotations

import re
from typing import Any

VALID_CATEGORIES = frozenset({"realia", "inscription", "institution", "cultural_code", "anti_myth"})
VALID_SPHERES = frozenset({
    "egyptian", "ane_mesopotamian", "canaanite_israelite",
    "persian", "second_temple_jewish", "greco_roman", "general",
})
VALID_TIERS = frozenset({"tier_1", "tier_2"})
VALID_ERAS = frozenset({
    "primeval", "patriarchs", "exodus_wilderness", "conquest_judges",
    "monarchy", "exile", "post_exilic", "wisdom", "gospels", "acts_epistles", "revelation",
})

HYPE_RE = re.compile(
    r"(proves the bible is true|undeniably proves|miraculously confirms|beyond any shadow of doubt|"
    r"證明聖經無誤|無可置疑地證明|鐵證如山證明聖經|徹底推翻批判學者)",
    re.I,
)
LATE_RABBINIC_RE = re.compile(r"\b(mishnah|talmud|tosefta|midrash|babylonian talmud|jerusalem talmud)\b", re.I)
FIRST_CENTURY_CORROB_RE = re.compile(
    r"\b(josephus|philo|qumran|dead sea|dss|ossur|inscription|excavat|archaeolog|coin|denarius|"
    r"stone vessel|miqveh|papyr|ostraca|nt text|new testament|gospel|acts|septuagint|lxx|sirach|maccabees|1 enoch|jubilees)\b",
    re.I,
)
STRONG_RE = re.compile(r"^[HG]\d{1,5}$")


def validate_atom(atom: dict[str, Any], valid_strongs: set[str] | None = None) -> list[str]:
    errs: list[str] = []
    aid = str(atom.get("atom_id") or "").strip()
    if not aid or not re.match(r"^[a-z0-9_]{3,80}$", aid):
        errs.append(f"{aid or '<missing>'}: invalid atom_id (lowercase alnum/underscore 3-80 chars)")

    cat = atom.get("category")
    if cat not in VALID_CATEGORIES:
        errs.append(f"{aid}: invalid category={cat!r}")

    sph = atom.get("culture_sphere")
    if sph not in VALID_SPHERES:
        errs.append(f"{aid}: invalid culture_sphere={sph!r}")

    tier = atom.get("consensus_tier")
    if tier not in VALID_TIERS:
        errs.append(f"{aid}: invalid consensus_tier={tier!r} (tier_3 rejected)")

    req_str = (
        "title_en", "title_zh",
        "material_fact_en", "material_fact_zh",
        "modern_misreading_trap_en", "modern_misreading_trap_zh",
        "social_mechanism_en", "social_mechanism_zh",
    )
    for k in req_str:
        val = str(atom.get(k) or "").strip()
        if len(val) < 8:
            errs.append(f"{aid}: field {k} missing or too short")
        elif HYPE_RE.search(val):
            errs.append(f"{aid}: apologetic hype/preachiness detected in {k}")

    # Anti-Parallelomania for cultural_code
    if cat == "cultural_code":
        for k in ("shared_vs_contrast_en", "shared_vs_contrast_zh"):
            if len(str(atom.get(k) or "").strip()) < 12:
                errs.append(f"{aid}: cultural_code MUST provide {k} (Anti-Parallelomania)")

    # Triggers check
    trig = atom.get("triggers")
    if not isinstance(trig, dict):
        errs.append(f"{aid}: triggers must be a dict")
    else:
        has_any = bool(trig.get("strongs") or trig.get("refs") or trig.get("books") or trig.get("keywords_en"))
        if not has_any:
            errs.append(f"{aid}: triggers must specify at least one of strongs/refs/books/keywords_en")
        for s in trig.get("strongs") or []:
            if not STRONG_RE.match(str(s)):
                errs.append(f"{aid}: malformed Strong's ID {s!r}")
            elif valid_strongs is not None and str(s) not in valid_strongs:
                errs.append(f"{aid}: Strong's ID {s!r} not found in bibleome DB")
        for er in trig.get("eras") or []:
            if er not in VALID_ERAS:
                errs.append(f"{aid}: unknown era {er!r}")
        for r in trig.get("refs") or []:
            if not (isinstance(r, dict) and 1 <= int(r.get("b") or 0) <= 66 and int(r.get("c") or 0) >= 1):
                errs.append(f"{aid}: malformed ref trigger {r!r}")

    # Provenance & Anti-Anachronism check
    prov = atom.get("provenance")
    if not isinstance(prov, dict):
        errs.append(f"{aid}: provenance must be a dict")
    else:
        ps = prov.get("primary_sources") or []
        if not isinstance(ps, list) or not ps or not all(len(str(x).strip()) >= 4 for x in ps):
            errs.append(f"{aid}: provenance.primary_sources must be a non-empty list")
        if not str(prov.get("license") or "").strip():
            errs.append(f"{aid}: provenance.license is required")
        prov_blob = " ".join(str(x) for x in ps) + " " + str(prov.get("era_note") or "")
        if LATE_RABBINIC_RE.search(prov_blob) and not FIRST_CENTURY_CORROB_RE.search(prov_blob):
            if tier == "tier_1":
                errs.append(
                    f"{aid}: Anti-Anachronism violation — late Rabbinic source without 1st-c. corroboration MUST be tier_2"
                )

    return errs


def validate_corpus(atoms: list[dict[str, Any]], valid_strongs: set[str] | None = None) -> tuple[bool, list[str]]:
    all_errs: list[str] = []
    seen_ids: set[str] = set()
    for a in atoms:
        aid = str(a.get("atom_id") or "")
        if aid in seen_ids:
            all_errs.append(f"duplicate atom_id: {aid}")
        seen_ids.add(aid)
        all_errs.extend(validate_atom(a, valid_strongs=valid_strongs))
    return (len(all_errs) == 0), all_errs
