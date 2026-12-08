"""Unit tests for Project 150 BST0 neutral doctrine loci & coordinate-matched tension hints."""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bibleomecore.client import (
    build_o_layer_prompt,
    format_doctrine_tension_hints,
    load_doctrine_tensions,
    match_doctrine_tensions,
)
from bibleomecore.vocab import TRADITIONS, VERDICT_PATTERNS


def test_doctrine_loci_and_tensions_schema_strictly_neutral():
    loci_doc = json.load(open(os.path.join(ROOT, "data", "doctrine_loci.json"), encoding="utf-8"))
    tens_doc = json.load(open(os.path.join(ROOT, "data", "doctrine_tensions.json"), encoding="utf-8"))

    assert len(loci_doc["loci"]) == 10
    assert set(loci_doc["traditions_vocab"]) == set(TRADITIONS.keys())
    loci_ids = {x["id"] for x in loci_doc["loci"]}
    forbidden = set(loci_doc["policy"]["forbidden_fields"])

    issues = tens_doc["issues"]
    assert 30 <= len(issues) <= 50
    for it in issues:
        assert not (set(it.keys()) & forbidden), f"Forbidden key in {it['issue_id']}"
        assert it["locus"] in loci_ids
        assert len(it["involved_traditions"]) >= 2
        for tr in it["involved_traditions"]:
            assert tr in TRADITIONS, f"Unknown tradition {tr}"
        blob = (
            it["title"]["zh-HK"] + " " + it["title"]["en"] + " "
            + it["neutral_framing"]["zh-HK"] + " " + it["neutral_framing"]["en"]
        ).lower()
        for vp in VERDICT_PATTERNS:
            assert vp.lower() not in blob, f"Verdict pattern {vp} in {it['issue_id']}"


def test_coordinate_matching_hits_and_misses_cleanly():
    # Gen 1:1-5 -> hits theo_creation_days_genesis1
    hits_gen1 = match_doctrine_tensions(1, 1, 1, 5)
    assert any(h["issue_id"] == "theo_creation_days_genesis1" for h in hits_gen1)

    # Rom 9:6-24 -> hits sot_election_and_human_responsibility
    hits_rom9 = match_doctrine_tensions(45, 9, 6, 24)
    assert any(h["issue_id"] == "sot_election_and_human_responsibility" for h in hits_rom9)

    # Jas 2:14-26 -> hits sot_justification_faith_and_works
    hits_jas2 = match_doctrine_tensions(59, 2, 14, 26)
    assert any(h["issue_id"] == "sot_justification_faith_and_works" for h in hits_jas2)

    # Non-battleground genealogy (1 Chr 1:1-10) -> ZERO injection!
    hits_none = match_doctrine_tensions(13, 1, 1, 10)
    assert hits_none == []
    assert format_doctrine_tension_hints(hits_none) == ""


def test_build_o_layer_prompt_injects_only_on_hit():
    def _dummy_bundle(b: int, c: int, v0: int, v1: int):
        return {
            "passage_id": 99999,
            "lang": "en",
            "group": {
                "b": b, "c": c, "v_start": v0, "v_end": v1,
                "ref": f"Book{b} {c}:{v0}-{v1}",
                "verses": [{"v": v0, "text": "Sample verse text."}],
            },
            "verses_detail": {},
        }

    # Strict one-way firewall: default build_o_layer_prompt NEVER injects theology hints into OIA
    p_default = build_o_layer_prompt(_dummy_bundle(58, 6, 4, 8), include_oia_kal=False, lang="en")
    assert "sot_perseverance_vs_apostasy_warnings" not in p_default

    # Opt-in A/B research mode injects strictly on coordinate hit
    p_hit = build_o_layer_prompt(
        _dummy_bundle(58, 6, 4, 8), include_oia_kal=False, include_doctrine_tensions=True, lang="en"
    )
    assert "sot_perseverance_vs_apostasy_warnings" in p_hit
    assert "NEVER adopt a verdict" in p_hit

    p_miss = build_o_layer_prompt(
        _dummy_bundle(13, 1, 1, 10), include_oia_kal=False, include_doctrine_tensions=True, lang="en"
    )
    assert "Neutral Church-History Exegetical Tension Hints" not in p_miss
