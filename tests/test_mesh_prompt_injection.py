"""Unit tests for Option B: Stage 1a Pure Text-Only O Firewall -> O->I Mesh Bridge -> Stage 1b I+A."""

from __future__ import annotations

import json
import re
import unittest

from bibleomecore.client import build_o_layer_prompt, format_mesh_facts_for_prompt
from bibleomecore.graft import build_post_graft_insight_prompt
from bibleomecore.stage1a_pure_o import (
    build_stage1a_pure_o_prompt,
    run_stage1a_pure_o,
    validate_stage1a_pure_o,
)


class TestOptionBTwoStepIsolation(unittest.TestCase):
    def _sample_mesh_en(self) -> dict:
        return {
            "passage_id": 14038,
            "lang": "en",
            "era": "divided_monarchy",
            "era_label": "Divided Monarchy",
            "timeline": {
                "event_id": "ev_split_931",
                "title": "Division of the United Kingdom",
                "year_label": "931 BC",
            },
            "contemporaries": [
                {"title": "Rehoboam (Judah)", "year_label": "931–913 BC"},
                {"title": "Jeroboam I (Israel)", "year_label": "931–910 BC"},
            ],
            "events": [
                {
                    "verse_span": "12:1",
                    "title": "Rehoboam Goes to Shechem to Reign",
                    "event_type_label": "Event",
                    "actors": [{"name": "Rehoboam"}],
                    "places": [{"name": "Shechem"}],
                }
            ],
            "place_history": [
                {"place": "Shechem", "ref": "Genesis 12:6-7", "title": "Abram builds first altar in Canaan"},
                {"place": "Shechem", "ref": "Joshua 24:1-25", "title": "Joshua renews the covenant at Shechem"},
            ],
            "person_history": [
                {"person": "Jeroboam", "ref": "1 Kings 11:29-31", "title": "Ahijah tears cloak into twelve pieces"},
            ],
        }

    def _sample_bundle(self) -> dict:
        return {
            "passage_id": 14038,
            "lang": "en",
            "group": {
                "b": 11, "c": 12, "v_start": 1, "v_end": 4,
                "ref": "1 Kings 12:1-4",
                "genre": "記敘",
                "verses": [
                    {"v": 1, "text": "Rehoboam went to Shechem, for all Israel had come to Shechem to make him king."},
                    {"v": 2, "text": "Jeroboam son of Nebat heard of it while still in Egypt."},
                    {"v": 3, "text": "They sent and called him; Jeroboam and all the assembly of Israel spoke to Rehoboam."},
                    {"v": 4, "text": "Your father made our yoke heavy. Now lighten the hard service and heavy yoke."},
                ],
                "who": ["Rehoboam", "Jeroboam"], "where": ["Shechem", "Egypt"], "when": [],
                "cues": ["for", "now"], "repeats": ["Shechem", "yoke"],
                "anchors": [{"b": 1, "c": 12, "v": 6, "ref": "Gen 12:6", "text": "Abram passed through to Shechem"}],
            },
            "verses_detail": {},
            "xrefs": {"top": [{"b": 6, "c": 24, "v": 1, "ref": "Josh 24:1", "text": "Joshua gathered Israel to Shechem"}]},
            "allusions": [],
            "kg_facts": {"entities": [{"name": "Rehoboam", "kind": "person", "brief": "Son of Solomon, first king of Judah"}]},
            "mesh_facts": self._sample_mesh_en(),
        }

    def test_stage1a_physical_firewall_excludes_all_external_history(self) -> None:
        b = self._sample_bundle()
        p1a = build_stage1a_pure_o_prompt(b, lang="en")
        # Pure passage text IS present
        self.assertIn("Rehoboam went to Shechem", p1a)
        # External timeline, place history, person history, KG, xrefs are PHYSICALLY ABSENT!
        self.assertNotIn("931 BC", p1a)
        self.assertNotIn("Division of the United Kingdom", p1a)
        self.assertNotIn("Joshua renews the covenant at Shechem", p1a)
        self.assertNotIn("Ahijah tears cloak", p1a)
        self.assertNotIn("Son of Solomon, first king of Judah", p1a)
        self.assertNotIn("Gen 12:6", p1a)
        self.assertFalse(re.findall(r"[\u4e00-\u9fff]+", p1a))

    def test_stage1a_validator_blocks_bc_ad_leak_and_repairs_cleanly(self) -> None:
        b = self._sample_bundle()
        bad_o = {
            "segments": [{"v_start": 1, "v_end": 4, "level": 1, "label": "Assembly at Shechem"}],
            "observations": [
                {"kind": "detail", "point": "In 931 BC Rehoboam traveled north to Shechem.", "support": [{"b": 11, "c": 12, "v": 1}]},
                {"kind": "repetition", "point": "Shechem appears twice in verse 1 emphasizing the assembly site.", "support": [{"b": 11, "c": 12, "v": 1}]},
                {"kind": "contrast", "point": "The assembly contrasts the father's heavy yoke with their plea to lighten service.", "support": [{"b": 11, "c": 12, "v": 4}]},
            ],
            "layer_notes": [{"layer": "repeats", "note": "Yoke and Shechem anchor the opening demand."}],
        }
        ok, errs, _ = validate_stage1a_pure_o(bad_o, b, lang="en")
        self.assertFalse(ok)
        self.assertTrue(any("BC/AD" in e for e in errs), errs)

        good_o = {
            "segments": [
                {"v_start": 1, "v_end": 2, "level": 1, "label": "Gathering at Shechem and Jeroboam's summons"},
                {"v_start": 3, "v_end": 4, "level": 1, "label": "Israel's plea to lighten the heavy yoke"},
            ],
            "observations": [
                {"kind": "repetition", "point": "Shechem is repeated twice in verse 1 as the exact place where all Israel gathers to crown Rehoboam.", "support": [{"b": 11, "c": 12, "v": 1}]},
                {"kind": "detail", "point": "Jeroboam is introduced in verse 2 as still residing in Egypt until summoned by the assembly.", "support": [{"b": 11, "c": 12, "v": 2}, {"b": 11, "c": 12, "v": 3}]},
                {"kind": "contrast", "point": "Verse 4 sets the father's heavy yoke directly against Israel's plea to lighten hard service.", "support": [{"b": 11, "c": 12, "v": 4}]},
            ],
            "layer_notes": [{"layer": "repeats", "note": "The double mention of 'heavy yoke' and 'hard service' frames the grievance."}],
        }
        calls = {"n": 0}
        def _fake_llm(_msgs, **_kw):
            calls["n"] += 1
            return json.dumps(bad_o if calls["n"] == 1 else good_o)

        res, meta = run_stage1a_pure_o(b, lang="en", llm_call=_fake_llm, max_repairs=1)
        self.assertTrue(meta["ok"], meta)
        self.assertTrue(meta["repaired"])
        self.assertEqual(len(res["observations"]), 3)

        # Stage 1b prompt now locks pure Stage 1a O AND unlocks Post-O Historical Bridge (without Passage Events spoiler!)
        p1b = build_o_layer_prompt(b, lang="en", include_oia_kal=False, locked_o=res)
        self.assertIn("## 0. LOCKED Stage 1a Pure Text-Only O", p1b)
        self.assertIn("## 5c. Post-O Historical & Contextual Bridge", p1b)
        self.assertIn("Division of the United Kingdom (931 BC)", p1b)
        self.assertIn("Joshua renews the covenant at Shechem", p1b)
        self.assertNotIn("Passage Events:", p1b)  # no spoiler!

    def test_en_mesh_bridge_zero_cjk_and_stage15_receives_bridge(self) -> None:
        txt = format_mesh_facts_for_prompt(self._sample_mesh_en(), lang="en")
        self.assertIn("Post-O Historical & Contextual Bridge", txt)
        self.assertIn("STRICT FIREWALL: NEVER copy external dates", txt)
        self.assertNotIn("Passage Events:", txt)
        self.assertFalse(re.findall(r"[\u4e00-\u9fff]+", txt))

        b = self._sample_bundle()
        a_plus = {"meta": {"principle": "Harsh leadership fractures unity."}, "observations": [], "theses": [], "tensions": [], "applications": [], "glossary": []}
        p15 = build_post_graft_insight_prompt(a_plus, b, lang="en")
        self.assertIn("Joshua renews the covenant at Shechem", p15)
        self.assertFalse(re.findall(r"[\u4e00-\u9fff]+", p15))

    def test_empty_mesh_returns_empty_string(self) -> None:
        self.assertEqual(format_mesh_facts_for_prompt(None, lang="en"), "")
        self.assertEqual(format_mesh_facts_for_prompt({}, lang="zh-HK"), "")


if __name__ == "__main__":
    unittest.main()
