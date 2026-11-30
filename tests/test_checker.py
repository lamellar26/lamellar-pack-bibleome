"""Unit tests for the 5-gate deterministic O/I/A checker against real 17956 gold JSON and injected faults."""

import copy
import json
import os
import sys
import unittest

PACK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PACK_DIR not in sys.path:
    sys.path.insert(0, PACK_DIR)

from bibleomecore.checker import check_oia_json
from bibleomecore.client import BibleomeClient

CACHE_DB = os.path.join(PACK_DIR, "data", "cache.db")
GOLD_17956 = os.path.join(PACK_DIR, "tests", "fixtures", "gold_17956_opus5.json")


class TestFiveGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.exists(CACHE_DB) or not os.path.exists(GOLD_17956):
            raise unittest.SkipTest("Missing cache.db or gold_17956_opus5.json fixture")
        cls.client = BibleomeClient(api_base="http://127.0.0.1:1", cache_db=CACHE_DB)
        cls.bundle = cls.client.get_passage_bundle(17956, include_verses=True)
        with open(GOLD_17956, encoding="utf-8") as f:
            cls.gold = json.load(f)["content"]

    def test_gold_17956_opus5_passes_all_5_gates(self):
        # Gold 17956 predates the 8th mechanical question, so test with strict_all_questions=False
        rep = check_oia_json(self.gold, self.bundle, strict_all_questions=False)
        self.assertTrue(rep["passed"], f"Real Opus 5 gold failed gates: {rep['errors']}")

    def test_gate1_catches_missing_key_and_bad_obs_kind(self):
        bad = copy.deepcopy(self.gold)
        del bad["layer_notes"]
        bad["observations"][0]["kind"] = "hallucinated_kind"
        rep = check_oia_json(bad, self.bundle, strict_all_questions=False)
        self.assertFalse(rep["passed"])
        self.assertFalse(rep["gates"]["gate1_schema_answers"]["passed"])
        self.assertGreaterEqual(rep["gates"]["gate1_schema_answers"]["count"], 2)

    def test_gate2_catches_hallucinated_verse_ref(self):
        bad = copy.deepcopy(self.gold)
        # Romans 16:27 is definitely not in Rom 8:1-11 anchors/allusions/xrefs
        bad["theses"][0]["support"].append({"b": 45, "c": 16, "v": 27})
        rep = check_oia_json(bad, self.bundle, strict_all_questions=False)
        self.assertFalse(rep["passed"])
        self.assertFalse(rep["gates"]["gate2_refs_zero_hallucination"]["passed"])

    def test_gate3_catches_hallucinated_greek_and_missing_glossary(self):
        bad = copy.deepcopy(self.gold)
        # ἀγάπη does not appear in Romans 8:1-11
        bad["observations"][0]["point"] += " 並且提到 ἀγάπη。"
        # Remove first glossary entry to also trigger missing glossary coverage
        bad["glossary"] = bad["glossary"][5:]
        rep = check_oia_json(bad, self.bundle, strict_all_questions=False)
        self.assertFalse(rep["passed"])
        self.assertFalse(rep["gates"]["gate3_orig_tokens_glossary"]["passed"])

    def test_gate4_catches_single_tradition_and_verdict_tone(self):
        bad = copy.deepcopy(self.gold)
        bad["tensions"][0]["positions"] = [
            {
                "reading": "這節顯然是指摩西律法，毫無疑問是唯一正確的理解。",
                "support": [{"b": 45, "c": 8, "v": 2}],
                "tradition": "reformed",
            }
        ]
        rep = check_oia_json(bad, self.bundle, strict_all_questions=False)
        self.assertFalse(rep["passed"])
        self.assertFalse(rep["gates"]["gate4_tensions_balance"]["passed"])

    def test_gate5_catches_preachy_application_and_bad_divergence(self):
        bad = copy.deepcopy(self.gold)
        bad["applications"][0]["question"] = "我們應該每天更努力順服聖靈。"
        bad["divergence_notes"][0]["v"] = 99
        rep = check_oia_json(bad, self.bundle, strict_all_questions=False)
        self.assertFalse(rep["passed"])
        self.assertFalse(rep["gates"]["gate5_anti_preach_divergence"]["passed"])
        self.assertGreaterEqual(rep["gates"]["gate5_anti_preach_divergence"]["count"], 3)


if __name__ == "__main__":
    unittest.main()
