"""Unit & live-DB tests for Project 160 (GO1): Group Diff + Slim Brief Builder."""

from __future__ import annotations

import os
import sys
import unittest

PACK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PACK_DIR not in sys.path:
    sys.path.insert(0, PACK_DIR)

from bibleomecore.group_brief import build_group_brief
from bibleomecore.group_diff import get_conn


class TestGroupDiffAndBrief(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.conn = get_conn()
        except Exception as exc:
            raise unittest.SkipTest(f"MySQL bibleome DB unavailable in CI: {exc}")

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()

    def test_pilot1_synoptic_sower(self):
        brief = build_group_brief(self.conn, 1)
        diff = brief["stage1a_payload"]["python_diff"]
        self.assertEqual(diff["diff_mode"], "synoptic")
        shared_sns = {x["strong"] for x in diff["shared_all_members"]}
        # G4687 (σπείρω sow) or G2590 (καρπός fruit) must be detected across Matt/Mark/Luke
        self.assertTrue({"G4687", "G2590"} & shared_sns, f"Expected sower shared strongs, got {shared_sns}")
        # Luke unique parable terms: G2429 (ἱκμάς moisture, hapax) & G4855 (συμφύω grew up with)
        luke_unique = {x["strong"] for x in diff["unique_content_words_by_member"].get("Luke 8:1-8", [])}
        self.assertTrue({"G2429", "G4855"} <= luke_unique, f"Expected Luke unique parable terms, got {luke_unique}")
        self.assertLessEqual(brief["token_stats"]["stage1b_total_est_tokens"], 4500)

    def test_pilot2_ot_in_nt_nazareth_truncation(self):
        brief = build_group_brief(self.conn, 2)
        diff = brief["stage1a_payload"]["python_diff"]
        self.assertEqual(diff["diff_mode"], "ot_in_nt")
        self.assertTrue(len(diff["lxx_to_nt_greek_overlaps"]) >= 3, "Expected LXX->NT Greek overlaps")
        # Isaiah 61:3 (after the mid-sentence stop before day of vengeance) must appear in unquoted OT verses
        unquoted = diff["unquoted_or_truncated_ot_verses"]
        self.assertTrue(any("61:3" in u for u in unquoted), f"Expected Isa 61:3 in unquoted: {unquoted}")
        self.assertLessEqual(brief["token_stats"]["stage1b_total_est_tokens"], 4500)

    def test_pilot3_abraham_multi_nt_contrast(self):
        brief = build_group_brief(self.conn, 3)
        diff = brief["stage1a_payload"]["python_diff"]
        self.assertEqual(diff["diff_mode"], "ot_in_nt")
        self.assertIsNotNone(diff["multi_nt_contrast"])
        self.assertIn("12577", brief["member_oia_versions"])
        self.assertLessEqual(brief["token_stats"]["stage1b_total_est_tokens"], 4500)


if __name__ == "__main__":
    unittest.main()
