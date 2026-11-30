"""Regression tests for KAL prompt formatting (shared roots + no empty parens) and verified KAL allowlist."""

from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bibleomecore.checker import collect_allowed_refs
from bibleomecore.oia_kal import format_kal_card_for_prompt


class TestKalFormattingAndAllowlist(unittest.TestCase):
    def test_shared_strong_preserved_and_empty_parens_eliminated(self) -> None:
        kh = {
            "b": 40,
            "c": 5,
            "v_start": 1,
            "v_end": 16,
            "text": (
                "關鍵原文：μακάριος(G3107:有福了)、πτωχοὶ(G4434:虛心)、φῶς(G5457:光)\n"
                "文本張力：「虛心（πτωχοὶ）」是指經濟貧窮定屬靈破產？"
            ),
        }
        out = format_kal_card_for_prompt(kh, cur_strongs={"G5457"})
        self.assertIn("φῶς(G5457:光)", out)
        self.assertIn("★跨卷共同詞根", out)
        self.assertIn("有福了", out)
        self.assertIn("虛心", out)
        self.assertNotIn("(:有福了)", out)
        self.assertNotIn("（）", out)
        self.assertNotIn("()", out)
        self.assertIn("[可用座標 b=40, c=5, v=1..16]", out)

    def test_collect_allowed_refs_includes_verified_kal_hits(self) -> None:
        bundle = {
            "group": {"b": 43, "c": 1, "verses": [{"v": 1}, {"v": 2}]},
            "kal_hits": [{"b": 1, "c": 1, "v_start": 1, "v_end": 5}],
        }
        refs = collect_allowed_refs(bundle)
        self.assertIn((43, 1, 1), refs)
        self.assertIn((1, 1, 1), refs)
        self.assertIn((1, 1, 5), refs)


if __name__ == "__main__":
    unittest.main()
