"""Regression tests for 3-slot KAL recall (prev_context, coord + OT anti-anachronism, same-genre RAG) and formatting."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bibleomecore.checker import collect_allowed_refs
from bibleomecore.oia_kal import (
    book_genre,
    format_kal_card_for_prompt,
    recall_cross_passage_insights,
    upsert_oia_to_kal,
)


def _sample_oia(title: str, principle: str, strong: str = "H3068", orig: str = "יְהוָה", zh: str = "耶和華") -> dict:
    return {
        "meta": {"title": title, "principle": principle},
        "observations": [
            {"kind": "repeat", "point": f"重複出現 {zh}"},
            {"kind": "order", "point": "段落結構層次分明"},
        ],
        "theses": [{"claim": principle}],
        "tensions": [{"issue": "文本張力", "positions": [{"tradition": "evangelical"}, {"tradition": "critical"}]}],
        "glossary": [
            {"orig": orig, "strong": strong, "zh": zh},
            {"orig": "בְּרִית", "strong": "H1285", "zh": "約"},
        ],
    }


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

    def test_book_genre_covers_all_66_books(self) -> None:
        for b in range(1, 67):
            self.assertNotEqual(book_genre(b), "general", f"Book {b} missing genre")
        self.assertEqual(book_genre(3), "law")
        self.assertEqual(book_genre(19), "poetry_wisdom")
        self.assertEqual(book_genre(23), "prophecy")
        self.assertEqual(book_genre(45), "epistle")
        self.assertEqual(book_genre(66), "apocalyptic")

    def test_three_slot_prev_context_and_ot_anti_anachronism(self) -> None:
        # Runs whenever kalcore is available (skipped cleanly in standalone without kalcore)
        import bibleomecore.oia_kal as okmod
        if okmod.kstore is None:
            self.skipTest("kalcore not installed in standalone environment")

        class _NoEmb:
            def available(self) -> bool:
                return False

        with tempfile.TemporaryDirectory() as td:
            dbp = os.path.join(td, "kal.db")
            # Seed Lev 1 (earlier law), Lev 3 (closest preceding law), Deut 6 (law xref), Rom 8 (NT epistle xref)
            upsert_oia_to_kal(1001, "利未記 1:1-9", 3, 1, 1, 9, _sample_oia("燔祭", "完全奉獻"), db_path=dbp, embedder=_NoEmb())
            upsert_oia_to_kal(1003, "利未記 3:1-5", 3, 3, 1, 5, _sample_oia("平安祭", "與神相交"), db_path=dbp, embedder=_NoEmb())
            upsert_oia_to_kal(1005, "申命記 6:4-9", 5, 6, 4, 9, _sample_oia("示瑪", "全心愛神"), db_path=dbp, embedder=_NoEmb())
            upsert_oia_to_kal(1045, "羅馬書 8:1-11", 45, 8, 1, 11, _sample_oia("聖靈釋放", "在基督裡不定罪"), db_path=dbp, embedder=_NoEmb())

            bundle = {
                "group": {
                    "passage_id": 1004,
                    "b": 3, "c": 4, "v_start": 27, "v_end": 31,
                    "ref": "利未記 4:27-31",
                    "verses": [{"v": 27, "text": "民中若有人行了耶和華所吩咐不可行的甚麼事"}],
                    "anchors": [],
                },
                "xrefs": {"items": [
                    {"b": 45, "c": 8, "v": 3},  # NT epistle -> must be blocked by OT anti-anachronism!
                    {"b": 5, "c": 6, "v": 5},   # Deut 6 (OT law) -> allowed!
                ]},
                "verses_detail": {"27": {"words": [{"strong": "H3068"}]}},
            }
            hits = recall_cross_passage_insights(bundle, db_path=dbp, max_items=3, allow_semantic_fallback=False)
            self.assertEqual(hits[0]["via"], "prev_context")
            self.assertEqual(hits[0]["passage_id"], 1003)  # Lev 3 (closest preceding), NOT Lev 1!
            recalled_pids = [h["passage_id"] for h in hits]
            self.assertIn(1005, recalled_pids)       # Deut 6 recalled via coord
            self.assertNotIn(1045, recalled_pids)    # Rom 8 blocked from hijacking OT Lev 4!


if __name__ == "__main__":
    unittest.main()
