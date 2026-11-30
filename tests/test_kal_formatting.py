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

from bibleomecore.checker import (
    build_repair_whitelist_hint,
    check_oia_json,
    collect_allowed_refs,
    format_bounce_feedback,
)
from bibleomecore.oia_kal import (
    STOPWORD_STRONGS,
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
        self.assertIn("★共同神學詞根", out)
        self.assertNotIn("(:有福了)", out)
        self.assertNotIn("（）", out)
        self.assertNotIn("()", out)
        self.assertTrue(out.startswith("[可用座標 b=40, c=5, v=1..16]"))

    def test_stopword_strongs_filtered_and_coords_never_truncated(self) -> None:
        kh = {
            "b": 2,
            "c": 15,
            "v_start": 12,
            "v_end": 19,
            "text": (
                "# 出埃及記 15:12-19｜紅海之歌\n"
                "段落：出埃及記 15:12-19（b=2, c=15, v=12-19）\n"
                "核心原則：神藉著對仇敵的審判與對百姓的贖回，建立祂永恆的聖所與王權。\n"
                "主旨：\n"
                "- 紅海翻轉彰顯神超越自然力量的主權與救贖之約。\n"
                "關鍵原文：כִּי(H3588:因為)、לֹא(H3808:不)、חֶסֶד(H2617:慈愛)\n"
                "文本張力（多傳統）：\n"
                "- 張力：v17所指的聖山是指西奈山、示羅還是預示耶路撒冷聖殿？（evangelical vs critical）\n"
                + ("長文填充" * 120)
            ),
        }
        # Only stopword Strongs shared -> MUST NOT highlight ★共同神學詞根!
        out_sw = format_kal_card_for_prompt(kh, cur_strongs={"H3588", "H3808"}, max_chars=220)
        self.assertIn("H3588", STOPWORD_STRONGS)
        self.assertNotIn("★共同神學詞根", out_sw)
        self.assertTrue(out_sw.startswith("[可用座標 b=2, c=15, v=12..19]"))

        # Meaningful theological root H2617 shared -> MUST highlight!
        out_real = format_kal_card_for_prompt(kh, cur_strongs={"H3588", "H2617"}, max_chars=220)
        self.assertIn("★共同神學詞根：חֶסֶד(H2617:慈愛)", out_real)
        self.assertNotIn("H3588", out_real)
        self.assertTrue(out_real.startswith("[可用座標 b=2, c=15, v=12..19]"))

    def test_tension_depth_guard_and_repair_whitelist_hint(self) -> None:
        bundle = {
            "group": {
                "b": 9, "c": 17, "v_start": 20, "v_end": 27,
                "verses": [{"v": v, "text": "大衛問站旁邊的人"} for v in range(20, 28)],
                "questions": [],
            },
            "verses_detail": {
                "26": {"words": [{"strong": "H2778", "lemma": "חָרַף", "surface": "חֵרֵף"}]}
            },
        }
        stub_oia = {
            "meta": {"title": "大衛的挑戰", "principle": "神的名不被羞辱", "principle_type": "direct"},
            "layer_notes": {"cues": "轉折明顯", "seven": "動詞密集", "repeats": "重複以色列"},
            "observations": [
                {"kind": "repeat", "point": "觀察一", "support": [{"b": 9, "c": 17, "v": 24}]},
                {"kind": "contrast", "point": "觀察二", "support": [{"b": 9, "c": 17, "v": 26}]},
                {"kind": "order", "point": "觀察三", "support": [{"b": 9, "c": 17, "v": 20}]},
            ],
            "theses": [{"claim": "主旨一", "support": [{"b": 9, "c": 17, "v": 26}]}],
            "answers": [],
            "tensions": [
                {
                    "issue": "歌利亞挑戰的本質",
                    "positions": [
                        {"tradition": "critical", "reading": "僅是單純的軍事挑戰。", "support": [{"b": 9, "c": 17, "v": 23}]},
                        {"tradition": "evangelical", "reading": "此挑戰直接冒犯永生神的軍隊，將戰事升格為對耶和華主權的公開褻瀆。", "support": [{"b": 9, "c": 17, "v": 26}]},
                    ],
                },
                {
                    "issue": "以色列恐懼的成因",
                    "positions": [
                        {"tradition": "reformed", "reading": "以色列眾人因忘記耶和華立約同在的應許，在敵人外在威勢前顯出信心軟弱。", "support": [{"b": 9, "c": 17, "v": 24}]},
                        {"tradition": "critical", "reading": "敘事刻意鋪陳全軍潰退的群體心理，藉此襯托年輕大衛不合常理的挺身而出。", "support": [{"b": 9, "c": 17, "v": 24}]},
                    ],
                },
            ],
            "glossary": [{"orig": "חָרַף", "strong": "H2778", "zh": "罵陣／羞辱"}],
            "segments": [{"v_start": 20, "v_end": 27, "title": "大衛抵營", "basis": "speech", "why": "完整對話"}],
            "applications": [
                {"for_whom": "信徒", "principle": "靠神得勝", "question": "面對威脅時我先看見敵人還是永生神？", "support": [{"b": 9, "c": 17, "v": 26}]},
                {"for_whom": "群體", "principle": "忠於呼召", "question": "我行事是追求賞賜還是維護神名？", "support": [{"b": 9, "c": 17, "v": 25}]},
            ],
            "allusion_notes": [],
            "divergence_notes": [],
        }
        rep = check_oia_json(stub_oia, bundle, lang="zh-HK")
        self.assertFalse(rep["passed"])
        self.assertTrue(any("過短" in e for e in rep["errors"]))
        self.assertTrue(any("稻草人" in e for e in rep["errors"]))

        hint = build_repair_whitelist_hint(bundle)
        self.assertIn("חָרַף(H2778)", hint)
        fb = format_bounce_feedback({"errors": ["[gate3_orig_tokens_glossary] 原文不在詞表"]}, bundle=bundle)
        self.assertIn("חָרַף(H2778)", fb)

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
