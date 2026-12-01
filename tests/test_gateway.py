"""Unit tests for the Three-Layer Gateway localization engine (bibleomecore.gateway)."""

from __future__ import annotations

import unittest

from bibleomecore.gateway import (
    find_stray_latin_tokens,
    lock_structure_from_en,
    prune_excess_uncited_glossary,
    strip_api_labels,
    strip_paren_latin_translits,
)


class TestGatewayLocalization(unittest.TestCase):
    def test_strip_api_labels_removes_readonly_fields(self) -> None:
        oia = {
            "segments": [{"level": 1, "v_start": 1, "v_end": 5, "basis": "speech", "basis_label": "Change of speaker"}],
            "observations": [{"kind": "repeat", "kind_label": "Repetition", "point": "Test"}],
            "tensions": [
                {
                    "issue": "Issue",
                    "positions": [
                        {"tradition": "reformed", "tradition_label": "Reformed", "reading": "A"},
                        {"tradition": "critical", "tradition_label": "Historical-critical", "reading": "B"},
                    ],
                }
            ],
        }
        cleaned = strip_api_labels(oia)
        self.assertNotIn("basis_label", cleaned["segments"][0])
        self.assertNotIn("kind_label", cleaned["observations"][0])
        self.assertNotIn("tradition_label", cleaned["tensions"][0]["positions"][0])
        # Original input untouched
        self.assertIn("basis_label", oia["segments"][0])

    def test_strip_paren_latin_translits_and_find_stray_latin(self) -> None:
        doc = {
            "observations": [
                {"kind": "repeat", "point": "動詞「出去」（wayyetsê）與連接詞（waw）在 v16 出現，對應 H3318（H3318）與 v16。"},
                {"kind": "grammar", "point": "連接詞 ki 在此引出原因，參考 KJV。"},
            ],
            "answers": [
                {"question": "「ʼâkal（吃）」出現 3 次", "answer": "「吃」（H398）連結違背與勞苦。"}
            ],
        }
        stripped = strip_paren_latin_translits(doc)
        self.assertNotIn("wayyetsê", stripped["observations"][0]["point"])
        self.assertNotIn("waw", stripped["observations"][0]["point"])
        self.assertIn("（H3318）", stripped["observations"][0]["point"])
        self.assertIn("KJV", stripped["observations"][1]["point"])

        stray = find_stray_latin_tokens(stripped)
        self.assertEqual(len(stray), 1)
        self.assertIn("`ki`", stray[0])

    def test_lock_structure_cleans_title_suffix_and_glossary_dupes(self) -> None:
        en_oia = {
            "meta": {"title": "Curse and Provision", "principle": "P", "principle_type": "direct", "sensitive": 0},
            "segments": [{"level": 1, "v_start": 16, "v_end": 21, "basis": "scene", "title": "T", "why": "W"}],
            "observations": [{"kind": "repeat", "point": "P", "support": [{"b": 1, "c": 3, "v": 17}]}],
            "theses": [{"claim": "C", "support": [{"b": 1, "c": 3, "v": 21}]}],
            "answers": [{"question": "EN Q", "answer": "A", "support": [{"b": 1, "c": 3, "v": 17}]}],
            "tensions": [
                {
                    "issue": "I",
                    "positions": [
                        {"tradition": "reformed", "reading": "R1", "support": [{"b": 1, "c": 3, "v": 16}]},
                        {"tradition": "critical", "reading": "R2", "support": [{"b": 1, "c": 3, "v": 16}]},
                    ],
                }
            ],
            "applications": [{"for_whom": "F", "principle": "P", "question": "Q?", "support": [{"b": 1, "c": 3, "v": 21}]}],
            "allusion_notes": [{"ref": {"b": 21, "c": 3, "v": 20}, "note": "N"}],
            "glossary": [{"orig": "יִמְשָׁל", "strong": "H4910", "zh": "to rule"}],
        }
        zh_draft = {
            "meta": {"title": "咒詛、命名與皮衣：創世記 3:16-21", "principle": "原則", "principle_type": "abstracted"},
            "segments": [{"level": 2, "v_start": 1, "v_end": 2, "basis": "topic", "basis_label": "Topic", "title": "段", "why": "因"}],
            "observations": [{"kind": "contrast", "point": "觀察", "support": []}],
            "theses": [{"claim": "命題", "support": []}],
            "answers": [{"question": "Wrong Q", "answer": "答", "support": []}],
            "tensions": [
                {
                    "issue": "張力",
                    "positions": [
                        {"tradition": "other", "tradition_label": "Reformed", "reading": "立場一", "support": []},
                        {"tradition": "other", "tradition_label": "Critical", "reading": "立場二", "support": []},
                    ],
                }
            ],
            "applications": [{"for_whom": "受壓者", "principle": "原則", "question": "你如何回應。", "support": []}],
            "allusion_notes": [{"ref": {"b": 1, "c": 1, "v": 1}, "note": "呼應"}],
            "glossary": [{"orig": "wrong", "strong": "H0", "zh": "統治、掌權、統治、支配"}],
        }
        zh_bundle = {"group": {"questions": [{"q": "中文系統問題？"}], "xt_verses": []}}
        locked = lock_structure_from_en(zh_draft, en_oia, zh_bundle)
        self.assertEqual(locked["meta"]["title"], "咒詛、命名與皮衣")
        self.assertEqual(locked["meta"]["principle_type"], "direct")
        self.assertEqual(locked["segments"][0]["v_start"], 16)
        self.assertEqual(locked["segments"][0]["basis"], "scene")
        self.assertNotIn("basis_label", locked["segments"][0])
        self.assertEqual(locked["answers"][0]["question"], "中文系統問題？")
        self.assertEqual(locked["tensions"][0]["positions"][0]["tradition"], "reformed")
        self.assertNotIn("tradition_label", locked["tensions"][0]["positions"][0])
        self.assertTrue(locked["applications"][0]["question"].endswith("？"))
        self.assertEqual(locked["glossary"][0]["orig"], "יִמְשָׁל")
        self.assertEqual(locked["glossary"][0]["strong"], "H4910")
        self.assertEqual(locked["glossary"][0]["zh"], "統治／掌權")

    def test_prune_excess_uncited_glossary_preserves_cited(self) -> None:
        data = {
            "observations": [{"point": "「神」（אֱלֹהִים）出現多次。"}],
            "glossary": [
                {"orig": "אָרֶץ", "strong": "H776", "zh": "地"},
                {"orig": "בָּרָא", "strong": "H1254", "zh": "創造"},
                {"orig": "אָדָם", "strong": "H120", "zh": "人"},
                {"orig": "חַיָּה", "strong": "H2416", "zh": "活物"},
                {"orig": "נֶפֶשׁ", "strong": "H5315", "zh": "生命"},
                {"orig": "פְּרוּ", "strong": "H6509", "zh": "生養"},
                {"orig": "וּרְבוּ", "strong": "H7235", "zh": "眾多"},
                {"orig": "אֱלֹהִים", "strong": "H430", "zh": "神"},
            ],
        }
        removed = prune_excess_uncited_glossary(data)
        self.assertEqual(removed, 1)
        origs = [g["orig"] for g in data["glossary"]]
        self.assertIn("אֱלֹהִים", origs)
        self.assertEqual(len(origs), 7)


if __name__ == "__main__":
    unittest.main()
