"""Unit tests for Project 160 (GO2.1): Group OIA Deterministic Checker."""

from __future__ import annotations

import os
import sys
import unittest

PACK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PACK_DIR not in sys.path:
    sys.path.insert(0, PACK_DIR)

from bibleomecore.group_checker import validate_group_oia


def _valid_sample(lang: str = "en") -> dict:
    if lang == "en":
        return {
            "meta": {"title": "Sower Parallel", "subtitle": "Matt/Mark/Luke", "group_type": "synoptic", "synthesis_summary": "Editorial contrasts."},
            "shared_core": [
                {"point": "Four soils frame hearing the word.", "support": [{"b": 40, "c": 13, "v": 4}, {"b": 42, "c": 8, "v": 5}]},
                {"point": "Good soil bears abundant fruit.", "support": [{"b": 40, "c": 13, "v": 8}, {"b": 42, "c": 8, "v": 8}]},
            ],
            "key_divergences": [
                {"dimension": "Rock vs Moisture", "comparison": "Luke uses G2429 lack of moisture.", "theological_significance": "Highlights internal spiritual dryness.", "strong_terms": ["G2429"], "support": [{"b": 42, "c": 8, "v": 6}]},
                {"dimension": "Yield Ratio", "comparison": "Luke reports only hundredfold.", "theological_significance": "Sharpens binary contrast.", "strong_terms": ["G1542"], "support": [{"b": 42, "c": 8, "v": 8}]},
            ],
            "recontextualization": [],
            "group_tensions": [
                {
                    "issue": "Why do yields differ across Gospels?",
                    "positions": [
                        {"tradition": "Redaction Reading", "reading": "Luke streamlines 30/60/100 into a single hundredfold peak to sharpen hearing vs failing.", "support": [{"b": 42, "c": 8, "v": 8}]},
                        {"tradition": "Oral Performance Reading", "reading": "Jesus likely told the parable multiple times with varied rhetorical rhythms.", "support": [{"b": 40, "c": 13, "v": 8}]},
                    ],
                }
            ],
            "group_insight": {
                "headline": "Moisture vs Sun: Two Diagnoses of Shallow Faith",
                "body": "Placed side by side, Matthew and Mark blame external scorching heat while Luke blames an internal absence of moisture on the rock.",
                "why_cross_passage_only": "Only synoptic comparison exposes the shift from external heat to internal moisture.",
                "support": [{"b": 40, "c": 13, "v": 6}, {"b": 42, "c": 8, "v": 6}],
            },
            "hashtags": [
                {"slug": "faith-doubt", "label": "Faith & Doubt", "category": "spiritual-tension", "source": "insight", "why": "Diagnosing shallow roots."},
                {"slug": "waiting-patience", "label": "Waiting & Patience", "category": "emotions-inner", "source": "application", "why": "Persevering to bear fruit."},
            ],
        }
    return {}


class TestGroupChecker(unittest.TestCase):
    def setUp(self):
        self.refs = {(40, 13, v) for v in range(1, 10)} | {(42, 8, v) for v in range(1, 9)}
        self.strongs = {"G2429", "G1542", "G4687"}

    def test_valid_passes(self):
        errs = validate_group_oia(_valid_sample("en"), group_type="synoptic", allowed_refs=self.refs, allowed_strongs=self.strongs, lang="en")
        self.assertEqual(errs, [])

    def test_catches_hallucinated_ref_and_strong(self):
        bad = _valid_sample("en")
        bad["shared_core"][0]["support"].append({"b": 43, "c": 3, "v": 16})
        bad["key_divergences"][0]["comparison"] += " Also G9999."
        errs = validate_group_oia(bad, group_type="synoptic", allowed_refs=self.refs, allowed_strongs=self.strongs, lang="en")
        self.assertTrue(any("gate2_refs" in e for e in errs))
        self.assertTrue(any("gate3_strongs" in e and "G9999" in e for e in errs))

    def test_catches_unbalanced_tension(self):
        bad = _valid_sample("en")
        bad["group_tensions"][0]["positions"][1]["reading"] = "Short."
        errs = validate_group_oia(bad, group_type="synoptic", allowed_refs=self.refs, allowed_strongs=self.strongs, lang="en")
        self.assertTrue(any("gate4_tensions" in e for e in errs))

    def test_catches_cjk_in_en(self):
        bad = _valid_sample("en")
        bad["meta"]["title"] = "撒種比喻"
        errs = validate_group_oia(bad, group_type="synoptic", allowed_refs=self.refs, allowed_strongs=self.strongs, lang="en")
        self.assertTrue(any("gate5_lang" in e for e in errs))

    def test_catches_strong_code_or_jargon_in_group_insight(self):
        bad = _valid_sample("en")
        bad["group_insight"]["body"] = "Luke uses G2429 in a four-way diff window."
        errs = validate_group_oia(bad, group_type="synoptic", allowed_refs=self.refs, allowed_strongs=self.strongs, lang="en")
        self.assertTrue(any("gate5_insight_prose" in e for e in errs))

    def test_catches_leaked_english_in_zh_group_insight(self):
        zh = _valid_sample("en")
        zh["meta"] = {"title": "撒種比喻", "subtitle": "三福音", "group_type": "synoptic", "synthesis_summary": "對觀精研。"}
        zh["shared_core"][0]["point"] = "四種土壤代表聽道回應。"
        zh["shared_core"][1]["point"] = "好土結出豐盛果實。"
        zh["key_divergences"][0]["comparison"] = "路加指出磐石缺滋潤。"
        zh["key_divergences"][0]["theological_significance"] = "揭示內在枯乾。"
        zh["key_divergences"][1]["comparison"] = "路加只報百倍。"
        zh["key_divergences"][1]["theological_significance"] = "凸顯對比。"
        zh["group_tensions"][0]["issue"] = "為何倍數不同？"
        zh["group_tensions"][0]["positions"][0]["tradition"] = "編輯讀法"
        zh["group_tensions"][0]["positions"][0]["reading"] = "路加簡化為單一收成以突顯聽道分別。"
        zh["group_tensions"][0]["positions"][1]["tradition"] = "口傳讀法"
        zh["group_tensions"][0]["positions"][1]["reading"] = "耶穌在不同場合宣講時調整收成節奏。"
        zh["group_insight"] = {
            "headline": "種子死法有三",
            "body": "路加卻 withholding 不寫那句判詞，令聽眾自行反思。",
            "why_cross_passage_only": "只有並排先睇得出。",
            "support": [{"b": 40, "c": 13, "v": 6}, {"b": 42, "c": 8, "v": 6}],
        }
        errs = validate_group_oia(zh, group_type="synoptic", allowed_refs=self.refs, allowed_strongs=self.strongs, lang="zh-HK")
        self.assertTrue(any("untranslated English" in e and "withholding" in e for e in errs))


if __name__ == "__main__":
    unittest.main()
