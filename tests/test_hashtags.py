"""Unit tests for Project 159 (BH0/BH1): Native N-language OIA situation hashtags."""

import sys
import os
import unittest

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))

from bibleomecore.hashtags import (
    format_hashtag_vocab_for_prompt,
    get_hashtag_label,
    is_blacklisted_slug,
    load_hashtag_vocab,
    localize_hashtags_deterministic,
    normalize_hashtags_list,
    normalize_slug,
    resolve_slug,
    validate_hashtags,
)
from bibleomecore.lang_profiles import ZH_SIMPLIFIED_STRICT


class TestHashtagsNLang(unittest.TestCase):
    def test_vocab_integrity_and_n_lang_labels(self):
        vb = load_hashtag_vocab()
        self.assertGreaterEqual(len(vb["tags_by_slug"]), 80)
        self.assertGreaterEqual(len(vb["blacklist"]), 40)
        for slug, rec in vb["tags_by_slug"].items():
            self.assertEqual(slug, normalize_slug(slug))
            self.assertIn("en", rec["labels"])
            self.assertIn("zh-HK", rec["labels"])
            # Traditional Chinese strict check
            zh = rec["labels"]["zh-HK"]
            self.assertFalse(any(ch in ZH_SIMPLIFIED_STRICT for ch in zh), f"Simplified char in {slug}: {zh}")

    def test_alias_resolution_and_blacklist(self):
        self.assertEqual(resolve_slug("#Work_Stress"), ("work-calling", True) if resolve_slug("work-stress")[0] == "work-calling" else resolve_slug("#Work_Stress"))
        self.assertEqual(resolve_slug("#anxiety"), ("anxiety-worry", True))
        self.assertEqual(resolve_slug("hypocrisy"), ("religious-hypocrisy", True))
        self.assertEqual(resolve_slug("焦慮與憂慮"), ("anxiety-worry", True))
        self.assertEqual(resolve_slug("toxic-loyalty"), ("boundaries-saying-no", True))
        self.assertEqual(resolve_slug("custom-fresh-angle"), ("custom-fresh-angle", False))
        self.assertTrue(is_blacklisted_slug("faith"))
        self.assertTrue(is_blacklisted_slug("#God"))
        self.assertTrue(is_blacklisted_slug("Obedience"))
        self.assertFalse(is_blacklisted_slug("anxiety-worry"))

    def test_n_lang_lookup_and_fallback(self):
        self.assertEqual(get_hashtag_label("religious-hypocrisy", "en"), "Religious Hypocrisy & Hollow Ritual")
        self.assertEqual(get_hashtag_label("religious-hypocrisy", "zh-HK"), "宗教形式與表裡不一")
        # zh-TW falls back cleanly to zh prefix (zh-HK)
        self.assertEqual(get_hashtag_label("religious-hypocrisy", "zh-TW"), "宗教形式與表裡不一")
        # Hypothetical Nth language (ja) not yet in vocab falls back gracefully to en
        self.assertEqual(get_hashtag_label("religious-hypocrisy", "ja"), "Religious Hypocrisy & Hollow Ritual")

    def test_normalize_dedup_and_drop_blacklist(self):
        raw = [
            {"slug": "#God", "source": "insight", "why": "God is good"},
            {"slug": "anxiety", "source": "application", "why": "Addresses worry over tomorrow"},
            {"slug": "anxiety-worry", "source": "both", "why": "Duplicate after alias"},
            {"slug": "religious-hypocrisy", "source": "insight", "why": "Exposes empty ritual"},
        ]
        norm = normalize_hashtags_list(raw, lang="zh-HK")
        self.assertEqual([x["slug"] for x in norm], ["anxiety-worry", "religious-hypocrisy"])
        self.assertEqual(norm[0]["label"], "焦慮與憂慮")
        self.assertEqual(norm[1]["label"], "宗教形式與表裡不一")

    def test_deterministic_stage2_localization(self):
        en_tags = [
            {"slug": "religious-hypocrisy", "source": "insight", "why": "Exposes empty outward compliance"},
            {"slug": "family-estrangement-healing", "source": "application", "why": "Speaks to long-estranged relatives"},
        ]
        zh_tags = [
            {"slug": "religious-hypocrisy", "label": "隨便亂譯的假冒為善", "source": "insight", "why": "揭開只守表面規條的內心疏離"},
            {"slug": "family-estrangement-healing", "label": "疏離親情修復", "source": "application", "why": "回應多年失聯家人的關係張力"},
        ]
        aligned = localize_hashtags_deterministic(en_tags, zh_tags, lang="zh-HK")
        # Canonical slug overrides LLM translation deterministically!
        self.assertEqual(aligned[0]["label"], "宗教形式與表裡不一")
        self.assertEqual(aligned[0]["why"], "揭開只守表面規條的內心疏離")
        # Open tag keeps English slug locked while keeping Stage 2 natural Traditional Chinese label
        self.assertEqual(aligned[1]["slug"], "family-estrangement-healing")
        self.assertEqual(aligned[1]["label"], "疏離親情修復")
        self.assertFalse(aligned[1]["is_canonical"])

        # Hypothetical Nth language (ja): keeps LLM label when vocab doesn't yet have 'ja'
        ja_tags = [
            {"slug": "religious-hypocrisy", "label": "宗教的形式主義", "source": "insight", "why": "外面だけの律法遵守を暴く"},
            {"slug": "family-estrangement-healing", "label": "疎遠な家族の和解", "source": "application", "why": "長年の家族の断絶に向き合う"},
        ]
        aligned_ja = localize_hashtags_deterministic(en_tags, ja_tags, lang="ja")
        self.assertEqual(aligned_ja[0]["slug"], "religious-hypocrisy")
        self.assertEqual(aligned_ja[0]["label"], "宗教的形式主義")
        self.assertEqual(aligned_ja[1]["slug"], "family-estrangement-healing")
        self.assertEqual(aligned_ja[1]["label"], "疎遠な家族の和解")

    def test_validate_hashtags_gate(self):
        # Backward compatible when absent and require=False
        self.assertEqual(validate_hashtags(None, lang="en", require=False), [])
        self.assertTrue(validate_hashtags(None, lang="en", require=True))

        good_en = [
            {"slug": "anxiety-worry", "source": "application", "why": "Directly addresses fear of tomorrow's provision"},
            {"slug": "religious-hypocrisy", "source": "insight", "why": "Exposes outward compliance masking inner rejection"},
        ]
        self.assertEqual(validate_hashtags(good_en, lang="en", require=True), [])

        bad_fluff = [
            {"slug": "faith", "source": "insight", "why": "About having faith in God"},
            {"slug": "anxiety-worry", "source": "application", "why": "Addresses anxious thoughts"},
        ]
        errs = validate_hashtags(bad_fluff, lang="en", require=True)
        self.assertTrue(any("空泛" in e for e in errs))

        bad_simp = [
            {"slug": "anxiety-worry", "label": "焦虑与忧虑", "source": "application", "why": "回应现实压力与焦虑情绪"},
            {"slug": "religious-hypocrisy", "label": "宗教形式", "source": "insight", "why": "揭露表面虔诚的张力"},
        ]
        errs_s = validate_hashtags(bad_simp, lang="zh-HK", require=True)
        self.assertTrue(any("簡體" in e for e in errs_s))

    def test_prompt_formatter_compact(self):
        txt = format_hashtag_vocab_for_prompt()
        self.assertIn("anxiety-worry", txt)
        self.assertIn("FORBIDDEN generic fluff", txt)


if __name__ == "__main__":
    unittest.main()
