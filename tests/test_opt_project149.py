"""Comprehensive regression tests for Project 149 (OPT0–OPT4)."""

from __future__ import annotations

import copy
import json
import os
import sys
import unittest

PACK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PACK_DIR not in sys.path:
    sys.path.insert(0, PACK_DIR)

from bibleomecore.checker import check_oia_json, extract_json_object
from bibleomecore.client import build_o_layer_prompt, extract_polysemy_hints
from bibleomecore.lang_profiles import ZH_SIMPLIFIED_STRICT, get_profile


def _mock_bundle(b: int = 10, c: int = 7, v0: int = 4, v1: int = 6) -> dict:
    return {
        "passage_id": 13859,
        "lang": "zh-HK",
        "group": {
            "b": b,
            "c": c,
            "v_start": v0,
            "v_end": v1,
            "ref": f"book{b} {c}:{v0}-{v1}",
            "superscription": "大衛的詩" if b == 19 else None,
            "turning_verse": v0 + 1,
            "verses": [
                {"v": v0, "text": "耶和華的話臨到拿單"},
                {"v": v0 + 1, "text": "你豈可建造殿宇給我居住呢"},
                {"v": v1, "text": "耶和華必為你建立家室"},
            ],
            "who": ["拿單", "大衛"],
            "where": [],
            "when": [],
            "cues": {},
            "repeats": [],
            "signals": [{"label": "主題：國度·約"}],
            "anchors": [],
            "xt_verses": [
                {"v": v0 + 1, "xt_var_pct": 85, "xt_high": True, "xt_texts": {"cut": "殿宇", "kjv": "an house"}},
            ],
            "questions": [{"cls": "A", "q": "本段人物係邊個？"}],
        },
        "xrefs": {},
        "allusions": {},
        "verses_detail": {
            str(v0): {"words": [{"surface": "דְּבַר", "lemma": "דָּבָר", "strong": "H1697", "morph": "HNcmsc", "definition": "1) speech, word"}]},
            str(v0 + 1): {"words": [{"surface": "בַיִת", "lemma": "בַּיִת", "strong": "H1004", "morph": "HNcmsa", "definition": "1) house; 2) household, family, dynasty"}]},
            str(v1): {"words": [{"surface": "בַּיִת", "lemma": "בַּיִת", "strong": "H1004", "morph": "HNcmsa", "definition": "1) house; 2) household, family, dynasty"}]},
        },
        "bibleml": {
            "person_shifts": ["第 5 節由第三人稱轉為第一人稱直接宣告"],
            "loss_features": {str(v1): [{"label": "希伯來文同字根雙關（殿宇／家室）"}]},
        },
    }


def _valid_zh_payload(b: int = 10, c: int = 7, v0: int = 4, v1: int = 6) -> dict:
    sup = [{"b": b, "c": c, "v": v0 + 1}]
    return {
        "meta": {"title": "神建家室", "principle": "神的盟約超越人的建造。", "principle_type": "abstracted", "sensitive": 0},
        "segments": [{"level": 1, "v_start": v0, "v_end": v1, "title": "神諭反轉", "basis": "speech", "why": "耶和華透過拿單回應"}],
        "observations": [
            {"kind": "repeat", "point": "原文 בַּיִת 於第 5 與第 6 節重複出現。", "support": sup},
            {"kind": "contrast", "point": "第 5 節提建殿，第 6 節提建家室。", "support": sup},
            {"kind": "actor", "point": "耶和華透過拿單向大衛發話。", "support": [{"b": b, "c": c, "v": v0}]},
        ],
        "layer_notes": {"cues": "第 5 節以反問開啟對話", "seven": "主角由大衛轉為耶和華", "repeats": "בַּיִת 串聯殿宇與王朝"},
        "theses": [
            {"claim": "神以 בַּיִת 雙關反轉大衛建殿的計劃，主動為大衛建立家室。", "support": sup},
            {"claim": "盟約的根基在神的主權而非人的建築。", "support": [{"b": b, "c": c, "v": v1}]},
        ],
        "answers": [{"question": "本段人物係邊個？", "answer": "耶和華、拿單與大衛。", "support": [{"b": b, "c": c, "v": v0}]}],
        "tensions": [
            {
                "issue": "反問句是否全面否定建殿本身？",
                "positions": [
                    {"reading": "強調神回應的重心在於時機與建殿者未定，而非永久否定大衛建殿敬拜的心志。", "support": sup, "tradition": "covenant"},
                    {"reading": "強調耶和華游牧會幕傳統不受固定建築物限制的超越性與主權自由。", "support": sup, "tradition": "reformed"},
                ],
            },
            {
                "issue": "家室應許的指向範圍為何？",
                "positions": [
                    {"reading": "按上下文歷史語境直接指向所羅門與大衛歷史王朝在耶路撒冷延續的應許。", "support": [{"b": b, "c": c, "v": v1}], "tradition": "jewish"},
                    {"reading": "在整本聖經救贖史脈絡下最終指向彌賽亞永恆國度與永遠堅立的寶座。", "support": [{"b": b, "c": c, "v": v1}], "tradition": "evangelical"},
                ],
            },
        ],
        "applications": [
            {"for_whom": "急於為神成就大事的領袖", "principle": "人的熱心仍須降服於神的藍圖。", "question": "當神打斷你的計劃時，你會如何回應？", "support": sup},
            {"for_whom": "感到自身有限的服事者", "principle": "神主動立約建立人。", "question": "你是否正試圖靠建造外在成果來換取神的悅納？", "support": sup},
        ],
        "allusion_notes": [],
        "divergence_notes": [
            {"v": v0 + 1, "note": "關於殿宇與家屋的譯法差異。", "readings": [{"trans": ["cut"], "rendering": "殿宇", "represents": "強調宗教聖殿意義"}, {"trans": ["kjv"], "rendering": "an house", "represents": "保留家屋與殿宇雙關"}]}
        ],
        "glossary": [{"orig": "בַּיִת", "strong": "H1004", "zh": "家室／殿宇"}],
    }


class TestProject149Upgrades(unittest.TestCase):
    def test_opt0_lang_profiles_zh_and_en(self) -> None:
        zh = get_profile("zh-HK")
        en = get_profile("en")
        cn = get_profile("zh-CN")
        self.assertTrue(zh.forbid_simplified)
        self.assertTrue(zh.ban_latin_in_prose)
        self.assertFalse(en.forbid_simplified)
        self.assertFalse(en.ban_latin_in_prose)
        self.assertFalse(cn.forbid_simplified)
        self.assertFalse(zh.char_allowed("ঘ"))  # Bengali rejected in zh-HK
        self.assertFalse(en.char_allowed("ঘ"))  # Bengali rejected in en
        self.assertTrue(zh.char_allowed("繁"))
        self.assertIn("对", ZH_SIMPLIFIED_STRICT)
        self.assertIn("匮", ZH_SIMPLIFIED_STRICT)
        self.assertNotIn("對", ZH_SIMPLIFIED_STRICT)

    def test_opt1_polysemy_and_bibleml_in_prompt(self) -> None:
        b = _mock_bundle()
        hints = extract_polysemy_hints(b, lang="zh-HK")
        self.assertTrue(any(h["strong"] == "H1004" for h in hints))
        prompt = build_o_layer_prompt(b, lang="zh-HK")
        self.assertIn("polysemy_hints", prompt)
        self.assertIn("H1004", prompt)
        self.assertIn("BibleML Level 1", prompt)
        self.assertIn("嚴禁呼叫工具", prompt)

    def test_opt2_catches_bengali_simplified_translit_and_fixes_trans_and_comma(self) -> None:
        b = _mock_bundle()
        base = _valid_zh_payload()
        self.assertTrue(check_oia_json(base, b, lang="zh-HK")["passed"])

        # Bengali gibberish caught
        bad_bn = copy.deepcopy(base)
        bad_bn["applications"][0]["question"] = "你依 ঘুম保持敬畏嗎？"
        rep_bn = check_oia_json(bad_bn, b, lang="zh-HK")
        self.assertFalse(rep_bn["passed"])
        self.assertTrue(any("異常字元" in e for e in rep_bn["errors"]))

        # Simplified char caught in zh-HK, allowed in zh-CN
        bad_s = copy.deepcopy(base)
        bad_s["answers"][0]["answer"] = "這是对象之一。"
        self.assertFalse(check_oia_json(bad_s, b, lang="zh-HK")["passed"])
        self.assertTrue(check_oia_json(bad_s, b, lang="zh-CN")["passed"])

        # Translit ĕlôhîym caught in zh-HK
        bad_tr = copy.deepcopy(base)
        bad_tr["theses"][0]["claim"] = "神（ĕlôhîym）以 בַּיִת 反轉計劃。"
        self.assertFalse(check_oia_json(bad_tr, b, lang="zh-HK")["passed"])

        # String trans normalized cleanly to list
        str_tr = copy.deepcopy(base)
        str_tr["divergence_notes"][0]["readings"][0]["trans"] = "cut"
        rep_tr = check_oia_json(str_tr, b, lang="zh-HK")
        self.assertTrue(rep_tr["passed"], rep_tr["errors"])
        self.assertEqual(rep_tr["parsed"]["divergence_notes"][0]["readings"][0]["trans"], ["cut"])

        # Single missing comma JSON leniently parsed
        broken_json = '{\n  "a": "hello"\n  "b": 123\n}'
        obj, err = extract_json_object(broken_json)
        self.assertIsNone(err)
        self.assertEqual(obj, {"a": "hello", "b": 123})

    def test_opt2_en_profile_allows_english_prose_and_gloss(self) -> None:
        b = _mock_bundle()
        en_payload = {
            "meta": {"title": "God Builds a House", "principle": "God's covenant transcends human building.", "principle_type": "abstracted", "sensitive": 0},
            "segments": [{"level": 1, "v_start": 4, "v_end": 6, "title": "Oracle Reversal", "basis": "speech", "why": "YHWH responds via Nathan"}],
            "observations": [
                {"kind": "repeat", "point": "The noun בַּיִת recurs across verses 5 and 6.", "support": [{"b": 10, "c": 7, "v": 5}]},
                {"kind": "contrast", "point": "Verse 5 speaks of a house of cedar while verse 6 promises a dynasty.", "support": [{"b": 10, "c": 7, "v": 6}]},
                {"kind": "actor", "point": "YHWH addresses David through Nathan.", "support": [{"b": 10, "c": 7, "v": 4}]},
            ],
            "layer_notes": {"cues": "A rhetorical question pivots the speech in v5.", "seven": "YHWH becomes the primary actor.", "repeats": "בַּיִת links temple and dynasty."},
            "theses": [
                {"claim": "YHWH inverts David's temple plan through a wordplay on בַּיִת.", "support": [{"b": 10, "c": 7, "v": 5}]},
                {"claim": "Covenant endurance rests on divine initiative.", "support": [{"b": 10, "c": 7, "v": 6}]},
            ],
            "answers": [{"question": "本段人物係邊個？", "answer": "YHWH, Nathan, and David.", "support": [{"b": 10, "c": 7, "v": 4}]}],
            "tensions": [
                {"issue": "Does v5 reject a temple permanently?", "positions": [{"reading": "Defers temple building to David's heir.", "support": [{"b": 10, "c": 7, "v": 5}], "tradition": "covenant"}, {"reading": "Highlights divine freedom from fixed shrines.", "support": [{"b": 10, "c": 7, "v": 5}], "tradition": "reformed"}]},
                {"issue": "Scope of the promised dynasty?", "positions": [{"reading": "Focuses on historical royal succession.", "support": [{"b": 10, "c": 7, "v": 6}], "tradition": "jewish"}, {"reading": "Points forward to the eternal Messiah.", "support": [{"b": 10, "c": 7, "v": 6}], "tradition": "evangelical"}]},
            ],
            "applications": [
                {"for_whom": "Leaders planning grand projects", "principle": "Zeal still submits to God's timing.", "question": "How do you respond when God redirects your best plans?", "support": [{"b": 10, "c": 7, "v": 5}]},
                {"for_whom": "Anxious builders", "principle": "God establishes His people by grace.", "question": "Where are you building for God to earn what He freely promises?", "support": [{"b": 10, "c": 7, "v": 6}]},
            ],
            "allusion_notes": [],
            "divergence_notes": [],
            "glossary": [{"orig": "בַּיִת", "strong": "H1004", "zh": "house / dynasty"}],
        }
        rep = check_oia_json(en_payload, b, lang="en")
        self.assertTrue(rep["passed"], rep["errors"])

    def test_opt3_ot_new_perspective_dual_stance_and_soft_lint(self) -> None:
        b = _mock_bundle(b=1, c=3, v0=4, v1=6)
        base = _valid_zh_payload(b=1, c=3, v0=4, v1=6)
        # OT new_perspective -> Hard Gate 4 error
        bad_np = copy.deepcopy(base)
        bad_np["tensions"][0]["positions"][1]["tradition"] = "new_perspective"
        self.assertFalse(check_oia_json(bad_np, b, lang="zh-HK")["passed"])

        # Dual stance inside one position -> Hard Gate 4 error
        bad_ds = copy.deepcopy(base)
        bad_ds["tensions"][0]["positions"][0]["reading"] = "一種讀法強調時間，另一種讀法強調地點。"
        self.assertFalse(check_oia_json(bad_ds, b, lang="zh-HK")["passed"])

        # Empty boilerplate layer_notes -> Soft warning ONLY (passed stays True!)
        soft = copy.deepcopy(base)
        soft["layer_notes"]["seven"] = "包含人物、地點、時間、對話等元素。"
        rep_soft = check_oia_json(soft, b, lang="zh-HK")
        self.assertTrue(rep_soft["passed"], rep_soft["errors"])
        self.assertTrue(any("soft_layer_notes" in w for w in rep_soft["soft_warnings"]))


if __name__ == "__main__":
    unittest.main()
