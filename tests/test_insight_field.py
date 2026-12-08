"""Unit tests for the OIA `insight` (洞見) field across checker, gateway, and KAL."""

from __future__ import annotations

import copy
import json
import unittest

from bibleomecore.checker import autofill_missing_glossary, check_oia_json, extract_json_object
from bibleomecore.gateway import (
    JUDGE_JSON_SCHEMA,
    _compact_for_judge,
    _sanitize_source_quotes,
    backfill_missing_sections,
    build_localize_prompt,
    build_oia_json_schema,
    judge_localized_pair,
    load_locale_pack,
    lock_structure_from_en,
)
from bibleomecore.oia_kal import distill_oia_card


def _make_bundle(lang: str = "zh-HK") -> dict:
    return {
        "passage_id": 12517,
        "lang": lang,
        "group": {
            "passage_id": 12517,
            "b": 1,
            "c": 1,
            "v_start": 1,
            "v_end": 5,
            "ref": "創世記 1:1-5" if lang != "en" else "Genesis 1:1-5",
            "verses": [
                {"v": 1, "text": "起初，神創造天地。" if lang != "en" else "In the beginning, God created the heavens and the earth."},
                {"v": 2, "text": "地是空虛混沌，淵面黑暗；神的靈運行在水面上。" if lang != "en" else "The earth was formless and empty; darkness was over the deep."},
                {"v": 3, "text": "神說：「要有光」，就有了光。" if lang != "en" else "God said, 'Let there be light,' and there was light."},
                {"v": 4, "text": "神看光是好的，就把光暗分開了。" if lang != "en" else "God saw that the light was good, and divided light from darkness."},
                {"v": 5, "text": "神稱光為「晝」，稱暗為「夜」。有晚上，有早晨，這是頭一日。" if lang != "en" else "God called the light Day and the darkness Night."},
            ],
            "questions": [{"cls": "A", "q": "神喺呢段經文做咗邊啲動作？" if lang != "en" else "What actions does God perform in vv.1-5?"}],
            "anchors": [],
            "xt_verses": [],
        },
        "verses_detail": {
            "1": {
                "words": [
                    {"surface": "בָּרָא", "lemma": "בָּרָא", "strong": "H1254", "zh_span": "創造", "definition": "to create"},
                    {"surface": "אֱלֹהִים", "lemma": "אֱלֹהִים", "strong": "H430", "zh_span": "神", "definition": "God"},
                ]
            },
            "3": {
                "words": [
                    {"surface": "אוֹר", "lemma": "אוֹר", "strong": "H216", "zh_span": "光", "definition": "light"},
                ]
            },
            "4": {
                "words": [
                    {"surface": "חֹשֶׁךְ", "lemma": "חֹשֶׁךְ", "strong": "H2822", "zh_span": "暗", "definition": "darkness"},
                ]
            },
        },
        "allusions": {},
        "xrefs": {},
    }


def _make_oia_zh() -> dict:
    return {
        "meta": {
            "title": "起初說話與分開光暗",
            "principle": "神藉說話從混沌中劃定秩序與邊界。",
            "principle_type": "direct",
            "sensitive": 0,
        },
        "segments": [
            {"level": 1, "v_start": 1, "v_end": 2, "title": "起初創造與淵面混沌", "basis": "scene", "why": "先交代起初背景與混沌狀態"},
            {"level": 1, "v_start": 3, "v_end": 5, "title": "神說話造光與命名晝夜", "basis": "speech", "why": "轉入神首次發聲命令並劃分晝夜"},
        ],
        "observations": [
            {"kind": "repeat", "point": "五節內神連續出現作主語，動詞依序為創造、說、看、分開、稱。", "support": [{"b": 1, "c": 1, "v": 1}, {"b": 1, "c": 1, "v": 3}]},
            {"kind": "contrast", "point": "經文並未消滅黑暗，而是把光暗分開並分別命名為晝與夜。", "support": [{"b": 1, "c": 1, "v": 4}, {"b": 1, "c": 1, "v": 5}]},
            {"kind": "order", "point": "時間記號先講有晚上再講有早晨，然後定為頭一日。", "support": [{"b": 1, "c": 1, "v": 5}]},
        ],
        "layer_notes": {
            "cues": "由第三節神首次發聲起，敘事由靜態背景轉入有節奏嘅創造行動。",
            "seven": "全段唯一主動者是神，未有其他受造者發聲或協作。",
            "repeats": "重複詞光與暗貫穿三至五節，將焦點鎖定在劃界而非消滅。",
        },
        "theses": [
            {"claim": "開篇動詞 בָּרָא 只以神為主語，顯明創造並非與既有神明爭戰。", "support": [{"b": 1, "c": 1, "v": 1}]},
            {"claim": "命名晝夜顯出主權在於劃定界線，而非抹除黑夜嘅存在。", "support": [{"b": 1, "c": 1, "v": 4}, {"b": 1, "c": 1, "v": 5}]},
        ],
        "answers": [
            {"question": "神喺呢段經文做咗邊啲動作？", "answer": "神創造天地、發聲造光、察看光為好、分開光暗並為晝夜命名。", "support": [{"b": 1, "c": 1, "v": 1}, {"b": 1, "c": 1, "v": 5}]},
        ],
        "tensions": [
            {
                "issue": "創世記一章一節是獨立宣言抑或時間從句？",
                "positions": [
                    {"tradition": "reformed", "reading": "傳統讀法把第一節視為獨立子句，宣告神從無中創造整個宇宙秩序。", "support": [{"b": 1, "c": 1, "v": 1}]},
                    {"tradition": "critical", "reading": "文法學者指出開首介詞結構亦可作時間從句，聚焦神開始賦予混沌以功用。", "support": [{"b": 1, "c": 1, "v": 1}, {"b": 1, "c": 1, "v": 2}]},
                ],
            },
            {
                "issue": "未造太陽前出現嘅光屬何種性質？",
                "positions": [
                    {"tradition": "patristic", "reading": "早期教父多將頭一日之光理解為神先設下時間與創造次序嘅記號，不依賴天體。", "support": [{"b": 1, "c": 1, "v": 3}]},
                    {"tradition": "evangelical", "reading": "近代福音派釋經常指出神本身先賜下光照，第四日才設立光體作晝夜記號。", "support": [{"b": 1, "c": 1, "v": 3}, {"b": 1, "c": 1, "v": 5}]},
                ],
            },
        ],
        "applications": [
            {"for_whom": "面對人生混亂與未知邊界嘅決策者", "principle": "秩序始於分辨與劃界而非勉強消滅一切黑夜。", "question": "喺你眼前最混亂嘅處境入面，邊條界線係最需要先被誠實劃清嘅？", "support": [{"b": 1, "c": 1, "v": 4}]},
            {"for_whom": "習慣用勞碌證明價值嘅同工", "principle": "神嘅創造喺黑夜與清晨之間設下節律，並先稱之為好。", "question": "當你睇唔見即時成果時，會唔會仍然相信黑夜都喺神嘅節律之內？", "support": [{"b": 1, "c": 1, "v": 5}]},
        ],
        "insight": {
            "headline": "神第一件創造唔係消滅黑暗，而係為黑暗劃定邊界同命名",
            "body": "好多讀者以為神造 אוֹר 就代表黑暗從此消失，但第四至五節刻意保留 חֹשֶׁךְ，只係將光暗分開並親自命名為「晝」與「夜」。喺古近東神話入面，神明要打贏混沌怪獸先有秩序；呢段經文卻用一句話就將混沌納入受造節律，連黑夜都成為神劃界之下嘅時間結構。",
            "support": [{"b": 1, "c": 1, "v": 3}, {"b": 1, "c": 1, "v": 4}, {"b": 1, "c": 1, "v": 5}],
        },
        "allusion_notes": [],
        "divergence_notes": [],
        "glossary": [
            {"orig": "בָּרָא", "strong": "H1254", "zh": "創造"},
            {"orig": "אוֹר", "strong": "H216", "zh": "光"},
            {"orig": "חֹשֶׁךְ", "strong": "H2822", "zh": "黑暗"},
        ],
    }


class TestInsightField(unittest.TestCase):
    def test_valid_insight_passes_when_required(self) -> None:
        b = _make_bundle("zh-HK")
        data = _make_oia_zh()
        rep = check_oia_json(data, b, lang="zh-HK", require_insight=True)
        self.assertTrue(rep["passed"], rep["errors"])

    def test_legacy_without_insight_backward_compat_and_strict_mode(self) -> None:
        b = _make_bundle("zh-HK")
        legacy = _make_oia_zh()
        legacy.pop("insight")
        rep_compat = check_oia_json(legacy, b, lang="zh-HK")
        self.assertTrue(rep_compat["passed"], rep_compat["errors"])
        rep_strict = check_oia_json(legacy, b, lang="zh-HK", require_insight=True)
        self.assertFalse(rep_strict["passed"])
        self.assertTrue(any("insight" in e for e in rep_strict["errors"]))

    def test_bad_insight_coord_and_preachy_caught(self) -> None:
        b = _make_bundle("zh-HK")
        bad = _make_oia_zh()
        bad["insight"]["support"] = [{"b": 1, "c": 1, "v": 99}]
        bad["insight"]["body"] = "我們必須緊記神創造光暗嘅大能，每日都要儆醒禱告順服安排。"
        rep = check_oia_json(bad, b, lang="zh-HK", require_insight=True)
        self.assertFalse(rep["passed"])
        self.assertTrue(any("insight.support" in e for e in rep["errors"]))
        self.assertTrue(any("insight.body" in e for e in rep["errors"]))

    def test_insight_orig_token_checked_and_autofilled(self) -> None:
        b = _make_bundle("zh-HK")
        data = _make_oia_zh()
        # Drop חֹשֶׁךְ from glossary — cited ONLY in insight.body!
        data["glossary"] = [g for g in data["glossary"] if g["strong"] != "H2822"]
        rep_before = check_oia_json(data, b, lang="zh-HK", require_insight=True)
        self.assertFalse(rep_before["passed"])
        self.assertTrue(any("insight.body" in e and "glossary" in e for e in rep_before["errors"]))
        added = autofill_missing_glossary(data, b, lang="zh-HK")
        self.assertTrue(any("H2822" in x for x in added))
        rep_after = check_oia_json(data, b, lang="zh-HK", require_insight=True)
        self.assertTrue(rep_after["passed"], rep_after["errors"])

    def test_gateway_locks_and_backfills_insight(self) -> None:
        b = _make_bundle("zh-HK")
        en_oia = _make_oia_zh()
        en_oia["insight"] = {
            "headline": "God does not erase darkness; He sets its boundary and names it",
            "body": "Instead of destroying darkness, God separates light from darkness and names both Day and Night, turning chaos into ordered rhythm.",
            "support": [{"b": 1, "c": 1, "v": 4}, {"b": 1, "c": 1, "v": 5}],
        }
        loc_obj = _make_oia_zh()
        loc_obj["insight"]["support"] = [{"b": 1, "c": 1, "v": 1}]  # wrong coord
        locked = lock_structure_from_en(loc_obj, en_oia, b, load_locale_pack("zh-HK"))
        self.assertEqual(locked["insight"]["support"], [{"b": 1, "c": 1, "v": 4}, {"b": 1, "c": 1, "v": 5}])

        # Backfill when dropped in Stage 2
        dropped = _make_oia_zh()
        dropped.pop("insight")
        called = {"n": 0}

        def _fake_llm(_msgs):
            called["n"] += 1
            return json.dumps({"insight": _make_oia_zh()["insight"]}, ensure_ascii=False)

        filled = backfill_missing_sections(dropped, en_oia, b, load_locale_pack("zh-HK"), llm_call=_fake_llm)
        self.assertEqual(filled, ["insight"])
        self.assertEqual(called["n"], 1)
        self.assertIn("headline", dropped["insight"])

        # Legacy EN without insight must NOT trigger backfill
        legacy_en = copy.deepcopy(en_oia)
        legacy_en.pop("insight")
        legacy_loc = _make_oia_zh()
        legacy_loc.pop("insight")
        called["n"] = 0
        filled2 = backfill_missing_sections(legacy_loc, legacy_en, b, load_locale_pack("zh-HK"), llm_call=_fake_llm)
        self.assertEqual(filled2, [])
        self.assertEqual(called["n"], 0)

        # Prompt mentions insight
        prompt = build_localize_prompt(en_oia, b, load_locale_pack("zh-HK"))
        self.assertIn("`insight`", prompt)

    def test_kal_distill_includes_insight(self) -> None:
        data = _make_oia_zh()
        _, summary, _, _ = distill_oia_card(
            pid=12517, ref="創世記 1:1-5", b=1, c=1, v_start=1, v_end=5, data=data
        )
        self.assertIn("核心洞見：", summary)
        self.assertIn("神第一件創造唔係消滅黑暗", summary)

    def test_insight_blocks_jargon_translit_and_principle_recycling(self) -> None:
        b = _make_bundle("zh-HK")

        # 1) ZH academic jargon blocked
        bad_jargon = _make_oia_zh()
        bad_jargon["insight"]["headline"] = "從身體解剖到本體論的認識論閉環"
        rep1 = check_oia_json(bad_jargon, b, lang="zh-HK", require_insight=True)
        self.assertFalse(rep1["passed"])
        self.assertTrue(any("學院黑話" in e for e in rep1["errors"]), rep1["errors"])

        # 2) Principle recycling blocked
        bad_dup = _make_oia_zh()
        bad_dup["insight"]["body"] = "這段指出神藉說話從混沌中劃定秩序與邊界，成為天地開始嘅基礎。"
        rep2 = check_oia_json(bad_dup, b, lang="zh-HK", require_insight=True)
        self.assertFalse(rep2["passed"])
        self.assertTrue(any("meta.principle" in e for e in rep2["errors"]), rep2["errors"])

        # 3) EN academic jargon + romanized transliteration blocked
        b_en = _make_bundle("en")
        en_data = _make_oia_zh()
        en_data["meta"] = {
            "title": "Light Divided from Darkness",
            "principle": "God brings ordered rhythm to chaos by speaking and setting clear boundaries.",
            "principle_type": "direct",
            "sensitive": 0,
        }
        en_data["segments"] = [
            {"level": 1, "v_start": 1, "v_end": 2, "title": "Opening chaos", "basis": "scene", "why": "Sets the formless backdrop"},
            {"level": 1, "v_start": 3, "v_end": 5, "title": "First speech and naming", "basis": "speech", "why": "God speaks light into being"},
        ]
        en_data["observations"] = [
            {"kind": "repeat", "point": "God is the sole grammatical subject of five verbs across vv.1-5.", "support": [{"b": 1, "c": 1, "v": 1}]},
            {"kind": "contrast", "point": "Darkness is separated and named rather than erased in vv.4-5.", "support": [{"b": 1, "c": 1, "v": 4}]},
            {"kind": "order", "point": "Evening precedes morning before the text labels the first day.", "support": [{"b": 1, "c": 1, "v": 5}]},
        ]
        en_data["layer_notes"] = {
            "cues": "God's first spoken word in v.3 turns the narrative from stillness into rhythmic action.",
            "seven": "God is the sole actor in vv.1-5; no rival figure speaks or acts.",
            "repeats": "Light and darkness repeat across vv.3-5 to frame separation rather than destruction.",
        }
        en_data["theses"] = [
            {"claim": "Opening with בָּרָא attributes creation exclusively to God without cosmic combat.", "support": [{"b": 1, "c": 1, "v": 1}]},
            {"claim": "Naming Night shows divine rule works through boundary-setting rather than erasing darkness.", "support": [{"b": 1, "c": 1, "v": 5}]},
        ]
        en_data["answers"] = [
            {"question": "What actions does God perform in vv.1-5?", "answer": "God creates, speaks light, sees it is good, separates light from darkness, and names Day and Night.", "support": [{"b": 1, "c": 1, "v": 1}, {"b": 1, "c": 1, "v": 5}]},
        ]
        en_data["tensions"] = [
            {
                "issue": "Is Genesis 1:1 an independent title sentence or a temporal clause?",
                "positions": [
                    {"tradition": "reformed", "reading": "Traditional exegesis reads v.1 as an independent declaration of absolute creation out of nothing.", "support": [{"b": 1, "c": 1, "v": 1}]},
                    {"tradition": "critical", "reading": "Grammarians note the construct syntax can open a temporal clause introducing God's ordering of chaos.", "support": [{"b": 1, "c": 1, "v": 1}, {"b": 1, "c": 1, "v": 2}]},
                ],
            },
            {
                "issue": "How does light exist in v.3 before the sun appears on day four?",
                "positions": [
                    {"tradition": "patristic", "reading": "Early fathers treated day-one light as God's own inaugural illumination establishing cosmic time.", "support": [{"b": 1, "c": 1, "v": 3}]},
                    {"tradition": "evangelical", "reading": "Many evangelical commentators read light as a real temporal sequence later assigned to celestial bodies.", "support": [{"b": 1, "c": 1, "v": 3}, {"b": 1, "c": 1, "v": 5}]},
                ],
            },
        ]
        en_data["applications"] = [
            {"for_whom": "Leaders facing unstructured organizational chaos", "principle": "Order begins with clear boundaries rather than trying to eliminate every unknown.", "question": "Where are you trying to erase uncertainty instead of naming clear boundaries within it?", "support": [{"b": 1, "c": 1, "v": 4}]},
            {"for_whom": "Exhausted workers measuring worth by nonstop output", "principle": "Creation's first day begins with evening before morning.", "question": "How would your pace shift if rest came before productivity rather than after?", "support": [{"b": 1, "c": 1, "v": 5}]},
        ]
        en_data["glossary"] = [{"orig": "בָּרָא", "strong": "H1254", "zh": "to create"}]
        en_data["insight"] = {
            "headline": "From Somatic Chaos to Ontological Light",
            "body": "The text uses hebel and ṭôwb to show a vertical-horizontal tension where darkness becomes ordered.",
            "support": [{"b": 1, "c": 1, "v": 4}],
        }
        rep3 = check_oia_json(en_data, b_en, lang="en", require_insight=True)
        self.assertFalse(rep3["passed"])
        self.assertTrue(any("學院腔" in e for e in rep3["errors"]), rep3["errors"])
        self.assertTrue(any("拉丁音譯" in e for e in rep3["errors"]), rep3["errors"])

        # Clean, vivid EN insight passes!
        en_data["insight"] = {
            "headline": "God does not erase darkness; He gives it a boundary and a name",
            "body": "Most readers expect the arrival of light in v.3 to abolish darkness altogether. Instead, vv.4-5 leave darkness intact, draw a sharp border between light and dark, and name both Day and Night — turning raw chaos into an ordered rhythm.",
            "support": [{"b": 1, "c": 1, "v": 4}, {"b": 1, "c": 1, "v": 5}],
        }
        rep4 = check_oia_json(en_data, b_en, lang="en", require_insight=True)
        self.assertTrue(rep4["passed"], rep4["errors"])

    def test_json_repair_unescaped_quotes_and_single_line_missing_comma(self) -> None:
        # 1) Unescaped ASCII double quotes inside Chinese prose (exact Qwen failure pattern!)
        raw1 = '{"meta": {"title": "死塵中的崩解"}, "insight": {"headline": "鎔化之心", "body": "14節使用"蠟"是詩篇最銳利的工具，描繪"公牛"的外部壓力。"}}'
        obj1, err1 = extract_json_object(raw1)
        self.assertIsNone(err1)
        self.assertIsInstance(obj1, dict)
        self.assertIn('"蠟"', obj1["insight"]["body"])
        self.assertIn('"公牛"', obj1["insight"]["body"])

        # 2) Unescaped quote followed by comma + prose word
        raw2 = '{"body": "He said "light", and saw it was good.", "ok": true}'
        obj2, err2 = extract_json_object(raw2)
        self.assertIsNone(err2)
        self.assertEqual(obj2["body"], 'He said "light", and saw it was good.')
        self.assertTrue(obj2["ok"])

        # 3) Single-line missing comma before next object key
        raw3 = '{"headline": "Title" "body": "Content here"}'
        obj3, err3 = extract_json_object(raw3)
        self.assertIsNone(err3)
        self.assertEqual(obj3, {"headline": "Title", "body": "Content here"})

        # 4) Raw newline inside JSON string
        raw4 = '{"headline": "Line1\nLine2", "body": "ok"}'
        obj4, err4 = extract_json_object(raw4)
        self.assertIsNone(err4)
        self.assertEqual(obj4["headline"], "Line1\nLine2")

    def test_gateway_quote_sanitizer_schema_and_judge_includes_insight_anti_jargon(self) -> None:
        src = {
            "theses": [{"claim": 'God said "let there be light" here.'}],
            "divergence_notes": [{"v": 3, "readings": [{"rendering": 'And God said, "Let there be light"', "represents": 'Literal "quote"'}]}],
        }
        san = _sanitize_source_quotes(src)
        self.assertEqual(san["theses"][0]["claim"], "God said 'let there be light' here.")
        self.assertEqual(san["divergence_notes"][0]["readings"][0]["rendering"], 'And God said, "Let there be light"')
        self.assertEqual(san["divergence_notes"][0]["readings"][0]["represents"], "Literal 'quote'")

        sch12 = build_oia_json_schema(include_insight=True)
        self.assertIn("insight", sch12["required"])
        self.assertEqual(len(sch12["required"]), 12)
        sch11 = build_oia_json_schema(include_insight=False)
        self.assertNotIn("insight", sch11["required"])
        self.assertEqual(len(sch11["required"]), 11)
        self.assertEqual(JUDGE_JSON_SCHEMA["required"], ["winner", "reason"])

        oia = _make_oia_zh()
        comp = _compact_for_judge(oia)
        self.assertIn("insight", comp)
        self.assertIn("headline", comp["insight"])

        seen_prompts: list[str] = []

        def _fake_judge(msgs):
            seen_prompts.append(msgs[-1]["content"])
            return '{"winner": "A", "reason": "Vivid insight without academic jargon"}'

        b = _make_bundle("zh-HK")
        winner, reason = judge_localized_pair(oia, oia, oia, b, load_locale_pack("zh-HK"), judge_call=_fake_judge)
        self.assertIn(winner, ("host", "peer"))
        self.assertIn("insight", seen_prompts[0])
        self.assertIn("本體論", seen_prompts[0])
        self.assertIn("HEAVILY PENALIZE pretentious academic jargon", seen_prompts[0])


if __name__ == "__main__":
    unittest.main()
