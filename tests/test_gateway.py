"""Unit tests for the Language-Agnostic Three-Layer Gateway + Parallel Ensemble (bibleomecore.gateway)."""

from __future__ import annotations

import json
import unittest

from bibleomecore.gateway import (
    apply_locale_cleanups,
    build_localize_prompt,
    check_locale_purity,
    find_stray_latin_tokens,
    load_locale_pack,
    localize_oia_ensemble,
    lock_structure_from_en,
    prune_excess_uncited_glossary,
    strip_api_labels,
    strip_paren_latin_translits,
)


def _sample_en_oia() -> dict:
    return {
        "meta": {"title": "Curse and Provision", "principle": "Judgment and mercy are paired.", "principle_type": "direct", "sensitive": 0},
        "segments": [{"level": 1, "v_start": 16, "v_end": 21, "basis": "scene", "title": "Curse and Covering", "why": "Shift from speech to action."}],
        "observations": [
            {"kind": "repeat", "point": "The root H398 repeats across verses 17-19.", "support": [{"b": 1, "c": 3, "v": 17}]},
            {"kind": "order", "point": "Naming Eve precedes clothing.", "support": [{"b": 1, "c": 3, "v": 20}, {"b": 1, "c": 3, "v": 21}]},
            {"kind": "contrast", "point": "Dust contrasts with mother of all living.", "support": [{"b": 1, "c": 3, "v": 19}, {"b": 1, "c": 3, "v": 20}]},
        ],
        "layer_notes": {
            "cues": "Direct speech gives way to narrative action in v20.",
            "seven": "God, Adam, and Eve interact after the fall.",
            "repeats": "Eating recurs three times to link transgression with toil.",
        },
        "theses": [
            {"claim": "Toil reshapes humanity's relationship with the ground.", "support": [{"b": 1, "c": 3, "v": 17}]},
            {"claim": "Naming Eve affirms continuing life under death's sentence.", "support": [{"b": 1, "c": 3, "v": 20}]},
            {"claim": "Tunics of skin enact tangible provision amid judgment.", "support": [{"b": 1, "c": 3, "v": 21}]},
        ],
        "answers": [{"question": "What is the main theme?", "answer": "Judgment paired with grace.", "support": [{"b": 1, "c": 3, "v": 21}]}],
        "tensions": [
            {
                "issue": "Theological weight of tunics of skin in v21.",
                "positions": [
                    {"tradition": "evangelical", "reading": "Skins foreshadow sacrificial covering through an animal's death.", "support": [{"b": 1, "c": 3, "v": 21}]},
                    {"tradition": "critical", "reading": "Skins depict practical divine care without implying a formal sacrificial system.", "support": [{"b": 1, "c": 3, "v": 21}]},
                ],
            },
            {
                "issue": "Nature of desire and rule in v16.",
                "positions": [
                    {"tradition": "reformed", "reading": "The terms mark distorted relational power struggles after the fall.", "support": [{"b": 1, "c": 3, "v": 16}]},
                    {"tradition": "critical", "reading": "The clause explains existing patriarchal norms in ancient society.", "support": [{"b": 1, "c": 3, "v": 16}]},
                ],
            },
        ],
        "applications": [
            {"for_whom": "People exhausted by daily labor", "principle": "Grace meets human toil.", "question": "Where do you overlook quiet provision amid hard seasons?", "support": [{"b": 1, "c": 3, "v": 21}]},
            {"for_whom": "Couples navigating conflict", "principle": "Sin distorts partnership.", "question": "How might humility replace control in your closest relationships?", "support": [{"b": 1, "c": 3, "v": 16}]},
        ],
        "allusion_notes": [],
        "divergence_notes": [],
        "glossary": [
            {"orig": "יִמְשָׁל", "strong": "H4910", "zh": "to rule"},
            {"orig": "עוֹר", "strong": "H5785", "zh": "skin"},
            {"orig": "חַוָּה", "strong": "H2332", "zh": "Eve"},
            {"orig": "עָפָר", "strong": "H6083", "zh": "dust"},
        ],
    }


def _sample_zh_bundle() -> dict:
    return {
        "passage_id": 12529,
        "group": {
            "b": 1, "c": 3, "v_start": 16, "v_end": 21, "ref": "創世記 3:16-21",
            "verses": [
                {"v": 16, "text": "又對女人說：我必多多加增你懷胎的苦楚…你必戀慕你丈夫，你丈夫必管轄你。"},
                {"v": 17, "text": "又對亞當說：你既聽從妻子的話…地必為你的緣故受咒詛。"},
                {"v": 18, "text": "地必給你長出荊棘和蒺藜來。"},
                {"v": 19, "text": "你必汗流滿面才得糊口，直到你歸了土，因為你是從土而出的。"},
                {"v": 20, "text": "亞當給他妻子起名叫夏娃，因為她是眾生之母。"},
                {"v": 21, "text": "耶和華神為亞當和他妻子用皮子做衣服給他們穿。"},
            ],
            "questions": [{"q": "本段嘅中心思想係咩？"}],
            "xt_verses": [],
        },
        "verses_detail": {
            "16": {"words": [{"surface": "יִמְשָׁל", "lemma": "יִמְשָׁל", "strong": "H4910", "zh_span": "管轄"}]},
            "19": {"words": [{"surface": "עָפָר", "lemma": "עָפָר", "strong": "H6083", "zh_span": "塵土"}]},
            "20": {"words": [{"surface": "חַוָּה", "lemma": "חַוָּה", "strong": "H2332", "zh_span": "夏娃"}]},
            "21": {"words": [{"surface": "עוֹר", "lemma": "עוֹר", "strong": "H5785", "zh_span": "皮子"}]},
        },
    }


def _valid_zh_oia(title: str = "咒詛與恩典遮蓋") -> dict:
    return {
        "meta": {"title": title, "principle": "神在審判中同時賜下生命延續與皮衣遮蓋的恩典。", "principle_type": "direct", "sensitive": 0},
        "segments": [{"level": 1, "v_start": 16, "v_end": 21, "basis": "scene", "title": "審判與遮蓋", "why": "從宣告轉入命名與賜衣行動。"}],
        "observations": [
            {"kind": "repeat", "point": "「吃」一詞在第 17 至 19 節重複三次，連接違背與勞苦。", "support": [{"b": 1, "c": 3, "v": 17}]},
            {"kind": "order", "point": "亞當為夏娃（חַוָּה）命名先於神賜下皮衣（עוֹר）。", "support": [{"b": 1, "c": 3, "v": 20}, {"b": 1, "c": 3, "v": 21}]},
            {"kind": "contrast", "point": "塵土（עָפָר）與眾生之母形成鮮明對比。", "support": [{"b": 1, "c": 3, "v": 19}, {"b": 1, "c": 3, "v": 20}]},
        ],
        "layer_notes": {
            "cues": "第 16 至 19 節的宣告在第 20 節轉為敘事行動，打開恩典轉折。",
            "seven": "神、亞當與夏娃在墮落後的園中展開審判與供應的互動。",
            "repeats": "「吃」字三次重複，把罪行與終身勞碌緊密扣連。",
        },
        "theses": [
            {"claim": "土地受咒詛改變了人與勞動的關係，使供應化為汗流滿面的辛勞。", "support": [{"b": 1, "c": 3, "v": 17}]},
            {"claim": "在歸回塵土的宣告後命名夏娃為眾生之母，肯定生命仍在恩典中延續。", "support": [{"b": 1, "c": 3, "v": 20}]},
            {"claim": "神親手以皮子（עוֹר）製衣，以具體行動回應人類墮落後的羞恥與赤身。", "support": [{"b": 1, "c": 3, "v": 21}]},
        ],
        "answers": [{"question": "本段嘅中心思想係咩？", "answer": "神在嚴厲審判之中依然主動施行恩典供應。", "support": [{"b": 1, "c": 3, "v": 21}]}],
        "tensions": [
            {
                "issue": "第 21 節「皮子」（עוֹר）的神學分量為何？",
                "positions": [
                    {"tradition": "evangelical", "reading": "皮衣預表藉動物犧牲帶來的代贖遮蓋，回應人類犯罪後的羞恥與赤身露體。", "support": [{"b": 1, "c": 3, "v": 21}]},
                    {"tradition": "critical", "reading": "皮衣屬於神聖眷顧的敘事母題，提供實際生活保護，未必預設後期祭祀制度。", "support": [{"b": 1, "c": 3, "v": 21}]},
                ],
            },
            {
                "issue": "第 16 節「管轄」（יִמְשָׁל）反映何種關係狀態？",
                "positions": [
                    {"tradition": "reformed", "reading": "此詞描繪墮落後被罪扭曲的權力支配，破壞原先平等互助的夥伴關係。", "support": [{"b": 1, "c": 3, "v": 16}]},
                    {"tradition": "critical", "reading": "此句從起源敘事角度解釋古代近東既有的父權社會現象，非規範性命令。", "support": [{"b": 1, "c": 3, "v": 16}]},
                ],
            },
        ],
        "applications": [
            {"for_whom": "在繁重工作壓力下疲憊的人", "principle": "神的供應常隱含在艱辛日常之中。", "question": "你在勞碌重壓裡是否留意到神微細卻真實的遮蓋？", "support": [{"b": 1, "c": 3, "v": 21}]},
            {"for_whom": "在親密關係權力拉扯中掙扎的伴侶", "principle": "罪使夥伴關係傾斜為支配與控制。", "question": "你在關係衝突裡如何分辨自己在保護愛，還是試圖掌控對方？", "support": [{"b": 1, "c": 3, "v": 16}]},
        ],
        "allusion_notes": [],
        "divergence_notes": [],
        "glossary": [
            {"orig": "יִמְשָׁל", "strong": "H4910", "zh": "管轄"},
            {"orig": "עוֹר", "strong": "H5785", "zh": "皮子"},
            {"orig": "חַוָּה", "strong": "H2332", "zh": "夏娃"},
            {"orig": "עָפָר", "strong": "H6083", "zh": "塵土"},
        ],
    }


class TestGatewayLocalization(unittest.TestCase):
    def test_locale_packs_load_multilingual_and_fallback(self) -> None:
        zh = load_locale_pack("zh-HK")
        es = load_locale_pack("es")
        ar = load_locale_pack("ar")
        sw = load_locale_pack("sw")
        self.assertTrue(zh["forbid_latin_prose"])
        self.assertEqual(zh["question_mark"], "？")
        self.assertFalse(es["forbid_latin_prose"])
        self.assertEqual(es["question_mark"], "?")
        self.assertEqual(ar["direction"], "rtl")
        self.assertEqual(ar["question_mark"], "؟")
        self.assertFalse(sw["forbid_latin_prose"])

    def test_parallel_prompt_aligns_en_and_target_verses(self) -> None:
        en_bundle = {"group": {"c": 3, "verses": [{"v": 21, "text": "Yahweh God made coats of skins for Adam and his wife."}]}}
        es_bundle = {"group": {"c": 3, "ref": "Génesis 3:16-21", "verses": [{"v": 21, "text": "Y Jehová Dios hizo al hombre y á su mujer túnicas de pieles."}], "questions": [], "xt_verses": []}}
        prompt = build_localize_prompt(_sample_en_oia(), es_bundle, load_locale_pack("es"), en_bundle=en_bundle)
        self.assertIn("[EN] Yahweh God made coats of skins", prompt)
        self.assertIn("[es] Y Jehová Dios hizo", prompt)
        self.assertIn("consejo divino", prompt)

    def test_declarative_locale_cleanups_and_purity(self) -> None:
        zh_loc = load_locale_pack("zh-HK")
        doc = {"observations": [{"point": "動詞採 Piel 與 Qal 詞幹，形成逾越節 （pesach） 。"}]}
        cleaned = apply_locale_cleanups(doc, zh_loc)
        p = cleaned["observations"][0]["point"]
        self.assertIn("皮爾詞幹", p)
        self.assertIn("卡爾詞幹", p)
        self.assertNotIn("pesach", p)
        self.assertTrue(p.endswith("逾越節。"))
        self.assertEqual(check_locale_purity(cleaned, zh_loc), [])

        # Spanish purity catches untranslated English block without falsely flagging Spanish words
        es_loc = load_locale_pack("es")
        es_ok = {"meta": {"principle": "El juicio divino va unido a un pacto preciso que preserva la vida humana."}}
        self.assertEqual(check_locale_purity(es_ok, es_loc), [])
        es_lazy = {"meta": {"principle": "The divine judgment and the covenant narrative between human beings within this passage suggests that their verse through judgment."}}
        self.assertTrue(len(check_locale_purity(es_lazy, es_loc)) > 0)

    def test_strip_api_labels_and_lock_structure_and_prune(self) -> None:
        en_oia = _sample_en_oia()
        draft = _valid_zh_oia(title="咒詛與皮衣：創世記 3:16-21")
        draft["segments"][0]["basis_label"] = "Scene"
        draft["tensions"][0]["positions"][0]["tradition_label"] = "Evangelical"
        draft["glossary"][0]["zh"] = "統治、掌權、統治、管轄"
        draft["applications"][0]["question"] = "你如何回應。"
        locked = lock_structure_from_en(draft, en_oia, _sample_zh_bundle(), load_locale_pack("zh-HK"))
        self.assertEqual(locked["meta"]["title"], "咒詛與皮衣")
        self.assertNotIn("basis_label", locked["segments"][0])
        self.assertNotIn("tradition_label", locked["tensions"][0]["positions"][0])
        self.assertEqual(locked["glossary"][0]["zh"], "統治／掌權")
        self.assertTrue(locked["applications"][0]["question"].endswith("？"))
        self.assertEqual(len(strip_api_labels({"segments": [{"basis_label": "X"}]})["segments"][0]), 0)
        self.assertEqual(find_stray_latin_tokens({"observations": [{"point": "連接詞 ki"}]}).__len__(), 1)
        self.assertNotIn("waw", strip_paren_latin_translits({"p": "詞（waw）"})["p"])
        self.assertGreaterEqual(prune_excess_uncited_glossary(locked), 0)

    def test_ensemble_deterministic_gate_only_win_and_blind_judge_win(self) -> None:
        en_oia = _sample_en_oia()
        zb = _sample_zh_bundle()
        good_host = _valid_zh_oia(title="主機佳作")
        good_peer = _valid_zh_oia(title="副機更佳")
        bad_host = _valid_zh_oia(title="主機有雜詞")
        bad_host["meta"]["principle"] = "主機漏譯了 Goshen 這個地名。"

        # 1. Host fails purity gate, Peer passes -> deterministic gate_only_peer (ZERO judge calls!)
        judge_called = []
        res1 = localize_oia_ensemble(
            en_oia, zb, lang="zh-HK",
            host_call=lambda m: json.dumps(bad_host, ensure_ascii=False),
            peer_call=lambda m: json.dumps(good_peer, ensure_ascii=False),
            judge_call=lambda m: (judge_called.append(1) or '{"winner":"A","reason":"n/a"}'),
            max_repairs=0,
        )
        self.assertTrue(res1["passed"])
        self.assertEqual(res1["ensemble"]["decision"], "gate_only_peer")
        self.assertEqual(res1["parsed"]["meta"]["title"], "副機更佳")
        self.assertEqual(len(judge_called), 0)

        # 2. Both pass -> anonymized blind judge picks winner verbatim
        def fake_judge(msgs):
            txt = msgs[-1]["content"]
            # Always vote for whichever slot holds "副機更佳"
            a_part = txt.split("## Candidate A")[1].split("## Candidate B")[0]
            w = "A" if "副機更佳" in a_part else "B"
            return json.dumps({"winner": w, "reason": "More idiomatic Chinese"})

        res2 = localize_oia_ensemble(
            en_oia, zb, lang="zh-HK",
            host_call=lambda m: json.dumps(good_host, ensure_ascii=False),
            peer_call=lambda m: json.dumps(good_peer, ensure_ascii=False),
            judge_call=fake_judge,
            max_repairs=0,
        )
        self.assertTrue(res2["passed"])
        self.assertEqual(res2["ensemble"]["decision"], "judge_peer")
        self.assertEqual(res2["parsed"]["meta"]["title"], "副機更佳")

        # 3. Peer disabled -> graceful single-host fallback
        res3 = localize_oia_ensemble(
            en_oia, zb, lang="zh-HK",
            host_call=lambda m: json.dumps(good_host, ensure_ascii=False),
            peer_call=None,
        )
        self.assertTrue(res3["passed"])
        self.assertEqual(res3["ensemble"]["mode"], "single_host")


if __name__ == "__main__":
    unittest.main()
