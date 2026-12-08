"""Comprehensive unit tests for Project 149 Phase 2:
OPT6 (genre_lenses), OPT7 (oia_kal cross-passage recall & self-exclusion),
OPT9 (bibleml discourse/ambiguity/variant, loss_features dedup, xrefs 12+ev+dist,
      strip link_notes, outgoing cross_refs, chiasm),
OPT10 (same_zh, chapter context anti-peek, strong_df rare words, alignments zh_span),
OPT11 (pure-CPU Hybrid RAG SQLite store, upsert idempotency, RRF, negative empty recall).
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

PACK_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKS_DIR = os.path.dirname(PACK_ROOT)
for p in (PACK_ROOT, os.path.join(PACKS_DIR, "kal")):
    if p not in sys.path:
        sys.path.insert(0, p)

from bibleomecore.client import BibleomeClient, build_o_layer_prompt, strip_ai_fields  # noqa: E402
from bibleomecore.genre_lenses import BOOK_TO_LENS, format_genre_lens, resolve_lens_key  # noqa: E402
from bibleomecore.oia_kal import (  # noqa: E402
    DEFAULT_OIA_KAL_DB,
    is_high_juice_oia,
    recall_cross_passage_insights,
    upsert_oia_to_kal,
)
try:
    from kalcore import embedder as kembed  # noqa: E402
    from kalcore import store as kstore  # noqa: E402
except ImportError:
    kembed = None  # type: ignore
    kstore = None  # type: ignore


class TestProject149Phase2(unittest.TestCase):
    def test_opt6_all_66_books_covered_bilingual(self):
        for b in range(1, 67):
            self.assertIn(b, BOOK_TO_LENS)
        self.assertEqual(resolve_lens_key(28), "prophecy")
        zh_prophecy = format_genre_lens(28, "先知", lang="zh-HK")
        self.assertIn("先知反諷", zh_prophecy)
        en_epistle = format_genre_lens(45, "論說", lang="en")
        self.assertIn("indicative", en_epistle.lower())

    def test_opt9_strip_xref_link_notes_and_chapter_ai_titles(self):
        raw = {
            "top": [
                {"ref": "帖前 4:14", "b": 52, "c": 4, "v": 14, "to_v": 11, "votes": 33,
                 "note": "OLD OPUS LINK NOTE SHOULD BE STRIPPED",
                 "ev": {"words": [], "themes": ["復活"]}},
            ],
            "bibleml_note": {"note": "呢段暫無訊號"},
            "passages": [
                {"id": 17956, "v_start": 1, "v_end": 11, "title": "OLD AI TITLE SHOULD BE STRIPPED", "ai_segments": [1, 2]},
            ],
        }
        clean = strip_ai_fields(raw)
        self.assertNotIn("note", clean["top"][0])
        self.assertEqual(clean["bibleml_note"]["note"], "呢段暫無訊號")
        self.assertNotIn("title", clean["passages"][0])
        self.assertNotIn("ai_segments", clean["passages"][0])

    @unittest.skipUnless(os.environ.get("BIBLEOME_LIVE_TEST") == "1", "requires live Bibleome API (set BIBLEOME_LIVE_TEST=1)")
    def test_opt9_opt10_live_rom8_and_john21_and_ps51_prompt(self):
        with tempfile.TemporaryDirectory() as td:
            cli = BibleomeClient(api_base=os.environ.get("BIBLEOME_API_BASE", "http://127.0.0.1:8080"), cache_db=os.path.join(td, "c.db"))
            # 1. Romans 8:1-11 (pid=17956)
            b_rom = cli.get_passage_bundle(17956, include_verses=True, lang="zh-HK")
            self.assertNotIn("note", (b_rom["xrefs"].get("top") or [{}])[0])
            p_rom = build_o_layer_prompt(b_rom, lang="zh-HK", include_oia_kal=False)
            self.assertIn("語篇邏輯鏈 discourse", p_rom)
            self.assertIn("確認歧義（譯者分歧為證）v10", p_rom)
            self.assertIn("抄本傳統分歧 v1", p_rom)
            self.assertIn("全經罕見詞／孤例", p_rom)
            self.assertIn("[和合本:體貼]", p_rom)
            self.assertIn("全經被引分佈", p_rom)
            self.assertIn("4d. 本段主動指向外卷 cross_refs", p_rom)
            self.assertIn("書信論說與語篇邏輯鏡頭", p_rom)
            self.assertIn("3d. 同章前後上下文", p_rom)
            # Ensure xrefs merged beyond 5 items
            xr_section = p_rom.split("### 4c.")[1].split("### 4d.")[0]
            self.assertGreaterEqual(xr_section.count("\n- {b:"), 10)

            # 2. Chiasm passage (Gen 6:1-22 -> pid=12543)
            b_chi = cli.get_passage_bundle(12543, include_verses=False, lang="zh-HK", include_bibleml=False, include_chapter=False)
            self.assertIsNotNone(b_chi.get("chiasm"))
            p_chi = build_o_layer_prompt(b_chi, lang="zh-HK", include_oia_kal=False)
            self.assertIn("交錯對稱結構 chiasm", p_chi)
            self.assertIn("★中心", p_chi)

            # 3. Psalm 51 superscription migrated to algo3
            ps51_list = cli.get_chapter_passages("ps", 51)["passages"]
            b_ps51 = cli.get_passage_bundle(ps51_list[0]["id"], include_verses=False, lang="zh-HK", include_bibleml=False, include_chapter=False)
            self.assertTrue(b_ps51["group"].get("superscription"))
            p_ps51 = build_o_layer_prompt(b_ps51, lang="zh-HK", include_oia_kal=False)
            self.assertIn("superscription", p_ps51)

    def test_opt11_store_upsert_idempotent_and_hybrid_rag(self):
        if kstore is None:
            self.skipTest('kalcore not installed')
        if kstore is None or kembed is None:
            self.skipTest("lamellar-pack-kal not installed")
        emb = kembed.make_embedder({"embedder": "ollama", "embed_url": os.environ.get("KAL_EMBED_URL", "http://127.0.0.1:11434"), "embed_model": "bge-m3"})
        has_emb = emb.available()
        active_emb = emb if has_emb else None
        with tempfile.TemporaryDirectory() as td:
            dbp = os.path.join(td, "test_kal.db")
            c = kstore.connect(dbp)
            r1 = kstore.upsert_doc(
                c, "bibleome:pid:17956", "羅馬書 8:1-11",
                "在基督裡不被定罪，隨從聖靈勝過肉體的死亡權勢。",
                ["觀察：重複聖靈與肉體對比。"], meta={"passage_id": 17956, "b": 45, "c": 8, "v_start": 1, "v_end": 11},
                embedder=active_emb,
            )
            self.assertEqual(r1["status"], "inserted")
            # Re-upsert modified version -> must mark old inactive (no duplicate active rows!)
            r2 = kstore.upsert_doc(
                c, "bibleome:pid:17956", "羅馬書 8:1-11",
                "在基督裡定罪解除，內住的靈賜予生命與平安。",
                ["觀察：聖靈內住帶來更新。"], meta={"passage_id": 17956, "b": 45, "c": 8, "v_start": 1, "v_end": 11},
                embedder=active_emb,
            )
            self.assertEqual(r2["status"], "updated")
            st = kstore.status(c)
            self.assertEqual(st["chunks"], 2)
            if has_emb:
                self.assertEqual(st["embedded"], 2)
                hits = kstore.search(c, "聖靈居住在信徒裡面勝過罪性", k=3, min_rel=0.35, min_cos=0.45, embedder=active_emb, layers={"summary"})
                self.assertTrue(len(hits) >= 1)
                self.assertEqual(hits[0]["doc_key"], "bibleome:pid:17956")
            hits_ex = kstore.search(
                c, "聖靈", k=3, min_rel=0.1, min_cos=0.45,
                embedder=active_emb, exclude_keys={"bibleome:pid:17956"}, layers={"summary"},
            )
            self.assertEqual(len(hits_ex), 0)
            c.close()

    def test_opt7_oia_kal_self_exclusion_and_filter(self):
        ok_bad, _ = is_high_juice_oia({"meta": {"title": "t"}, "observations": [], "theses": []})
        self.assertFalse(ok_bad)
        if os.path.isfile(DEFAULT_OIA_KAL_DB):
            with tempfile.TemporaryDirectory() as td:
                cli = BibleomeClient(api_base="http://127.0.0.1:8110", cache_db=os.path.join(td, "c.db"))
                b_rom = cli.get_passage_bundle(17956, include_verses=False, lang="zh-HK", include_bibleml=False, include_chapter=False)
                recalled = recall_cross_passage_insights(b_rom, db_path=DEFAULT_OIA_KAL_DB, max_items=3)
                for item in recalled:
                    self.assertNotEqual(item.get("passage_id"), 17956)
                    self.assertNotEqual(item.get("doc_key"), "bibleome:pid:17956")

    def test_strict_glossary_script_lock_blocks_katakana_and_phrases(self):
        from bibleomecore.checker import check_oia_json, is_strict_orig_word

        self.assertTrue(is_strict_orig_word("ἄμπελος"))
        self.assertTrue(is_strict_orig_word("בְּרֵאשִׁית"))
        self.assertFalse(is_strict_orig_word("ἄμペλος"))
        self.assertFalse(is_strict_orig_word("περὶ ἁμαρτίας"))

        bundle = {
            "passage_id": 17781,
            "lang": "zh-HK",
            "group": {"b": 43, "c": 15, "v_start": 1, "v_end": 2, "verses": [{"v": 1, "text": "我是真葡萄樹"}], "questions": []},
            "verses_detail": {
                "1": {"words": [{"surface": "ἄμπελος", "lemma": "ἄμπελος", "strong": "G288", "zh_span": "葡萄樹", "definition": "vine"}]},
            },
        }
        bad = {
            "meta": {"title": "真葡萄樹", "principle": "聯結帶來結果", "principle_type": "direct"},
            "layer_notes": {"cues": "說明", "seven": "時間", "repeats": "重複"},
            "segments": [{"level": 1, "v_start": 1, "v_end": 2, "basis": "subject_shift", "title": "葡萄樹", "why": "主旨"}],
            "observations": [{"kind": "repeat", "point": "出現 ἄμπελος。", "support": [{"b": 43, "c": 15, "v": 1}]}] * 3,
            "theses": [{"claim": "主旨", "support": [{"b": 43, "c": 15, "v": 1}]}] * 2,
            "answers": [],
            "tensions": [{"issue": "爭議", "positions": [
                {"tradition": "reformed", "reading": "立場甲", "support": [{"b": 43, "c": 15, "v": 1}]},
                {"tradition": "arminian", "reading": "立場乙", "support": [{"b": 43, "c": 15, "v": 1}]},
            ]}] * 2,
            "applications": [{"for_whom": "信徒", "principle": "反思", "question": "你如何面對？", "support": [{"b": 43, "c": 15, "v": 1}]}] * 2,
            "glossary": [{"orig": "ἄμペλος", "strong": "G288", "zh": "葡萄樹"}],
        }
        rep = check_oia_json(bad, bundle, lang="zh-HK")
        self.assertFalse(rep["gates"]["gate3_orig_tokens_glossary"]["passed"])
        self.assertTrue(any("純希臘文或純希伯來文" in e for e in rep["gates"]["gate3_orig_tokens_glossary"]["errors"]))

    def test_autofill_missing_glossary_fills_chronizo_deterministically(self):
        from bibleomecore.checker import autofill_missing_glossary, check_oia_json
        from bibleomecore.vocab import SEG_BASIS

        bundle = {
            "passage_id": 17390,
            "lang": "zh-HK",
            "group": {"b": 40, "c": 25, "v_start": 5, "v_end": 5, "verses": [{"v": 5, "text": "新郎遲延的時候"}], "questions": []},
            "verses_detail": {
                "5": {"words": [{"surface": "χρονίζοντος", "lemma": "χρονίζω", "strong": "G5549", "zh_span": "遲延", "definition": "to linger"}]},
            },
        }
        data = {
            "meta": {"title": "十童女比喻", "principle": "警醒等候", "principle_type": "direct"},
            "layer_notes": {"cues": "時間", "seven": "新郎遲延（χρονίζω）構成張力。", "repeats": "重複"},
            "segments": [{"level": 1, "v_start": 5, "v_end": 5, "basis": sorted(SEG_BASIS)[0], "title": "等候", "why": "轉折"}],
            "observations": [{"kind": "repeat", "point": "觀察", "support": [{"b": 40, "c": 25, "v": 5}]}] * 3,
            "theses": [{"claim": "主旨", "support": [{"b": 40, "c": 25, "v": 5}]}] * 2,
            "answers": [],
            "tensions": [{"issue": "爭議", "positions": [
                {"tradition": "reformed", "reading": "改革宗傳統認為新郎遲延考驗信徒內在油燈預備與恆忍等候的真實信心。", "support": [{"b": 40, "c": 25, "v": 5}]},
                {"tradition": "arminian", "reading": "亞米念傳統強調童女是否持續警醒預備取決於人對末世呼召的主動回應。", "support": [{"b": 40, "c": 25, "v": 5}]},
            ]}] * 2,
            "applications": [{"for_whom": "信徒", "principle": "反思", "question": "你預備好了嗎？", "support": [{"b": 40, "c": 25, "v": 5}]}] * 2,
            "allusion_notes": [],
            "divergence_notes": [],
            "glossary": [],
        }
        rep_before = check_oia_json(data, bundle, lang="zh-HK")
        self.assertFalse(rep_before["passed"])
        added = autofill_missing_glossary(data, bundle, lang="zh-HK")
        self.assertEqual(added, ["χρονίζω(G5549)=遲延"])
        rep_after = check_oia_json(data, bundle, lang="zh-HK")
        self.assertTrue(rep_after["passed"], rep_after["errors"])

    def test_lamellar_loop_hard_disables_tools(self):
        if os.environ.get("BIBLEOME_TEST_FORK_LOOP") != "1":
            self.skipTest("optional local loop fork test")
        app_dir = os.environ.get("LAMELLAR_CORE", "")
        if app_dir and os.path.isdir(app_dir) and app_dir not in sys.path:
            sys.path.insert(0, app_dir)
        from unittest.mock import patch
        try:
            from lamellar.core import loop as lloop
        except ImportError:
            self.skipTest("lamellar core not on PYTHONPATH")

        seen_tools = []
        seen_sys = []

        def fake_chat(cfg, messages, tool_specs=None):
            seen_tools.append(tool_specs)
            seen_sys.append(messages[0]["content"])
            return {"content": '{"ok": true}', "tool_calls": [], "finish": "stop", "usage": {"prompt": 10, "completion": 5}}

        cfg = {
            "model": "test-model", "max_steps": 3, "armor_max_bounce": 0,
            "packs": [], "memory": False, "context": 32768, "compact_ratio": 0.85,
        }
        with patch.object(lloop.model, "chat", side_effect=fake_chat):
            res = lloop.run(cfg, "【嚴禁呼叫工具】只輸出 JSON")
        self.assertTrue(res["ok"])
        self.assertEqual(seen_tools, [None])
        self.assertIn("Tools are DISABLED", seen_sys[0])

    def test_hebrew_cantillation_stripped_and_latex_arrow_and_prose_strongs_guard(self):
        from bibleomecore.checker import check_oia_json, extract_json_object
        from bibleomecore.client import build_o_layer_prompt, strip_hebrew_cantillation
        from bibleomecore.vocab import SEG_BASIS

        # 1) Strip Masoretic cantillation marks U+0591-U+05AF while keeping consonants + Niqqud
        self.assertEqual(strip_hebrew_cantillation("וְ֝נַחֲלָת֗וֹ"), "וְנַחֲלָתוֹ")
        self.assertEqual(strip_hebrew_cantillation("הָאָ֔רֶץ"), "הָאָרֶץ")
        bundle = {
            "passage_id": 15454,
            "lang": "zh-HK",
            "group": {
                "b": 19, "c": 89, "v_start": 11, "v_end": 12,
                "verses": [{"v": 11, "text": "天屬你，地也屬你"}],
                "questions": [],
            },
            "verses_detail": {
                "11": {"words": [{"surface": "הָאָ֔רֶץ", "lemma": "אֶ֔רֶץ", "strong": "H776", "zh_span": "地", "definition": "earth"}]},
            },
        }
        prompt = build_o_layer_prompt(bundle, include_oia_kal=False)
        self.assertIn("הָאָרֶץ", prompt)
        self.assertNotIn("\u0594", prompt)  # Zaqef Qatan cantillation removed

        # 2) Accidental LaTeX \rightarrow (escaped as \r + ightarrow in JSON) normalized to →
        raw_json = '{"observations": [{"kind": "order", "point": "由起點\\rightarrow終點"}], "meta": {"title": "a"}}'
        obj, err = extract_json_object(raw_json)
        self.assertIsNone(err)
        self.assertEqual(obj["observations"][0]["point"], "由起點→終點")

        # 3) Prose hallucinated Strong's ID (e.g. H4042 not in passage word list) caught locally by Gate 3
        data = {
            "meta": {"title": "宇宙主權", "principle": "耶和華掌管天地", "principle_type": "direct"},
            "layer_notes": {"cues": "結構明確", "seven": "空間對比", "repeats": "重複天地"},
            "segments": [{"level": 1, "v_start": 11, "v_end": 12, "basis": sorted(SEG_BASIS)[0], "title": "創造主權", "why": "主題集中"}],
            "observations": [{"kind": "repeat", "point": "反映對 H4042 功能側重的不同，並且提及 הָאָרֶץ。", "support": [{"b": 19, "c": 89, "v": 11}]}] * 3,
            "theses": [{"claim": "天地主權歸屬耶和華，構成全詩讚美神信實與大能的根基。", "support": [{"b": 19, "c": 89, "v": 11}]}] * 2,
            "answers": [],
            "tensions": [{"issue": "爭議", "positions": [
                {"tradition": "reformed", "reading": "傳統甲認為此處重在創造主權與盟約信實之間的必然連結。", "support": [{"b": 19, "c": 89, "v": 11}]},
                {"tradition": "critical", "reading": "傳統乙認為此處反映古代近東神聖王權詩歌對宇宙秩序的修辭運用。", "support": [{"b": 19, "c": 89, "v": 11}]},
            ]}] * 2,
            "applications": [{"for_whom": "信徒", "principle": "反思主權", "question": "面對動盪時你倚靠誰的主權？", "support": [{"b": 19, "c": 89, "v": 11}]}] * 2,
            "allusion_notes": [],
            "divergence_notes": [],
            "glossary": [{"orig": "הָאָרֶץ", "strong": "H776", "zh": "地"}],
        }
        rep = check_oia_json(data, bundle, lang="zh-HK")
        self.assertFalse(rep["gates"]["gate3_orig_tokens_glossary"]["passed"])
        self.assertTrue(any("H4042" in e for e in rep["gates"]["gate3_orig_tokens_glossary"]["errors"]))


if __name__ == "__main__":
    unittest.main()
