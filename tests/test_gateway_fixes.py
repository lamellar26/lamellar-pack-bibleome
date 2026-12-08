"""Regression tests for Fix #2 (Strong's-aware glossary pruning, unequal-length glossary locking, divergence backfill)."""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bibleomecore.gateway import (
    backfill_missing_sections,
    load_locale_pack,
    lock_structure_from_en,
    prune_excess_uncited_glossary,
)


def test_prune_glossary_preserves_inflected_surface_via_strongs():
    bundle = {
        "verses_detail": {
            "1": {
                "words": [
                    {"surface": "וַיֹּ֣אמֶר", "lemma": "אָמַר", "strong": "H559"},
                    {"surface": "הַנַּעֲרָ֥ה", "lemma": "נַעֲרָה", "strong": "H5291"},
                ]
            }
        }
    }
    # Prose uses inflected surface forms while glossary stores lemmas + Strong's + 10 uncited fillers
    data = {
        "observations": [{"point": "經文以 וַיֹּ֣אמֶר 引入對話，並聚焦於 הַנַּעֲרָ֥ה。"}],
        "glossary": [
            {"orig": "בּוֹא", "strong": "H935", "zh": "來"},
            {"orig": "הָלַךְ", "strong": "H1980", "zh": "行"},
            {"orig": "רָאָה", "strong": "H7200", "zh": "看"},
            {"orig": "שָׁמַע", "strong": "H8085", "zh": "聽"},
            {"orig": "יָדַע", "strong": "H3045", "zh": "知道"},
            {"orig": "נָתַן", "strong": "H5414", "zh": "賜予"},
            {"orig": "עָשָׂה", "strong": "H6213", "zh": "行作"},
            {"orig": "דָּבָר", "strong": "H1697", "zh": "話語"},
            {"orig": "אָמַר", "strong": "H559", "zh": "說"},
            {"orig": "נַעֲרָה", "strong": "H5291", "zh": "少女"},
        ],
    }
    prune_excess_uncited_glossary(data, bundle=bundle)
    kept_strongs = {g["strong"] for g in data["glossary"]}
    assert "H559" in kept_strongs, "Inflected וַיֹּ֣אמֶר -> lemma H559 must NEVER be pruned!"
    assert "H5291" in kept_strongs, "Inflected הַנַּעֲרָ֥ה -> lemma H5291 must NEVER be pruned!"


def test_lock_glossary_matches_by_strong_when_lengths_differ():
    en_oia = {
        "glossary": [
            {"orig": "אָמַר", "strong": "H559", "zh": "to say"},
            {"orig": "בְּרִית", "strong": "H1285", "zh": "covenant"},
        ]
    }
    # LLM dropped 1 item and corrupted orig diacritics on the remaining item
    loc_obj = {
        "glossary": [
            {"orig": "ברית", "strong": "H1285", "zh": "盟約、立約、約定"},
        ]
    }
    out = lock_structure_from_en(loc_obj, en_oia, {"group": {}}, load_locale_pack("zh-HK"))
    assert out["glossary"][0]["orig"] == "בְּרִית"
    assert out["glossary"][0]["strong"] == "H1285"


def test_backfill_rebuilds_wiped_divergence_notes_with_target_xt_verses():
    en_oia = {
        "divergence_notes": [
            {"v": 5, "issue": "Rendering split", "readings": [{"trans": ["esv"], "rendering": "x"}, {"trans": ["web"], "rendering": "y"}]}
        ]
    }
    target_bundle = {
        "passage_id": 12345,
        "group": {
            "ref": "創世記 1:1-5",
            "xt_verses": [{"v": 5, "xt_texts": {"cut": "和合本譯法", "cnv": "新譯本譯法"}}],
        },
    }
    loc_obj = {"divergence_notes": []}  # wiped after English codes filtered out

    def fake_llm(msgs):
        assert "cut" in msgs[1]["content"] and "cnv" in msgs[1]["content"]
        return json.dumps({
            "divergence_notes": [{
                "v": 5,
                "issue": "譯本分歧",
                "readings": [
                    {"trans": ["cut"], "rendering": "和合本譯法"},
                    {"trans": ["cnv"], "rendering": "新譯本譯法"},
                ],
            }]
        }, ensure_ascii=False)

    filled = backfill_missing_sections(loc_obj, en_oia, target_bundle, load_locale_pack("zh-HK"), llm_call=fake_llm)
    assert "divergence_notes" in filled
    assert len(loc_obj["divergence_notes"]) == 1
