"""Tests for targeted Simplified->Traditional cleanup in bibleomecore.oia_sanitizer."""

from __future__ import annotations

import bibleomecore.oia_sanitizer as oia_sanitizer


def _stub_db(monkeypatch):
    monkeypatch.setattr(
        oia_sanitizer,
        "_load_passage_orig_context",
        lambda pid: {
            "orig_ok": {"h1697", "דָּבָר", "dabar"},
            "strongs": {"H1697": {"orig": "דָּבָר", "zh": "話語", "en": "word"}},
            "forms": [("דבר", "H1697")],
        },
    )
    monkeypatch.setattr(
        oia_sanitizer,
        "_load_global_words_index",
        lambda: ({}, {}),
    )


def test_fix_detected_simplified_only_touches_leaked_clauses():
    sample = "如此一來，言語背後真正的主动权屬於神。"
    assert oia_sanitizer._fix_detected_simplified(sample) == "如此一來，言語背後真正的主動權屬於神。"

    pure_trad = "裡面的啟示與頭髮及後來，都是純正繁體。"
    assert oia_sanitizer._fix_detected_simplified(pure_trad) == pure_trad

    mixed = "裡面的頭髮，與真正的主动权。"
    assert oia_sanitizer._fix_detected_simplified(mixed) == "裡面的頭髮，與真正的主動權。"


def test_sanitize_oia_fixes_simplified_in_prose_and_preserves_skip_keys(monkeypatch):
    _stub_db(monkeypatch)
    payload = {
        "summary": "如此一來，言語背後真正的主动权屬於神。",
        "observations": [
            {"finding": "裡面的頭髮及後來並無問題。", "verse": "1"},
            {"finding": "先知指出真正的权柄來源。", "verse": "2"},
        ],
        "divergence_notes": [
            {
                "note": "這裡提及主动权與揀選。",
                "readings": [
                    {"rendering": "主动权（原文直譯保留）", "trans": "zhu动权", "tradition": "简体保留测试"},
                ],
            }
        ],
        "answers": [
            {"question": "为什么问题原文不改？", "answer": "因為这是預先注入的题目。"}
        ],
        "hashtags": [
            {"slug": "zh-cn-slug-主动", "category": "theme-主动", "source": "主动", "label": "真正的权柄"}
        ],
        "glossary": [
            {"orig": "דָּבָר", "strong": "H1697", "zh": "话语与言语"}
        ],
    }

    cleaned, stats = oia_sanitizer.sanitize_oia_before_import(payload, 13198, lang="zh-HK")

    assert stats["simplified_fixed"] >= 4
    assert cleaned["summary"] == "如此一來，言語背後真正的主動權屬於神。"
    assert cleaned["observations"][0]["finding"] == "裡面的頭髮及後來並無問題。"
    assert cleaned["observations"][1]["finding"] == "先知指出真正的權柄來源。"
    assert cleaned["divergence_notes"][0]["note"] == "這裡提及主動權與揀選。"
    # Protected fields untouched
    assert cleaned["divergence_notes"][0]["readings"][0]["rendering"] == "主动权（原文直譯保留）"
    assert cleaned["divergence_notes"][0]["readings"][0]["trans"] == "zhu动权"
    assert cleaned["divergence_notes"][0]["readings"][0]["tradition"] == "简体保留测试"
    assert cleaned["answers"][0]["question"] == "为什么问题原文不改？"
    assert cleaned["answers"][0]["answer"] == "因為這是預先注入的題目。"
    assert cleaned["hashtags"][0]["slug"] == "zh-cn-slug-主动"
    assert cleaned["hashtags"][0]["label"] == "真正的權柄"
    assert cleaned["glossary"][0]["zh"] == "話語與言語"


def test_sanitize_oia_skips_simplified_fix_for_zh_cn(monkeypatch):
    _stub_db(monkeypatch)
    payload = {"summary": "言语背后的主动权属于神。"}
    cleaned, stats = oia_sanitizer.sanitize_oia_before_import(payload, 13198, lang="zh-CN")
    assert stats["simplified_fixed"] == 0
    assert cleaned["summary"] == "言语背后的主动权属于神。"


def test_fix_detected_simplified_graceful_when_opencc_missing(monkeypatch):
    monkeypatch.setattr(oia_sanitizer, "_OPENCC_UNAVAILABLE", True)
    monkeypatch.setattr(oia_sanitizer, "_SIMP_CHAR_TABLE", None)
    text = "言語背後真正的主动权屬於神。"
    out = oia_sanitizer._fix_detected_simplified(text)
    assert out == "言語背後真正的主動權屬於神。"
