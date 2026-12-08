"""Unit tests for Project 154 Level 0 KG -> OIA bundle & cross-testament KAL recall."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from bibleomecore.client import format_kg_facts_for_prompt
from bibleomecore.oia_kal import (
    distill_oia_card,
    format_kal_card_for_prompt,
    recall_cross_passage_insights,
)


def test_format_kg_facts_excludes_oia_inferred_and_localizes():
    kg_facts = {
        "entities": [
            {
                "node_id": "tipnr:Ruth@Rut.1.4-Mat",
                "kind": "person",
                "kind_label": "Person",
                "name": "Ruth",
                "brief": "Moabite ancestor of King David and Jesus",
                "cross_testament": True,
                "has_gps": False,
            },
            {
                "node_id": "tipnr:Bethlehem@Gen.35.16-Jhn",
                "kind": "place",
                "kind_label": "Place",
                "name": "Bethlehem",
                "brief": "City of David's birth in Judah",
                "cross_testament": True,
                "has_gps": True,
            },
        ],
        "internal_edges": [
            {
                "from_name": "Ruth",
                "rel_label": "mother of",
                "to_name": "Obed",
                "source": "tipnr",
            },
            {
                "from_name": "Ruth",
                "rel_label": "interacted with (OIA)",
                "to_name": "David",
                "source": "oia_inferred",
            },
        ],
    }
    en_txt = format_kg_facts_for_prompt(kg_facts, lang="en")
    assert "Level 0 Disambiguated People, Kinship & Geography" in en_txt
    assert "Ruth (Person [OT+NT])" in en_txt
    assert "Bethlehem (Place [OT+NT, GPS])" in en_txt
    assert "Ruth (mother of) Obed" in en_txt
    # Strictly exclude oia_inferred edges (one-way firewall!)
    assert "interacted with (OIA)" not in en_txt

    zh_txt = format_kg_facts_for_prompt(kg_facts, lang="zh-HK")
    assert "Level 0 本段人物消歧、家譜與地理事實" in zh_txt
    assert "跨約" in zh_txt
    assert "interacted with (OIA)" not in zh_txt


def test_distill_oia_card_records_kg_entities():
    sample_oia = {
        "meta": {"title": "Call of Abram", "principle": "God calls Abram by grace."},
        "observations": [{"kind": "actor", "point": "Abram departs Haran"}, {"kind": "place", "point": "Canaan"}],
        "theses": [{"claim": "Promise of blessing to all nations"}],
        "glossary": [{"orig": "בָּרַךְ", "strong": "H1288", "zh": "賜福"}, {"orig": "אַבְרָם", "strong": "H87", "zh": "亞伯蘭"}],
        "tensions": [],
    }
    _, _, _, meta = distill_oia_card(
        pid=12611, ref="Genesis 12:1-9", b=1, c=12, v_start=1, v_end=9,
        data=sample_oia, kg_entities=["tipnr:Abraham@Gen.11.26-1Pe", "tipnr:Canaan@Gen.11.31-Act"],
    )
    assert meta["kg_entities"] == ["tipnr:Abraham@Gen.11.26-1Pe", "tipnr:Canaan@Gen.11.31-Act"]


def test_cross_testament_kg_entity_recall_in_kal(tmp_path: Path, monkeypatch):
    """NT Romans 4 (G11) should recall OT Genesis 12 (H85) via unified tipnr:Abraham@Gen.11.26-1Pe,
    even with zero Strong's overlap and zero coord links; OT must still block NT anachronism.
    """
    import bibleomecore.oia_kal as okal

    db_file = tmp_path / "test_kal.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute(
        "CREATE TABLE chunk (doc_key TEXT, ref TEXT, text TEXT, meta TEXT, active INT, layer TEXT)"
    )
    # Seed OT Genesis 12 OIA card tagged with unified tipnr:Abraham@Gen.11.26-1Pe
    gen12_meta = {
        "passage_id": 12611, "ref": "Genesis 12:1-9", "b": 1, "c": 12, "v_start": 1, "v_end": 9,
        "genre": "narrative",
        "kg_entities": ["tipnr:Abraham@Gen.11.26-1Pe"],
    }
    rom4_meta = {
        "passage_id": 17001, "ref": "Romans 4:1-8", "b": 45, "c": 4, "v_start": 1, "v_end": 8,
        "genre": "epistle",
        "kg_entities": ["tipnr:Abraham@Gen.11.26-1Pe"],
    }
    conn.execute(
        "INSERT INTO chunk VALUES (?,?,?,?,1,'summary')",
        ("bibleome:pid:12611", "Genesis 12:1-9", "核心原則：God calls Abraham by covenant promise.", json.dumps(gen12_meta)),
    )
    conn.execute(
        "INSERT INTO chunk VALUES (?,?,?,?,1,'summary')",
        ("bibleome:pid:17001", "Romans 4:1-8", "核心原則：Abraham justified by faith.", json.dumps(rom4_meta)),
    )
    conn.commit()
    conn.close()

    class _FakeKStore:
        @staticmethod
        def connect(path):
            return sqlite3.connect(path)

    monkeypatch.setattr(okal, "kstore", _FakeKStore)

    # 1) NT Romans 4:9-15 recalls OT Genesis 12 via unified tipnr:Abraham@Gen.11.26-1Pe!
    nt_bundle = {
        "passage_id": 17002,
        "group": {"passage_id": 17002, "b": 45, "c": 4, "v_start": 9, "v_end": 15, "ref": "Romans 4:9-15"},
        "verses_detail": {},
        "kg_facts": {
            "entities": [{"node_id": "tipnr:Abraham@Gen.11.26-1Pe", "name": "Abraham"}],
        },
    }
    hits = recall_cross_passage_insights(nt_bundle, db_path=str(db_file), max_items=3, allow_semantic_fallback=False)
    gen_hits = [h for h in hits if h["passage_id"] == 12611]
    assert len(gen_hits) == 1, f"Expected Gen 12 cross-testament KG hit, got: {hits}"
    assert gen_hits[0]["via"] == "kg_entity:Abraham"
    assert gen_hits[0]["shared_kg_names"] == ["Abraham"]
    formatted = format_kal_card_for_prompt(gen_hits[0])
    assert "★同一消歧實體：Abraham" in formatted

    # 2) OT Genesis 15 must NOT recall NT Romans 4 (anti-anachronism guard stays intact!)
    ot_bundle = {
        "passage_id": 12620,
        "group": {"passage_id": 12620, "b": 1, "c": 15, "v_start": 1, "v_end": 6, "ref": "Genesis 15:1-6"},
        "verses_detail": {},
        "kg_facts": {
            "entities": [{"node_id": "tipnr:Abraham@Gen.11.26-1Pe", "name": "Abraham"}],
        },
    }
    ot_hits = recall_cross_passage_insights(ot_bundle, db_path=str(db_file), max_items=3, allow_semantic_fallback=False)
    assert all(h["b"] <= 39 for h in ot_hits), f"NT leaked into OT recall: {ot_hits}"
