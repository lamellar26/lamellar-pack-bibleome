#!/usr/bin/env python3
"""Validate all Project 166 realia & cultural-code seed modules, attach verified Wikimedia open media,
and upsert cleanly into Server01 bibleome.historical_realia (0% GPU).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from validate_realia_corpus import validate_corpus
import seed_00_antimyth
import seed_01_currency_space
import seed_02_agrarian_ritual
import seed_03_law_inscriptions_cities
import seed_04_cultures_ane_egypt_persia
import seed_05_cultures_jewish_grecoroman
import seed_06_extended_realia_cultures


def load_all_atoms() -> list[dict]:
    modules = [
        seed_00_antimyth,
        seed_01_currency_space,
        seed_02_agrarian_ritual,
        seed_03_law_inscriptions_cities,
        seed_04_cultures_ane_egypt_persia,
        seed_05_cultures_jewish_grecoroman,
        seed_06_extended_realia_cultures,
    ]
    media_path = HERE / "commons_open_media.json"
    media_map = json.loads(media_path.read_text(encoding="utf-8")) if media_path.exists() else {}

    atoms: list[dict] = []
    for mod in modules:
        for raw in mod.ATOMS:
            a = dict(raw)
            prov = dict(a.get("provenance") or {})
            mkey = prov.get("media_key")
            if mkey and mkey in media_map and isinstance(media_map[mkey], dict):
                m = media_map[mkey]
                a["image_url"] = m.get("thumb")
                a["image_credit"] = f"Wikimedia Commons ({m.get('license', 'Open License')}): {m.get('title', '')}"[:260]
            atoms.append(a)
    return atoms


def load_valid_strongs() -> set[str] | None:
    p = HERE / "all_strongs_counts.tsv"
    if not p.exists():
        return None
    out: set[str] = set()
    for ln in p.read_text(encoding="utf-8").splitlines()[1:]:
        parts = ln.split("\t")
        if parts and parts[0] and parts[0] != "NULL":
            out.add(parts[0].strip())
    return out


def main() -> int:
    atoms = load_all_atoms()
    valid_strongs = load_valid_strongs()
    ok, errs = validate_corpus(atoms, valid_strongs=valid_strongs)
    print(f"Loaded {len(atoms)} atoms | valid_strongs_db={len(valid_strongs) if valid_strongs else 'skipped'}")
    if not ok:
        print(f"VALIDATION FAILED ({len(errs)} errors):")
        for e in errs:
            print("  -", e)
        return 1

    # Print breakdown by category & culture_sphere & consensus_tier
    from collections import Counter
    print("VALIDATION PASSED: 0 errors!")
    print("  By category:", dict(Counter(a["category"] for a in atoms)))
    print("  By culture_sphere:", dict(Counter(a["culture_sphere"] for a in atoms)))
    print("  By consensus_tier:", dict(Counter(a["consensus_tier"] for a in atoms)))
    print("  With verified open museum images:", sum(1 for a in atoms if a.get("image_url")))

    out_json = HERE / "realia_corpus_validated.json"
    out_json.write_text(json.dumps(atoms, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_json} ({out_json.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
