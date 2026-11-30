"""Unit tests for the duet `ensemble_verify` hook in lamellar-pack-bibleome."""

from __future__ import annotations

import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pack  # noqa: E402


class TestEnsembleVerifyHook(unittest.TestCase):
    def _sample_bundle(self):
        return {
            "passage_id": 99999,
            "group": {
                "passage_id": 99999,
                "b": 45,
                "c": 8,
                "book_no": 45,
                "chapter": 8,
                "v_start": 1,
                "v_end": 2,
                "ref": "Rom 8:1-2",
                "verses": [
                    {"v": 1, "text": "There is therefore now no condemnation to those who are in Christ Jesus."},
                    {"v": 2, "text": "For the law of the Spirit of life in Christ Jesus made me free from the law of sin and of death."},
                ],
                "repeats": [],
                "cues": [],
                "questions": [],
                "anchors": [],
                "allusions": [],
                "xrefs": [],
                "xt_verses": [],
            },
            "verses_detail": {
                "45:8:1": {"words": [{"surface": "κατάκριμα", "lemma": "κατάκριμα", "strong": "G2631", "definition": "condemnation"}]},
                "45:8:2": {"words": [{"surface": "πνεῦμα", "lemma": "πνεῦμα", "strong": "G4151", "definition": "spirit"}]},
            },
            "allusions": {},
            "xrefs": {},
        }

    def test_ignores_non_bibleome_task(self):
        self.assertIsNone(pack.ensemble_verify("Write a sorting function in Python", "a", "b", {}))

    def test_picks_passing_candidate_over_failing_candidate(self):
        bundle = self._sample_bundle()
        good_json = json.dumps({
            "meta": {"title": "No condemnation in Christ", "principle": "Standing in Christ rests on the Spirit of life rather than condemnation.", "principle_type": "abstracted", "sensitive": 0},
            "segments": [{"v_start": 1, "v_end": 2, "level": 1, "basis": "rhetoric", "title": "Verdict and ground", "why": "v2 gives the ground via gar"}],
            "layer_notes": {"cues": "v1 ara + v2 gar", "repeats": "in Christ Jesus", "seven": "Christ Jesus, Spirit"},
            "observations": [
                {"kind": "connective", "point": "v1 opens with inferential ara followed by gar in v2", "support": [{"b": 45, "c": 8, "v": 1}, {"b": 45, "c": 8, "v": 2}]},
                {"kind": "contrast", "point": "law of the Spirit of life contrasts with law of sin and death", "support": [{"b": 45, "c": 8, "v": 2}]},
                {"kind": "repeat", "point": "in Christ Jesus anchors both verses", "support": [{"b": 45, "c": 8, "v": 1}, {"b": 45, "c": 8, "v": 2}]},
            ],
            "answers": [],
            "theses": [
                {"claim": "Present verdict of no condemnation applies to those in Christ Jesus", "support": [{"b": 45, "c": 8, "v": 1}]},
                {"claim": "Freedom from sin and death is grounded in the Spirit of life", "support": [{"b": 45, "c": 8, "v": 2}]},
            ],
            "tensions": [
                {"issue": "Meaning of nomos in v2: principle or Torah?", "positions": [
                    {"tradition": "reformed", "reading": "Operative principle or power of the Spirit", "support": [{"b": 45, "c": 8, "v": 2}]},
                    {"tradition": "new_perspective", "reading": "Torah fulfilled and vivified by the Spirit", "support": [{"b": 45, "c": 8, "v": 2}]},
                ]},
                {"issue": "Scope of present vs eschatological verdict in v1", "positions": [
                    {"tradition": "lutheran", "reading": "Forensic acquittal already pronounced now", "support": [{"b": 45, "c": 8, "v": 1}]},
                    {"tradition": "catholic", "reading": "Forensic and transformative renewal begun in union with Christ", "support": [{"b": 45, "c": 8, "v": 1}]},
                ]},
            ],
            "applications": [
                {"for_whom": "Believers struggling with guilt", "principle": "Anchor identity in v1", "question": "Where do you look when conscience accuses you?", "support": [{"b": 45, "c": 8, "v": 1}]},
                {"for_whom": "Readers pursuing renewal", "principle": "Walk by the Spirit", "question": "What habit reflects freedom in v2 this week?", "support": [{"b": 45, "c": 8, "v": 2}]},
            ],
            "allusion_notes": [],
            "glossary": [
                {"orig": "κατάκριμα", "strong": "G2631", "zh": "condemnation"},
                {"orig": "πνεῦμα", "strong": "G4151", "zh": "spirit"},
            ],
        })
        bad_json = '{"meta": {"title": "Broken"}}'
        cfg = {"bibleome": {"lang": "en", "strict_all_questions": False, "require_glossary_coverage": False}}
        res = pack.ensemble_verify("Bibleome passage_id=99999", good_json, bad_json, cfg=cfg, bundle=bundle)
        self.assertIsNotNone(res)
        self.assertEqual(res["pick"], "host")

        res2 = pack.ensemble_verify("Bibleome passage_id=99999", bad_json, good_json, cfg=cfg, bundle=bundle)
        self.assertEqual(res2["pick"], "peer")


if __name__ == "__main__":
    unittest.main()
