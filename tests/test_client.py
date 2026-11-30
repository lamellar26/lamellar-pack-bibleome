"""Unit tests for BibleomeClient SQLite cache and strict anti-peek stripping."""

import os
import sys
import tempfile
import time
import unittest

PACK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PACK_DIR not in sys.path:
    sys.path.insert(0, PACK_DIR)

from bibleomecore.client import BibleomeClient, strip_ai_fields

CACHE_DB = os.path.join(PACK_DIR, "data", "cache.db")


class TestClient(unittest.TestCase):
    def test_strip_ai_fields_recursive(self):
        dirty = {
            "passage_id": 17956,
            "ai": {"theses": [{"claim": "leaked"}]},
            "ai_gloss": {"G4151": "spirit"},
            "questions": [
                {"cls": "A", "has_answer": True, "q": "Test?", "ai_answer": {"answer": "secret"}}
            ],
            "nested": [{"ai_note": "secret_note", "has_ai": True, "v": 1}],
        }
        clean = strip_ai_fields(dirty)
        self.assertNotIn("ai", clean)
        self.assertNotIn("ai_gloss", clean)
        self.assertNotIn("ai_answer", clean["questions"][0])
        self.assertNotIn("has_answer", clean["questions"][0])
        self.assertEqual(clean["questions"][0]["q"], "Test?")
        self.assertNotIn("ai_note", clean["nested"][0])
        self.assertNotIn("has_ai", clean["nested"][0])

    def test_cached_17956_fast_and_blind(self):
        if not os.path.exists(CACHE_DB):
            self.skipTest("data/cache.db not pre-populated")
        # Point api_base to an unreachable port to prove 100% cache hit without network!
        client = BibleomeClient(api_base="http://127.0.0.1:1", cache_db=CACHE_DB)
        t0 = time.perf_counter()
        bundle = client.get_passage_bundle(17956, include_verses=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 200.0, f"Cache hit too slow: {elapsed_ms:.1f}ms")
        self.assertEqual(bundle["passage_id"], 17956)
        self.assertEqual(len(bundle["verses_detail"]), 11)
        # Verify zero AI leakage anywhere in bundle
        g = bundle["group"]
        self.assertNotIn("ai", g)
        self.assertNotIn("ai_gloss", g)
        for q in g.get("questions") or []:
            self.assertNotIn("ai_answer", q)
            self.assertNotIn("has_answer", q)
        self.assertNotIn("has_ai", bundle["xrefs"])
        self.assertNotIn("ai_versions", bundle["allusions"])


if __name__ == "__main__":
    unittest.main()
