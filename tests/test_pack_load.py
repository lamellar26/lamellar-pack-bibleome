"""Unit tests for pack.py registration, before_delivery bounce cap (2 rounds), and Staging SQLite write."""

import json
import os
import sys
import tempfile
import unittest

PACK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PACK_DIR not in sys.path:
    sys.path.insert(0, PACK_DIR)

import pack as bibleome_pack
from bibleomecore.staging import StagingStore

CACHE_DB = os.path.join(PACK_DIR, "data", "cache.db")
GOLD_17956 = os.path.join(PACK_DIR, "tests", "fixtures", "gold_17956_opus5.json")


class DummyAPI:
    def __init__(self, cfg=None):
        self.cfg = cfg or {}
        self.tools = {}
        self.hooks = {}
        self.commands = {}

    def add_tool(self, spec, fn):
        self.tools[spec["function"]["name"]] = (spec, fn)

    def on(self, hook, fn):
        self.hooks[hook] = fn

    def add_command(self, name, fn, help=""):
        self.commands[name] = (fn, help)


class TestPackLifecycle(unittest.TestCase):
    def test_register_and_hooks_and_bounce_cap(self):
        if not os.path.exists(CACHE_DB) or not os.path.exists(GOLD_17956):
            self.skipTest("Missing cache.db or gold fixture")

        api = DummyAPI()
        bibleome_pack.register(api)
        self.assertEqual(
            set(api.tools.keys()),
            {"bo_passage", "bo_verse", "bo_xrefs", "bo_allusions"},
        )
        self.assertIn("before_task", api.hooks)
        self.assertIn("before_delivery", api.hooks)
        self.assertIn("after_delivery", api.hooks)
        self.assertIn("bibleome", api.commands)

        with tempfile.TemporaryDirectory() as td:
            staging_db = os.path.join(td, "staging.db")
            cfg = {
                "model": "gemma26-duet",
                "bibleome": {
                    "api_base": "http://127.0.0.1:1",
                    "cache_db": CACHE_DB,
                    "staging_db": staging_db,
                    "max_bounces": 2,
                    "strict_all_questions": False,
                },
            }
            ctx = {"cfg": cfg, "session": "test-sess-1"}

            # 1. before_task injects rules & binds passage_id=17956
            injected = api.hooks["before_task"]("請幫我做 passage_id=17956 歸納式查經", ctx)
            self.assertIsNotNone(injected)
            self.assertIn("Round 1", injected)
            self.assertEqual(ctx["_bibleome"]["passage_id"], 17956)

            # 2. Bad output triggers up to 2 bounces, then stops on 3rd try
            b1 = api.hooks["before_delivery"]("not valid json", ctx)
            self.assertIsNotNone(b1)
            self.assertIn("五重確定性驗收未通過", b1)
            b2 = api.hooks["before_delivery"]("still not valid json", ctx)
            self.assertIsNotNone(b2)
            b3 = api.hooks["before_delivery"]("third try still bad", ctx)
            self.assertIsNone(b3)  # Cap reached (2 bounces)

            # 3. after_delivery logs failed draft to staging
            api.hooks["after_delivery"]("third try still bad", ctx, None)
            store = StagingStore(staging_db)
            rows = store.list_drafts(17956)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "failed_gates")
            self.assertEqual(rows[0]["bounces"], 2)

            # 4. Good gold output passes with 0 bounces and saves draft_local_v5
            ctx2 = {"cfg": cfg, "session": "test-sess-2"}
            api.hooks["before_task"]("passage_id=17956", ctx2)
            with open(GOLD_17956, encoding="utf-8") as f:
                gold_txt = json.dumps(json.load(f)["content"], ensure_ascii=False)
            self.assertIsNone(api.hooks["before_delivery"](gold_txt, ctx2))
            api.hooks["after_delivery"](gold_txt, ctx2, None)
            rows2 = store.list_drafts(17956)
            self.assertEqual(len(rows2), 2)
            self.assertEqual(rows2[0]["status"], "draft_local_v5")
            self.assertEqual(rows2[0]["check_passed"], 1)


if __name__ == "__main__":
    unittest.main()
