"""Unit tests for Stage 1 Append-Only Verified Graft (A+) engine (`bibleomecore/graft.py`)."""

from __future__ import annotations

import copy
import json
import unittest

from bibleomecore.checker import check_oia_json
from bibleomecore.graft import (
    filter_clean_donor_candidates,
    graft_exclusive_from_donor,
    reapply_a_plus_after_bounce,
    synthesize_post_graft_insight,
)


def _bundle_en() -> dict:
    return {
        "passage_id": 12517,
        "lang": "en",
        "group": {
            "passage_id": 12517,
            "b": 1,
            "c": 1,
            "v_start": 1,
            "v_end": 5,
            "ref": "Genesis 1:1-5",
            "verses": [
                {"v": 1, "text": "In the beginning, God created the heavens and the earth."},
                {"v": 2, "text": "The earth was formless and empty; darkness was over the deep."},
                {"v": 3, "text": "God said, 'Let there be light,' and there was light."},
                {"v": 4, "text": "God saw that the light was good, and divided light from darkness."},
                {"v": 5, "text": "God called the light Day and the darkness Night."},
            ],
            "questions": [{"cls": "A", "q": "What actions does God perform in vv.1-5?"}],
            "anchors": [],
            "xt_verses": [],
        },
        "verses_detail": {
            "1": {"words": [{"surface": "בָּרָא", "lemma": "בָּרָא", "strong": "H1254", "definition": "to create"}]},
            "3": {"words": [{"surface": "אוֹר", "lemma": "אוֹר", "strong": "H216", "definition": "light"}]},
            "4": {"words": [{"surface": "חֹשֶׁךְ", "lemma": "חֹשֶׁךְ", "strong": "H2822", "definition": "darkness"}]},
        },
        "allusions": {},
        "xrefs": {},
    }


def _base_a_en() -> dict:
    return {
        "meta": {
            "title": "Light Divided from Darkness",
            "principle": "God orders chaos through sovereign speech and deliberate boundaries.",
            "principle_type": "direct",
            "sensitive": 0,
        },
        "segments": [
            {"level": 1, "v_start": 1, "v_end": 2, "title": "Opening chaos", "basis": "scene", "why": "Sets the formless backdrop"},
            {"level": 1, "v_start": 3, "v_end": 5, "title": "First speech and naming", "basis": "speech", "why": "God speaks light into being"},
        ],
        "observations": [
            {"kind": "repeat", "point": "God is the sole grammatical subject of five verbs across vv.1-5.", "support": [{"b": 1, "c": 1, "v": 1}]},
            {"kind": "contrast", "point": "Darkness is separated and named rather than erased in vv.4-5.", "support": [{"b": 1, "c": 1, "v": 4}]},
            {"kind": "order", "point": "Evening precedes morning before the text labels the first day.", "support": [{"b": 1, "c": 1, "v": 5}]},
        ],
        "layer_notes": {
            "cues": "God's first spoken word in v.3 turns the narrative from stillness into rhythmic action.",
            "seven": "God is the sole actor in vv.1-5; no rival figure speaks or acts.",
            "repeats": "Light and darkness repeat across vv.3-5 to frame separation rather than destruction.",
        },
        "theses": [
            {"claim": "Opening with בָּרָא attributes creation exclusively to God without cosmic combat.", "support": [{"b": 1, "c": 1, "v": 1}]},
            {"claim": "Naming Night shows divine rule works through boundary-setting rather than erasing darkness.", "support": [{"b": 1, "c": 1, "v": 5}]},
        ],
        "answers": [
            {"question": "What actions does God perform in vv.1-5?", "answer": "God creates, speaks light, sees it is good, separates light from darkness, and names Day and Night.", "support": [{"b": 1, "c": 1, "v": 1}, {"b": 1, "c": 1, "v": 5}]},
        ],
        "tensions": [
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
        ],
        "applications": [
            {"for_whom": "Leaders facing unstructured organizational chaos", "principle": "Order begins with clear boundaries rather than trying to eliminate every unknown.", "question": "Where are you trying to erase uncertainty instead of naming clear boundaries within it?", "support": [{"b": 1, "c": 1, "v": 4}]},
            {"for_whom": "Exhausted workers measuring worth by nonstop output", "principle": "Creation's first day begins with evening before morning.", "question": "How would your pace shift if rest came before productivity rather than after?", "support": [{"b": 1, "c": 1, "v": 5}]},
        ],
        "insight": {
            "headline": "Light divides darkness instead of erasing it",
            "body": "Most readers expect light in v.3 to abolish darkness completely. Instead, vv.4-5 leave darkness intact and draw a firm border between Day and Night.",
            "support": [{"b": 1, "c": 1, "v": 4}, {"b": 1, "c": 1, "v": 5}],
        },
        "allusion_notes": [],
        "divergence_notes": [],
        "glossary": [{"orig": "בָּרָא", "strong": "H1254", "zh": "to create"}],
    }


class TestAppendOnlyVerifiedGraft(unittest.TestCase):
    def test_graft_succeeds_even_when_donor_b_fails_overall_gates_and_autofills_glossary(self) -> None:
        b = _bundle_en()
        base_a = _base_a_en()
        self.assertTrue(check_oia_json(base_a, b, lang="en", require_insight=True)["passed"])

        # Donor B FAILS overall 5 gates (missing segments, broken answers, dirty items mixed with clean ones!)
        donor_b = {
            "meta": {"title": "Broken Overall"},
            "segments": [],  # fails Gate 1!
            "answers": [],   # fails Gate 1!
            "observations": [
                # Dirty (hallucinated verse 99) -> must be filtered out in Step 1
                {"kind": "repeat", "point": "Fabricated observation on a nonexistent verse.", "support": [{"b": 1, "c": 1, "v": 99}]},
                # Clean & exclusive
                {"kind": "omission", "point": "God calls light 'good' in v.4, yet notably refrains from applying that verdict to darkness.", "support": [{"b": 1, "c": 1, "v": 4}]},
            ],
            "theses": [
                # Clean & exclusive AND cites Hebrew אוֹר (H216) which is NOT yet in Base A's glossary!
                {"claim": "Speaking אוֹר into existence before any heavenly body detaches cosmic order from ancient astral deities.", "support": [{"b": 1, "c": 1, "v": 3}]},
                # Near-duplicate of Base A thesis[0] -> filtered out in Step 1
                {"claim": "Opening with בָּרָא attributes creation exclusively to God without cosmic combat.", "support": [{"b": 1, "c": 1, "v": 1}]},
            ],
            "tensions": [
                # Dirty (only 1 position) -> filtered out in Step 1
                {"issue": "Single stance bad tension", "positions": [{"tradition": "reformed", "reading": "Only one side here which is invalid in our multi-view checker.", "support": [{"b": 1, "c": 1, "v": 2}]}]},
                # Clean & exclusive tension
                {
                    "issue": "Does the Spirit hovering over the deep in v.2 signify a mighty wind or the personal Spirit of God?",
                    "positions": [
                        {"tradition": "jewish", "reading": "Some ancient Jewish readings render the phrase as an awesome wind sweeping over the primordial waters.", "support": [{"b": 1, "c": 1, "v": 2}]},
                        {"tradition": "covenant", "reading": "Covenant interpreters read the hovering presence as God's personal Spirit preparing creation to receive speech.", "support": [{"b": 1, "c": 1, "v": 2}]},
                    ],
                },
            ],
            "applications": [
                # Dirty (preachy 'you must') -> filtered out in Step 1
                {"for_whom": "Busy parents", "principle": "You must always obey God immediately.", "question": "Will you obey?", "support": [{"b": 1, "c": 1, "v": 3}]},
            ],
            "insight": {
                "headline": "Evening comes first: God's clock starts in the dark",
                "body": "Modern readers treat daylight as the starting line of a day, yet v.5 counts 'evening and morning' as day one — signaling that God begins His creative clock while darkness is still on the stage, not after human activity wakes up.",
                "support": [{"b": 1, "c": 1, "v": 5}],
            },
        }
        # Confirm Donor B fails overall 5 gates
        self.assertFalse(check_oia_json(donor_b, b, lang="en", require_insight=True)["passed"])

        # Step 1 verification: only clean non-duplicate items survive!
        clean = filter_clean_donor_candidates(base_a, donor_b, b, lang="en")
        self.assertEqual([i for i, _ in clean["observations"]], [1])
        self.assertEqual([i for i, _ in clean["theses"]], [0])
        self.assertEqual([i for i, _ in clean["tensions"]], [1])
        self.assertEqual(clean["applications"], [])
        self.assertIsNotNone(clean["insight"])

        # Step 2-4 full graft with fake index-only selector
        def _fake_selector(_msgs):
            return json.dumps({
                "observations": [1],
                "theses": [0],
                "tensions": [1],
                "applications": [],
                "use_b_insight": True,
                "reason": "Donor B caught the asymmetric 'good' omission, astral polemic on אוֹר, v.2 Spirit tension, and sharper evening-first insight.",
            })

        merged, meta = graft_exclusive_from_donor(
            base_a, donor_b, b, lang="en", selector_call=_fake_selector, require_insight=True
        )
        self.assertTrue(meta["grafted"], meta)
        self.assertEqual(set(meta["applied"]), {"theses[0]", "tensions[1]", "observations[1]", "insight"})
        self.assertTrue(meta["replaced_insight"])
        self.assertEqual(len(merged["theses"]), 3)
        self.assertEqual(len(merged["tensions"]), 3)
        self.assertEqual(len(merged["observations"]), 4)
        # Glossary automatically gained אוֹר (H216) from the grafted thesis!
        self.assertTrue(any(g["strong"] == "H216" for g in merged["glossary"]))
        self.assertIn("Evening comes first", merged["insight"]["headline"])
        # Final A+ MUST pass all 5 gates with 0 errors!
        final_rep = check_oia_json(merged, b, lang="en", require_insight=True)
        self.assertTrue(final_rep["passed"], final_rep["errors"])

    def test_dirty_donor_insight_with_jargon_or_translit_is_rejected(self) -> None:
        b = _bundle_en()
        base_a = _base_a_en()
        donor_b = copy.deepcopy(base_a)
        donor_b["insight"] = {
            "headline": "Ontological Light Over Somatic Chaos",
            "body": "Using hebel and ṭôwb, the vertical-horizontal architecture establishes cosmic order.",
            "support": [{"b": 1, "c": 1, "v": 4}],
        }
        clean = filter_clean_donor_candidates(base_a, donor_b, b, lang="en")
        self.assertIsNone(clean["insight"])

    def test_rollback_protects_base_a_when_trial_graft_breaks_a_gate(self) -> None:
        b = _bundle_en()
        base_a = _base_a_en()
        # Fill Base A glossary to cap with uncited tokens or simulate a donor item with an un-glossable word
        donor_b = {
            "theses": [
                # Valid structure & valid Hebrew token חֹשֶׁךְ, plus we'll strip its definition from bundle to force glossary gate rollback
                {"claim": "Leaving חֹשֶׁךְ unnamed until v.5 delays its formal role in cosmic time.", "support": [{"b": 1, "c": 1, "v": 5}]},
            ],
        }
        # Remove definition for H2822 so autofill_missing_glossary cannot invent a gloss -> check_oia_json rejects!
        b_no_def = copy.deepcopy(b)
        b_no_def["verses_detail"]["4"]["words"][0]["definition"] = ""

        def _fake_selector(_msgs):
            return json.dumps({
                "observations": [], "theses": [0], "tensions": [], "applications": [],
                "use_b_insight": False, "reason": "Try grafting thesis[0]",
            })

        merged, meta = graft_exclusive_from_donor(
            base_a, donor_b, b_no_def, lang="en", selector_call=_fake_selector, require_insight=True
        )
        self.assertFalse(meta["grafted"])
        self.assertTrue(any("rollback" in s for s in meta["skipped"]), meta)
        self.assertEqual(len(merged["theses"]), len(base_a["theses"]))
        self.assertTrue(check_oia_json(merged, b_no_def, lang="en", require_insight=True)["passed"])

    def test_stage15_option_b_parallel_micro_repair_and_blind_judge(self) -> None:
        b = _bundle_en()
        # Start from an 11-key A+ (NO insight yet!)
        a_plus = _base_a_en()
        a_plus.pop("insight")
        self.assertTrue(check_oia_json(a_plus, b, lang="en", require_insight=False)["passed"])

        host_calls = {"n": 0}

        def _host_call(_msgs):
            host_calls["n"] += 1
            if host_calls["n"] == 1:
                # Pass 1 fails anti-jargon & anti-translit gates -> triggers fast micro-repair!
                return json.dumps({
                    "headline": "Ontological Light Over Somatic Darkness",
                    "body": "The text uses hebel to show how light triumphs over darkness in v.4.",
                    "support": [{"b": 1, "c": 1, "v": 4}],
                })
            # Pass 2 repaired cleanly!
            return json.dumps({
                "headline": "Light divides darkness instead of erasing it",
                "body": "Casual readers expect v.3 light to abolish darkness, yet vv.4-5 leave darkness intact and set a firm boundary between Day and Night.",
                "support": [{"b": 1, "c": 1, "v": 4}, {"b": 1, "c": 1, "v": 5}],
            })

        def _peer_call(_msgs):
            # Peer passes immediately AND cites Hebrew אוֹר (H216) not yet in A+'s glossary!
            return json.dumps({
                "headline": "God calls light good, yet stays silent about darkness",
                "body": "Most readers lump vv.3-5 together as a blanket blessing, yet God calls אוֹר good in v.4 and deliberately withholds that verdict from darkness while still naming it Night.",
                "support": [{"b": 1, "c": 1, "v": 4}, {"b": 1, "c": 1, "v": 5}],
            })

        judge_calls = {"n": 0}

        def _judge_call(msgs):
            judge_calls["n"] += 1
            # Pick whichever candidate mentions "stays silent about darkness"
            prompt = msgs[-1]["content"]
            a_part = prompt.split("## Candidate A")[1].split("## Candidate B")[0]
            pick = "A" if "stays silent about darkness" in a_part else "B"
            return json.dumps({"winner": pick, "reason": "Sharper surface-vs-depth silence observation."})

        out, meta = synthesize_post_graft_insight(
            a_plus,
            b,
            lang="en",
            host_call=_host_call,
            peer_call=_peer_call,
            judge_call=_judge_call,
            max_repairs=2,
        )
        self.assertTrue(meta["ok"], meta)
        self.assertEqual(meta["mode"], "dual_option_b")
        self.assertEqual(meta["winner"], "peer")
        self.assertEqual(meta["decision"], "judge_peer")
        self.assertTrue(meta["host"]["repaired"])
        self.assertEqual(host_calls["n"], 2)
        self.assertEqual(judge_calls["n"], 1)
        self.assertIn("stays silent about darkness", out["insight"]["headline"])
        # Glossary automatically gained אוֹר (H216) from Peer's winning insight!
        self.assertTrue(any(g["strong"] == "H216" for g in out["glossary"]))
        self.assertTrue(check_oia_json(out, b, lang="en", require_insight=True)["passed"])

    def test_stage15_option_b_gate_only_win_skips_judge(self) -> None:
        b = _bundle_en()
        a_plus = _base_a_en()
        a_plus.pop("insight")

        def _host_always_bad(_msgs):
            return json.dumps({
                "headline": "Bad Ontological Jargon",
                "body": "Vertical-horizontal somatic typology with hebel and verse 99.",
                "support": [{"b": 1, "c": 1, "v": 99}],
            })

        def _peer_clean(_msgs):
            return json.dumps({
                "headline": "God's clock starts in the dark",
                "body": "Rather than beginning day one at sunrise, v.5 puts evening before morning — framing rest and darkness as the starting line of God's ordered time.",
                "support": [{"b": 1, "c": 1, "v": 5}],
            })

        def _judge_must_not_run(_msgs):
            raise AssertionError("Judge should NOT be called on gate-only win!")

        out, meta = synthesize_post_graft_insight(
            a_plus,
            b,
            lang="en",
            host_call=_host_always_bad,
            peer_call=_peer_clean,
            judge_call=_judge_must_not_run,
            max_repairs=1,
        )
        self.assertTrue(meta["ok"], meta)
        self.assertEqual(meta["winner"], "peer")
        self.assertEqual(meta["decision"], "gate_only_peer")
        self.assertTrue(check_oia_json(out, b, lang="en", require_insight=True)["passed"])

    def test_bug_b_preexisting_glossary_error_does_not_reject_clean_insight(self) -> None:
        b = _bundle_en()
        a_plus = _base_a_en()
        a_plus.pop("insight")
        # Inject a pre-existing unmapped Hebrew typo in observations so a_plus already has a glossary error
        a_plus["observations"][0]["point"] += " (note: שָׁלוֹם)"

        def _clean_ins(_msgs):
            return json.dumps({
                "headline": "God names the light, not the chaos",
                "body": "Verse 5 explicitly names light as Day and darkness as Night, establishing sovereign boundaries without calling the chaotic void good.",
                "support": [{"b": 1, "c": 1, "v": 5}],
            })

        out, meta = synthesize_post_graft_insight(
            a_plus, b, lang="en", host_call=_clean_ins, peer_call=None, max_repairs=0
        )
        self.assertTrue(meta["ok"], f"Clean insight was falsely rejected by pre-existing error: {meta}")
        self.assertIn("God names the light", out["insight"]["headline"])
        self.assertIsInstance(meta.get("insight"), dict)

    def test_bug_a_reapply_a_plus_and_insight_after_bounce(self) -> None:
        b = _bundle_en()
        bounced = _base_a_en()
        bounced.pop("insight")  # host emitted 11-key JSON after before_delivery bounce
        cached_ins = {
            "headline": "Evening comes first in God's ordered day",
            "body": "Instead of opening at dawn, v.5 places evening before morning — teaching that God's day begins in rest rather than human toil.",
            "support": [{"b": 1, "c": 1, "v": 5}],
        }
        cached_graft = [(
            "observations",
            {
                "kind": "contrast",
                "point": "Verse 4 marks an explicit separation between light and darkness before any heavenly body is created.",
                "support": [{"b": 1, "c": 1, "v": 4}],
            },
        )]
        restored, rmeta = reapply_a_plus_after_bounce(
            bounced, b, lang="en", cached_grafted_items=cached_graft, cached_insight=cached_ins
        )
        self.assertTrue(rmeta["restored_insight"])
        self.assertEqual(rmeta["restored_grafts"], ["observations"])
        self.assertEqual(restored["insight"]["headline"], cached_ins["headline"])
        self.assertTrue(check_oia_json(restored, b, lang="en", require_insight=True)["passed"])


if __name__ == "__main__":
    unittest.main()
