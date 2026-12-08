"""Unit tests for Stage 1.3a/1.3b consensus lightweight A+ and Stage 1.5 lightweight A+."""

from __future__ import annotations

import json
import unittest

from bibleomecore.checker import check_oia_json
from bibleomecore.graft import (
    _format_divine_audit_directive,
    _format_human_audit_directive,
    audit_divine_character_duet,
    audit_human_struggle_duet,
    graft_stage15_lightweight,
    synthesize_post_graft_insight,
)


def _make_sample_bundle_and_base() -> tuple[dict, dict]:
    bundle = {
        "passage_id": 99901,
        "lang": "en",
        "group": {
            "b": 43,
            "c": 3,
            "v_start": 16,
            "v_end": 18,
            "ref": "John 3:16-18",
            "verses": [
                {"b": 43, "c": 3, "v": 16, "text": "For God so loved the world, that he gave his one and only Son, that whoever believes in him should not perish, but have eternal life."},
                {"b": 43, "c": 3, "v": 17, "text": "For God didn't send his Son into the world to judge the world, but that the world should be saved through him."},
                {"b": 43, "c": 3, "v": 18, "text": "He who believes in him is not judged. He who doesn't believe has been judged already."},
            ],
            "questions": [
                {"q": "Why does v17 clarify the purpose of sending the Son?"},
            ],
        },
        "verses_detail": {},
    }
    base_oi = {
        "meta": {
            "title": "God's Costly Gift to a Perishing World",
            "genre": "gospel_discourse",
            "principle": "God sends His Son at ultimate personal cost to rescue rather than condemn.",
            "principle_type": "direct",
        },
        "layer_notes": {
            "cues": "Two consecutive purpose clauses (v16-17) contrast perishing and condemnation with rescue.",
            "seven": "Sender (God), gift (one and only Son), recipient (the world), action (gave/sent), outcome (life vs. already judged).",
            "repeats": "The world (3x in v17 alone) and believing/not believing anchor the paragraph's rhythm.",
        },
        "segments": [
            {"v_start": 16, "v_end": 17, "label": "The Father's saving initiative", "basis": "grammar"},
            {"v_start": 18, "v_end": 18, "label": "Present verdict of belief and unbelief", "basis": "semantic"},
        ],
        "observations": [
            {"kind": "contrast", "point": "Verse 17 explicitly negates condemnation as the mission's purpose before affirming rescue.", "support": [{"b": 43, "c": 3, "v": 17}]},
            {"kind": "repeat", "point": "The noun world recurs four times across vv16-17, emphasizing universal scope despite hostility.", "support": [{"b": 43, "c": 3, "v": 16}, {"b": 43, "c": 3, "v": 17}]},
            {"kind": "grammar", "point": "Verse 18 shifts from future perishing to an already-standing verdict for unbelief.", "support": [{"b": 43, "c": 3, "v": 18}]},
        ],
        "theses": [
            {"claim": "The Father's sending is framed as costly self-giving toward a world already heading toward ruin, not as reluctant rescue.", "support": [{"b": 43, "c": 3, "v": 16}, {"b": 43, "c": 3, "v": 17}]},
            {"claim": "Unbelief does not trigger a new hostile decree; it leaves a person inside an existing sentence while refusing the rescue offered.", "support": [{"b": 43, "c": 3, "v": 18}]},
        ],
        "answers": [
            {"question": "Why does v17 clarify the purpose of sending the Son?", "answer": "Verse 17 guards against reading the Son's arrival as a courtroom raid; the primary intent is rescue even though refusal carries a real verdict in v18.", "support": [{"b": 43, "c": 3, "v": 17}, {"b": 43, "c": 3, "v": 18}]},
        ],
        "tensions": [
            {
                "issue": "How does the universal scope of world in v16 relate to the verdict in v18?",
                "positions": [
                    {"tradition": "reformed", "reading": "Reads world as breaking ethnic boundaries beyond Israel while emphasizing the decisive saving efficacy of belief in v18.", "support": [{"b": 43, "c": 3, "v": 16}, {"b": 43, "c": 3, "v": 18}]},
                    {"tradition": "arminian", "reading": "Reads world as every human being sincerely invited to rescue, making human refusal in v18 the decisive barrier to eternal life.", "support": [{"b": 43, "c": 3, "v": 16}, {"b": 43, "c": 3, "v": 18}]},
                ],
            },
            {
                "issue": "What does already judged in v18 signify about final judgment?",
                "positions": [
                    {"tradition": "critical", "reading": "Highlights John's realized eschatology, where decisive judgment happens in the present encounter with Jesus rather than only at the end of history.", "support": [{"b": 43, "c": 3, "v": 18}]},
                    {"tradition": "evangelical", "reading": "Holds present verdict together with future resurrection judgment elsewhere in John, viewing v18 as an anticipation of the final courtroom.", "support": [{"b": 43, "c": 3, "v": 18}]},
                ],
            },
        ],
        "glossary": [],
        "allusion_notes": [],
        "divergence_notes": [],
    }
    return bundle, base_oi


class TestStage13And15LightweightGraft(unittest.TestCase):
    def test_stage13a_consensus_merges_verses_and_peer_note(self):
        bundle, base_oi = _make_sample_bundle_and_base()

        def host_call(msgs, **kw):
            return json.dumps({
                "bucket": "explicit_love_mercy",
                "has_love_signal": True,
                "evidence_verses": [16],
                "asymmetry_or_cost": "God gives His only Son to a world already perishing rather than demanding prior merit.",
                "heart_summary": "The Father initiates costly rescue toward a broken world.",
                "anti_cliche_note": "Avoid reducing v16 to a flat bumper sticker.",
            })

        def peer_call(msgs, **kw):
            return json.dumps({
                "bucket": "explicit_love_mercy",
                "has_love_signal": True,
                "evidence_verses": [16, 17],
                "asymmetry_or_cost": "Verse 17 explicitly renounces courtroom condemnation as the motive for sending the Son.",
                "heart_summary": "God sends His Son to save rather than prosecute.",
                "anti_cliche_note": "",
            })

        res = audit_divine_character_duet(base_oi, bundle, lang="en", host_call=host_call, peer_call=peer_call)
        self.assertTrue(res["ok"])
        self.assertEqual(res["bucket"], "explicit_love_mercy")
        self.assertEqual(res["duet_mode"], "agree+pn")
        self.assertTrue(res["peer_note_grafted"])
        self.assertEqual(res["evidence_verses"], [16, 17])
        self.assertIn("renounces courtroom condemnation", res["peer_note"])

        en_dir = _format_divine_audit_directive(res, is_en=True)
        zh_dir = _format_divine_audit_directive(res, is_en=False)
        self.assertIn("consensus A+", en_dir)
        self.assertIn("共識輕量 A+", zh_dir)

    def test_stage13a_non_signal_never_leaks_peer_note(self):
        bundle, base_oi = _make_sample_bundle_and_base()

        def host_call(msgs, **kw):
            return json.dumps({
                "bucket": "sovereign_wisdom",
                "has_love_signal": False,
                "evidence_verses": [],
                "asymmetry_or_cost": "",
                "heart_summary": "",
                "anti_cliche_note": "Do not force sentimentality.",
            })

        def peer_call(msgs, **kw):
            return json.dumps({
                "bucket": "sovereign_wisdom",
                "has_love_signal": False,
                "evidence_verses": [],
                "asymmetry_or_cost": "Some leftover text",
                "heart_summary": "Should be wiped",
                "anti_cliche_note": "",
            })

        res = audit_divine_character_duet(base_oi, bundle, lang="en", host_call=host_call, peer_call=peer_call)
        self.assertFalse(res["has_love_signal"])
        self.assertEqual(res["duet_mode"], "agree")
        self.assertFalse(res["peer_note_grafted"])
        self.assertEqual(res["peer_note"], "")

    def test_stage13b_consensus_and_disagreement_isolation(self):
        bundle, base_oi = _make_sample_bundle_and_base()

        def host_sig(msgs, **kw):
            return json.dumps({
                "bucket": "raw_vulnerability_pain",
                "has_human_signal": True,
                "evidence_verses": [16],
                "human_actor_and_cue": "A perishing world trapped in mortality and dread of condemnation.",
                "inner_struggle_summary": "Humans fear being exposed before a judging God.",
                "anti_psychologizing_note": "Keep grounded in the courtroom imagery of vv17-18.",
            })

        def peer_sig(msgs, **kw):
            return json.dumps({
                "bucket": "raw_vulnerability_pain",
                "has_human_signal": True,
                "evidence_verses": [18],
                "human_actor_and_cue": "Unbelievers shrink back under an already-standing sentence in v18.",
                "inner_struggle_summary": "Refusal to trust leaves people trapped in hidden shame.",
                "anti_psychologizing_note": "",
            })

        res_agree = audit_human_struggle_duet(base_oi, bundle, lang="en", host_call=host_sig, peer_call=peer_sig)
        self.assertEqual(res_agree["duet_mode"], "agree+pn")
        self.assertTrue(res_agree["peer_note_grafted"])
        self.assertEqual(res_agree["evidence_verses"], [16, 18])
        self.assertIn("consensus A+", _format_human_audit_directive(res_agree, is_en=True))

        # Disagreement must NEVER leak peer_note across mutually exclusive buckets
        def peer_none(msgs, **kw):
            return json.dumps({
                "bucket": "structural_or_non_emotional",
                "has_human_signal": False,
                "evidence_verses": [],
                "human_actor_and_cue": "",
                "inner_struggle_summary": "",
                "anti_psychologizing_note": "Treat as doctrinal statement.",
            })

        def judge_call(msgs, **kw):
            return json.dumps({"winner": "A", "reason": "Stronger textual fit"})

        res_dis = audit_human_struggle_duet(
            base_oi, bundle, lang="en", host_call=host_sig, peer_call=peer_none, judge_call=judge_call
        )
        self.assertFalse(res_dis["agreed"])
        self.assertFalse(res_dis["peer_note_grafted"])
        self.assertEqual(res_dis["peer_note"], "")

    def test_stage15_lightweight_graft_filters_corporate_and_grafts_distinct_app_and_canonical_tag(self):
        bundle, base_oi = _make_sample_bundle_and_base()
        win_trial = json.loads(json.dumps(base_oi))
        win_trial["applications"] = [
            {
                "for_whom": "Someone bracing for God's disapproval every time they stumble",
                "principle": "Verse 17 explicitly rules out condemnation as the purpose of the Son's mission.",
                "question": "Where do you still read God's approach toward your failure as a courtroom raid rather than a rescue?",
                "support": [{"b": 43, "c": 3, "v": 17}],
            },
            {
                "for_whom": "A skeptic treating spiritual indecision as a neutral waiting room",
                "principle": "Verse 18 shows that refusing rescue leaves an existing verdict untouched.",
                "question": "What keeps you treating delay as safe neutrality when the text frames belief as stepping out of danger?",
                "support": [{"b": 43, "c": 3, "v": 18}],
            },
        ]
        win_trial["insight"] = {
            "headline": "Jesus Arrives as Rescue Team, Not Courtroom Prosecutor",
            "body": "Readers often rush past v17, yet John pauses immediately after v16 to dismantle the instinct that God sent His Son to indict a failing world. The shock is not that judgment vanishes, but that judgment is the default state humans already sit in—meaning the Father's initiative is pure rescue at ultimate personal cost.",
            "support": [{"b": 43, "c": 3, "v": 16}, {"b": 43, "c": 3, "v": 17}, {"b": 43, "c": 3, "v": 18}],
        }
        win_trial["hashtags"] = [
            {"slug": "guilt-shame", "label": "Guilt & Shame", "category": "emotions-inner", "is_canonical": True, "source": "application", "why": "Addresses bracing for divine disapproval after failure."},
            {"slug": "doubt-honest-questions", "label": "Doubt & Honest Questions", "category": "spiritual-tension", "is_canonical": True, "source": "application", "why": "Engages skeptics delaying trust in Jesus."},
            {"slug": "grace-vs-merit", "label": "Grace vs. Earning Approval", "category": "spiritual-tension", "is_canonical": True, "source": "both", "why": "Contrasts earning safety with receiving rescue."},
        ]

        donor_apps = [
            # idx 0: corporate template -> MUST be filtered out before selector!
            {
                "for_whom": "A team lead conducting a tense performance review",
                "principle": "Lead with rescue rather than punishment.",
                "question": "How can your feedback feel less like condemnation?",
                "support": [{"b": 43, "c": 3, "v": 17}],
            },
            # idx 1: hallucinated verse ref -> MUST be filtered out!
            {
                "for_whom": "Someone feeling unloved and replaceable",
                "principle": "God pays an irreplaceable cost.",
                "question": "What shifts when you remember the cost?",
                "support": [{"b": 99, "c": 99, "v": 99}],
            },
            # idx 2: genuinely distinct, clean human/divine-cost application -> SHOULD be selected & grafted!
            {
                "for_whom": "Someone quietly convinced they are too costly or broken for anyone to keep choosing",
                "principle": "The Father measures love not by our worthiness but by willingly giving His one and only Son.",
                "question": "What changes in how you view your worth when God's care is measured by what He gave up rather than what you achieved?",
                "support": [{"b": 43, "c": 3, "v": 16}],
            },
        ]
        donor_hashtags = [
            {"slug": "custom-open-fluff", "source": "both", "why": "An open tag that must NOT be grafted by Stage 1.5 A+."},
            {"slug": "costly-divine-love", "source": "both", "why": "Captures the Father giving His only Son at ultimate cost in v16."},
        ]

        seen_idxs = []

        def selector_call(msgs, **kw):
            txt = msgs[-1]["content"]
            self.assertNotIn("team lead", txt)
            self.assertIn('"idx": 2', txt)
            seen_idxs.append(2)
            return json.dumps({"pick_idx": 2, "reason": "Adds distinct costly-love self-worth angle from v16."})

        merged, gmeta = graft_stage15_lightweight(
            win_trial,
            donor_apps,
            donor_hashtags,
            bundle,
            lang="en",
            selector_call=selector_call,
            divine_audit={"bucket": "explicit_love_mercy", "has_love_signal": True, "heart_summary": "Costly gift of Son."},
            human_audit={"bucket": "raw_vulnerability_pain", "has_human_signal": True, "inner_struggle_summary": "Fear of rejection."},
        )
        self.assertEqual(seen_idxs, [2])
        self.assertTrue(gmeta["app_grafted"])
        self.assertEqual(gmeta["app_graft_idx"], 2)
        self.assertEqual(len(merged["applications"]), 3)
        self.assertEqual(gmeta["hashtag_grafted"], "costly-divine-love")
        self.assertEqual(len(merged["hashtags"]), 4)
        self.assertNotIn("custom-open-fluff", [h["slug"] for h in merged["hashtags"]])

        rep = check_oia_json(
            merged,
            bundle,
            lang="en",
            strict_all_questions=True,
            require_glossary_coverage=True,
            require_insight=True,
            require_hashtags=True,
            require_applications=True,
        )
        self.assertTrue(rep["passed"], f"Expected 0 errors after Stage 1.5 A+, got: {rep['errors']}")

    def test_stage15_donor_rescue_when_peer_fails_insight_gate(self):
        bundle, base_oi = _make_sample_bundle_and_base()

        def host_call(msgs, **kw):
            return json.dumps({
                "applications": [
                    {
                        "for_whom": "Someone bracing for God's disapproval after repeated failure",
                        "principle": "Verse 17 explicitly denies that condemnation was the goal of sending the Son.",
                        "question": "Where do you still brace for indictment when the text announces a rescue mission?",
                        "support": [{"b": 43, "c": 3, "v": 17}],
                    },
                    {
                        "for_whom": "A skeptic treating delay as harmless neutrality",
                        "principle": "Verse 18 warns that unbelief remains under an existing verdict.",
                        "question": "What keeps you treating postponement as safety when refusal leaves the verdict standing?",
                        "support": [{"b": 43, "c": 3, "v": 18}],
                    },
                ],
                "insight": {
                    "headline": "The Father Sends a Rescuer, Not a Prosecutor",
                    "body": "Most readers quote v16 and stop, missing the startling clarification in v17: God did not dispatch His Son to prosecute a hostile world, because the world was already standing under judgment. That single contrast turns grace from vague affection into an intentional rescue paid at supreme cost.",
                    "support": [{"b": 43, "c": 3, "v": 16}, {"b": 43, "c": 3, "v": 17}],
                },
                "hashtags": [
                    {"slug": "guilt-shame", "source": "application", "why": "Addresses expecting divine condemnation after failure."},
                    {"slug": "doubt-honest-questions", "source": "application", "why": "Speaks to skeptics hesitating over trusting Jesus."},
                ],
            })

        def peer_call(msgs, **kw):
            # Peer FAILS insight gate due to forbidden jargon "ontological",
            # YET has a spotless distinct application + canonical tag!
            return json.dumps({
                "applications": [
                    {
                        "for_whom": "Someone convinced their flaws make them too costly to keep loving",
                        "principle": "God proves steadfast commitment by giving His one and only Son to a perishing world.",
                        "question": "How would your deepest insecurity loosen if God's care rested on His gift rather than your track record?",
                        "support": [{"b": 43, "c": 3, "v": 16}],
                    },
                    {
                        "for_whom": "Someone tired of pretending to have life under control",
                        "principle": "Rescue begins by trusting the One sent rather than defending oneself.",
                        "question": "What defenses could you lay down if rescue depended on trust rather than self-defense?",
                        "support": [{"b": 43, "c": 3, "v": 18}],
                    },
                ],
                "insight": {
                    "headline": "An Ontological Shift in Divine Posture",
                    "body": "This ontological reality reveals an epistemic break in how humanity perceives divine justice across the world.",
                    "support": [{"b": 43, "c": 3, "v": 16}],
                },
                "hashtags": [
                    {"slug": "costly-divine-love", "source": "both", "why": "Highlights the Father giving His only Son at great personal cost."},
                    {"slug": "identity-worth", "source": "application", "why": "Speaks to insecurity about being unworthy of love."},
                ],
            })

        def judge_call(msgs, **kw):
            # Selector call picks donor idx 0
            return json.dumps({"pick_idx": 0, "reason": "Distinct self-worth angle anchored in v16 costly gift."})

        merged, imeta = synthesize_post_graft_insight(
            base_oi,
            bundle,
            lang="en",
            host_call=host_call,
            peer_call=peer_call,
            judge_call=judge_call,
            max_repairs=0,
            divine_audit={"bucket": "explicit_love_mercy", "has_love_signal": True, "heart_summary": "Costly gift."},
            human_audit={"bucket": "raw_vulnerability_pain", "has_human_signal": True, "inner_struggle_summary": "Fear of shame."},
            generate_applications=True,
        )
        self.assertTrue(imeta["ok"])
        self.assertEqual(imeta["decision"], "gate_only_host")
        self.assertTrue(imeta["app_grafted"])
        self.assertEqual(len(merged["applications"]), 3)
        self.assertEqual(imeta["hashtag_grafted"], "costly-divine-love")
        self.assertEqual(len(merged["hashtags"]), 3)

    def test_stage15_selector_negative_one_and_caps(self):
        bundle, base_oi = _make_sample_bundle_and_base()
        win_trial = json.loads(json.dumps(base_oi))
        win_trial["applications"] = [
            {
                "for_whom": "Someone bracing for God's disapproval after stumbling",
                "principle": "Verse 17 rules out condemnation as the goal of sending the Son.",
                "question": "Where do you read God's approach as indictment instead of rescue?",
                "support": [{"b": 43, "c": 3, "v": 17}],
            },
            {
                "for_whom": "A skeptic treating delay as harmless neutrality",
                "principle": "Verse 18 warns that unbelief leaves the verdict standing.",
                "question": "What keeps you treating delay as safe neutrality?",
                "support": [{"b": 43, "c": 3, "v": 18}],
            },
        ]
        win_trial["insight"] = {
            "headline": "Jesus Arrives as Rescue Team, Not Prosecutor",
            "body": "Readers often rush past v17, yet John immediately clarifies that the Father did not dispatch His Son to indict a failing world, because humanity already sat under judgment—making the gift pure costly rescue.",
            "support": [{"b": 43, "c": 3, "v": 16}, {"b": 43, "c": 3, "v": 17}],
        }
        win_trial["hashtags"] = [
            {"slug": "guilt-shame", "label": "Guilt & Shame", "category": "emotions-inner", "is_canonical": True, "source": "application", "why": "Addresses bracing for divine disapproval."},
            {"slug": "doubt-honest-questions", "label": "Doubt & Honest Questions", "category": "spiritual-tension", "is_canonical": True, "source": "application", "why": "Engages skeptics hesitating over belief."},
            {"slug": "grace-vs-merit", "label": "Grace vs. Earning Approval", "category": "spiritual-tension", "is_canonical": True, "source": "both", "why": "Contrasts earning merit with receiving grace."},
            {"slug": "fear-courage", "label": "Fear & Courage", "category": "emotions-inner", "is_canonical": True, "source": "application", "why": "Addresses fear of divine condemnation."},
            {"slug": "identity-worth", "label": "Identity & Self-Worth", "category": "emotions-inner", "is_canonical": True, "source": "both", "why": "Anchors worth in God's costly gift."},
        ]
        donor_apps = [
            {
                "for_whom": "Someone carrying quiet loneliness in a skeptical household",
                "principle": "Trusting the Son brings immediate life rather than waiting on external applause.",
                "question": "Where could quiet trust anchor you even when those around you remain unconvinced?",
                "support": [{"b": 43, "c": 3, "v": 16}],
            }
        ]
        donor_ht = [{"slug": "costly-divine-love", "source": "both", "why": "Should not exceed 5-tag cap."}]

        # Selector returns -1 -> zero bloat; hashtags already at 5 -> cap respected
        merged, gmeta = graft_stage15_lightweight(
            win_trial,
            donor_apps,
            donor_ht,
            bundle,
            lang="en",
            selector_call=lambda msgs, **kw: json.dumps({"pick_idx": -1, "reason": "No distinct angle needed"}),
        )
        self.assertFalse(gmeta["app_grafted"])
        self.assertEqual(len(merged["applications"]), 2)
        self.assertIsNone(gmeta["hashtag_grafted"])
        self.assertEqual(len(merged["hashtags"]), 5)


if __name__ == "__main__":
    unittest.main()
