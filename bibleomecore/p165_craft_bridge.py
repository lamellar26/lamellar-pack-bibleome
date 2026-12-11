"""Project 165 Bridge (v0.3.0): Wires Layer 1 (Exegetical Lenses) + Layer 3 (tacit oia-craft v0.3.0) into OIA v10.

Division of labor:
  - bibleome pack (Layer 1): exegetical_lenses.py (0-GPU DB signals) + oia_objective_guard.py (hard checks).
  - tacit pack (Layer 3): packs_private/oia-craft v0.3.0 (19 pure generative exegesis craft moves across all biblical genres).

Fail-safe: disabled cleanly if BIBLEOME_P165_CRAFT=0; any exception logs a warning and returns empty blocks.
"""
from __future__ import annotations

import os
import sys
from typing import Any

from bibleomecore.exegetical_lenses import compute_exegetical_lenses, render_lenses_prompt_block
from bibleomecore.i_layer_context import (
    compute_i_layer_context,
    render_i_layer_context_block,
    render_stage15_realia_bridge_hint,
)

_TACIT_ROOT = os.environ.get("BIBLEOME_TACIT_ROOT", "")
_OIA_CRAFT_DIR = os.environ.get(
    "BIBLEOME_OIA_CRAFT_DIR",
    os.path.join(_TACIT_ROOT, "packs", "oia-craft") if _TACIT_ROOT else "",
)
_PACK_CACHE: Any = None
_PACK_TRIED = False

_DIFFICULT_ETHICS_STRONGS = {"H2026", "H2763", "H5221", "H7523", "H8045", "H2873"}


def is_p165_enabled() -> bool:
    return os.environ.get("BIBLEOME_P165_CRAFT", "1").strip().lower() not in ("0", "false", "no", "off")


def _get_oia_craft_pack() -> Any | None:
    global _PACK_CACHE, _PACK_TRIED
    if _PACK_TRIED:
        return _PACK_CACHE
    _PACK_TRIED = True
    try:
        if _TACIT_ROOT not in sys.path and os.path.isdir(_TACIT_ROOT):
            sys.path.insert(0, _TACIT_ROOT)
        from tacitcore.schema import load_tacit_pack
        if os.path.isdir(_OIA_CRAFT_DIR):
            _PACK_CACHE = load_tacit_pack(_OIA_CRAFT_DIR)
    except Exception:
        _PACK_CACHE = None
    return _PACK_CACHE


def infer_passage_features(lenses: dict[str, Any], bundle: dict[str, Any] | None = None) -> dict[str, Any]:
    """Infer objective, non-sectarian text features from DB lenses + passage metadata for oia-craft v0.3 routing."""
    g = (bundle or {}).get("group") or {}
    b = int(g.get("b") or lenses.get("book_no") or 0)
    c = int(g.get("c") or lenses.get("chapter") or 0)
    v0 = int(g.get("v_start") or lenses.get("v_start") or 0)
    v1 = int(g.get("v_end") or lenses.get("v_end") or 0)
    n_verses = int(lenses.get("n_verses") or (max(1, v1 - v0 + 1) if v0 and v1 else 5))
    gl = lenses.get("genre_lenses") or {}

    # Genre inference across all 66 canonical books
    genre = "narrative"
    has_formula_break = any(
        any("breaks_formula" in r for r in (a.get("reasons") or []))
        for a in (lenses.get("list_anomaly_detector") or [])
    )
    if has_formula_break and b <= 17:
        genre = "list"
    elif b == 66:
        genre = "revelation"
    elif b == 44:
        genre = "acts"
    elif 45 <= b <= 65:
        genre = "epistle"
    elif 40 <= b <= 43:
        par_sig = gl.get("parable_metadata_signal") or {}
        genre = "parable" if par_sig.get("is_parable") else "gospel"
    elif b == 19:
        genre = "psalm"
    elif b == 18:
        genre = "job"
    elif b == 20:
        genre = "proverb"
    elif b == 21:
        genre = "ecclesiastes"
    elif b == 22:
        genre = "song"
    elif 23 <= b <= 39:
        genre = "apocalyptic" if (b == 27 and c >= 7) else "prophecy"
    elif b == 3:
        genre = "law"
    elif b == 2 and c >= 20:
        genre = "law"
    elif b in (4, 5):
        if b == 4 and c in (26, 33, 34):
            genre = "list"
        elif b == 4 and c in (23, 24):
            genre = "oracle"
        elif (b == 4 and c in (28, 29, 30, 35, 36)) or (b == 5 and (c == 5 or 12 <= c <= 26)):
            genre = "law"
        else:
            genre = "narrative"

    # Embedded major poetic songs inside narrative/law/prophetic books
    _EMBEDDED_POETRY_OVERRIDES = (
        (1, 49, 1, 27),   # Gen 49:1-27 Jacob's Poetic Blessing
        (2, 15, 1, 21),   # Exod 15:1-21 Song of the Sea
        (5, 32, 1, 43),   # Deut 32:1-43 Song of Moses
        (5, 33, 1, 29),   # Deut 33:1-29 Blessing of Moses
        (7, 5, 1, 31),    # Judg 5:1-31 Song of Deborah
        (9, 2, 1, 10),    # 1 Sam 2:1-10 Hannah's Song
        (10, 22, 1, 51),  # 2 Sam 22:1-51 David's Psalm
        (32, 2, 2, 9),    # Jonah 2:2-9 Jonah's Psalm
        (35, 3, 1, 19),   # Hab 3:1-19 Habakkuk's Psalm
    )
    if any(b == pb and c == pc and v0 <= pve and v1 >= pvs for pb, pc, pvs, pve in _EMBEDDED_POETRY_OVERRIDES):
        genre = "poetry"

    pd = lenses.get("parallel_three_column_diff")
    has_parallel_passage = bool(
        pd and int(pd.get("votes_sum") or 0) >= 25 and int(pd.get("shared_roots_count") or 0) >= 8
    )
    has_parallel_law = bool(has_parallel_passage and genre in ("law", "narrative") and b <= 5)

    # Landmark creeds (e.g., Shema Deut 6:4-9, Exod 34:6-7)
    is_landmark_creed = bool(
        (b == 5 and c == 6 and v0 <= 4 and v1 >= 5)
        or (b == 2 and c == 34 and v0 <= 6 and v1 >= 7)
    )

    # Difficult ethics / warfare / judgment texts (avoid hijacking Law/Wisdom/Gospel/Revelation routes)
    v_sts = {
        vb.get("strong")
        for item in (lenses.get("verb_voice_shift_table") or [])
        for vb in (item.get("notable_verbs") or [])
    } | {lw.get("strong") for lw in (lenses.get("leitwort_pivot_cards") or [])}
    ab = lenses.get("absence_signals") or {}
    is_difficult_ethics = bool(
        genre == "narrative"
        and (v_sts & _DIFFICULT_ETHICS_STRONGS)
        and (ab.get("no_direct_divine_speech_detected") or n_verses >= 5)
    )

    bb4 = gl.get("bb004_precision_signals") or {}
    ind = gl.get("inductive_oipa_signals") or {}
    cp = gl.get("canon_paratext_and_pragmatic_signals") or {}
    pn = gl.get("prophetic_and_narrative_craft_signals") or {}
    pr = gl.get("parable_and_first_century_realia_signals") or {}
    # High-specificity v0.6/v0.7/v0.8 signals take slot #4 precedence over broad fallback inductive flags
    has_high_spec_v06 = any(
        bool(pr.get(k))
        for k in (
            "has_contrast_parable_or_antihero_signal",
            "has_parable_cluster_or_two_line_signal",
            "has_defamiliarization_or_fault_isolation_signal",
            "has_first_century_legal_or_economic_realia_signal",
            "has_botanical_realia_or_allegory_trap_signal",
        )
    ) or any(
        bool(pn.get(k))
        for k in (
            "has_prophetic_report_or_sign_act_signal",
            "has_prophetic_speech_or_lament_arc_signal",
            "has_prophetic_poetics_or_persona_signal",
            "has_prophetic_macro_seam_or_edition_signal",
            "has_oan_or_prophetic_role_signal",
            "has_misunderstanding_or_dramatic_irony_signal",
            "has_narrator_aside_or_intratextual_gap_signal",
            "has_divergent_arc_or_foil_matrix_signal",
            "has_threshold_staging_or_symbolic_time_signal",
            "has_farewell_or_dual_closure_signal",
        )
    ) or any(
        bool(cp.get(k))
        for k in (
            "has_word_order_or_acrostic_signal",
            "has_entrapment_or_series_curve_signal",
            "has_action_discourse_or_two_horizon_signal",
            "has_epistolary_paratext_or_hymn_signal",
            "has_indicative_mirror_or_root_axis_signal",
            "has_spiral_or_hookword_signal",
            "has_pragmatic_tension_or_cross_genre_signal",
            "has_dual_canon_or_paratext_signal",
            "has_internal_seam_or_pericope_signal",
        )
    )
    return {
        "n_verses": n_verses,
        "genre": genre,
        "has_parallel_passage": has_parallel_passage,
        "has_parallel_law": has_parallel_law,
        "is_landmark_creed": is_landmark_creed,
        "is_difficult_ethics": is_difficult_ethics,
        "has_translation_bias_or_pun": bool(bb4.get("has_translation_bias_or_pun")),
        "has_corporate_or_truncation_signal": bool(bb4.get("has_corporate_or_truncation_signal")),
        "has_macro_structure_or_negation_signal": bool(bb4.get("has_macro_structure_or_negation_signal")),
        "has_realia_polemic_or_cycle_signal": bool(bb4.get("has_realia_polemic_or_cycle_signal")),
        "has_theological_term_or_ot_citation": bool(bb4.get("has_theological_term_or_ot_citation")),
        "has_meta_theology_tension": bool(bb4.get("has_meta_theology_tension")),
        "has_discourse_syntax_or_conditional": (not has_high_spec_v06) and bool(ind.get("has_discourse_syntax_or_conditional")),
        "has_character_or_emotion_signal": (not has_high_spec_v06) and bool(ind.get("has_character_or_emotion_signal")),
        "has_macro_proportion_or_xref_signal": (not has_high_spec_v06) and bool(has_parallel_passage or n_verses >= 15),
        "has_principle_or_promise_signal": (not has_high_spec_v06) and bool(ind.get("has_principle_or_promise_signal")),
        "has_oi_purity_or_q_signal": (not has_high_spec_v06) and bool(ind.get("has_oi_purity_or_q_signal")),
        "has_dual_canon_or_paratext_signal": bool(cp.get("has_dual_canon_or_paratext_signal")),
        "has_internal_seam_or_pericope_signal": bool(cp.get("has_internal_seam_or_pericope_signal")),
        "has_word_order_or_acrostic_signal": bool(cp.get("has_word_order_or_acrostic_signal")),
        "has_ultra_rare_or_speaking_name_signal": (not has_high_spec_v06) and bool(cp.get("has_ultra_rare_or_speaking_name_signal")),
        "has_entrapment_or_series_curve_signal": bool(cp.get("has_entrapment_or_series_curve_signal")),
        "has_action_discourse_or_two_horizon_signal": bool(cp.get("has_action_discourse_or_two_horizon_signal")),
        "has_epistolary_paratext_or_hymn_signal": bool(cp.get("has_epistolary_paratext_or_hymn_signal")),
        "has_indicative_mirror_or_root_axis_signal": bool(cp.get("has_indicative_mirror_or_root_axis_signal")),
        "has_spiral_or_hookword_signal": bool(cp.get("has_spiral_or_hookword_signal")),
        "has_pragmatic_tension_or_cross_genre_signal": bool(cp.get("has_pragmatic_tension_or_cross_genre_signal")),
        "has_prophetic_report_or_sign_act_signal": bool(pn.get("has_prophetic_report_or_sign_act_signal")),
        "has_prophetic_speech_or_lament_arc_signal": bool(pn.get("has_prophetic_speech_or_lament_arc_signal")),
        "has_prophetic_poetics_or_persona_signal": bool(pn.get("has_prophetic_poetics_or_persona_signal")),
        "has_prophetic_macro_seam_or_edition_signal": bool(pn.get("has_prophetic_macro_seam_or_edition_signal")),
        "has_oan_or_prophetic_role_signal": bool(pn.get("has_oan_or_prophetic_role_signal")),
        "has_misunderstanding_or_dramatic_irony_signal": bool(pn.get("has_misunderstanding_or_dramatic_irony_signal")),
        "has_narrator_aside_or_intratextual_gap_signal": bool(pn.get("has_narrator_aside_or_intratextual_gap_signal")),
        "has_divergent_arc_or_foil_matrix_signal": bool(pn.get("has_divergent_arc_or_foil_matrix_signal")),
        "has_threshold_staging_or_symbolic_time_signal": bool(pn.get("has_threshold_staging_or_symbolic_time_signal")),
        "has_farewell_or_dual_closure_signal": bool(pn.get("has_farewell_or_dual_closure_signal")),
        "has_contrast_parable_or_antihero_signal": bool(pr.get("has_contrast_parable_or_antihero_signal")),
        "has_parable_cluster_or_two_line_signal": bool(pr.get("has_parable_cluster_or_two_line_signal")),
        "has_defamiliarization_or_fault_isolation_signal": bool(pr.get("has_defamiliarization_or_fault_isolation_signal")),
        "has_first_century_legal_or_economic_realia_signal": bool(pr.get("has_first_century_legal_or_economic_realia_signal")),
        "has_botanical_realia_or_allegory_trap_signal": bool(pr.get("has_botanical_realia_or_allegory_trap_signal")),
    }


def build_p165_stage1b_block(pid: int, bundle: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    """Build combined Stage 1b block: [EXEGETICAL LENSES (0-GPU)] + [OIA-CRAFT v0.3 MOVES]."""
    if not is_p165_enabled():
        return "", {"enabled": False}
    try:
        lenses = compute_exegetical_lenses(pid)
        lens_blk = render_lenses_prompt_block(lenses, max_chars=1500)
        try:
            i_ctx = compute_i_layer_context(pid)
            i_ctx_blk = render_i_layer_context_block(i_ctx, max_chars=1450)
        except Exception:
            i_ctx_blk = ""
        feats = infer_passage_features(lenses, bundle)

        pack = _get_oia_craft_pack()
        craft_lines: list[str] = []
        meta: dict[str, Any] = {
            "enabled": True,
            "pid": pid,
            "lens_chars": len(lens_blk),
            "i_ctx_chars": len(i_ctx_blk),
            "features": feats,
        }
        if pack is not None:
            from tacitcore.router import route_fuel
            rt = route_fuel(pack, feats)
            arch = rt["archetype"]
            moves = rt["micro_moves"]
            directives = rt.get("inject_directives") or []
            ver = (pack.manifest or {}).get("version", "0.3.0")
            meta.update({
                "pack_version": ver,
                "rule_id": rt["rule_id"],
                "archetype_id": rt["archetype_id"],
                "micro_move_ids": rt["micro_move_ids"],
            })
            craft_lines.append(
                f"[OIA-CRAFT v{ver} EXEGESIS MOVES · Archetype={arch['id']} ({arch['name']}) · Rule={rt['rule_id']}]"
            )
            craft_lines.append(
                "Apply these objective craft moves inside your O/I/T analysis while strictly preserving all required OIA JSON keys:"
            )
            for m in moves:
                craft_lines.append(f"- {m['id']}: {m['instruction']} (Avoid: {m.get('anti_pattern', '')})")
            for d in directives[:2]:
                craft_lines.append(f"- Directive: {d}")
            has_par = bool(feats.get("has_parallel_passage"))
            par_slot_hint = (
                " REQUIRED because a parallel passage was detected: populate top-level `parallel_comparison` as "
                '[{"parallel_ref": "...", "only_here": "...", "only_parallel": "...", "editorial_shift": "..."}] '
                "highlighting the sharpest 3-column diff without harmonizing."
                if has_par
                else ""
            )
            rl_slot_hint = (
                ""
                if feats["n_verses"] <= 2
                else (
                    " REQUIRED for every passage >= 3 verses: populate top-level `reading_lens` with "
                    '{"speaker_addressee": "...", "expectation_gap": "...", "trap_alert": "..."} '
                    "(1 crisp, text-grounded sentence per key)."
                )
            )
            ci_slot_hint = (
                " Two-Layer Interpretation Split (I-1 vs I-2): Keep `theses[]` and `answers[]` (I-1) strictly grounded in inner-textual evidence "
                "(wording, grammar, structure, and immediate context that stand even without external background). "
                "REQUIRED because `[I-LAYER CONTEXTUAL BRIDGE]` was triggered above: populate top-level `context_insight` (I-2) as "
                '{"background_lens": "1-2 crisp sentences synthesizing ONLY what the provided geography, kinship, chronology/calendar, archaeology, or ancient culture adds (citing exact source/verse; present tier-2 hypotheses and competing dates neutrally)", '
                '"misreading_cleared": "1 crisp sentence naming the specific modern assumption or myth cleared", '
                '"source_tags": ["Geo"|"Kinship"|"Chrono/Calendar"|"Realia"|"Culture"]}. '
                if i_ctx_blk
                else " Do NOT populate `context_insight` when no external contextual bridge applies."
            )
            craft_lines.append(
                "- Tacit-Native Template Slots: "
                "ALWAYS populate `meta.genre_frame` (1 concise phrase naming the passage's literary/reading frame). "
                "For `observations[].kind`, PRIORITIZE the 4 specialist tags over generic `omission`/`grammar` whenever applicable: "
                "use `voice_silence` for divine silence, absent direct speech, or speaker/voice shifts; "
                "`parallel_diff` for synoptic/parallel-law differences; "
                "`lexical_trap` for rare/hapax/translation-trap words; "
                "and `macro_frame` for spatial zoom arcs, chiasms, inclusios, or canonical framing."
                + rl_slot_hint
                + par_slot_hint
                + ci_slot_hint
            )
            craft_lines.append(
                "- O/I Purity Firewall & Exact-Count Discipline: Keep `observations[]` strictly single-passage literal and verifiable — move inferred motives, "
                "unspoken psychology, or cross-book theology into `theses`/`tensions`. Whenever citing a Strong's word occurrence count, "
                "COPY the exact `exact=Nx` integer from `[EXEGETICAL LENSES]` verbatim and verify that your listed verses sum to that exact integer (NEVER estimate by mental math); "
                "use uniform H####/G#### Strong's format; cap allusion_notes to the 3-6 strongest nearest-ring parallels; "
                "NEVER write meta-phrases like 'in the provided data', 'in the supplied corpus', or verdict language ('obviously', 'undoubtedly')."
            )
            if feats["n_verses"] <= 2:
                craft_lines.append(
                    "- Short-Unit Restraint (1-2 verses): Stay strictly inside these verses without previewing later passages or padding length."
                )
            ci_chk = (
                ", and (3) `context_insight` (`background_lens`, `misreading_cleared`, `source_tags`)"
                if i_ctx_blk
                else ""
            )
            rl_chk = (
                ", (2) `reading_lens` (`speaker_addressee`, `expectation_gap`, `trap_alert`)"
                if feats["n_verses"] >= 3
                else ""
            )
            craft_lines.append(
                f"[FINAL JSON KEY CHECKLIST] Before outputting JSON, verify your object includes: "
                f"(1) `meta.genre_frame` (1 concise phrase){rl_chk}{ci_chk}."
            )

        parts = [p for p in (lens_blk, i_ctx_blk, "\n".join(craft_lines) if craft_lines else "") if p]
        combined = ("\n\n" + "\n\n".join(parts)) if parts else ""
        return combined, meta
    except Exception as exc:
        return "", {"enabled": True, "error": str(exc)[:180]}


def build_p165_stage15_block(n_verses: int = 5, *, is_en: bool = True, pid: int | None = None) -> str:
    """Build concise CM08 v0.3 + Cognitive Scaffolding + Project 166 social_mechanism directive for Stage 1.5."""
    if not is_p165_enabled() or not is_en:
        return ""
    realia_bridge = render_stage15_realia_bridge_hint(pid, max_items=2) if pid else ""
    short_note = (
        "5. **Short-Unit Proportionality (1-2 verses)**: Keep `applications` to 2 concise items strictly grounded in this unit itself — NEVER import laws or outcomes from later verses.\n"
        if 1 <= n_verses <= 2
        else ""
    )
    return (
        "\n\n## 4b. OIA-Craft v0.8 Application & Insight Discipline (CM08 + CM30 Principle Abstraction Ladder `bridge` First)\n"
        "1. **Principle Abstraction Ladder Field `bridge` (WRITE FIRST in every `applications[]` object)**: Before writing `principle` and `question`, output a concise `"
        '"bridge"` field (15-35 words) executing TWO steps cleanly: (a) anchor the text\'s concrete ancient situation/human mechanism and institutional distance -> (b) abstract upward (stripping ancient proper names/customs, Occam\'s razor: neither trivial micro-rules nor vague platitudes) into a present-tense mid-level transferable principle. Enforce conditional-promise checks, power-position role reversal (map ancient religious authorities onto our own authority roles), anti-divination/projection boundaries, and corporate 2pl scope (never shrink communal passages into first-person singular \'I/me\' slogans).\n'
        "2. **Break Formulaic Repetition**: Vary `for_whom` openings across your applications (NEVER start all applications identically with 'Someone who...').\n"
        "3. **Crisp Reflection Questions**: Keep each `question` incisive and concise (ideally <= 28 words, single clear question mark `?`, no bloated triple-nested hypotheticals).\n"
        + realia_bridge
        + short_note
    )
