# -*- coding: utf-8 -*-
"""Bibleome O/I/A Duet Arbitrator (decoupled from lamellar-pack-duet).

Implements the generic Duet pack arbitrator protocol:
  - arbitrate(ensemble, host, peer, peer_result) -> final text with footer or None
  - on_bounce(ensemble, answer) -> restored text with footer or None

Registered via packs/bibleome/pack.py: get_duet_arbitrator(cfg).
Zero dependency on duetcore internals — uses only public methods on `ensemble`:
  ensemble.task, ensemble.cfg, ensemble.opt, ensemble.judge_pair(...),
  ensemble._finish(...), ensemble.with_footer(...).
"""
from __future__ import annotations

import copy
import json
import os
import re
import sys
import urllib.parse
from typing import Any

from bibleomecore.checker import check_oia_json, extract_json_object
from bibleomecore.client import BibleomeClient
from bibleomecore.env_cfg import get_env
from bibleomecore.gateway import make_llm_caller
from bibleomecore.graft import (
    append_stage13_audit_log,
    audit_divine_character_duet,
    audit_human_struggle_duet,
    graft_exclusive_from_donor,
    reapply_a_plus_after_bounce,
    synthesize_post_graft_insight,
)


def _derive_peer_ollama_url(ensemble: Any) -> str:
    """Resolve peer Ollama /api/chat URL from env, local.env, or ensemble.opt['peer_url']."""
    explicit = get_env("BIBLEOME_PEER_URL", "")
    if explicit:
        return explicit
    opt = getattr(ensemble, "o", None) or getattr(ensemble, "opt", None) or {}
    raw_peer = str(opt.get("peer_url") or "").strip()
    if raw_peer:
        try:
            u = urllib.parse.urlparse(raw_peer)
            if u.hostname:
                scheme = u.scheme or "http"
                port = get_env("BIBLEOME_PEER_OLLAMA_PORT", "11434")
                return f"{scheme}://{u.hostname}:{port}/api/chat"
        except Exception:
            pass
    return "http://127.0.0.1:11434/api/chat"


def _model_think_enabled(model_name: str) -> bool:
    """Enable thinking for Gemma models; disable for Qwen dense models to avoid slow/truncated runs."""
    return "qwen" not in (model_name or "").lower()


def _make_role_caller(
    api_url: str,
    model: str,
    *,
    temperature: float,
    think_timeout: int,
    fast_timeout: int,
    think_max_tokens: int,
    fast_max_tokens: int,
) -> Any:
    """Build an Ollama caller whose think/json_mode/budget follow the model family rather than host/peer role."""
    think = _model_think_enabled(model)
    return make_llm_caller(
        api_url=api_url,
        model=model,
        timeout=think_timeout if think else fast_timeout,
        retries=1,
        think=think,
        json_mode=not think,
        temperature=temperature,
        max_tokens=think_max_tokens if think else fast_max_tokens,
    )


def _bibleome_core_meat(parsed: Any) -> str:
    """Extract core exegetical fields (including `insight`) so long OIA JSON never gets truncated."""
    if not isinstance(parsed, dict):
        return ""
    keep = {}
    for k in ("meta", "layer_notes", "observations", "theses", "tensions", "applications", "insight"):
        if k in parsed:
            keep[k] = parsed[k]
    return json.dumps(keep, ensure_ascii=False, indent=1)


class BibleomeDuetArbitrator:
    """Specialized deterministic 5-gate + A+ verified graft + Stage 1.3a/1.3b/1.5 arbitrator for Bibleome OIA."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or {}

    def arbitrate(self, ensemble: Any, host: str, peer: str, r: Any) -> str | None:
        task = getattr(ensemble, "task", "") or ""
        if "bibleome" not in task.lower():
            return None
        m = re.search(r"passage_id\s*[=:]\s*(\d+)", task, re.I)
        if not m:
            return None
        pid = int(m.group(1))

        cfg = getattr(ensemble, "cfg", None) or self.cfg or {}
        bo_cfg = cfg.get("bibleome") or {}
        api_base = bo_cfg.get("api_base") or get_env("BIBLEOME_API_BASE", "http://127.0.0.1:8110")
        cache_db = bo_cfg.get("cache_db") or None
        lang = bo_cfg.get("lang") or get_env("BIBLEOME_LANG", "zh-HK")

        try:
            client = BibleomeClient(api_base=api_base, cache_db=cache_db)
            bundle = client.get_passage_bundle(pid, include_verses=True, lang=lang)
            hr = check_oia_json(host, bundle, lang=lang, require_insight=False, require_applications=False)
            pr = check_oia_json(peer, bundle, lang=lang, require_insight=False, require_applications=False)
        except Exception:
            return None

        he, pe = int(hr["error_count"]), int(pr["error_count"])
        hp_ok, pp_ok = bool(hr["passed"]), bool(pr["passed"])
        h_parsed, p_parsed = hr.get("parsed"), pr.get("parsed")

        if not hasattr(ensemble, "_arb_state") or not isinstance(ensemble._arb_state, dict):
            ensemble._arb_state = {}
        state = ensemble._arb_state

        def _finish_a_plus(pick_side: str, chosen_raw: str, chosen_parsed: Any, donor_parsed: Any, how_tag: str, h_lbl=None, p_lbl=None):
            final_text = chosen_raw
            final_how = how_tag
            working = copy.deepcopy(chosen_parsed) if isinstance(chosen_parsed, dict) else None
            changed = False

            host_url = get_env("BIBLEOME_GRAFT_URL", "http://127.0.0.1:11434/api/chat")
            host_model = get_env("BIBLEOME_GRAFT_MODEL", str(cfg.get("model") or "gemma26-duet:latest"))
            if host_model == "gemma26-duet":
                host_model = "gemma26-duet:latest"
            peer_url = _derive_peer_ollama_url(ensemble)
            peer_model = get_env("BIBLEOME_PEER_MODEL", "qwen3.8:27b-96k")

            # Phase A: Append-Only Verified Graft (pure O+I)
            if isinstance(working, dict) and isinstance(donor_parsed, dict):
                try:
                    sel_call = make_llm_caller(
                        api_url=host_url, model=host_model, timeout=90, retries=1,
                        think=False, json_mode=True, temperature=0.1, max_tokens=512,
                    )
                    merged, gmeta = graft_exclusive_from_donor(
                        working,
                        donor_parsed,
                        bundle,
                        lang=lang,
                        selector_call=sel_call,
                        require_insight=False,
                        require_applications=False,
                        graft_insight=False,
                    )
                    if gmeta.get("grafted"):
                        working = merged
                        changed = True
                        final_how = f"{final_how}+graft({len(gmeta['applied'])})"
                        state["grafted_items"] = list(gmeta.get("applied_items") or [])
                    sys.stderr.write(
                        f"[bibleome:A+graft] pid={pid} winner={pick_side} applied={gmeta.get('applied')} "
                        f"skipped={gmeta.get('skipped')} avail={gmeta.get('available_clean')} ({gmeta.get('elapsed_s')}s)\n"
                    )
                except Exception as gexc:
                    sys.stderr.write(f"[bibleome:A+graft] pid={pid} warn (fallback to base A): {gexc!r}\n")

            # Phase B1a + B1b (Stage 1.3a & 1.3b True Duet)
            audit_res = None
            human_res = None
            if isinstance(working, dict):
                audit_host_call = _make_role_caller(
                    host_url, host_model, temperature=0.15,
                    think_timeout=120, fast_timeout=120, think_max_tokens=3072, fast_max_tokens=768,
                )
                audit_peer_call = _make_role_caller(
                    peer_url, peer_model, temperature=0.15,
                    think_timeout=120, fast_timeout=120, think_max_tokens=3072, fast_max_tokens=768,
                )
                audit_judge_call = make_llm_caller(
                    api_url=host_url, model=host_model, timeout=60, retries=1,
                    think=False, json_mode=True, temperature=0.1, max_tokens=384,
                )
                try:
                    audit_res = audit_divine_character_duet(
                        working, bundle, lang=lang,
                        host_call=audit_host_call, peer_call=audit_peer_call, judge_call=audit_judge_call,
                    )
                    sys.stderr.write(
                        f"[bibleome:Stage1.3a-DivineDuet] pid={pid} ok={audit_res.get('ok')} "
                        f"bucket={audit_res.get('bucket')} love={audit_res.get('has_love_signal')} "
                        f"duet={audit_res.get('duet_mode')} (h={audit_res.get('host_bucket')}, p={audit_res.get('peer_bucket')}) "
                        f"ev={audit_res.get('evidence_verses')} ({audit_res.get('elapsed_s')}s)\n"
                    )
                except Exception as aexc:
                    sys.stderr.write(f"[bibleome:Stage1.3a-DivineDuet] pid={pid} warn: {aexc!r}\n")

                try:
                    human_res = audit_human_struggle_duet(
                        working, bundle, lang=lang,
                        host_call=audit_host_call, peer_call=audit_peer_call, judge_call=audit_judge_call,
                    )
                    sys.stderr.write(
                        f"[bibleome:Stage1.3b-HumanDuet] pid={pid} ok={human_res.get('ok')} "
                        f"bucket={human_res.get('bucket')} human={human_res.get('has_human_signal')} "
                        f"duet={human_res.get('duet_mode')} (h={human_res.get('host_bucket')}, p={human_res.get('peer_bucket')}) "
                        f"ev={human_res.get('evidence_verses')} ({human_res.get('elapsed_s')}s)\n"
                    )
                except Exception as hexc:
                    sys.stderr.write(f"[bibleome:Stage1.3b-HumanDuet] pid={pid} warn: {hexc!r}\n")

            # Phase B2 (Stage 1.5 Plan B-D1)
            if isinstance(working, dict):
                try:
                    ins_host_call = _make_role_caller(
                        host_url, host_model, temperature=0.25,
                        think_timeout=150, fast_timeout=200, think_max_tokens=6000, fast_max_tokens=2048,
                    )
                    ins_peer_call = _make_role_caller(
                        peer_url, peer_model, temperature=0.25,
                        think_timeout=150, fast_timeout=200, think_max_tokens=6000, fast_max_tokens=2048,
                    )
                    ins_judge_call = make_llm_caller(
                        api_url=host_url, model=host_model, timeout=90, retries=1,
                        think=False, json_mode=True, temperature=0.1, max_tokens=512,
                    )
                    enriched, imeta = synthesize_post_graft_insight(
                        working, bundle, lang=lang,
                        host_call=ins_host_call, peer_call=ins_peer_call, judge_call=ins_judge_call,
                        max_repairs=1, divine_audit=audit_res, human_audit=human_res, generate_applications=True,
                    )
                    state["bundle"] = bundle
                    state["lang"] = lang
                    state["pid"] = pid
                    if imeta.get("ok"):
                        working = enriched
                        changed = True
                        bkt_tag = (audit_res or {}).get("bucket", "na")
                        hb_tag = (human_res or {}).get("bucket", "na")
                        s15_a_plus = ""
                        if imeta.get("app_grafted") or imeta.get("hashtag_grafted"):
                            parts_g = []
                            if imeta.get("app_grafted"):
                                parts_g.append("app")
                            if imeta.get("hashtag_grafted"):
                                parts_g.append("ht")
                            s15_a_plus = f"+s15a+({','.join(parts_g)})"
                        final_how = f"{final_how}+s13a({bkt_tag})+s13b({hb_tag})+s15({imeta.get('decision')}){s15_a_plus}"
                        state["applications"] = (
                            copy.deepcopy(imeta.get("applications"))
                            if isinstance(imeta.get("applications"), list)
                            else copy.deepcopy(working.get("applications"))
                        )
                        state["insight"] = (
                            copy.deepcopy(imeta.get("insight"))
                            if isinstance(imeta.get("insight"), dict)
                            else copy.deepcopy(working.get("insight"))
                        )
                        state["hashtags"] = (
                            copy.deepcopy(imeta.get("hashtags"))
                            if isinstance(imeta.get("hashtags"), list)
                            else copy.deepcopy(working.get("hashtags"))
                        )
                    sys.stderr.write(
                        f"[bibleome:Stage1.5-PlanB] pid={pid} ok={imeta.get('ok')} decision={imeta.get('decision')} "
                        f"apps={len(working.get('applications') or [])} "
                        f"s15a_app={imeta.get('app_grafted')} s15a_ht={imeta.get('hashtag_grafted')} "
                        f"headline={str(imeta.get('headline',''))[:60]!r} reason={str(imeta.get('reason',''))[:90]!r} ({imeta.get('elapsed_s')}s)\n"
                    )
                    append_stage13_audit_log({
                        "pid": pid,
                        "ref": (bundle.get("group") or {}).get("ref") or f"pid={pid}",
                        "bucket": (audit_res or {}).get("bucket"),
                        "divine_duet": (audit_res or {}).get("duet_mode"),
                        "divine_host": (audit_res or {}).get("host_bucket"),
                        "divine_peer": (audit_res or {}).get("peer_bucket"),
                        "divine_peer_note_grafted": bool((audit_res or {}).get("peer_note_grafted")),
                        "has_love_signal": bool((audit_res or {}).get("has_love_signal")),
                        "evidence_verses": (audit_res or {}).get("evidence_verses") or [],
                        "heart_summary": (audit_res or {}).get("heart_summary") or "",
                        "stage13_s": (audit_res or {}).get("elapsed_s"),
                        "human_bucket": (human_res or {}).get("bucket"),
                        "human_duet": (human_res or {}).get("duet_mode"),
                        "human_host": (human_res or {}).get("host_bucket"),
                        "human_peer": (human_res or {}).get("peer_bucket"),
                        "human_peer_note_grafted": bool((human_res or {}).get("peer_note_grafted")),
                        "has_human_signal": bool((human_res or {}).get("has_human_signal")),
                        "human_evidence_verses": (human_res or {}).get("evidence_verses") or [],
                        "human_summary": (human_res or {}).get("inner_struggle_summary") or "",
                        "stage13b_s": (human_res or {}).get("elapsed_s"),
                        "stage15_ok": bool(imeta.get("ok")),
                        "stage15_decision": imeta.get("decision"),
                        "stage15_app_grafted": bool(imeta.get("app_grafted")),
                        "stage15_app_graft_reason": str(imeta.get("app_graft_reason") or ""),
                        "stage15_ht_grafted": imeta.get("hashtag_grafted"),
                        "stage15_s": imeta.get("elapsed_s"),
                        "insight_headline": str(imeta.get("headline") or ""),
                        "apps_count": len(working.get("applications") or []),
                        "apps_for_whom": [str(a.get("for_whom") or "")[:80] for a in (working.get("applications") or []) if isinstance(a, dict)],
                        "hashtags": [str(h.get("slug") or "") for h in (working.get("hashtags") or []) if isinstance(h, dict)],
                    })
                except Exception as iexc:
                    sys.stderr.write(f"[bibleome:Stage1.5-PlanB] pid={pid} warn: {iexc!r}\n")

            if changed and isinstance(working, dict):
                final_text = json.dumps(working, ensure_ascii=False)

            ev = "ens_pick_peer" if pick_side == "peer" else "ens_pick_host"
            return ensemble._finish(
                final_text, ev, pick_side, False,
                h_lbl if h_lbl is not None else f"err={he}",
                p_lbl if p_lbl is not None else f"err={pe}",
                r, how=final_how,
            )

        # 1) Deterministic 5-gate winner
        if pp_ok and not hp_ok:
            return _finish_a_plus("peer", peer, p_parsed, h_parsed, "bibleome:5gate_peer")
        if hp_ok and not pp_ok:
            return _finish_a_plus("host", host, h_parsed, p_parsed, "bibleome:5gate_host")
        # 2) Valid JSON beats unparseable JSON
        if p_parsed is not None and h_parsed is None:
            return _finish_a_plus("peer", peer, p_parsed, None, "bibleome:valid_json", h_lbl="parse_err", p_lbl=f"err={pe}")
        if h_parsed is not None and p_parsed is None:
            return _finish_a_plus("host", host, h_parsed, None, "bibleome:valid_json", h_lbl=f"err={he}", p_lbl="parse_err")
        # 3) Large deterministic error gap (>=3)
        if not hp_ok and not pp_ok and abs(he - pe) >= 3:
            if pe < he:
                return _finish_a_plus("peer", peer, p_parsed, h_parsed, "bibleome:fewer_errors")
            return _finish_a_plus("host", host, h_parsed, p_parsed, "bibleome:fewer_errors")

        # 4) Both passed (or close tie) -> anonymized blind judge via ensemble.judge_pair()
        hm = _bibleome_core_meat(h_parsed) or host
        pm = _bibleome_core_meat(p_parsed) or peer
        rubric = (
            "Bibleome Stage 1b 純 O+I 釋經品質評審（兩份候選皆已過格式檢查，以下為完整核心內容）：\n"
            "請比較 Candidate 1 與 Candidate 2，選出**更有原文釋經深度且忠於文本主樑**嘅一份：\n"
            "1. theses 是否用具體原文／結構證據挖出深層洞見（重罰：學院黑話如 ontological/epistemic/somatic/本體論/認識論、或空洞口號；同時切忌把有原文代價與語篇證據支撐嘅「神愛／憐憫／立約信實」主樑誤判為套話）；\n"
            "2. tensions 是否為真實文本張力且立場分明（扣分：硬湊假對立）；\n"
            "3. observations 是否客觀準確、無明顯事實錯誤。\n"
        )
        pick_peer, used_fast = ensemble.judge_pair(rubric, hm, pm)
        jtag = "bibleome:core_judge_fast" if used_fast else "bibleome:core_judge"
        if pick_peer is True:
            return _finish_a_plus("peer", peer, p_parsed, h_parsed, jtag)
        if pick_peer is False:
            return _finish_a_plus("host", host, h_parsed, p_parsed, jtag)
        if pe <= he:
            return _finish_a_plus("peer", peer, p_parsed, h_parsed, "bibleome:tie_peer")
        return _finish_a_plus("host", host, h_parsed, p_parsed, "bibleome:tie_host")

    def on_bounce(self, ensemble: Any, answer: str) -> str | None:
        state = getattr(ensemble, "_arb_state", None) or {}
        bo_bundle = state.get("bundle")
        if bo_bundle is None:
            return None
        try:
            bounced_obj, _ = extract_json_object(answer)
            if isinstance(bounced_obj, dict):
                restored, rmeta = reapply_a_plus_after_bounce(
                    bounced_obj,
                    bo_bundle,
                    lang=state.get("lang", "en"),
                    cached_grafted_items=state.get("grafted_items"),
                    cached_insight=state.get("insight"),
                    cached_hashtags=state.get("hashtags"),
                    cached_applications=state.get("applications"),
                )
                if (
                    rmeta.get("restored_insight")
                    or rmeta.get("restored_grafts")
                    or rmeta.get("restored_hashtags")
                    or rmeta.get("restored_applications")
                ):
                    sys.stderr.write(
                        f"[bibleome:bounce-restore] pid={state.get('pid', '?')} "
                        f"grafts={rmeta.get('restored_grafts')} apps={rmeta.get('restored_applications')} "
                        f"insight={rmeta.get('restored_insight')} hashtags={rmeta.get('restored_hashtags')}\n"
                    )
                    return ensemble.with_footer(json.dumps(restored, ensure_ascii=False))
        except Exception as bexc:
            sys.stderr.write(f"[bibleome:bounce-restore] warn: {bexc!r}\n")
        return None
