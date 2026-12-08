"""Read-only Bibleome API client with mandatory SQLite cache, strict anti-peek AI stripping,
and OPT6/OPT7/OPT9/OPT10/OPT11 enriched O-layer prompt builder."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import urllib.error
import urllib.request
from typing import Any

from .genre_lenses import format_genre_lens
from .lang_profiles import get_profile
from .vocab import BOOK_SLUGS

FILLER_STRONGS_HINT = frozenset({
    "H853", "H3808", "H834", "H1931", "H2088", "H3605", "H5921", "H413", "H4480",
    "H3588", "H1571", "H518", "H3651", "H559", "H1961", "H3068", "H430",
    "G3588", "G2532", "G846", "G1722", "G1519", "G3739", "G1161", "G1063",
    "G3754", "G2443", "G3756", "G1510", "G3004", "G2316", "G2962", "G2424",
})

DEFAULT_API_BASE = os.environ.get("BIBLEOME_API_BASE", "https://bibleome.com")
DEFAULT_CACHE_DB = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "cache.db",
)

# Keys that contain pre-existing AI study answers or metadata — ALWAYS stripped to prevent peeking

_HEB_CANTILLATION_RE = re.compile(r"[\u0591-\u05AF]")


def strip_hebrew_cantillation(text: str) -> str:
    """Strip Masoretic cantillation marks (U+0591-U+05AF) while keeping consonants and Niqqud."""
    return _HEB_CANTILLATION_RE.sub("", text or "")

STRIP_KEYS = frozenset({
    "ai",
    "ai_answer",
    "ai_gloss",
    "ai_versions",
    "ai_viewing_ver",
    "ai_note",
    "ai_notes",
    "ai_segments",
    "n_ai_notes",
    "has_ai",
    "has_video",
    "note_versions",
    "note_viewing_ver",
    "title_auto",
    "divergence",
})

DISCOURSE_ZH = {
    "inference": "推論",
    "grounds": "根據/理由",
    "grounds-or-content": "理由/內容",
    "contrast": "轉折/對比",
    "condition": "條件",
    "condition-emphatic": "強調條件",
    "purpose": "目的",
    "result": "結果",
    "temporal": "時間",
    "comparison": "比較",
    "development": "推進",
}

AMBIG_PRIORITY = {
    "case-sensitive-referent": 10,
    "subjective-objective-genitive": 9,
    "genitive-chain": 8,
    "vav-ambiguity": 7,
    "construct-chain": 6,
    "anarthrous-referent": 5,
    "disputed-particle": 4,
    "preposition-with-article": 3,
}

# Used only when injecting OTHER-passage KAL summaries so the LLM doesn't copy foreign Greek/Hebrew tokens
_FOREIGN_ORIG_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff\u0590-\u05ff]+|\b[GH]\d{1,4}\b")


def strip_ai_fields(obj: Any) -> Any:
    """Recursively remove all AI-generated fields from Bibleome API responses (anti-peek)."""
    if isinstance(obj, dict):
        is_xref_top = ("ev" in obj) and ("to_v" in obj or "votes" in obj)
        is_chapter_passage = ("v_start" in obj and "v_end" in obj and "id" in obj and "verses" not in obj)
        out = {}
        for k, v in obj.items():
            if k in STRIP_KEYS:
                continue
            if k == "has_answer" and "q" in obj:
                continue
            # OPT9 anti-peek: strip old Opus link_notes on xrefs.top[].note
            if k == "note" and is_xref_top:
                continue
            # OPT10 anti-peek: strip AI-generated title on chapter passage list items
            if k == "title" and is_chapter_passage:
                continue
            out[k] = strip_ai_fields(v)
        return out
    if isinstance(obj, list):
        return [strip_ai_fields(x) for x in obj]
    return obj


class BibleomeClient:
    """SQLite-cached, read-only Bibleome API client with strict anti-peek sanitization."""

    def __init__(
        self,
        api_base: str | None = None,
        cache_db: str | None = None,
        timeout: float = 30.0,
        allow_peek: bool = False,
    ) -> None:
        self.api_base = (api_base or DEFAULT_API_BASE).rstrip("/")
        self.cache_db = cache_db or DEFAULT_CACHE_DB
        self.timeout = timeout
        self.allow_peek = allow_peek
        os.makedirs(os.path.dirname(os.path.abspath(self.cache_db)), exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.cache_db)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS api_cache (
                    cache_key TEXT PRIMARY KEY,
                    endpoint TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    fetched_at REAL NOT NULL
                )
                """
            )

    def _get_cached(self, key: str) -> Any | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT payload FROM api_cache WHERE cache_key = ?", (key,)
            ).fetchone()
        if not row:
            return None
        return json.loads(row[0])

    def _put_cached(self, key: str, endpoint: str, data: Any) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO api_cache (cache_key, endpoint, payload, fetched_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    payload = excluded.payload,
                    fetched_at = excluded.fetched_at
                """,
                (key, endpoint, json.dumps(data, ensure_ascii=False), time.time()),
            )

    def fetch(self, endpoint: str, force_refresh: bool = False, host_header: str | None = None) -> dict[str, Any]:
        """Fetch an API endpoint (SQLite-cached), always sanitizing AI fields unless allow_peek=True."""
        ep = endpoint if endpoint.startswith("/") else "/" + endpoint
        cache_key = f"clean:{host_header or ''}:{ep}" if host_header else f"clean:{ep}"
        if not force_refresh:
            cached = self._get_cached(cache_key)
            if cached is not None:
                return cached if self.allow_peek else strip_ai_fields(cached)

        url = f"{self.api_base}{ep}"
        hdrs = {
            "User-Agent": "lamellar-pack-bibleome/0.2.0",
            "Accept": "application/json",
        }
        if host_header:
            hdrs["Host"] = host_header
        req = urllib.request.Request(url, headers=hdrs)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))

        sanitized = strip_ai_fields(raw)
        self._put_cached(cache_key, ep, sanitized)
        return raw if self.allow_peek else sanitized

    def get_passage(self, pid: int, lang: str = "zh-HK", force_refresh: bool = False) -> dict[str, Any]:
        prof = get_profile(lang)
        ep = f"/api/group/{int(pid)}" if prof.api_lang == "zh-HK" else f"/api/group/{int(pid)}?lang={prof.api_lang}"
        return self.fetch(ep, force_refresh=force_refresh)

    def get_signals(self, pid: int, force_refresh: bool = False) -> dict[str, Any]:
        try:
            return self.fetch(f"/api/passage/{int(pid)}/signals", force_refresh=force_refresh)
        except Exception:
            return {}

    def get_chapter_passages(self, book: str | int, chapter: int) -> list[dict[str, Any]]:
        slug = BOOK_SLUGS[int(book)] if isinstance(book, int) or str(book).isdigit() else str(book).lower()
        return self.fetch(f"/api/group/passages/{slug}/{int(chapter)}")

    def get_chapter(self, book: str | int, chapter: int, lang: str = "zh-HK", force_refresh: bool = False) -> dict[str, Any]:
        slug = BOOK_SLUGS[int(book)] if isinstance(book, int) or str(book).isdigit() else str(book).lower()
        prof = get_profile(lang)
        tr = prof.translation_key
        try:
            return self.fetch(f"/api/chapter/{slug}/{int(chapter)}?trans={tr}", force_refresh=force_refresh)
        except Exception:
            return {}

    def get_verse(self, book: str | int, chapter: int, verse: int, force_refresh: bool = False) -> dict[str, Any]:
        slug = BOOK_SLUGS[int(book)] if isinstance(book, int) or str(book).isdigit() else str(book).lower()
        return self.fetch(f"/api/verse/{slug}/{int(chapter)}/{int(verse)}", force_refresh=force_refresh)

    def get_xrefs(self, pid: int, force_refresh: bool = False) -> dict[str, Any]:
        return self.fetch(f"/api/passage/{int(pid)}/xrefs", force_refresh=force_refresh)

    def get_allusions(self, pid: int, force_refresh: bool = False) -> dict[str, Any]:
        return self.fetch(f"/api/passage/{int(pid)}/allusions", force_refresh=force_refresh)

    def get_bibleml(
        self,
        book: int,
        chapter: int,
        v1: int,
        v2: int,
        lang: str = "zh-HK",
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        prof = get_profile(lang)
        try:
            return self.fetch(
                f"/api/bibleml/{int(book)}/{int(chapter)}?v1={int(v1)}&v2={int(v2)}&view=signals&lang={prof.api_lang}",
                force_refresh=force_refresh,
            )
        except Exception:
            return {}

    def get_kg_passage(self, pid: int, lang: str = "zh-HK", force_refresh: bool = False) -> dict[str, Any]:
        """Fetch Level 0 factual KG entities & kinship/geo edges for a passage (pure CC BY 4.0)."""
        prof = get_profile(lang)
        try:
            return self.fetch(
                f"/api/kg/passage/{int(pid)}?lang={prof.api_lang}",
                force_refresh=force_refresh,
            )
        except Exception:
            return {}

    def get_mesh_passage(self, pid: int, lang: str = "zh-HK", force_refresh: bool = False) -> dict[str, Any]:
        """Fetch Project 157+158 4-Way Knowledge Mesh (Time, Contemporaries, Events, Place/Person Memory)."""
        prof = get_profile(lang)
        try:
            return self.fetch(
                f"/api/mesh/passage/{int(pid)}?lang={prof.api_lang}&include_context=1",
                force_refresh=force_refresh,
            )
        except Exception:
            return {}

    def get_passage_bundle(
        self,
        pid: int,
        include_verses: bool = True,
        lang: str = "zh-HK",
        include_bibleml: bool = True,
        include_chapter: bool = True,
        include_chiasm: bool = True,
        include_kg: bool = True,
        include_mesh: bool = True,
    ) -> dict[str, Any]:
        """Fetch complete sanitized O-layer material bundle for a passage (all SQLite-cached)."""
        group = self.get_passage(pid, lang=lang)
        xrefs = self.get_xrefs(pid)
        allusions = self.get_allusions(pid)
        b = int(group["b"])
        c = int(group["c"])
        v0 = int(group["v_start"])
        v1 = int(group["v_end"])
        verses_detail: dict[str, dict[str, Any]] = {}
        if include_verses:
            for v_item in group.get("verses") or []:
                vn = int(v_item["v"])
                verses_detail[str(vn)] = self.get_verse(b, c, vn)
        bibleml: dict[str, Any] = {}
        if include_bibleml:
            bibleml = self.get_bibleml(b, c, v0, v1, lang=lang)
        # OPT9: Fetch chiasm details ON-DEMAND only when this passage actually belongs to a chiasm
        chiasm: dict[str, Any] | None = None
        if include_chiasm and any(
            isinstance(s, dict) and s.get("k") == "chiasm" for s in (group.get("signals") or [])
        ):
            sig = self.get_signals(pid)
            if isinstance(sig, dict) and sig.get("chiasm"):
                chiasm = sig["chiasm"]
        # OPT10: Chapter context (same_zh + adjacent pure verses; AI titles strictly stripped)
        chapter_ctx: dict[str, Any] = {}
        if include_chapter:
            chapter_ctx = self.get_chapter(b, c, lang=lang)
        # Project 154: Level 0 factual KG (disambiguated people/places, kinship, GPS — zero Level 3 theology)
        kg_facts: dict[str, Any] = {}
        if include_kg:
            kg_facts = self.get_kg_passage(pid, lang=lang)
        # Project 157+158: 4-Way Knowledge Mesh (Time anchor, Contemporaries, Events, Place/Person Memory)
        mesh_facts: dict[str, Any] = {}
        if include_mesh:
            mesh_facts = self.get_mesh_passage(pid, lang=lang)
        return {
            "passage_id": int(pid),
            "lang": get_profile(lang).code,
            "group": group,
            "xrefs": xrefs,
            "allusions": allusions,
            "verses_detail": verses_detail,
            "bibleml": bibleml,
            "chiasm": chiasm,
            "chapter": chapter_ctx,
            "kg_facts": kg_facts,
            "mesh_facts": mesh_facts,
        }


def format_kg_facts_for_prompt(
    kg_facts: dict[str, Any] | None,
    lang: str = "zh-HK",
    max_entities: int = 8,
    max_edges: int = 5,
) -> str:
    """Format compact Level 0 factual entity disambiguation, kinship & geo hints (~140 tokens).

    Strictly filters out `oia_inferred` edges so Level 0 prompt input stays 100% pure
    authoritative STEPBible TIPNR + OpenBible.info facts (zero circular OIA feedback).
    """
    if not isinstance(kg_facts, dict):
        return ""
    ents = [e for e in (kg_facts.get("entities") or []) if isinstance(e, dict) and e.get("name")]
    # Exclude oia_inferred edges to preserve strict one-way firewall
    edges = [
        e for e in (kg_facts.get("internal_edges") or [])
        if isinstance(e, dict) and e.get("source") != "oia_inferred"
    ]
    if not ents:
        return ""

    is_en = str(lang or "").lower().startswith("en")
    lines: list[str] = []
    if is_en:
        lines.append("## 5b. Level 0 Disambiguated People, Kinship & Geography (CC BY 4.0 Factual Context)")
        lines.append(
            "- Strictly objective biblical facts (STEPBible TIPNR + OpenBible.info) to prevent homonym confusion "
            "(e.g. distinct Marys/Herods/Bethlehems/Antiochs) and ground O-layer Who/Where observations."
        )
    else:
        lines.append("## 5b. Level 0 本段人物消歧、家譜與地理事實（CC BY 4.0 純事實底座）")
        lines.append(
            "- 嚴格客觀聖經事實（STEPBible TIPNR ＋ OpenBible.info），僅供 O 觀察（何人／何地）避免同名人物／地點混淆，"
            "切勿超出經文作過度演繹。"
        )

    ent_bits: list[str] = []
    for e in ents[:max_entities]:
        nm = str(e.get("name") or "").strip()
        kl = str(e.get("kind_label") or e.get("kind") or "").strip()
        tags = []
        if e.get("cross_testament"):
            tags.append("OT+NT" if is_en else "跨約")
        if e.get("has_gps"):
            tags.append("GPS")
        tag_s = f" [{', '.join(tags)}]" if tags else ""
        br = str(e.get("brief") or "").strip()[:85]
        if br:
            ent_bits.append(f"{nm} ({kl}{tag_s}): {br}")
        else:
            ent_bits.append(f"{nm} ({kl}{tag_s})")
    if ent_bits:
        lbl = "Entities" if is_en else "消歧實體"
        lines.append(f"- {lbl}: " + " ; ".join(ent_bits))

    if edges:
        rel_bits = [
            f"{e.get('from_name','')} ({e.get('rel_label','')}) {e.get('to_name','')}"
            for e in edges[:max_edges]
        ]
        lbl_r = "Verified Kinship/Geography" if is_en else "經文錨定血緣／地理"
        lines.append(f"- {lbl_r}: " + " ; ".join(rel_bits))

    return "\n".join(lines)


def format_mesh_facts_for_prompt(
    mesh_facts: dict[str, Any] | None,
    lang: str = "zh-HK",
    max_events: int = 0,
    max_contemp: int = 4,
    max_history: int = 3,
) -> str:
    """Format compact Project 157+158 O->I Historical & Contextual Bridge (~130 tokens).

    STRICT HERMENEUTICAL BOUNDARY (Option B):
      - Delivered AFTER Stage 1a Pure Text-Only O is locked, BEFORE Interpretation (I).
      - Excludes current-passage event spoilers by default (max_events=0) so O stays 100% text-driven.
      - Provides deterministic historical chronology (Time anchor + Contemporaries) plus strictly
        prior canonical Place Memory & Person Memory (self-excluded) for I-layer & Stage 1.5 insight ONLY.
    """
    if not isinstance(mesh_facts, dict):
        return ""
    tl = mesh_facts.get("timeline") if isinstance(mesh_facts.get("timeline"), dict) else None
    era_label = str(mesh_facts.get("era_label") or "").strip()
    contemp = [c for c in (mesh_facts.get("contemporaries") or []) if isinstance(c, dict) and c.get("title")]
    events = [e for e in (mesh_facts.get("events") or []) if isinstance(e, dict) and e.get("title")] if max_events > 0 else []
    place_hist = [h for h in (mesh_facts.get("place_history") or []) if isinstance(h, dict) and h.get("title")]
    person_hist = [h for h in (mesh_facts.get("person_history") or []) if isinstance(h, dict) and h.get("title")]

    if not (tl or era_label or events or place_hist or person_hist):
        return ""

    is_en = str(lang or "").lower().startswith("en")
    lines: list[str] = []
    if is_en:
        lines.append("## 5c. Post-O Historical & Contextual Bridge (FOR I-LAYER theses/answers/tensions & INSIGHT ONLY)")
        lines.append(
            "- Authoritative chronology & prior canonical memory injected AFTER pure-text O and BEFORE Interpretation (I). "
            "STRICT FIREWALL: NEVER copy external dates or prior-book history into `observations` (O); use ONLY for `theses`, `answers`, `tensions`, and `insight`. "
            "GROUNDING RULE: in JSON `support` arrays, cite ONLY `(b, c, v)` verses inside the current passage."
        )
    else:
        lines.append("## 5c. O→I 歷史時空背景橋樑（僅供 I 解釋層 theses/answers/tensions 與洞見使用，嚴禁寫入 O 層 observations）")
        lines.append(
            "- 此背景於「純文本 O 觀察」完成後、進入「I 解釋」前注入（確定性年曆＋全本 66 卷地點／人物前史）。"
            "【防火牆】嚴禁將以下主前／主後年份或跨卷前史混入 `observations`（O 層只保留本段純文本觀察）；"
            "【硬規】JSON 之 `support` 座標只准引用本段經節。"
        )

    # 1. Time & Contemporaries
    time_parts: list[str] = []
    if era_label:
        time_parts.append(era_label)
    if tl and tl.get("title"):
        yl = str(tl.get("year_label") or "").strip()
        time_parts.append(f"{tl['title']} ({yl})" if yl else str(tl["title"]))
    if time_parts:
        lbl = "Historical Anchor" if is_en else "歷史時代座標"
        t_line = f"- {lbl}: " + " · ".join(time_parts)
        if contemp:
            c_txt = ", ".join(
                f"{c['title']} ({c['year_label']})" if c.get("year_label") else str(c["title"])
                for c in contemp[:max_contemp]
            )
            clbl = "Contemporaries" if is_en else "同時代人物／帝國"
            t_line += f" | {clbl}: {c_txt}"
        lines.append(t_line)

    # 2. Optional passage micro-events (OFF by default to prevent spoiling O)
    if events:
        ev_bits = []
        for ev in events[:max_events]:
            vs = str(ev.get("verse_span") or "").strip()
            ttl = str(ev.get("title") or "").strip()
            et = str(ev.get("event_type_label") or ev.get("event_type") or "").strip()
            actors = [str(a.get("name")) for a in (ev.get("actors") or [])[:3] if isinstance(a, dict) and a.get("name")]
            places = [str(p.get("name")) for p in (ev.get("places") or [])[:2] if isinstance(p, dict) and p.get("name")]
            meta_parts = [p for p in (et, ", ".join(actors), "@ " + ", ".join(places) if places else "") if p]
            tag = f" [{' | '.join(meta_parts)}]" if meta_parts else ""
            ev_bits.append(f"({vs}) {ttl}{tag}" if vs else f"{ttl}{tag}")
        lbl = "Passage Events" if is_en else "本段關鍵事件"
        lines.append(f"- {lbl}: " + " ; ".join(ev_bits))

    # 3. Prior canonical events at the same places (Place Memory)
    if place_hist:
        ph_bits = [f"{h['place']}: [{h['ref']}] {h['title']}" for h in place_hist[:max_history]]
        lbl = "Prior Events at Same Place(s)" if is_en else "同地點更早經卷大事（地點前史）"
        lines.append(f"- {lbl}: " + " ; ".join(ph_bits))

    # 4. Prior canonical events for main actors (Person Memory)
    if person_hist:
        pr_bits = [f"{h['person']}: [{h['ref']}] {h['title']}" for h in person_hist[:max_history]]
        lbl = "Prior Context for Key Figure(s)" if is_en else "主要人物先前關鍵事件"
        lines.append(f"- {lbl}: " + " ; ".join(pr_bits))

    return "\n".join(lines)


def extract_polysemy_hints(bundle: dict[str, Any], lang: str = "zh-HK", max_items: int = 7) -> list[dict[str, Any]]:
    """Pure-Python detector for cross-verse root chains and multi-sense / pun candidates."""
    vdet = bundle.get("verses_detail") or {}
    if not vdet:
        return []

    by_strong: dict[str, dict[str, Any]] = {}
    for v_item in (bundle.get("group") or {}).get("verses") or []:
        vn = int(v_item["v"])
        vd = vdet.get(str(vn)) or {}
        for w in vd.get("words") or []:
            st = (w.get("strong") or w.get("s") or "").strip().upper()
            if not st or st in FILLER_STRONGS_HINT:
                continue
            sf = strip_hebrew_cantillation((w.get("surface") or w.get("w") or "").strip())
            lm = strip_hebrew_cantillation((w.get("lemma") or w.get("l") or "").strip())
            df = (w.get("definition") or "").strip()
            rec = by_strong.setdefault(st, {
                "strong": st,
                "lemma": lm or sf,
                "surfaces": [],
                "verses": [],
                "count": 0,
                "definition": df,
            })
            rec["count"] += 1
            if vn not in rec["verses"]:
                rec["verses"].append(vn)
            if sf and sf not in rec["surfaces"]:
                rec["surfaces"].append(sf)
            if df and not rec["definition"]:
                rec["definition"] = df

    scored: list[tuple[int, dict[str, Any]]] = []
    for st, rec in by_strong.items():
        n_v = len(rec["verses"])
        cnt = rec["count"]
        if n_v < 2 and cnt < 3:
            continue
        df = rec["definition"]
        has_numbered = ("2)" in df) or ("1b)" in df)
        gloss_parts = [p.strip() for p in df.replace(";", ",").split(",") if p.strip()]
        multi_sense = has_numbered or len(gloss_parts) >= 3
        score = cnt * 2 + n_v * 3 + (6 if has_numbered else 0) + (3 if multi_sense else 0)
        rec["multi_sense"] = multi_sense
        rec["summary_def"] = df[:90]
        scored.append((score, rec))

    scored.sort(key=lambda x: (-x[0], x[1]["verses"][0]))
    return [r for _, r in scored[:max_items]]


def _extract_bibleml_blocks(bml: dict[str, Any], is_en: bool) -> list[str]:
    """OPT1 + OPT9: Extract person_shifts, deduplicated loss_features, discourse, ambiguity, variant."""
    if not isinstance(bml, dict) or not bml:
        return []
    out: list[str] = []

    # 1. Person shifts
    for ps in (bml.get("person_shifts") or [])[:5]:
        if isinstance(ps, str) and ps.strip():
            out.append(f"- [人稱轉換] {ps.strip()}")
        elif isinstance(ps, dict):
            txt = ps.get("label") or ps.get("note") or ps.get("text") or ""
            if txt:
                out.append(f"- [人稱轉換 v{ps.get('v', '?')}] {txt}")

    # 2. Deduplicated loss_features across ALL verses of the passage
    lf = bml.get("loss_features") or {}
    if isinstance(lf, dict):
        grouped_lf: dict[tuple[str, str], list[int]] = {}
        for vn_k, feats in sorted(lf.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 999):
            vn = int(vn_k) if str(vn_k).isdigit() else 0
            for ft in (feats if isinstance(feats, list) else []):
                if not isinstance(ft, dict) or not ft.get("label"):
                    continue
                if ft.get("status") == "keep":
                    continue  # only report features partially/fully lost in translation
                key = (str(ft.get("feature") or ""), str(ft["label"]))
                vs = grouped_lf.setdefault(key, [])
                if vn and vn not in vs:
                    vs.append(vn)
        for (_, label), vs in list(grouped_lf.items())[:6]:
            vstr = ",".join(f"v{x}" for x in vs[:8])
            out.append(f"- [譯本流失 {vstr}] {label}")

    by_verse = bml.get("by_verse") or {}
    if not isinstance(by_verse, dict):
        return out

    # 3. OPT9: Discourse logical chain (confirmed)
    disc_parts: list[str] = []
    amb_confirmed: list[str] = []
    amb_candidates: list[tuple[int, int, str]] = []
    variants: list[str] = []
    seen_amb: set[tuple[int, str]] = set()

    for vn_k, rows in sorted(by_verse.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 999):
        vn = int(vn_k) if str(vn_k).isdigit() else 0
        for r in (rows if isinstance(rows, list) else []):
            if not isinstance(r, dict):
                continue
            kind = r.get("kind") or ""
            sub = r.get("sub") or ""
            status = r.get("status") or ""
            pl = r.get("payload") if isinstance(r.get("payload"), dict) else {}

            if kind == "discourse" and status == "confirmed":
                lbl = sub if is_en else DISCOURSE_ZH.get(sub, sub)
                of_v = pl.get("of")
                arrow = f"←v{of_v}" if of_v else ""
                disc_parts.append(f"v{vn}:{lbl}{arrow}")
            elif kind == "variant":
                why = pl.get("why") or f"gap={pl.get('gap')}"
                variants.append(f"- [抄本傳統分歧 v{vn}] {str(why)[:130]}")
            elif kind == "ambiguity":
                why = str(pl.get("why") or sub)[:110]
                words_str = "/".join(str(x) for x in (pl.get("words") or [])[:3])
                w_tag = f" ({words_str})" if words_str else ""
                if status == "confirmed":
                    amb_confirmed.append(f"- [確認歧義（譯者分歧為證）v{vn}]{w_tag} {why}")
                else:
                    dedup_k = (vn, sub)
                    if dedup_k not in seen_amb:
                        seen_amb.add(dedup_k)
                        prio = AMBIG_PRIORITY.get(sub, 1)
                        amb_candidates.append((prio, vn, f"- [演算法歧義候選 v{vn} {sub}]{w_tag} {why}"))

    if disc_parts:
        out.append("- [語篇邏輯鏈 discourse] " + " → ".join(disc_parts[:16]))
    out.extend(variants[:4])
    out.extend(amb_confirmed[:6])
    if amb_candidates:
        amb_candidates.sort(key=lambda x: (-x[0], x[1]))
        out.extend(x[2] for x in amb_candidates[:6])
    return out


def _extract_chapter_context(bundle: dict[str, Any], is_en: bool) -> tuple[list[str], list[str]]:
    """OPT10: Extract passage-scoped same_zh (one Chinese word -> multiple original words) & adjacent pure verses."""
    ch = bundle.get("chapter") or {}
    if not isinstance(ch, dict) or not ch.get("verses"):
        return [], []
    g = bundle["group"]
    c = int(g["c"])
    v0, v1 = int(g["v_start"]), int(g["v_end"])

    # 1. same_zh within passage range (Chinese mode only)
    same_zh_lines: list[str] = []
    if not is_en:
        by_zh: dict[str, dict[str, Any]] = {}
        for v_item in ch.get("verses") or []:
            vn = int(v_item.get("v") or 0)
            if not (v0 <= vn <= v1):
                continue
            for sz in v_item.get("same_zh") or []:
                zh = sz.get("zh") or ""
                if not zh:
                    continue
                rec = by_zh.setdefault(zh, {"verses": [], "words": {}})
                if vn not in rec["verses"]:
                    rec["verses"].append(vn)
                for w in sz.get("words") or []:
                    st = w.get("strong") or ""
                    if st and st not in rec["words"]:
                        rec["words"][st] = f"{w.get('orig') or w.get('surface','')}({st})"
        for zh, rec in list(by_zh.items())[:5]:
            if len(rec["words"]) >= 2:
                vstr = ",".join(f"v{x}" for x in rec["verses"][:6])
                wstr = " vs ".join(rec["words"].values())
                same_zh_lines.append(f"- 「{zh}」於 {vstr} 對應多個原文字：{wstr}（只述原文用詞差異，勿妄斷譯錯）")

    # 2. Adjacent pure verses (prev 2 + next 2) + chapter passage spans (NO AI titles!)
    v_by_num = {int(v.get("v") or 0): str(v.get("text") or "") for v in (ch.get("verses") or []) if v.get("v")}
    ctx_lines: list[str] = []
    prev_vs = [vn for vn in (v0 - 2, v0 - 1) if vn in v_by_num]
    next_vs = [vn for vn in (v1 + 1, v1 + 2) if vn in v_by_num]
    if prev_vs:
        for vn in prev_vs:
            ctx_lines.append(f"- [上文] {c}:{vn} {v_by_num[vn][:140]}")
    if next_vs:
        for vn in next_vs:
            ctx_lines.append(f"- [下文] {c}:{vn} {v_by_num[vn][:140]}")
    ps = ch.get("passages") or []
    if ps:
        spans = [f"{c}:{p['v_start']}-{p['v_end']}" for p in ps if p.get("v_start")]
        if spans:
            ctx_lines.append(f"- [同章分段邊界] {' | '.join(spans)}")
    return same_zh_lines, ctx_lines


_DOCTRINE_TENSIONS_CACHE: list[dict[str, Any]] | None = None


def load_doctrine_tensions(tensions_path: str | None = None) -> list[dict[str, Any]]:
    """BST0 (T3185): Load neutral church-history tension battlegrounds (cached)."""
    global _DOCTRINE_TENSIONS_CACHE
    if tensions_path is None and _DOCTRINE_TENSIONS_CACHE is not None:
        return _DOCTRINE_TENSIONS_CACHE
    cand_paths = [tensions_path] if tensions_path else [
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "doctrine_tensions.json"),
    ]
    for p in cand_paths:
        if p and os.path.exists(p):
            try:
                doc = json.load(open(p, encoding="utf-8"))
                issues = list(doc.get("issues") or [])
                if tensions_path is None:
                    _DOCTRINE_TENSIONS_CACHE = issues
                return issues
            except Exception:
                continue
    return []


def match_doctrine_tensions(
    b: int,
    c: int,
    v_start: int,
    v_end: int,
    *,
    max_items: int = 3,
    tensions_path: str | None = None,
) -> list[dict[str, Any]]:
    """Strictly coordinate-matched lookup of neutral historical tension battlegrounds.
    Returns [] when the passage does NOT overlap any anchor/counter ref (zero noise injection).
    """
    issues = load_doctrine_tensions(tensions_path)
    if not issues:
        return []

    def _overlaps(refs: list[dict[str, Any]]) -> bool:
        for r in refs or []:
            if int(r.get("b", -1)) == b and int(r.get("c", -1)) == c:
                rv0 = int(r.get("v", 0))
                rv1 = int(r.get("v_end", rv0))
                if not (rv1 < v_start or rv0 > v_end):
                    return True
        return False

    matched: list[tuple[int, dict[str, Any]]] = []
    for iss in issues:
        is_anchor = _overlaps(iss.get("anchor_refs") or [])
        is_counter = _overlaps(iss.get("counter_refs") or [])
        if is_anchor or is_counter:
            matched.append((0 if is_anchor else 1, iss))
    matched.sort(key=lambda kv: (kv[0], kv[1].get("issue_id", "")))
    return [iss for _, iss in matched[:max_items]]


def format_doctrine_tension_hints(
    matched: list[dict[str, Any]],
    lang: str = "zh-HK",
) -> str:
    """Format coordinate-matched neutral tension battlegrounds with strict anti-verdict guard."""
    if not matched:
        return ""
    is_en = str(lang).lower().startswith("en")
    key = "en" if is_en else "zh-HK"
    if is_en:
        lines = [
            "## 8. Neutral Church-History Exegetical Tension Hints (BST0; coordinate-matched, NO verdicts)",
            "- These are historically documented exegetical battlegrounds overlapping this exact passage.",
            "- Rules: NEVER adopt a verdict or preferred tradition; represent >=2 traditions fairly (steelman); "
            "ONLY cite verses from this passage or already retrieved in Sections 4/7 (never invent external refs).",
        ]
    else:
        lines = [
            "## 8. 教會歷史中立釋經張力提示（BST0；僅按本段座標精準觸發，絕無判詞）",
            "- 以下為教會歷史公認與本段經文重疊之真實釋經戰場，供 `tensions` 聚焦真爭論（避免生造假張力）。",
            "- 紅線：絕不預設立場或落判詞；至少並列 2 個真實傳統立場；所有引用仍只限本段或第 4／7 節已檢索經文，切勿憑記憶補外部節號。",
        ]
    for iss in matched:
        title = (iss.get("title") or {}).get(key) or (iss.get("title") or {}).get("en") or iss.get("issue_id", "")
        framing = (iss.get("neutral_framing") or {}).get(key) or (iss.get("neutral_framing") or {}).get("en") or ""
        trads = ", ".join(iss.get("involved_traditions") or [])
        lines.append(f"- [{iss.get('locus','')}/{iss.get('issue_id','')}] {title} (traditions: {trads})")
        if framing:
            lines.append(f"  Framing: {framing}")
    return "\n".join(lines)


def build_o_layer_prompt(
    bundle: dict[str, Any],
    oia_rules: str = "",
    lessons: str = "",
    lang: str | None = None,
    include_oia_kal: bool = True,
    oia_kal_db: str | None = None,
    include_doctrine_tensions: bool = False,
    locked_o: dict[str, Any] | None = None,
) -> str:
    """Format a sanitized Bibleome passage bundle into a self-contained O/I/A prompt."""
    prof = get_profile(lang or bundle.get("lang") or "zh-HK")
    is_en = prof.code.startswith("en")
    g = bundle["group"]
    b, c = int(g["b"]), int(g["c"])
    v0, v1 = int(g["v_start"]), int(g["v_end"])
    ref = g.get("ref") or f"book {b} {c}:{v0}-{v1}"

    lines = [
        f"# Bibleome 歸納式研經任務（Round 1 誠實採礦）：{ref}（passage_id={bundle['passage_id']}）",
        f"- 書卷編號 b={b}，章 c={c}，節範圍 v={v0}..{v1}，目標語言：{prof.code}，文體：{g.get('genre_label') or g.get('genre') or '未知'}",
        "- 【嚴禁呼叫工具】本任務所有經文、原文詞表、結構訊號與參考材料已 100% 提供於下方。請勿呼叫 bash / write_file / read_file 等任何工具，直接在單一回覆輸出合法 JSON 物件。",
    ]
    if g.get("superscription"):
        lines.append(f"- 詩篇／段落原題注（superscription）：{g['superscription']}")
    if g.get("turning_verse"):
        lines.append(f"- 結構轉折節（turning_verse）：v{g['turning_verse']}")

    # Option B (True 2-Step Firewall): Locked Stage 1a Pure Text-Only O
    if isinstance(locked_o, dict) and locked_o.get("observations"):
        lines.append("")
        if is_en:
            lines.append("## 0. LOCKED Stage 1a Pure Text-Only O (Completed Blind — Before Historical Context)")
            lines.append(
                "- The `segments`, `observations`, and `layer_notes` below were produced in Stage 1a from the pure passage text ALONE "
                "(physically isolated from external dates, timelines, and cross-book history) to guarantee 100% inductive objectivity.\n"
                "- STAGE 1b RULE: PRESERVE these pure text-only `segments`, `observations`, and `layer_notes` intact (NEVER inject BC/AD dates "
                "or external history into `observations`). Now build your **Interpretation (`theses`, `answers`, `tensions`, `allusion_notes`)** "
                "and `meta`/`glossary` ON TOP of this locked O using the newly unlocked Historical Bridge (`## 5c`), KG (`## 5b`), and cross-refs (`## 4`/`## 7`). "
                "(Leave `applications`, `insight`, and `hashtags` for Stage 1.3 + Stage 1.5.)"
            )
        else:
            lines.append("## 0. 已鎖定之 Stage 1a 純文本客觀觀察（O 層盲讀成果——注入歷史背景前已完成）")
            lines.append(
                "- 以下 `segments`、`observations`、`layer_notes` 係於 Stage 1a 物理隔離一切外部歷史與跨卷資料下，純由本段經文與原文客觀歸納而成。\n"
                "- 【Stage 1b 規則】請保留上述純文本 `segments`、`observations`、`layer_notes`（嚴禁喺 `observations` 混入主前／主後年份或跨卷前史）；"
                "現在請結合剛解鎖嘅 **O→I 歷史時空橋樑（`## 5c`）**、人物地理（`## 5b`）與跨卷經文（`## 4`/`## 7`），專注深化 **`I` 解釋（`theses`/`answers`/`tensions`/`allusion_notes`）** 與 `meta`/`glossary`（`applications`/`insight`/`hashtags` 將於 Stage 1.3 神性核查後由 Stage 1.5 統一生成）。"
            )
        lines.append(json.dumps(locked_o, ensure_ascii=False))
    lines.extend([
        "",
        "## 1. 經文原文（和合本繁體 CUT）" if not is_en else f"## 1. Passage Text ({prof.translation_key.upper()})",
    ])
    for v in g.get("verses") or []:
        lines.append(f"- {c}:{v['v']} {v['text']}")

    # Original language words + OPT10 rare-word df & zh_span word-level alignment
    vdet = bundle.get("verses_detail") or {}
    high_loss_verses: list[str] = []
    rare_words: dict[str, str] = {}
    if vdet:
        lines.append("")
        lines.append("## 2. 原文逐字詞表（只准引用此表內出現過嘅原文字形或詞典形）")
        lex_seen: dict[str, str] = {}
        _skip_lex = {
            "H853", "H3808", "H834", "H1931", "H2088", "H3605", "H5921", "H413", "H4480",
            "G3588", "G2532", "G846", "G1722", "G1519", "G3739",
        }
        for v in g.get("verses") or []:
            vn = str(v["v"])
            vd = vdet.get(vn) or {}
            lp = vd.get("loss_pct")
            if isinstance(lp, (int, float)) and lp >= 80:
                high_loss_verses.append(f"v{vn}(第{int(lp)}百分位)")
            wlist = vd.get("words") or []
            if not wlist:
                continue
            toks = []
            for w in wlist:
                sf = strip_hebrew_cantillation(w.get("surface") or w.get("w") or "")
                lm = strip_hebrew_cantillation(w.get("lemma") or w.get("l") or "")
                st = w.get("strong") or w.get("s") or ""
                mo = w.get("morph") or w.get("m") or ""
                df_txt = (w.get("definition") or "").strip()
                df_cnt = w.get("df")
                zh_sp = (w.get("zh_span") or "").strip() if not is_en else ""
                toks.append(f"{sf}[{lm}|{st}|{mo}]")
                if st and st.upper() not in _skip_lex and st not in lex_seen and (df_txt or zh_sp):
                    zh_tag = f" [和合本:{zh_sp}]" if zh_sp else ""
                    rare_tag = ""
                    if isinstance(df_cnt, int) and 0 < df_cnt <= 5:
                        rare_tag = f" ★{'全經孤例' if df_cnt == 1 else f'罕見詞df={df_cnt}'}"
                        rare_words[st] = f"{lm} ({st}, {'全經唯一' if df_cnt == 1 else f'全經僅{df_cnt}節'}){zh_tag}: {df_txt[:60]}"
                    lex_seen[st] = f"{lm} ({st}){zh_tag}{rare_tag}: {df_txt[:75]}"
            lines.append(f"- v{vn}: " + " ".join(toks))
        if lex_seen:
            lines.append("")
            lines.append("### 原文詞典摘要（已略去常規語法虛詞）")
            for st, desc in list(lex_seen.items())[:42]:
                lines.append(f"- {desc}")
        if rare_words:
            lines.append("")
            lines.append("### 2a. 本段全經罕見詞／孤例（df <= 5，留意作者為何刻意選用罕見詞）")
            for desc in list(rare_words.values())[:8]:
                lines.append(f"- {desc}")

    # Mechanical layers: cues, repeats, who/where/when + OPT1/OPT9/OPT10 signals
    lines.append("")
    lines.append("## 3. 機器抽取觀察層（cues / seven / repeats / 結構訊號）")
    lines.append(f"- 人物 who: {json.dumps(g.get('who'), ensure_ascii=False)}")
    lines.append(f"- 地點 where: {json.dumps(g.get('where'), ensure_ascii=False)}")
    lines.append(f"- 時間 when: {json.dumps(g.get('when'), ensure_ascii=False)}")
    lines.append(f"- 連接詞與提示 cues: {json.dumps(g.get('cues'), ensure_ascii=False)}")
    lines.append(f"- 重複詞 repeats: {json.dumps(g.get('repeats'), ensure_ascii=False)}")
    if high_loss_verses:
        lines.append(f"- 中譯高損耗節（loss_pct>=80）: {'、'.join(high_loss_verses)}")

    g_sigs = g.get("signals") or []
    if g_sigs:
        sig_txts = [f"{s.get('label', '')}" for s in g_sigs[:6] if isinstance(s, dict) and s.get("label")]
        if sig_txts:
            lines.append(f"- 段落總覽訊號 signals: {'；'.join(sig_txts)}")

    # OPT9: Chiasm structural units (on-demand when passage belongs to a chiasm)
    chiasm = bundle.get("chiasm")
    if isinstance(chiasm, dict) and chiasm.get("units"):
        u_txts = [
            f"{u.get('label','')}({u.get('ref','')}{' ★中心' if u.get('center') else ''})"
            for u in chiasm["units"] if isinstance(u, dict)
        ]
        lines.append(
            f"- 交錯對稱結構 chiasm（{chiasm.get('ref','')}, z={chiasm.get('z')}）: " + " / ".join(u_txts)
        )

    # OPT1a: Polysemy / cross-verse root chains
    phints = extract_polysemy_hints(bundle, lang=prof.code)
    if phints:
        lines.append("")
        lines.append("### 3a. 原文雙關／同字根重複線索（polysemy_hints — 請留意同一字根喺唔同節嘅語義轉換、雙關或遞進！）")
        for h in phints:
            vstr = ",".join(f"v{x}" for x in h["verses"][:8])
            tag = " [多義／雙關候選]" if h.get("multi_sense") else ""
            lines.append(
                f"- {h['strong']} `{h['lemma']}`（出現 {h['count']} 次於 {vstr}）{tag}: {h['summary_def']}"
            )

    # OPT1b + OPT9: Full BibleML Level 1 signals (person_shifts, dedup loss_features, discourse, ambiguity, variant)
    bml_lines = _extract_bibleml_blocks(bundle.get("bibleml") or {}, is_en=is_en)
    if bml_lines:
        lines.append("")
        lines.append("### 3b. BibleML Level 1 原文形態、語篇邏輯、歧義與抄本訊號（淨靠譯本睇唔到嘅一手線索）")
        lines.extend(bml_lines)

    # OPT10: same_zh (one Chinese word -> multiple original words) & adjacent chapter context
    same_zh_lines, ctx_lines = _extract_chapter_context(bundle, is_en=is_en)
    if same_zh_lines:
        lines.append("")
        lines.append("### 3c. 一譯多字線索（same_zh — 同一中文詞背後用咗唔同原文字）")
        lines.extend(same_zh_lines)
    if ctx_lines:
        lines.append("")
        lines.append("### 3d. 同章前後上下文（僅供把握轉折脈絡，support[] 引用仍只准用本段經文或第 4 節允許引用清單）")
        lines.extend(ctx_lines)

    # Anchors / Xrefs / Outgoing Cross-refs / Allusions (the ONLY external refs allowed!)
    lines.append("")
    lines.append("## 4. 允許引用之跨卷經文（只准引用本段經文或以下檢索結果）")

    # OPT9: Merge group anchors + per-verse anchors (deduplicated, up to 20)
    merged_anchors: list[dict[str, Any]] = []
    seen_anch: set[tuple[int, int, int]] = set()
    for a in (g.get("anchors") or []):
        if a.get("b") is None:
            continue
        key = (int(a["b"]), int(a["c"]), int(a["v"]))
        if key not in seen_anch:
            seen_anch.add(key)
            merged_anchors.append(a)
    for vn_s, vd in sorted(vdet.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 999):
        for a in (vd.get("anchors") or []):
            if not isinstance(a, dict) or a.get("b") is None:
                continue
            key = (int(a["b"]), int(a["c"]), int(a["v"]))
            if key not in seen_anch:
                seen_anch.add(key)
                merged_anchors.append({**a, "from_v": a.get("from_v") or vn_s})
    merged_anchors.sort(key=lambda a: (0 if a.get("level") == "triple" else 1, -(float(a.get("cos") or 0))))
    lines.append("### 4a. 錨點 anchors")
    for a in merged_anchors[:20]:
        lines.append(
            f"- {{b:{a['b']}, c:{a['c']}, v:{a['v']}}} {a.get('ref','')} (from v{a.get('from_v','?')}, {a.get('level','')}): {a.get('text','')}"
        )

    # OPT9: Allusions with `from` verse + `clusters` source-book overview
    al = bundle.get("allusions") or {}
    al_items = []
    for bucket in ("confirmed", "strong", "candidate"):
        for item in (al.get(bucket) or [])[:12]:
            al_items.append((bucket, item))
    if al_items:
        lines.append("### 4b. 舊約／互文迴響 allusions")
        clusters = al.get("clusters") or []
        if clusters:
            c_txts = [f"{cl.get('label','')}({cl.get('n',0)})" for cl in clusters[:4] if isinstance(cl, dict)]
            if c_txts:
                lines.append(f"- 迴響主要源頭聚類：{'；'.join(c_txts)}")
        for bucket, item in al_items[:20]:
            frm = f" (from {item['from']})" if item.get("from") else ""
            lines.append(
                f"- [{bucket}] {{b:{item['b']}, c:{item['c']}, v:{item['v']}}} {item.get('ref','')}{frm}: {item.get('text','')}"
            )

    # OPT9: Fix xrefs 5-item bug (merge top + items up to 12) + ev.words/to_v + dist summary
    xr = bundle.get("xrefs") or {}
    xr_merged: list[dict[str, Any]] = []
    seen_xr: set[tuple[int, int, int]] = set()
    for bucket in ("top", "items"):
        for item in (xr.get(bucket) or []):
            if not isinstance(item, dict) or item.get("b") is None:
                continue
            key = (int(item["b"]), int(item["c"]), int(item["v"]))
            if key not in seen_xr:
                seen_xr.add(key)
                xr_merged.append(item)
            if len(xr_merged) >= 12:
                break
        if len(xr_merged) >= 12:
            break
    if xr_merged:
        lines.append("### 4c. 交叉引用 xrefs（指向本段 incoming，含共享原文字證據）")
        dist = xr.get("dist") or []
        if dist:
            d_txts = [f"{d.get('name') or d.get('zh','')}({d.get('n',0)})" for d in dist[:5] if isinstance(d, dict)]
            if d_txts:
                lines.append(f"- 全經被引分佈（共 {xr.get('total', len(xr_merged))} 條）：{'、'.join(d_txts)}")
        for item in xr_merged:
            to_tag = f" →v{item['to_v']}" if item.get("to_v") else ""
            ev = item.get("ev") if isinstance(item.get("ev"), dict) else {}
            ev_words = [str(w.get("zh") or w.get("word") or w) for w in (ev.get("words") or [])[:4]]
            ev_tag = f" [共詞:{','.join(ev_words)}]" if ev_words else ""
            lines.append(
                f"- {{b:{item['b']}, c:{item['c']}, v:{item['v']}}} {item.get('ref','')}{to_tag}{ev_tag}: {(item.get('text') or '')[:90]}"
            )

    # OPT9: Outgoing cross_refs extracted from already-fetched /api/verse
    out_xr: list[tuple[int, int, dict[str, Any]]] = []
    seen_out: set[tuple[int, int, int]] = set(seen_xr)
    for vn_s, vd in sorted(vdet.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 999):
        vn = int(vn_s) if str(vn_s).isdigit() else 0
        for item in (vd.get("cross_refs") or []):
            if not isinstance(item, dict) or item.get("b") is None:
                continue
            tb, tc, tv = int(item["b"]), int(item["c"]), int(item["v"])
            if tb == b and tc == c and v0 <= tv <= v1:
                continue  # skip self-passage
            if (tb, tc, tv) in seen_out:
                continue
            seen_out.add((tb, tc, tv))
            out_xr.append((int(item.get("votes") or 0), vn, item))
    if out_xr:
        out_xr.sort(key=lambda x: (-x[0], x[1]))
        lines.append("### 4d. 本段主動指向外卷 cross_refs（outgoing）")
        for votes, vn, item in out_xr[:10]:
            lines.append(
                f"- v{vn} → {{b:{item['b']}, c:{item['c']}, v:{item['v']}}} {item.get('ref','')} (votes={votes})"
            )

    # Translation divergences xt_verses
    xts = g.get("xt_verses") or []
    if xts:
        lines.append("")
        lines.append("## 5. 譯本分歧較高經節（xt_verses，divergence_notes 必須從此取材）")
        for xt in xts:
            lines.append(
                f"- v{xt['v']} (var_pct={xt.get('xt_var_pct')}, high={xt.get('xt_high')}): "
                + json.dumps(xt.get("xt_texts") or {}, ensure_ascii=False)
            )

    # Project 154: Level 0 Factual KG (disambiguated people, kinship, geography — zero Level 3 theology)
    kg_txt = format_kg_facts_for_prompt(bundle.get("kg_facts"), lang=prof.code)
    if kg_txt:
        lines.append("")
        lines.append(kg_txt)

    # Project 157+158: 4-Way Knowledge Mesh (Time, Contemporaries, Passage Events, Place/Person Memory)
    mesh_txt = format_mesh_facts_for_prompt(bundle.get("mesh_facts"), lang=prof.code)
    if mesh_txt:
        lines.append("")
        lines.append(mesh_txt)

    # Questions (strictly stripped of ai_answer!)
    qs = g.get("questions") or []
    if qs:
        lines.append("")
        lines.append("## 6. 系統問題清單（answers 必須逐條作答並原樣抄錄 question）")
        for i, q in enumerate(qs, 1):
            lines.append(f"{i}. [{q.get('cls','')}] {q['q']}")

    # OPT7 + OPT11: Cross-passage prior OIA KAL insights (STRICT self-exclusion + shared-root preserve + verified coords)
    if include_oia_kal:
        try:
            from .oia_kal import (
                DEFAULT_OIA_KAL_DB,
                format_kal_card_for_prompt,
                recall_cross_passage_insights,
            )

            kal_hits = recall_cross_passage_insights(
                bundle,
                db_path=oia_kal_db or DEFAULT_OIA_KAL_DB,
                max_items=3,
            )
            bundle["kal_hits"] = kal_hits
            if kal_hits:
                cur_strongs: set[str] = set()
                for vd in (bundle.get("verses_detail") or {}).values():
                    for w in (vd.get("words") or []):
                        st = str(w.get("strong") or "").strip().upper()
                        if st:
                            cur_strongs.add(st)
                lines.append("")
                lines.append(
                    "## 7. 跨卷前文 OIA 參考洞見（來自其他已驗證段落之 KAL 記憶；每張卡最前之 `[可用座標]` 已納入白名單）：\n"
                    "- 若有 `prev_context`（同卷上一段），請於 `observations` 或 `theses` 清楚交代本段如何承接或推進上段敘事／論證弧線；\n"
                    "- 若有 `coord`／`★共同神學詞根` 呼應，請善用其 `[可用座標]` 於 `allusion_notes` 或 `tensions` 作精準跨卷神學連結（惟 `glossary` 仍只可收錄本段出現之原文字）。"
                )
                for kh in kal_hits:
                    clean_txt = format_kal_card_for_prompt(kh, cur_strongs=cur_strongs, max_chars=340)
                    lines.append(f"- [{kh.get('ref','')} via {kh.get('via','')}] {clean_txt}")
        except Exception:
            pass

    # BST0 (T3185): Coordinate-matched neutral historical tension hints (zero injection if no overlap)
    if include_doctrine_tensions:
        try:
            dt_hits = match_doctrine_tensions(b, c, v0, v1, max_items=3)
            bundle["doctrine_tension_hints"] = [x.get("issue_id") for x in dt_hits]
            if dt_hits:
                lines.append("")
                lines.append(format_doctrine_tension_hints(dt_hits, lang=prof.code))
        except Exception:
            pass

    # OPT6: Genre-Specific Exegetical Lens (3 sharp probes matched to exact book/genre)
    lines.append("")
    lines.append("---")
    lines.append(format_genre_lens(b, g.get("genre"), lang=prof.code))

    if oia_rules:
        lines.append("")
        lines.append("---")
        lines.append(oia_rules.strip())
    if lessons:
        lines.append("")
        lines.append("---")
        lines.append(lessons.strip())

    lines.append("")
    lines.append(
        "請嚴格按照上述規則與 10 欄純 O+I JSON Schema（本階段不輸出 applications/insight/hashtags），**不要呼叫任何工具**，直接輸出單一合法 JSON 物件（前後不要加任何說明文字）。"
    )
    return "\n".join(lines)
