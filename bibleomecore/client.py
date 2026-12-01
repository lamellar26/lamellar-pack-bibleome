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

    def get_passage_bundle(
        self,
        pid: int,
        include_verses: bool = True,
        lang: str = "zh-HK",
        include_bibleml: bool = True,
        include_chapter: bool = True,
        include_chiasm: bool = True,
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
        }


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
            sf = (w.get("surface") or w.get("w") or "").strip()
            lm = (w.get("lemma") or w.get("l") or "").strip()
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


def build_o_layer_prompt(
    bundle: dict[str, Any],
    oia_rules: str = "",
    lessons: str = "",
    lang: str | None = None,
    include_oia_kal: bool = True,
    oia_kal_db: str | None = None,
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
                sf = w.get("surface") or w.get("w") or ""
                lm = w.get("lemma") or w.get("l") or ""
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
        "請嚴格按照上述規則與 11 欄 JSON Schema，**不要呼叫任何工具**，直接輸出單一合法 JSON 物件（前後不要加任何說明文字）。"
    )
    return "\n".join(lines)
