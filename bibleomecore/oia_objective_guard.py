"""Layer 1 Objective Guard for lamellar-pack-bibleome (Project 165 OC1.2 & OC1.3).

Division of labor (Project 165 Charter):
  - bibleome pack (Layer 1): deterministic objective error prevention (counts, Strong's,
    meta-leakage, short-unit proportionality, verdict tone, script purity).
  - tacit pack (Layer 3): generative exegetical craft skills (oia-craft v0.2).

Zero GPU, pure Python + MySQL read-only against bibleome.words / passages.
"""
from __future__ import annotations

import copy
import re
from collections import Counter, defaultdict
from typing import Any

try:
    import pymysql
except ImportError:
    pymysql = None  # type: ignore[assignment]

from bibleomecore.env_cfg import get_db_cfg

_CN_NUM = {
    "零": 0, "一": 1, "二": 2, "兩": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}

# Meta-leakage patterns exposing internal RAG/DB prompt wording to readers
META_LEAK_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"按(?:所給的?|馬索拉文本所給的?)形式[，、]?\s*"), "按希伯來原文抄本，"),
    (re.compile(r"在所給(?:的)?資料中(?:被標為)?"), "在舊約語料中"),
    (re.compile(r"所提供的交叉引用資料顯示[，：:]?\s*"), "對照平行經文可見，"),
    (re.compile(r"所給的譯本資料顯示[，：:]?\s*"), "對照古譯本可見，"),
    (re.compile(r"所給的資料在每一處都標記了"), "原文語法在每一處都呈現"),
    (re.compile(r"全語料僅出現於"), "全本舊約僅見於"),
    (re.compile(r"[；，]?這一點在篇章分析中已特別標出[。；]?"), "。"),
    (re.compile(r"資料顯示"), "平行經文可見"),
)

META_LEAK_DETECT_TOKENS: tuple[str, ...] = (
    "在所給資料中", "在所給的資料中", "所提供的交叉引用資料", "所給的譯本資料",
    "所給的資料", "全語料僅出現", "在篇章分析中已特別標出", "按馬索拉文本所給的形式",
    "以引號標記起頭", "希伯來文代碼", "原文編號", "希伯來文詞號",
)

VERDICT_TONE_TOKENS: tuple[str, ...] = (
    "顯然是", "毫無疑問", "毋庸置疑", "正確的理解是", "無可否認", "唯一正確的解釋",
)

# OC1.4 Book-distilled deterministic guard patterns (Provenance: 《讀經的藝術》Fee & Stuart)
JOB_REFUTED_COMFORTER_CHAPTERS: frozenset[int] = frozenset({4, 5, 8, 11, 15, 18, 20, 22, 25})
JOB_SPEAKER_ACK_TOKENS: tuple[str, ...] = ("以利法", "比勒達", "瑣法", "三友", "朋友", "42:7", "四十二章")
ORACLE_ENDORSE_RE = re.compile(r"(?:神應許|聖經保證|經文明確教導我們|神藉此應許)")
PROVERB_GUARANTEE_RE = re.compile(r"(?:只要[^。；]{1,24}(?:就必然|就必定|一定獲得|必能成功)|神保證必定)")
PROVERB_PRINCIPLE_ACK: tuple[str, ...] = ("原則", "通則", "格言", "一般而言", "並非無條件", "未必", "例外")
DESC_TO_NORM_RE = re.compile(r"(?:所有信徒(?:都)?必須照做|成為歷代教會(?:的)?硬性(?:規定|規範)|每間教會都必須照搬)")
ALLEGORY_MAP_RE = re.compile(r"[^，。；\n]{1,10}(?:象徵|代表|預表)[^，。；\n]{1,14}")
REV_NEWSPAPER_TOKENS: tuple[str, ...] = ("直升機", "微晶片", "核彈", "導彈", "歐盟", "蘇聯", "聯合國", "互聯網", "人工智慧")
FOLK_LEGEND_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"針眼門"),
    re.compile(r"針眼(?:是|指)[^。；]{0,16}(?:小門|城門)"),
    re.compile(r"駱駝(?:必須)?卸下(?:貨物)?才能(?:跪著)?(?:通過|進入)"),
    re.compile(r"(?:摺|折)(?:起|好)[^。；]{0,8}餐巾[^。；]{0,16}(?:回來|會回來)"),
    re.compile(r"folded\s+napkin[^.]{0,40}(?:coming\s+back|return)", re.I),
    re.compile(r"eye\s+of\s+the\s+needle[^.]{0,35}(?:small\s+gate|low\s+gate|city\s+gate)", re.I),
    re.compile(r"(?:神|上帝)[^。；]{0,12}(?:將|把)?掃羅改名為?保羅"),
    re.compile(r"God\s+(?:changed|renamed)\s+Saul(?:'s\s+name)?\s+to\s+Paul", re.I),
)
# OC1.7 Archaeological & Cultural Integrity Guard (Project 166)
OBS_REALIA_LEAK_RE = re.compile(
    r"(?:\b(?:BM|ME|AO|KAI|OGIS|SIG|IAA|ORACC|Perseus)\s*\d|\b(?:British Museum|Louvre|Israel Museum)\b|"
    r"大英博物館|羅浮宮|以色列博物館|考古發掘|出土銘文|館藏編號|拉吉浮雕|西拿基立稜柱|古列圓柱)",
    re.I,
)
LATE_RABBINIC_ABSOLUTE_RE = re.compile(
    r"(?:(?:他勒目|米示拿|Talmud|Mishnah)[^。.;]{0,30}(?:鐵證|絕對證明|確定證明第一世紀|proves\s+beyond\s+doubt))",
    re.I,
)
PROPHET_NEAR_HORIZON_TOKENS: tuple[str, ...] = (
    "以色列", "猶大", "耶路撒冷", "錫安", "撒瑪利亞", "亞述", "巴比倫", "波斯", "被擄", "歸回", "列國", "盟約", "聖殿", "尼尼微", "以東", "埃及",
)
# OC1.5 Book-distilled deterministic guard patterns (Provenance: Cheung Cheung-chi, What Does It Say)
CORP_ACK_TOKENS: tuple[str, ...] = ("群體", "教會", "彼此", "和平", "肢體", "信徒之間", "團契")
LAODICEA_REALIA_TOKENS: tuple[str, ...] = ("溫泉", "冷泉", "水源", "水道", "希拉波利", "歌羅西", "飲用", "醫治")
HEALTH_DRIFT_TOKENS: tuple[str, ...] = ("養生", "健身", "飲食健康", "多做運動", "戒煙")
HOLINESS_ANCHOR_TOKENS: tuple[str, ...] = ("聖潔", "淫亂", "性道德", "主權", "歸屬", "身體復活")
# OC1.6 O/I Purity Firewall & Principle Abstraction Guard (Provenance: BB001/BB003/BB005)
OBS_INFERENCE_LEAK_RE = re.compile(
    r"(?:出於(?:極大的?)?(?:敬畏|愛心|謙卑|順服|嫉妒|私心)|顯示出?(?:他|她|他們)內心|可見(?:他|她)心(?:裡|裏)|預表(?:基督|救恩|教會)|教導我們(?:應當|要)|象徵(?:屬靈|信徒的))"
)
COND_PROMISE_FLAT_RE = re.compile(r"(?:無條件(?:保證|應許)|必然(?:蒙福|亨通)而無(?:任何)?前提)")
CORP_SINGULAR_SHRINK_RE = re.compile(r"(?:對我個人而言|我個人(?:必須|應當)|我自己一定要)")

SKIP_KEYS = {
    "rendering", "trans", "slug", "category", "source", "kind", "basis",
    "tradition", "principle_type", "strong", "basis_label", "kind_label",
    "tradition_label", "role", "code", "orig", "translit",
    "craft_moves_used", "tacit_pack_ver",
}


def _parse_num_token(tok: str) -> int | None:
    tok = (tok or "").strip()
    if tok.isdigit():
        return int(tok)
    if tok in _CN_NUM:
        return _CN_NUM[tok]
    if len(tok) == 2 and tok[0] == "十" and tok[1] in _CN_NUM:
        return 10 + _CN_NUM[tok[1]]
    if len(tok) == 2 and tok[1] == "十" and tok[0] in _CN_NUM:
        return _CN_NUM[tok[0]] * 10
    if len(tok) == 3 and tok[1] == "十" and tok[0] in _CN_NUM and tok[2] in _CN_NUM:
        return _CN_NUM[tok[0]] * 10 + _CN_NUM[tok[2]]
    return None


def _norm_strong(st: str) -> str:
    m = re.fullmatch(r"([HGhg])0*(\d+)", (st or "").strip())
    return f"{m.group(1).upper()}{int(m.group(2))}" if m else (st or "").strip().upper()


def load_passage_word_counts(pid: int, conn: Any | None = None) -> dict[str, Any]:
    """Load exact Strong's counts per verse and per passage from bibleome.words (0% GPU)."""
    own = conn is None
    if own:
        if pymysql is None:
            return {"pid": pid, "book_no": 0, "chapter": 0, "v_start": 0, "v_end": 0, "total": Counter(), "by_verse": {}}
        cfg = get_db_cfg()
        conn = pymysql.connect(**cfg)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT book_no, chapter, v_start, v_end FROM passages WHERE passage_id=%s", (pid,))
            row = cur.fetchone()
            if not row:
                return {"pid": pid, "book_no": 0, "chapter": 0, "v_start": 0, "v_end": 0, "total": Counter(), "by_verse": {}}
            b, c, vs, ve = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            cur.execute(
                """SELECT verse, strong_no FROM words
                   WHERE book_no=%s AND chapter=%s AND verse BETWEEN %s AND %s AND strong_no IS NOT NULL""",
                (b, c, vs, ve),
            )
            tot: Counter[str] = Counter()
            by_v: dict[int, Counter[str]] = defaultdict(Counter)
            for v, st in cur.fetchall():
                nst = _norm_strong(str(st))
                if nst:
                    tot[nst] += 1
                    by_v[int(v)][nst] += 1
            return {
                "pid": pid,
                "book_no": b,
                "chapter": c,
                "v_start": vs,
                "v_end": ve,
                "n_verses": ve - vs + 1,
                "testament": "OT" if b <= 39 else "NT",
                "total": tot,
                "by_verse": dict(by_v),
            }
    finally:
        if own and conn is not None:
            conn.close()


def normalize_strongs_format(text: str, *, testament: str = "OT") -> str:
    """Normalize inconsistent Strong's labels (希伯來文代碼 2114 / 原文編號1961、5437) -> uniform H2114."""
    if not text:
        return text
    pfx = "H" if testament == "OT" else "G"

    def _repl_multi(m: re.Match[str]) -> str:
        nums = re.findall(r"[HGhg]?\d{1,4}", m.group(1))
        out = [(_norm_strong(n) if n[0] in "HGhg" else f"{pfx}{int(n)}") for n in nums]
        return "、".join(out)

    text = re.sub(
        r"(?:希伯來文|希臘文|原文)(?:編號|代碼|詞號)\s*[:：]?\s*([HGhg]?\d{1,4}(?:[、,，]\s*[HGhg]?\d{1,4})*)",
        _repl_multi,
        text,
    )
    text = re.sub(
        r"(?:希伯來文|希臘文)\s*(\d{2,4})(?!\d)",
        lambda m: f"{pfx}{int(m.group(1))}",
        text,
    )
    return text


def neutralize_meta_leaks(text: str) -> str:
    """Safely rewrite internal DB/prompt meta-leakage phrases into natural reader prose."""
    out = text
    for pat, repl in META_LEAK_PATTERNS:
        out = pat.sub(repl, out)
    return out


_CLAIM_TOTAL_RE = re.compile(
    r"(?:一共|共計|全段|本段|共)?出現(?:了)?\s*(\d+|[一二兩两三四五六七八九十]{1,3})\s*次"
)
_ITEM_COUNT_RE = re.compile(
    r"(?:第?\s*\d+\s*節(?:與|和|、)第?\s*\d+\s*節各出現\s*(\d+|[一二兩两三四五六七八九十])\s*次)"
    r"|(?:第?\s*\d+\s*節(?:出現)?\s*(\d+|[一二兩两三四五六七八九十])\s*次)"
    r"|(?:(\d+|[一二兩两三四五六七八九十])\s*次在)"
)
_SINGLE_VERSE_CLAIM_RE = re.compile(
    r"([HG]\d{1,4})[^。；\n]{0,22}?第\s*(\d+)\s*節(?:中|裡|裏)?(?:一共|共)?出現(?:了)?\s*(\d+|[一二兩两三四五六七八九十])\s*次"
)


def verify_text_counts(text: str, word_ctx: dict[str, Any], path: str = "") -> list[dict[str, Any]]:
    """OC1.2: Verify claimed Strong's counts against bibleome.words + itemized arithmetic consistency."""
    findings: list[dict[str, Any]] = []
    if not text:
        return findings

    by_v = word_ctx.get("by_verse") or {}
    tot_map = word_ctx.get("total") or {}
    for m in _SINGLE_VERSE_CLAIM_RE.finditer(text):
        st = _norm_strong(m.group(1))
        vno = int(m.group(2))
        claimed = _parse_num_token(m.group(3))
        if claimed is None or vno not in by_v:
            continue
        actual = by_v[vno].get(st, 0)
        if actual != claimed:
            findings.append({
                "rule": "OC1.2_verse_strong_count_mismatch",
                "path": path,
                "strong": st,
                "verse": vno,
                "claimed": claimed,
                "actual": actual,
                "snippet": m.group(0),
            })

    for sent in re.split(r"[。！？\n]", text):
        if not sent:
            continue
        sts = [_norm_strong(x) for x in re.findall(r"\b[HG]\d{1,4}\b", sent)]
        mtot = _CLAIM_TOTAL_RE.search(sent)
        if mtot:
            claimed_tot = _parse_num_token(mtot.group(1))
            tail = sent[mtot.end():]
            items_sum = 0
            item_hits = 0
            for im in _ITEM_COUNT_RE.finditer(tail):
                if im.group(1):
                    n = _parse_num_token(im.group(1))
                    if n is not None:
                        items_sum += 2 * n
                        item_hits += 2
                elif im.group(2):
                    n = _parse_num_token(im.group(2))
                    if n is not None:
                        items_sum += n
                        item_hits += 1
                elif im.group(3):
                    n = _parse_num_token(im.group(3))
                    if n is not None:
                        items_sum += n
                        item_hits += 1
            if claimed_tot is not None and item_hits >= 2 and items_sum != claimed_tot:
                findings.append({
                    "rule": "OC1.2_arithmetic_sum_mismatch",
                    "path": path,
                    "claimed_total": claimed_tot,
                    "itemized_sum": items_sum,
                    "snippet": sent[:120],
                })
            if claimed_tot is not None and len(set(sts)) == 1 and any(k in sent for k in ("全段", "本段", "共計", "一共出現")):
                st = sts[0]
                if st in tot_map and tot_map[st] != claimed_tot:
                    findings.append({
                        "rule": "OC1.2_passage_strong_count_mismatch",
                        "path": path,
                        "strong": st,
                        "claimed": claimed_tot,
                        "actual": tot_map[st],
                        "snippet": sent[:120],
                    })
    return findings


def sanitize_objective_oia(
    data: dict[str, Any],
    *,
    testament: str = "OT",
    lang: str = "zh-HK",
) -> tuple[dict[str, Any], dict[str, int]]:
    """Deterministically normalize Strong's format + neutralize DB meta-leakage in zh OIA JSON."""
    out = copy.deepcopy(data)
    stats = {"strongs_format_fixed": 0, "meta_leaks_fixed": 0}
    if not lang.lower().startswith("zh"):
        return out, stats

    def _walk(node: Any, key: str = "") -> Any:
        if key in SKIP_KEYS:
            return node
        if isinstance(node, dict):
            return {k: _walk(v, k) for k, v in node.items()}
        if isinstance(node, list):
            return [_walk(x, key) for x in node]
        if isinstance(node, str):
            s1 = normalize_strongs_format(node, testament=testament)
            if s1 != node:
                stats["strongs_format_fixed"] += 1
            s2 = neutralize_meta_leaks(s1)
            if s2 != s1:
                stats["meta_leaks_fixed"] += 1
            return s2
        return node

    return _walk(out), stats


def audit_oia_objective(
    data: dict[str, Any],
    pid: int,
    *,
    lang: str = "zh-HK",
    conn: Any | None = None,
) -> dict[str, Any]:
    """Run full Layer 1 objective audit (OC1.2 counts/arithmetic + OC1.3 meta/short-unit/allusions/verdict)."""
    wctx = load_passage_word_counts(pid, conn=conn)
    issues: list[dict[str, Any]] = []

    def _walk(node: Any, path: str = "", key: str = "") -> None:
        if key in SKIP_KEYS:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                _walk(v, f"{path}.{k}" if path else k, k)
        elif isinstance(node, list):
            for i, x in enumerate(node):
                _walk(x, f"{path}[{i}]", key)
        elif isinstance(node, str):
            issues.extend(verify_text_counts(node, wctx, path))
            if lang.lower().startswith("zh"):
                for tok in META_LEAK_DETECT_TOKENS:
                    if tok in node:
                        issues.append({"rule": "OC1.3_meta_leak", "path": path, "token": tok, "snippet": node[:90]})
                for tok in VERDICT_TONE_TOKENS:
                    if tok in node:
                        issues.append({"rule": "OC1.3_verdict_tone", "path": path, "token": tok, "snippet": node[:90]})

    _walk(data)

    n_verses = int(wctx.get("n_verses") or 0)
    total_chars = len(str(data))
    if 1 <= n_verses <= 2 and lang.lower().startswith("zh") and total_chars > 4200:
        issues.append({
            "rule": "OC1.3_short_unit_overlong",
            "path": "$",
            "n_verses": n_verses,
            "json_chars": total_chars,
            "limit": 4200,
        })

    allu = data.get("allusion_notes") or []
    if len(allu) > 8:
        issues.append({
            "rule": "OC1.3_allusion_bloat",
            "path": "allusion_notes",
            "count": len(allu),
            "recommended_max": 6,
        })

    apps = data.get("applications") or []
    dict_apps = [a for a in apps if isinstance(a, dict)] if isinstance(apps, list) else []
    if len(dict_apps) >= 3 and all(str(a.get("for_whom") or "").strip().startswith("有人") for a in dict_apps):
        issues.append({
            "rule": "OC1.3_app_monotony",
            "path": "applications",
            "detail": "All 3 applications open identically with 「有人」",
        })

    # ── OC1.4: Genre-specific deterministic guards (Provenance: 《讀經的藝術》) ──
    b = int(wctx.get("book_no") or 0)
    c = int(wctx.get("chapter") or 0)
    if lang.lower().startswith("zh"):
        full_zh = "\n".join(str(x) for x in [
            data.get("insight", ""),
            data.get("observations", ""),
            data.get("theses", ""),
            data.get("tensions", ""),
            data.get("applications", ""),
        ])
        theses_apps_zh = f"{data.get('theses', '')}\n{data.get('applications', '')}"

        # 1. Folk-background unattested legend blacklist (Ch.1)
        for pat in FOLK_LEGEND_PATTERNS:
            m = pat.search(full_zh)
            if m:
                issues.append({"rule": "OC1.4_folk_background_legend", "path": "$", "snippet": m.group(0)})

        # 2. Job 3-friends refuted speaker cited as divine oracle (Ch.12)
        if b == 18 and c in JOB_REFUTED_COMFORTER_CHAPTERS:
            if ORACLE_ENDORSE_RE.search(theses_apps_zh) and not any(t in full_zh for t in JOB_SPEAKER_ACK_TOKENS):
                issues.append({
                    "rule": "OC1.4_job_refuted_speaker_as_oracle",
                    "path": "theses/applications",
                    "detail": f"Job ch.{c} is spoken by one of the three friends (rebuked in Job 42:7) but cited as endorsed divine promise",
                })

        # 3. Proverbs unconditional guarantee warning (Ch.12)
        if b == 20 and PROVERB_GUARANTEE_RE.search(full_zh) and not any(t in full_zh for t in PROVERB_PRINCIPLE_ACK):
            issues.append({
                "rule": "OC1.4_proverb_absolute_guarantee",
                "path": "$",
                "detail": "Proverb phrased as unconditional guarantee without noting maxim/principle genre",
            })

        # 4. Pure narrative / Acts descriptive-to-normative leap (Ch.5-6)
        if b in (1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 44):
            m = DESC_TO_NORM_RE.search(theses_apps_zh)
            if m:
                issues.append({"rule": "OC1.4_descriptive_to_normative_leap", "path": "theses/applications", "snippet": m.group(0)})

        # 5. Gospel parable over-allegorizing (>=5 prop mappings) (Ch.8)
        if 40 <= b <= 43:
            alleg_hits = ALLEGORY_MAP_RE.findall(f"{data.get('observations', '')}\n{data.get('theses', '')}")
            if len(alleg_hits) >= 5:
                issues.append({
                    "rule": "OC1.4_parable_over_allegory",
                    "path": "observations/theses",
                    "count": len(alleg_hits),
                    "detail": "5+ prop-to-symbol mappings detected in Gospel passage; verify anti-allegory discipline",
                })

        # 6. Revelation newspaper exegesis guard (Ch.13)
        if b == 66:
            for tok in REV_NEWSPAPER_TOKENS:
                if tok in full_zh:
                    issues.append({"rule": "OC1.4_revelation_newspaper_exegesis", "path": "$", "token": tok})

        # 7. Prophets missing near-historical horizon (Ch.10)
        if 23 <= b <= 39:
            obs_th = f"{data.get('observations', '')}\n{data.get('theses', '')}"
            if len(obs_th) > 200 and not any(t in obs_th for t in PROPHET_NEAR_HORIZON_TOKENS):
                issues.append({
                    "rule": "OC1.4_prophecy_missing_near_horizon",
                    "path": "observations/theses",
                    "detail": "Prophetic passage O/I lacks near-historical Israel/Judah/ANE covenant context",
                })

        # ── OC1.5: Precision context/realia/domain guards (Provenance: Cheung Cheung-chi) ──
        if b == 51 and c == 3 and "平安" in theses_apps_zh and not any(t in full_zh for t in CORP_ACK_TOKENS):
            issues.append({
                "rule": "OC1.5_individualized_corporate_command",
                "path": "theses/applications",
                "detail": "Col 3 peace-arbitration lacks corporate/communal framing",
            })
        if b == 66 and c == 3 and "不冷不熱" in full_zh and not any(t in full_zh for t in LAODICEA_REALIA_TOKENS):
            issues.append({
                "rule": "OC1.5_laodicea_lukewarm_without_realia",
                "path": "$",
                "detail": "Rev 3 Laodicea lukewarm metaphor omits local hot/cold water-supply realia",
            })
        if b == 46 and c == 6 and any(t in theses_apps_zh for t in HEALTH_DRIFT_TOKENS) and not any(t in full_zh for t in HOLINESS_ANCHOR_TOKENS):
            issues.append({
                "rule": "OC1.5_concern_domain_health_drift",
                "path": "theses/applications",
                "detail": "1 Cor 6 temple-of-Spirit argument drifted into physical wellness without moral holiness anchor",
            })

        # ── OC1.6: O/I Purity Firewall & Principle Ladder Guard (BB001/BB003/BB005) ──
        for i, ob in enumerate(data.get("observations") or []):
            if isinstance(ob, dict):
                pt = str(ob.get("point") or "")
                m_inf = OBS_INFERENCE_LEAK_RE.search(pt)
                if m_inf:
                    issues.append({
                        "rule": "OC1.6_obs_inference_leak",
                        "path": f"observations[{i}].point",
                        "snippet": m_inf.group(0),
                        "detail": "Inferred motive/typology leaked into O-layer observation; move to theses/tensions",
                    })
        m_cp = COND_PROMISE_FLAT_RE.search(theses_apps_zh)
        if m_cp:
            issues.append({
                "rule": "OC1.6_conditional_promise_flattened",
                "path": "theses/applications",
                "snippet": m_cp.group(0),
            })
        if 45 <= b <= 65 and CORP_SINGULAR_SHRINK_RE.search(str(data.get("applications") or "")) and not any(t in full_zh for t in CORP_ACK_TOKENS):
            issues.append({
                "rule": "OC1.6_corporate_singular_shrink",
                "path": "applications",
                "detail": "Epistolary corporate passage narrowed into first-person singular private rule",
            })

        # ── OC1.7: Archaeological & Cultural Integrity Guard (Project 166) ──
        for i, ob in enumerate(data.get("observations") or []):
            if isinstance(ob, dict):
                pt = str(ob.get("point") or "")
                m_rl = OBS_REALIA_LEAK_RE.search(pt)
                if m_rl:
                    issues.append({
                        "rule": "OC1.7_obs_realia_leak",
                        "path": f"observations[{i}].point",
                        "snippet": m_rl.group(0),
                        "detail": "External archaeology/museum citation leaked into Pure-O observation; move to I-layer theses/layer_notes",
                    })
        m_ra = LATE_RABBINIC_ABSOLUTE_RE.search(full_zh)
        if m_ra:
            issues.append({
                "rule": "OC1.7_late_rabbinic_anachronism",
                "path": "prose",
                "snippet": m_ra.group(0),
                "detail": "Late Rabbinic text (AD 200-500) cited as absolute proof of 1st-century practice (Anti-Anachronism violation)",
            })

    return {
        "pid": pid,
        "n_verses": n_verses,
        "issue_count": len(issues),
        "issues": issues,
    }
