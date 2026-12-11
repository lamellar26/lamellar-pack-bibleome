#!/usr/bin/env python3
"""Deterministic, 0-GPU OIA Pre-Import Sanitizer.

Fixes the 3 dominant mechanical validation failures without ever weakening app.py's grounding gates:
  1. Non-whitelisted Latin transliterations & broken LaTeX arrows (e.g. `vav`, `hamah`, `ightarrow`)
     in non-Latin (zh-HK) prose -> mapped to clean Chinese grammar terms or stripped cleanly.
  2. In-passage Hebrew/Greek tokens missing from `glossary` -> resolved via passage words +
     full-Bible Strong's index and auto-filled into `glossary` using authentic DB lexicon data.
  3. Ungrounded / mismatched Hebrew/Greek tokens not in this passage's original words -> stripped
     cleanly (with surrounding empty quotes/parentheses) so zero memorized/hallucinated script remains.
"""

from __future__ import annotations

import copy
import re
import unicodedata
from typing import Any

try:
    import pymysql
except ImportError:
    pymysql = None  # type: ignore[assignment]

from bibleomecore.env_cfg import get_db_cfg
from bibleomecore.lang_profiles import ZH_SIMPLIFIED_STRICT, get_profile
from bibleomecore.oia_objective_guard import normalize_strongs_format, neutralize_meta_leaks
DB_CFG = get_db_cfg()

# Exact match with app.py GK_TOK and Latin transliteration detector
GK_TOK_RE = re.compile(r"[Ͱ-Ͽἀ-῿֐-׿](?:[Ͱ-Ͽἀ-῿֐-׿\u0300-\u036f]|['’](?=[Ͱ-Ͽἀ-῿֐-׿]))*")
LATIN_TOK_RE = re.compile(r"[A-Za-z\u00c0-\u024f\u1e00-\u1eff\u0300-\u036f]{3,}")
STRONG_RE = re.compile(r"\b[GH]\d{1,4}\b")

_OPENCC_CONVERTERS: dict[str, Any] = {}
_OPENCC_UNAVAILABLE = False
_CLAUSE_SPLIT_RE = re.compile(r"([，。！？；：、\s（）()「」『』《》〈〉【】\[\]\"'“”‘’,.;:?!]+)")


def _get_opencc(config: str = "s2hk") -> Any | None:
    """Lazy-load cached OpenCC converter; return None if opencc is not installed."""
    global _OPENCC_UNAVAILABLE
    if _OPENCC_UNAVAILABLE:
        return None
    cc = _OPENCC_CONVERTERS.get(config)
    if cc is not None:
        return cc
    try:
        from opencc import OpenCC
        cc = OpenCC(config)
    except Exception:
        _OPENCC_UNAVAILABLE = True
        return None
    _OPENCC_CONVERTERS[config] = cc
    return cc


_SIMP_CHAR_TABLE: dict[int, str] | None = None
_BIG5_SIMP_COLLISIONS: dict[str, str] = {
    "体": "體", "与": "與", "并": "並", "确": "確", "儿": "兒",
    "么": "麼", "万": "萬", "当": "當", "会": "會", "欢": "歡",
    "劝": "勸", "观": "觀", "权": "權", "归": "歸", "圣": "聖",
    "灵": "靈", "礼": "禮", "双": "雙", "发": "發", "号": "號",
    "听": "聽", "声": "聲", "处": "處", "备": "備", "离": "離",
}
_BUILTIN_SIMP_FALLBACK: dict[str, str] = {
    "动": "動", "话": "話", "语": "語", "这": "這", "题": "題",
    "为": "為", "属": "屬", "没": "沒", "终": "終", "争": "爭",
    "则": "則", "带": "帶", "杀": "殺", "条": "條", "总": "總",
    "数": "數", "结": "結", "将": "將", "写": "寫", "选": "選",
    "简": "簡", "测": "測", "试": "試", "问": "問", "现": "現",
    "实": "實", "义": "義", "经": "經", "历": "歷", "对": "對",
}
_SIMP_CTX_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"([忠奴神老女男惡義主你我他祂這那])仆"), r"\1僕"),
    (re.compile(r"仆([人役從婢們])"), r"僕\1"),
    (re.compile(r"([計規策籌刻區分])划"), r"\1劃"),
    (re.compile(r"划([定分界出清歸為一線入])"), r"劃\1"),
    (re.compile(r"准備"), "準備"),
    (re.compile(r"標准"), "標準"),
    (re.compile(r"准確"), "準確"),
    (re.compile(r"水准"), "水準"),
    (re.compile(r"基准"), "基準"),
    (re.compile(r"校准"), "校準"),
    (re.compile(r"瞄准"), "瞄準"),
    (re.compile(r"反复"), "反覆"),
    (re.compile(r"重复"), "重複"),
    (re.compile(r"复雜"), "複雜"),
    (re.compile(r"复制"), "複製"),
    (re.compile(r"复興"), "復興"),
    (re.compile(r"复活"), "復活"),
    (re.compile(r"恢复"), "恢復"),
    (re.compile(r"回复"), "回覆"),
    (re.compile(r"報复"), "報復"),
    (re.compile(r"往复"), "往復"),
    (re.compile(r"多余"), "多餘"),
    (re.compile(r"涂抹"), "塗抹"),
    (re.compile(r"干[淨净]"), "乾淨"),
    (re.compile(r"精准"), "精準"),
    (re.compile(r"最后"), "最後"),
    (re.compile(r"之后"), "之後"),
    (re.compile(r"背后"), "背後"),
    (re.compile(r"前后"), "前後"),
    (re.compile(r"以后"), "以後"),
    (re.compile(r"然后"), "然後"),
    (re.compile(r"此后"), "此後"),
    (re.compile(r"随后"), "隨後"),
    (re.compile(r"今后"), "今後"),
    (re.compile(r"往后"), "往後"),
    (re.compile(r"稍后"), "稍後"),
    (re.compile(r"事后"), "事後"),
    (re.compile(r"日后"), "日後"),
    (re.compile(r"复原"), "復原"),
    (re.compile(r"复仇"), "復仇"),
    (re.compile(r"隻([是在有要能不為靠看剩留得願])"), r"只\1"),
)



_VERDICT_SOFTEN_ZH: tuple[tuple[str, str], ...] = (
    ("顯然是", "清楚指向"),
    ("毫無疑問", "明確顯示"),
    ("正確的理解是", "一種較貼近文本的理解是"),
    ("無可否認", "文本清楚呈現"),
)

def _get_simp_char_table() -> dict[int, str]:
    global _SIMP_CHAR_TABLE
    if _SIMP_CHAR_TABLE is not None:
        return _SIMP_CHAR_TABLE
    m: dict[str, str] = {}
    s2t = _get_opencc("s2t")
    t2s = _get_opencc("t2s")
    if s2t is not None and t2s is not None:
        for cp in range(0x4E00, 0x9FFF + 1):
            ch = chr(cp)
            try:
                ch.encode("big5")
                continue
            except UnicodeEncodeError:
                pass
            t = s2t.convert(ch)
            if len(t) == 1 and t != ch and t2s.convert(t) == ch:
                m[ch] = t
    for k, v in _BIG5_SIMP_COLLISIONS.items():
        m.setdefault(k, v)
    for k, v in _BUILTIN_SIMP_FALLBACK.items():
        m.setdefault(k, v)
    _SIMP_CHAR_TABLE = str.maketrans(m)
    return _SIMP_CHAR_TABLE


def _fix_detected_simplified(s: str, *, config: str = "s2hk") -> str:
    """Convert unambiguous Simplified Chinese characters to Traditional (zh-HK).

    Uses full OpenCC non-Big5 1-to-1 map + verified Big5-collision chars + context rules,
    preventing false positives on valid Traditional chars (了/只/制/紀念/面對/仆倒/批准).
    """
    if not s:
        return s
    out = s.translate(_get_simp_char_table())
    for pat, repl in _SIMP_CTX_RULES:
        out = pat.sub(repl, out)
    for bad_v, soft_v in _VERDICT_SOFTEN_ZH:
        if bad_v in out:
            out = out.replace(bad_v, soft_v)
    return out

# Keys whose string values are schema/quoted-text fields exempt from prose translit/orig checks
SKIP_KEYS = {
    "rendering", "trans", "slug", "category", "source",
    "kind", "basis", "tradition", "principle_type", "craft_moves_used", "tacit_pack_ver", "strong",
    "basis_label", "kind_label", "tradition_label", "role", "code",
}

# Exact match with app.py ORIG_WHITELIST
ORIG_WHITELIST = {
    "direct", "abstracted", "unclear", "json", "sblgnt", "wlc", "lxx", "tsk",
    "strong", "strongs", "cos", "ai", "bibleome", "kjv", "web",
    "cut", "cus", "chiunl", "asv", "ylt", "darby", "bbe", "webster",
    "cuv", "wenli",
    "reformed", "arminian", "catholic", "orthodox", "critical", "historical",
    "evangelical", "wesleyan", "lutheran", "jewish", "patristic", "pentecostal",
    "new", "perspective", "apocalyptic", "dispensational", "covenant", "feminist",
    "literary", "rhetorical", "canonical", "socio", "narrative", "structural",
    "repeat", "contrast", "grammar", "structure", "omission", "lexical",
    "discourse", "thematic", "chiasm", "inclusio", "speaker", "setting",
    "time", "topic", "actor", "shift", "action", "speech", "genre", "syntax",
    "parallelism", "turning", "point", "climax", "frame", "unit", "section",
}

# Common grammatical / literary terms that models occasionally leave in Latin in zh-HK prose
ZH_GRAMMAR_MAP = {
    "vav": "連接詞",
    "waw": "連接詞",
    "wayyiqtol": "敘事連續態",
    "weqatal": "未來連續態",
    "qatal": "完成態",
    "yiqtol": "未完成態",
    "qal": "基本動詞態",
    "niphal": "被動動詞態",
    "piel": "加強動詞態",
    "pual": "加強被動態",
    "hiphil": "使役動詞態",
    "hophal": "使役被動態",
    "hithpael": "反身動詞態",
    "aorist": "不定過去式",
    "perfect": "完成式",
    "imperfect": "未完成式",
    "imperative": "祈使語氣",
    "participle": "分詞",
    "infinitive": "不定詞",
    "genitive": "屬格",
    "dative": "與格",
    "accusative": "受格",
    "nominative": "主格",
    "vocative": "呼格",
    "subjunctive": "假設語氣",
    "passive": "被動態",
    "active": "主動態",
    "middle": "關身語態",
    "chiasm": "交錯對稱結構",
    "chiastic": "交錯對稱",
    "inclusio": "首尾呼應",
    "merism": "對偶包舉",
    "hendiadys": "重言修辭",
    "parataxis": "並列句式",
    "asyndeton": "省略連接詞",
    "anaphora": "首語重複",
    "weqatals": "未來連續態",
    "wayyiqtols": "敘事連續態",
    "qatals": "完成態",
    "yiqtols": "未完成態",
    "qals": "基本動詞態",
    "niphals": "被動動詞態",
    "piels": "加強動詞態",
    "puals": "加強被動態",
    "hiphils": "使役動詞態",
    "hophals": "使役被動態",
    "hithpaels": "反身動詞態",
    "imperfects": "未完成式",
    "perfects": "完成式",
    "imperatives": "祈使語氣",
    "participles": "分詞",
    "infinitives": "不定詞",
    "apodictic": "絕對命令式",
    "casuistic": "案例條件式",
    "jussive": "願望語氣",
    "cohortative": "勸勉語氣",
    "prohibitive": "禁止語氣",
    "leitwort": "主題詞",
    "leitworter": "主題詞",
    "aposiopesis": "斷裂截句",
    "hapax": "孤立詞",
    "antithesis": "對比反襯",
    "hyperbole": "誇飾修辭",
    "metaphor": "隱喻",
    "ellipsis": "省略修辭",
    "septuagint": "七十士譯本",
    "masoretic": "馬所拉抄本",
    "targum": "亞蘭文譯本",
    "midrash": "猶太釋經傳統",
    "torah": "妥拉律法",
    "yahweh": "耶和華",
    "yhwh": "耶和華",
    "elohim": "神",
    "adonai": "主",
    "sheol": "陰間",
    "gehenna": "地獄",
    "messiah": "彌賽亞",
    "logos": "道",
    "pneuma": "聖靈",
    "sarx": "肉體",
    "agape": "聖愛",
    "charis": "恩典",
    "pistis": "信心",
    "nomos": "律法",
    "shalom": "平安",
    "chesed": "慈愛",
    "hesed": "慈愛",
    "berit": "聖約",
    "berith": "聖約",
    "kadosh": "聖潔",
    "ruach": "靈",
    "nephesh": "生命",
}

# Exact union of app.py GK_FUNC_ZH and GK_FUNC_EN keys (never skip a Strong's that app.py doesn't skip!)
GK_FUNC_SKIP = {
    "G3588", "G2532", "G1161", "G1063", "G1722", "G1519", "G1537", "G575",
    "G4314", "G1223", "G2596", "G3326", "G5228", "G4012", "G1909", "G5259",
    "G4862", "G3844", "G1799", "G1510", "G1096", "G2192", "G3756", "G3361",
    "G846", "G3778", "G1565", "G1473", "G4771", "G2249", "G5210", "G3739",
    "G5100", "G5101", "G3956", "G235", "G2228", "G1437", "G1487", "G3767",
    "G3754", "G5613", "G2443", "G1360", "G686", "G3568", "G5119", "G1352",
    "G5620", "G3303", "G1211", "G1065", "G2531", "G3752", "G3753", "G2089",
    "G2235", "G302", "G3363", "G3780", "G3364", "G473", "G4253", "G3694",
    "G1893", "G2400", "G3383", "G3777",
    "H853", "H3808", "H3605", "H834", "H413", "H5921", "H3588", "H4480",
    "H1961", "H1571", "H518", "H3651",
}

# OPT12 stray foreign scripts banned in zh-HK output (exact match with app.py line 4917)
FOREIGN_SCRIPT_RE = re.compile(
    r"[\u3040-\u30ff\uac00-\ud7af\u0900-\u097f\u0980-\u09ff\u0c00-\u0c7f\u0400-\u04ff\u0e00-\u0e7f]+"
)

# Reflective replacements for imperative triggers in applications[*] (matching app.py line 4320)
IMPER_ZH_MAP = [
    ("你應該", "你可以思考是否"),
    ("你必須", "你會否反思是否需要"),
    ("你哋要", "大家會否願意"),
    ("試吓你", "你會否嘗試"),
    ("你就要", "你會否考慮"),
    ("務要你", "你會否看重"),
    ("請你", "你會否願意"),
    ("你要", "你會否願意"),
]

IMPER_EN_RULES = [
    (re.compile(r"\byou'(?:ve|ll)\s+got\s+to\b", re.I), "one might consider needing to"),
    (re.compile(r"\bmake\s+sure\s+you\b", re.I), "consider whether you"),
    (re.compile(r"\bbe\s+sure\s+to\b", re.I), "consider whether to"),
    (re.compile(r"\blet\s+this\s+drive\s+you\b", re.I), "consider how this might invite you"),
    (re.compile(r"\byou\s+(?:should|must|need to|have to|ought to|are to|shall)\b", re.I), "you might consider how to"),
    (re.compile(r"\byou\s+ought\b", re.I), "you might consider"),
]

_GLOBAL_FORM_MAP: dict[str, str] | None = None
_GLOBAL_LEX_MAP: dict[str, dict[str, str]] | None = None


def _nrm(s: str) -> str:
    """Exact mirror of app.py _nrm(): NFD strip combining marks, lowercase."""
    if not s:
        return ""
    de = unicodedata.normalize("NFD", str(s))
    return "".join(c for c in de if not unicodedata.combining(c)).lower().strip()


def _load_global_words_index() -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    global _GLOBAL_FORM_MAP, _GLOBAL_LEX_MAP
    if _GLOBAL_FORM_MAP is not None and _GLOBAL_LEX_MAP is not None:
        return _GLOBAL_FORM_MAP, _GLOBAL_LEX_MAP
    fmap: dict[str, str] = {}
    lmap: dict[str, dict[str, str]] = {}
    conn = pymysql.connect(**DB_CFG)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT surface, lemma, strong_no, translit FROM words WHERE strong_no IS NOT NULL")
            for sf, lm, st, tr in cur.fetchall():
                st_u = str(st).strip().upper()
                for form in (sf, lm):
                    if form:
                        nf = _nrm(form)
                        if nf and nf not in fmap:
                            fmap[nf] = st_u
                if st_u not in lmap:
                    lmap[st_u] = {
                        "orig": unicodedata.normalize("NFC", str(lm or sf or "").strip()),
                        "strong": st_u,
                        "translit": str(tr or "").strip(),
                        "zh": "",
                        "en": "",
                    }
            cur.execute("SELECT strong_no, original, definition FROM lexicon")
            for st, orig, defn in cur.fetchall():
                st_u = str(st or "").strip().upper()
                if not st_u:
                    continue
                rec = lmap.setdefault(st_u, {"orig": unicodedata.normalize("NFC", str(orig or "").strip()), "strong": st_u, "translit": "", "zh": "", "en": ""})
                if defn and not rec["en"]:
                    en_short = re.sub(r"\s+", " ", str(defn)).strip().split(";")[0].split(":")[0][:40].strip()
                    rec["en"] = en_short
            # Load authentic Chinese glosses from zh_gloss table (same source as app.py)
            try:
                cur.execute("SELECT strong_no, zh FROM zh_gloss ORDER BY strong_no, rk")
                for st, zh_g in cur.fetchall():
                    st_u = str(st or "").strip().upper()
                    if st_u and zh_g and st_u in lmap and not lmap[st_u]["zh"]:
                        lmap[st_u]["zh"] = str(zh_g).strip()[:24]
            except Exception:
                pass
    finally:
        conn.close()
    _GLOBAL_FORM_MAP = fmap
    _GLOBAL_LEX_MAP = lmap
    return fmap, lmap


def _load_passage_orig_context(pid: int) -> dict[str, Any]:
    """Load exact passage orig_ok set, passage forms, and DB glosses mirroring app.py ai_orig_layer/ai_orig_allowed/ai_orig_forms 1:1."""
    conn = pymysql.connect(**DB_CFG)
    orig_ok: set[str] = set()
    passage_strongs: dict[str, dict[str, str]] = {}
    forms: list[tuple[str, str]] = []
    FUNC_PREFIX = ("T-", "CONJ", "PREP", "P-", "D-", "R-", "PRT", "INJ", "COND", "PRT-N")
    HEB_FUNC_PREFIX = ("HT", "HC", "HR", "HP", "HD")
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT book_no, chapter, v_start, v_end FROM passages WHERE passage_id=%s", (pid,))
            row = cur.fetchone()
            if not row:
                return {"orig_ok": orig_ok, "strongs": passage_strongs, "forms": forms}
            bno, ch, v0, v1 = row
            cur.execute(
                """
                SELECT w.surface, w.lemma, w.translit, w.strong_no, w.morph
                FROM words w
                WHERE w.book_no=%s AND w.chapter=%s AND w.verse BETWEEN %s AND %s
                ORDER BY w.verse, w.position
                """,
                (bno, ch, v0, v1),
            )
            lex_strongs: set[str] = set()
            for sf, lm, tr, st, mo in cur.fetchall():
                st_u = str(st or "").strip().upper()
                # Exact mirror of app.py ai_orig_allowed(): whole surface, lemma, translit, strong_no only
                for val in (sf, lm, tr, st):
                    if val:
                        nv = _nrm(str(val))
                        if nv:
                            orig_ok.add(nv)
                if st_u:
                    if not (mo or "").startswith(FUNC_PREFIX) and not (mo or "").startswith(HEB_FUNC_PREFIX):
                        lex_strongs.add(st_u)
                    # Exact mirror of app.py ai_orig_forms(): (surface, strong), (lemma, strong) in verse,position order
                    for f in (sf, lm):
                        if f:
                            nf = _nrm(f)
                            if nf:
                                forms.append((nf, st_u))
                    best_orig = unicodedata.normalize("NFC", str(lm or sf or "").strip())
                    mt = GK_TOK_RE.findall(best_orig)
                    single_orig = mt[0] if mt else ""
                    rec = passage_strongs.setdefault(
                        st_u,
                        {"orig": single_orig, "strong": st_u, "zh": "", "en": ""},
                    )
                    if not rec["orig"] and single_orig:
                        rec["orig"] = single_orig
            # Exact mirror of app.py ai_orig_layer() + ai_orig_allowed() lexicon entries
            if lex_strongs:
                ph = ",".join(["%s"] * len(lex_strongs))
                cur.execute(
                    f"SELECT strong_no, original, translit, definition FROM lexicon WHERE strong_no IN ({ph})",
                    tuple(lex_strongs),
                )
                for st, og, tl, defn in cur.fetchall():
                    st_u = str(st or "").strip().upper()
                    if not st_u:
                        continue
                    orig_ok.add(_nrm(st_u))
                    head = f"{og or ''} {tl or ''}"
                    for part in head.split():
                        np = _nrm(part)
                        if np:
                            orig_ok.add(np)
                    for cand_src in (og,):
                        if cand_src and st_u in passage_strongs:
                            mt = GK_TOK_RE.findall(unicodedata.normalize("NFC", str(cand_src).strip()))
                            if mt and _nrm(mt[0]) in orig_ok:
                                passage_strongs[st_u]["orig"] = mt[0]
                    if st_u in passage_strongs and defn and not passage_strongs[st_u]["en"]:
                        passage_strongs[st_u]["en"] = re.sub(r"\s+", " ", str(defn)).strip().split(";")[0].split(":")[0][:40].strip()
    finally:
        conn.close()
    return {"orig_ok": orig_ok, "strongs": passage_strongs, "forms": forms}


def _resolve_strong(tok: str, forms: list[tuple[str, str]], global_fmap: dict[str, str]) -> str | None:
    """Exact 1:1 mirror of app.py gk_form_strong(): passage forms first, then global index, then >=5 prefix."""
    nt = _nrm(tok)
    if not nt:
        return None
    # 1. Passage forms FIRST (exact mirror of app.py lines 3656-3658)
    for nf, st in forms:
        if nf == nt:
            return st
    # 2. Global Bible index fallback
    if nt in global_fmap:
        return global_fmap[nt]
    # 3. Prefix >= 5 fallback on passage forms
    for nf, st in forms:
        k = 0
        lim = min(len(nf), len(nt))
        while k < lim and nf[k] == nt[k]:
            k += 1
        if k >= 5:
            return st
    return None


def _clean_punctuation(s: str) -> str:
    # Remove empty brackets/quotes left behind after stripping ungrounded tokens
    for _ in range(3):
        s = re.sub(r"[（(]\s*[,，、;；/／:\s-]*\s*[）)]", "", s)
        s = re.sub(r"[「『\"'“‘]\s*[」』\"'”’]", "", s)
        s = re.sub(r"\s*[/／]\s*(?=[）)」』，。；、\s]|$)", "", s)
        s = re.sub(r"(?<=[（(「『])\s*[/／,，、;；:]\s*", "", s)
    s = re.sub(r"[，,]{2,}", "，", s)
    s = re.sub(r"[、]{2,}", "、", s)
    s = re.sub(r"([（(「『])\s+", r"\1", s)
    s = re.sub(r"\s+([）)」』，。、；：！？])", r"\1", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def sanitize_oia_before_import(
    data: dict[str, Any],
    pid: int,
    *,
    lang: str = "zh-HK",
    bundle: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Deterministically clean OIA JSON before /api/passage/{pid}/ai/import.

    Returns (cleaned_data, stats).
    """
    out = copy.deepcopy(data)
    prof = get_profile(lang)
    is_en = lang.lower().startswith("en")
    s2t_cfg = "s2tw" if prof.code == "zh-TW" else "s2hk"
    ctx = _load_passage_orig_context(pid)
    orig_ok: set[str] = ctx["orig_ok"]
    p_strongs: dict[str, dict[str, str]] = ctx["strongs"]
    forms: list[tuple[str, str]] = ctx["forms"]
    global_fmap, global_lmap = _load_global_words_index()

    # Also enrich passage_strongs zh glosses from bundle verses_detail zh_span if provided
    if isinstance(bundle, dict):
        for vd in (bundle.get("verses_detail") or {}).values():
            if not isinstance(vd, dict):
                continue
            for w in (vd.get("words") or []):
                if not isinstance(w, dict):
                    continue
                st_u = str(w.get("strong") or w.get("s") or "").strip().upper()
                zsp = str(w.get("zh_span") or "").strip()
                if st_u in p_strongs and zsp and re.search(r"[\u4e00-\u9fff]", zsp):
                    if not p_strongs[st_u]["zh"]:
                        p_strongs[st_u]["zh"] = zsp[:20]

    stats = {
        "latex_fixed": 0,
        "translits_cleaned": 0,
        "orig_removed": 0,
        "strongs_removed": 0,
        "glossary_added": 0,
        "glossary_fixed": 0,
        "foreign_script_cleaned": 0,
        "simplified_fixed": 0,
        "imperative_softened": 0,
    }

    def _clean_prose_str(s: str) -> str:
        s = unicodedata.normalize("NFC", s)
        # 1. Fix broken LaTeX arrows like \rightarrow / ightarrow
        s2 = re.sub(r"\\?r?ightarrow\b", "→", s)
        s2 = re.sub(r"\\?l?eftarrow\b", "←", s2)
        if s2 != s:
            stats["latex_fixed"] += 1
            s = s2

        # 1b. Strip stray non-target foreign scripts (Kana/Hangul/Thai/Devanagari/Cyrillic) in zh-HK
        if not is_en:
            s_fs = FOREIGN_SCRIPT_RE.sub("", s)
            if s_fs != s:
                stats["foreign_script_cleaned"] += 1
                s = s_fs

        # 1c. Convert only clauses containing detected Simplified-only chars to zh-HK/zh-TW
        if prof.forbid_simplified:
            s_tc = _fix_detected_simplified(s, config=s2t_cfg)
            if s_tc != s:
                stats["simplified_fixed"] += 1
                s = s_tc
        # 1d. OC1.3: Uniform H####/G#### format + neutralize internal DB meta-leakage phrases
        if not is_en:
            _tst = "OT" if int(ctx.get("book_no") or 1) <= 39 else "NT"
            s = neutralize_meta_leaks(normalize_strongs_format(s, testament=_tst))

        # 2. Remove ungrounded Strong's IDs not in this passage
        def _repl_strong(m: re.Match) -> str:
            tok = m.group(0)
            if _nrm(tok) in orig_ok:
                return tok
            stats["strongs_removed"] += 1
            return ""
        s = STRONG_RE.sub(_repl_strong, s)

        # 3. Check Hebrew/Greek original tokens: keep if in orig_ok or resolves to in-passage Strong's; else strip
        def _repl_gk(m: re.Match) -> str:
            tok = m.group(0)
            if _nrm(tok) in orig_ok:
                return tok
            st = _resolve_strong(tok, forms, global_fmap)
            if st and _nrm(st) in orig_ok:
                return tok
            stats["orig_removed"] += 1
            return ""
        s = GK_TOK_RE.sub(_repl_gk, s)

        # 4. For non-English prose (e.g. zh-HK): clean any Latin transliteration not in ORIG_WHITELIST | orig_ok
        if not is_en:
            _PROSE_LATIN_ALLOW = {
                "sblgnt", "wlc", "lxx", "tsk", "kjv", "web", "cut", "cus", "chiunl",
                "asv", "ylt", "darby", "bbe", "webster", "cuv", "wenli", "ai", "bibleome",
                "oia", "yhwh", "mt", "bhs", "esv", "niv", "nrsv", "nasb",
            }
            def _repl_lat(m: re.Match) -> str:
                tok = m.group(0)
                n = _nrm(tok)
                if n in _PROSE_LATIN_ALLOW or n in orig_ok:
                    return tok
                if re.fullmatch(r"[gh]\d{1,4}", n):
                    return tok
                stats["translits_cleaned"] += 1
                return ZH_GRAMMAR_MAP.get(n, "")
            s = LATIN_TOK_RE.sub(_repl_lat, s)

        if not is_en:
            s = re.sub(r"([\u4e00-\u9fff，；：、（「『])\s+(卡爾詞幹|皮爾詞幹|希菲爾|尼帕爾|希特帕爾|霍法爾|普阿爾|基本動詞態|被動動詞態|加強動詞態|使役動詞態|反身動詞態|連續完成式|敘事連續態|未來連續態|未完成式|完成式|不定詞|分詞|命令式|順敘|動名詞|連接詞|相屬結構)", r"\1\2", s)
            s = re.sub(r"(卡爾詞幹|皮爾詞幹|希菲爾|尼帕爾|希特帕爾|霍法爾|普阿爾|基本動詞態|被動動詞態|加強動詞態|使役動詞態|反身動詞態|連續完成式|敘事連續態|未來連續態|未完成式|完成式|不定詞|分詞|命令式|順敘|動名詞|連接詞|相屬結構)\s+([\u4e00-\u9fff])", r"\1\2", s)
        return _clean_punctuation(s)

    def _walk(node: Any, cur_key: str = "") -> Any:
        if cur_key in SKIP_KEYS:
            return node
        if isinstance(node, dict):
            res = {}
            for k, v in node.items():
                if k == "glossary":
                    res[k] = v  # handle glossary separately below
                elif k == "divergence_notes" and isinstance(v, list):
                    # Preserve readings[].rendering and readings[].trans verbatim; clean note/represents
                    dn_clean = []
                    for n_item in v:
                        if not isinstance(n_item, dict):
                            dn_clean.append(n_item)
                            continue
                        n2 = dict(n_item)
                        for dk, dv in list(n2.items()):
                            if dk == "readings" and isinstance(dv, list):
                                n2[dk] = [
                                    {rk: (rv if rk in ("rendering", "trans") else _walk(rv, rk)) for rk, rv in rd.items()}
                                    if isinstance(rd, dict) else rd
                                    for rd in dv
                                ]
                            else:
                                n2[dk] = _walk(dv, dk)
                        dn_clean.append(n2)
                    res[k] = dn_clean
                elif k == "answers" and isinstance(v, list):
                    # Preserve answers[].question verbatim (system-fed); clean answers[].answer
                    ans_clean = []
                    for a_item in v:
                        if not isinstance(a_item, dict):
                            ans_clean.append(a_item)
                            continue
                        ans_clean.append({ak: (av if ak == "question" else _walk(av, ak)) for ak, av in a_item.items()})
                    res[k] = ans_clean
                elif k == "hashtags" and isinstance(v, list):
                    ht_clean = []
                    for h_item in v:
                        if not isinstance(h_item, dict):
                            ht_clean.append(h_item)
                            continue
                        ht_clean.append({hk: (hv if hk in ("slug", "category", "source") else _walk(hv, hk)) for hk, hv in h_item.items()})
                    res[k] = ht_clean
                else:
                    res[k] = _walk(v, k)
            return res
        if isinstance(node, list):
            return [_walk(v, cur_key) for v in node]
        if isinstance(node, str):
            return _clean_prose_str(node)
        return node

    out = _walk(out)

    # 4b. Soften imperative triggers in applications[*].principle / question (matching app.py A-layer gate)
    if isinstance(out.get("applications"), list):
        for app_item in out["applications"]:
            if not isinstance(app_item, dict):
                continue
            for field in ("principle", "question"):
                val = app_item.get(field)
                if not isinstance(val, str) or not val:
                    continue
                new_val = val
                if not is_en:
                    for src_imp, dst_imp in IMPER_ZH_MAP:
                        if src_imp in new_val:
                            new_val = new_val.replace(src_imp, dst_imp)
                else:
                    for rx_imp, dst_imp in IMPER_EN_RULES:
                        new_val = rx_imp.sub(dst_imp, new_val)
                if new_val != val:
                    app_item[field] = new_val
                    stats["imperative_softened"] += 1

    # 5. Clean existing glossary & auto-fill ALL cited in-passage Hebrew/Greek tokens missing from glossary
    raw_gl = out.get("glossary") if isinstance(out.get("glossary"), list) else []
    clean_gl: list[dict[str, Any]] = []
    gmap_strongs: set[str] = set()

    for e in raw_gl:
        if not isinstance(e, dict):
            stats["glossary_fixed"] += 1
            continue
        o_raw = unicodedata.normalize("NFC", str(e.get("orig") or "").strip())
        st_raw = str(e.get("strong") or "").strip().upper()
        zh_raw = str(e.get("zh") or "").strip()
        toks = GK_TOK_RE.findall(o_raw)
        if not toks:
            stats["glossary_fixed"] += 1
            continue
        # Only single-word entries allowed by app.py; take first valid token if multi-word
        o_tok = toks[0]
        if len(toks) > 1:
            stats["glossary_fixed"] += 1
        st_key = st_raw if (st_raw and _nrm(st_raw) in orig_ok) else (_resolve_strong(o_tok, forms, global_fmap) or "")
        if not st_key or _nrm(st_key) not in orig_ok:
            stats["glossary_fixed"] += 1
            continue
        def _tok_ok_in_orig(cand: str) -> bool:
            if not cand:
                return False
            if _nrm(cand) in orig_ok:
                return True
            rst = _resolve_strong(cand, forms, global_fmap)
            return bool(rst and _nrm(rst) in orig_ok)

        if not _tok_ok_in_orig(o_tok):
            replaced_ok = False
            for cand_raw in (
                (p_strongs.get(st_key) or {}).get("orig") or "",
                (global_lmap.get(st_key) or {}).get("orig") or "",
            ):
                c_toks = GK_TOK_RE.findall(unicodedata.normalize("NFC", cand_raw))
                if c_toks and _tok_ok_in_orig(c_toks[0]):
                    o_tok = c_toks[0]
                    replaced_ok = True
                    stats["glossary_fixed"] += 1
                    break
            if not replaced_ok:
                # Try any valid form in passage `forms` matching st_key
                for nf, fst in forms:
                    if fst == st_key and _tok_ok_in_orig(nf):
                        o_tok = nf
                        replaced_ok = True
                        stats["glossary_fixed"] += 1
                        break
            if not replaced_ok:
                stats["glossary_fixed"] += 1
                continue
        # Clean zh gloss for target lang
        if not is_en:
            zh_clean = _clean_prose_str(zh_raw)
            if not re.search(r"[\u4e00-\u9fff]", zh_clean):
                zh_clean = (p_strongs.get(st_key) or {}).get("zh") or (global_lmap.get(st_key) or {}).get("zh") or "原文用詞"
        else:
            zh_clean = re.sub(GK_TOK_RE, "", zh_raw).strip()
            if len(zh_clean) < 2 or _nrm(zh_clean.replace(" ", "")) == _nrm(o_tok):
                zh_clean = (p_strongs.get(st_key) or {}).get("en") or (global_lmap.get(st_key) or {}).get("en") or "original term"
        if _nrm(st_key) in gmap_strongs:
            continue
        gmap_strongs.add(_nrm(st_key))
        clean_gl.append({"orig": o_tok, "strong": st_key, "zh": zh_clean})

    # Scan all prose strings outside glossary (matching app.py ai_check_gloss exactly)
    def _iter_rest(node: Any, k: str = "", in_answers: bool = False):
        if k in ("glossary", "rendering", "trans", "slug", "category", "source"):
            return
        if in_answers and k == "question":
            return
        if isinstance(node, dict):
            for dk, dv in node.items():
                yield from _iter_rest(dv, dk, in_answers=(in_answers or dk == "answers"))
        elif isinstance(node, list):
            for x in node:
                yield from _iter_rest(x, k, in_answers=in_answers)
        elif isinstance(node, str):
            yield node

    prose_blob = unicodedata.normalize("NFC", " ".join(_iter_rest(out)))
    for tok in GK_TOK_RE.findall(prose_blob):
        st = _resolve_strong(tok, forms, global_fmap)
        if not st or _nrm(st) not in orig_ok:
            continue
        if st in GK_FUNC_SKIP or _nrm(st) in gmap_strongs:
            continue
        rec = p_strongs.get(st) or global_lmap.get(st) or {}
        orig_entry = rec.get("orig") or tok
        orig_toks = GK_TOK_RE.findall(orig_entry)
        orig_single = orig_toks[0] if orig_toks else tok
        if not (_nrm(orig_single) in orig_ok or (_resolve_strong(orig_single, forms, global_fmap) and _nrm(_resolve_strong(orig_single, forms, global_fmap)) in orig_ok)):
            orig_single = tok
        if is_en:
            gloss = rec.get("en") or (global_lmap.get(st) or {}).get("en") or "biblical term"
            if len(gloss) < 2:
                gloss = "biblical term"
        else:
            gloss = rec.get("zh") or (global_lmap.get(st) or {}).get("zh") or "原文用詞"
            gloss = _clean_prose_str(gloss)
            if not re.search(r"[\u4e00-\u9fff]", gloss):
                gloss = "原文用詞"
        gmap_strongs.add(_nrm(st))
        clean_gl.append({"orig": orig_single, "strong": st, "zh": gloss})
        stats["glossary_added"] += 1

    # Double-check: if any remaining GK_TOK in prose still cannot resolve to a glossary Strong's (e.g. token matched orig_ok by surface but strong_no is NULL in words table), strip that unresolvable token so ai_check_gloss passes cleanly
    unresolvable: set[str] = set()
    for tok in GK_TOK_RE.findall(prose_blob):
        st = _resolve_strong(tok, forms, global_fmap)
        if st and (_nrm(st) in gmap_strongs or st in GK_FUNC_SKIP):
            continue
        unresolvable.add(tok)

    if unresolvable:
        def _strip_unres(node: Any, cur_key: str = "") -> Any:
            if cur_key in SKIP_KEYS or cur_key == "glossary":
                return node
            if isinstance(node, dict):
                return {k: _strip_unres(v, k) for k, v in node.items()}
            if isinstance(node, list):
                return [_strip_unres(v, cur_key) for v in node]
            if isinstance(node, str):
                s = node
                changed = False
                for u in unresolvable:
                    if u in s:
                        s = s.replace(u, "")
                        changed = True
                        stats["orig_removed"] += 1
                return _clean_punctuation(s) if changed else s
            return node
        out = _strip_unres(out)

    out["glossary"] = clean_gl
    return out, stats
