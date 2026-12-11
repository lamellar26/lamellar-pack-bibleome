"""Zero-false-positive Simplified -> Traditional (zh-HK) character guard for OIA JSON.

Why not blind OpenCC s2t/s2hk on whole strings?
  Whole-string OpenCC s2t/s2hk corrupts valid zh-HK prose (e.g. 說明了->說明瞭,
  只要->隻要, 制度->製度, 紀念->紀唸, 面對->麪對, 干擾->幹擾).
Instead, this module builds an unambiguous character map:
  1. Every CJK char NOT representable in Big5 whose OpenCC s2t mapping round-trips
     via t2s (~2,468 pure simplified-only characters).
  2. A curated set of Big5-archaic-collision simplified chars never used in modern
     zh-HK Bible prose (e.g. 体/与/并/确/儿).
  3. High-precision context regex rules for polysemous chars (e.g. 仆人->僕人 without
     touching 仆倒; 划分->劃分 without touching 划船; 标准->標準 without touching 批准).
"""
from __future__ import annotations

import re
from typing import Any

_SIMP_1TO1: dict[str, str] | None = None
_SIMP_TABLE: dict[int, str] | None = None

_BIG5_COLLISION_ALWAYS: dict[str, str] = {
    "体": "體", "与": "與", "并": "並", "确": "確", "儿": "兒",
    "么": "麼", "万": "萬", "当": "當", "会": "會", "欢": "歡",
    "劝": "勸", "观": "觀", "权": "權", "归": "歸", "圣": "聖",
    "灵": "靈", "礼": "禮", "双": "雙", "发": "發", "号": "號",
    "听": "聽", "声": "聲", "处": "處", "备": "備",
    "离": "離",
}

_CONTEXT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    # Applied AFTER 1-to-1 translate(), so unambiguous chars are already Traditional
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
    (re.compile(r"([\u4e00-\u9fff，；：、（「『])\s+(卡爾詞幹|皮爾詞幹|希菲爾|尼帕爾|希特帕爾|霍法爾|普阿爾|基本動詞態|被動動詞態|加強動詞態|使役動詞態|反身動詞態|連續完成式|敘事連續態|未來連續態|未完成式|完成式|不定詞|分詞|命令式|順敘|動名詞|連接詞|相屬結構)"), r"\1\2"),
    (re.compile(r"(卡爾詞幹|皮爾詞幹|希菲爾|尼帕爾|希特帕爾|霍法爾|普阿爾|基本動詞態|被動動詞態|加強動詞態|使役動詞態|反身動詞態|連續完成式|敘事連續態|未來連續態|未完成式|完成式|不定詞|分詞|命令式|順敘|動名詞|連接詞|相屬結構)\s+([\u4e00-\u9fff])"), r"\1\2"),
)

_SKIP_KEYS: frozenset[str] = frozenset({
    "slug", "category", "source", "tradition", "kind", "type", "strong",
    "orig", "translit", "rendering", "trans", "lang", "model", "code", "id",
})


def _is_big5(ch: str) -> bool:
    try:
        ch.encode("big5")
        return True
    except UnicodeEncodeError:
        return False


def _ensure_table() -> dict[int, str]:
    global _SIMP_1TO1, _SIMP_TABLE
    if _SIMP_TABLE is not None:
        return _SIMP_TABLE
    m: dict[str, str] = {}
    try:
        import opencc
        s2t = opencc.OpenCC("s2t")
        t2s = opencc.OpenCC("t2s")
        for cp in range(0x4E00, 0x9FFF + 1):
            ch = chr(cp)
            if _is_big5(ch):
                continue
            t = s2t.convert(ch)
            if len(t) == 1 and t != ch and t2s.convert(t) == ch:
                m[ch] = t
    except Exception:
        pass
    for k, v in _BIG5_COLLISION_ALWAYS.items():
        m.setdefault(k, v)
    _SIMP_1TO1 = m
    _SIMP_TABLE = str.maketrans(m)
    return _SIMP_TABLE


def sanitize_zh_trad_str(s: str) -> str:
    if not s or not isinstance(s, str):
        return s
    out = s.translate(_ensure_table())
    for pat, repl in _CONTEXT_RULES:
        out = pat.sub(repl, out)
    return out


def sanitize_zh_trad_obj(obj: Any, _stats: dict[str, int] | None = None) -> Any:
    if isinstance(obj, str):
        cleaned = sanitize_zh_trad_str(obj)
        if _stats is not None and cleaned != obj:
            _stats["strings_fixed"] = _stats.get("strings_fixed", 0) + 1
            _stats["chars_fixed"] = _stats.get("chars_fixed", 0) + sum(
                1 for a, b in zip(obj, cleaned) if a != b
            )
        return cleaned
    if isinstance(obj, list):
        return [sanitize_zh_trad_obj(x, _stats) for x in obj]
    if isinstance(obj, dict):
        return {
            k: (v if k in _SKIP_KEYS else sanitize_zh_trad_obj(v, _stats))
            for k, v in obj.items()
        }
    return obj
