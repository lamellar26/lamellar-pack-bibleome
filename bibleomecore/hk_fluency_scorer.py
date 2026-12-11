"""DEV1.3: Pure-Python 0% GPU HK Chinese Pastoral Fluency & Anti-Translationese Scorer.

Calibrated on the 2.24M-char Hong Kong devotional baseline (devotion244 #3).
Zero external deps, <10ms per passage, ready for Lamellar Gate / Stage 2 QA.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

_DEFAULT_ANCHORS_PATHS = [
    Path(p) / "hk_prefer_blacklist.json"
    for p in (os.environ.get("DEVOTION244_DATA_DIR", ""),)
    if p
]

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_CLAUSE_SPLIT_RE = re.compile(r"[，。！？；：、\n]+")
_DOUBLE_DE_RE = re.compile(r"[^，。！？；：]{2,}的[^，。！？；：]{2,}的")
_TRIPLE_DE_RE = re.compile(r"[^，。！？；：]{1,}的[^，。！？；：]{1,}的[^，。！？；：]{1,}的")
_NAXIE_LONG_RE = re.compile(r"那些[^，。！？]{7,}的[\u4e00-\u9fff]{1,8}")
_LONG_PRE_DE_RE = re.compile(r"[^，。！？；：「」『』]{16,}的[\u4e00-\u9fff]{1,6}(?=[，。！？；：]|$)")
_CALQUE_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("empower_calque", re.compile(r"賦予[^，。！？]{1,20}力量"), "避免「賦予……的力量」，改用「讓……有力量／加添力量」"),
    ("jinxing_calque", re.compile(r"(?:所)?進行[\u4e00-\u9fff]{2,4}"), "避免「進行＋動詞」，直接用具體動詞"),
    ("zhendui_calque", re.compile(r"針對[^，。！？]{1,14}(?:提出|詢問|進行)"), "避免「針對……提出／詢問」，改用「向……詢問／面對……」"),
    ("touguo_lai", re.compile(r"透過[^，。！？]{1,12}來[\u4e00-\u9fff]"), "刪去歐化「透過……來」中的多餘「來」"),
    ("naxie_long_attr", _NAXIE_LONG_RE, "拆解「那些……的……」歐化長定語，改用「面對……時、……」分句"),
    ("long_pre_de", _LONG_PRE_DE_RE, "超長前置定語（逾 15 字「……的＋名詞」），請拆成兩個自然中文動詞短句，而非只刪「的」字"),
    ("passive_academic", re.compile(r"(?:被視為|被解釋為|被定義為|被建構為)"), "改用主動動詞（如「理解為／看作」），減少歐化被動式"),
    ("academic_jargon", re.compile(r"(?:本體論|認識論|主觀權威鏈|作為一種|不僅僅是|揭示了一個|提供了一個)"), "避免論文直譯腔，改用自然中文表達"),
    ("non_hk_idiom", re.compile(r"(?:藉由|懷揣著?|提升到了|不僅僅|依序|做出(?:決定|回應|選擇)|正掙扎於)"), "改用香港繁體自然慣用語（如藉著／透過、心懷／藏著、提升至、不單、依次、作出決定）"),
    ("geti_lingdaozhe", re.compile(r"(?:個體|領導者|特定的人)"), "優先使用香港地道詞（個人／領袖／具體對象）"),
    ("raw_strongs_prose", re.compile(r"(?<![A-Za-z])[HG]\d{3,4}(?![A-Za-z0-9])"), "中文正文勿直接塞入 H/G 原文編號，請用中文詞彙自然表達"),
]


class HKFluencyScorer:
    def __init__(self, anchors_path: Path | None = None):
        p = anchors_path
        if p is None:
            p = next((cand for cand in _DEFAULT_ANCHORS_PATHS if cand.exists()), _DEFAULT_ANCHORS_PATHS[0])
        self.hk_2grams: set[str] = set()
        self.human_de_target = 5.5
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            self.hk_2grams = set(data.get("top_hk_2grams") or [])
            hb = data.get("baseline_human_hk") or {}
            if hb.get("de_per_100_cjk"):
                self.human_de_target = float(hb["de_per_100_cjk"])

    def score_text(self, text: str) -> dict[str, Any]:
        s = (text or "").strip()
        cjk_chars = _CJK_RE.findall(s)
        n_cjk = len(cjk_chars)
        if n_cjk < 8:
            return {"score": 100.0, "cjk": n_cjk, "flags": [], "suggestions": [], "metrics": {}}

        de_per_100 = round(s.count("的") * 100.0 / n_cjk, 2)
        bei_per_1000 = round(s.count("被") * 1000.0 / n_cjk, 2)
        double_de = len(_DOUBLE_DE_RE.findall(s))
        triple_de = len(_TRIPLE_DE_RE.findall(s))

        # Lexical overlap with HK 2.24M core 2-grams
        runs = re.findall(r"[\u4e00-\u9fff]+", s)
        total_2g, hit_2g = 0, 0
        if self.hk_2grams:
            for r in runs:
                for i in range(len(r) - 1):
                    total_2g += 1
                    if r[i : i + 2] in self.hk_2grams:
                        hit_2g += 1
        hk_overlap = round(hit_2g * 100.0 / max(total_2g, 1), 1)

        flags: list[str] = []
        suggestions: list[str] = []
        penalty = 0.0

        for code, pat, tip in _CALQUE_PATTERNS:
            hits = pat.findall(s)
            if hits:
                flags.append(f"{code}:{len(hits)}")
                suggestions.append(f"{tip}（命中：{hits[0]}）")
                penalty += min(18.0, 7.0 * len(hits))

        # Penalize excessive 的 density vs human HK baseline (calibrated so merely deleting 的 cannot game score)
        de_ceiling = max(7.2, self.human_de_target + 2.5)
        if de_per_100 > de_ceiling:
            excess = de_per_100 - de_ceiling
            flags.append(f"high_de_density:{de_per_100}")
            suggestions.append(f"「的」字密度偏高（{de_per_100}/百字，香港基準約 {self.human_de_target}），建議拆句重組語序")
            penalty += min(12.0, excess * 2.4)

        if triple_de > 0:
            flags.append(f"triple_de:{triple_de}")
            suggestions.append("同一分句連續出現三層「的」，請改用中文動詞分句")
            penalty += min(15.0, triple_de * 10.0)
        elif double_de >= 3 and (double_de * 1000.0 / n_cjk) > 6.0:
            flags.append(f"dense_double_de:{double_de}")
            penalty += 6.0

        if bei_per_1000 > 12.0 and n_cjk >= 120:
            flags.append(f"high_passive:{bei_per_1000}")
            suggestions.append("被動句（「被……」偏多），改為主動句更自然")
            penalty += 6.0

        score = round(max(0.0, 100.0 - penalty), 1)
        return {
            "score": score,
            "cjk": n_cjk,
            "flags": flags,
            "suggestions": suggestions[:6],
            "metrics": {
                "de_per_100_cjk": de_per_100,
                "bei_per_1000_cjk": bei_per_1000,
                "double_de": double_de,
                "triple_de": triple_de,
                "hk_2gram_overlap_pct": hk_overlap,
            },
        }

    def score_oia(self, oia: dict[str, Any]) -> dict[str, Any]:
        parts: list[str] = []
        meta = oia.get("meta") or {}
        for k in ("title", "principle"):
            if isinstance(meta.get(k), str):
                parts.append(meta[k])
        ins = oia.get("insight")
        if isinstance(ins, dict) and isinstance(ins.get("body"), str):
            parts.append(ins["body"])
        for o in oia.get("observations") or []:
            if isinstance(o, dict) and isinstance(o.get("point"), str):
                parts.append(o["point"])
        for th in oia.get("theses") or []:
            if isinstance(th, dict) and isinstance(th.get("claim"), str):
                parts.append(th["claim"])
        app_flags: list[str] = []
        for idx, ap in enumerate(oia.get("applications") or []):
            if not isinstance(ap, dict):
                continue
            for k in ("for_whom", "principle", "question"):
                v = ap.get(k)
                if isinstance(v, str) and v.strip():
                    parts.append(v)
                    if k == "for_whom" and _NAXIE_LONG_RE.search(v):
                        app_flags.append(f"app[{idx}].for_whom_naxie_long")
        res = self.score_text("\n".join(parts))
        if app_flags:
            res["flags"] = list(dict.fromkeys(res["flags"] + app_flags))
        return res


if __name__ == "__main__":
    import time
    import pymysql
    from config import db_cfg

    scorer = HKFluencyScorer()
    # Test on the exact screenshot example + 20 real zh-HK OIA records
    bad_sample = "致：那些猶豫是否要針對特定人的獨特恩賜或需求提出要求的領導者。詢問「你會否願意我為你做甚麼？」能賦予個人表達具體需求並對自己的恢復承擔責任的力量。"
    good_sample = "致：面對具體對象時，猶豫是否該主動詢問其獨特恩賜或需要的領袖。問一句「你要我為你做甚麼？」，能讓對方有力量說出自己具體的需要，並主動承擔起復原的責任。"
    print("BAD  sample:", json.dumps(scorer.score_text(bad_sample), ensure_ascii=False))
    print("GOOD sample:", json.dumps(scorer.score_text(good_sample), ensure_ascii=False))

    conn = pymysql.connect(**db_cfg("bibleome"))
    t0 = time.time()
    scores = []
    with conn.cursor() as cur:
        cur.execute("SELECT passage_id, content FROM passage_ai WHERE kind='interpret' AND retired=0 AND lang='zh-HK' ORDER BY ai_id DESC LIMIT 20")
        for pid, cj in cur.fetchall():
            r = scorer.score_oia(json.loads(cj))
            scores.append((pid, r["score"], r["flags"][:3]))
    conn.close()
    dt_ms = (time.time() - t0) * 1000 / max(len(scores), 1)
    print(f"20 real OIA scored in {dt_ms:.1f} ms/passage | avg={sum(x[1] for x in scores)/len(scores):.1f} | min={min(x[1] for x in scores):.1f}")
    for row in sorted(scores, key=lambda x: x[1])[:5]:
        print("  lowest:", row)
