#!/usr/bin/env python3
"""De-JSONed Plain-Text + think=True Local Stage 2 OIA Localizer (0 cloud cost).

Architecture (3-step zero-translationese pipeline):
  1. Python locks 100% of JSON structure, support verse coordinates, enum IDs,
     divergence_notes.rendering/trans, answers[].question, and glossary orig/strong.
  2. Local `gemma26-duet` (MoE 26B/A4B) runs with `think=True` on 3 small plain-text
     `[TAG]` chunks aligned with Modern Traditional CUV (`cut`) verses, eliminating
     JSON-schema cognitive load and English syntax calques (~80-110s/passage, $0).
  3. Python reassembles the JSON, locks structure from EN, auto-fills/prunes glossary,
     and runs `oia_sanitizer.sanitize_oia_before_import` before strict `app.py` import.
"""

from __future__ import annotations

import copy
import json
import re
import time
import urllib.request
from typing import Any

from .gateway import (
    apply_locale_cleanups,
    autofill_missing_glossary,
    load_locale_pack,
    lock_structure_from_en,
    prune_excess_uncited_glossary,
)
from .oia_sanitizer import sanitize_oia_before_import

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_PLAIN_MODEL = "gemma26-duet:latest"

_TAG_LINE_RE = re.compile(r"^\s*\[([A-Z0-9_]+)\]\s*(.*)$")


def _extract_verses_text(target_bundle: dict[str, Any]) -> tuple[str, str]:
    g = target_bundle.get("group") or {}
    ref = str(g.get("ref") or "")
    ch = g.get("c") or ""
    lines = []
    for v in (g.get("verses") or [])[:25]:
        if isinstance(v, dict) and v.get("text"):
            txt = re.sub(r"\s+", "", str(v["text"]))
            lines.append(f"{ch}:{v.get('v')} {txt}")
    return ref, "\n".join(lines)


def _extract_target_questions(target_bundle: dict[str, Any]) -> list[str]:
    out: list[str] = []
    g = target_bundle.get("group") or {}
    qs = g.get("questions") or target_bundle.get("questions") or []
    for q in qs:
        if isinstance(q, dict) and q.get("q"):
            out.append(str(q["q"]).strip())
        elif isinstance(q, str) and q.strip():
            out.append(q.strip())
    return out


def _collect_chunks(
    en_oia: dict[str, Any],
    target_questions: list[str],
) -> tuple[list[tuple[str, list[tuple[str, str]]]], dict[str, Any]]:
    """Extract all translatable prose slots into 3 focused plain-text chunks.

    Returns (chunks, slot_map) where each slot_map[tag] is a callable setter(out_dict, new_text).
    """
    slot_setters: dict[str, Any] = {}
    chunk1: list[tuple[str, str]] = []  # meta + segments + observations + layer_notes + insight
    chunk2: list[tuple[str, str]] = []  # theses + tensions + allusion_notes + divergence_notes
    chunk3: list[tuple[str, str]] = []  # answers + applications + hashtags + glossary

    def _add(chunk: list[tuple[str, str]], tag: str, src: Any, setter: Any) -> None:
        s = str(src or "").strip()
        if not s:
            return
        # Collapse embedded newlines so each tag stays single-line in prompt
        s_one = re.sub(r"\s*\n+\s*", " ", s)
        chunk.append((tag, s_one))
        slot_setters[tag] = setter

    # ── Chunk 1: meta, segments, observations, layer_notes, insight ──
    meta = en_oia.get("meta")
    if isinstance(meta, dict):
        _add(chunk1, "META_TITLE", meta.get("title"), lambda o, v: o["meta"].__setitem__("title", v))
        _add(chunk1, "META_PRIN", meta.get("principle"), lambda o, v: o["meta"].__setitem__("principle", v))

    for i, seg in enumerate(en_oia.get("segments") or []):
        if isinstance(seg, dict):
            _add(chunk1, f"SEG_{i}_TITLE", seg.get("title"), lambda o, v, idx=i: o["segments"][idx].__setitem__("title", v))
            _add(chunk1, f"SEG_{i}_WHY", seg.get("why"), lambda o, v, idx=i: o["segments"][idx].__setitem__("why", v))

    for i, obs in enumerate(en_oia.get("observations") or []):
        if isinstance(obs, dict):
            _add(chunk1, f"OBS_{i}", obs.get("point"), lambda o, v, idx=i: o["observations"][idx].__setitem__("point", v))

    lnotes = en_oia.get("layer_notes")
    if isinstance(lnotes, dict):
        for k in list(lnotes.keys()):
            if isinstance(lnotes.get(k), str) and lnotes.get(k).strip():
                tag_k = re.sub(r"[^A-Z0-9]", "_", str(k).upper())
                _add(chunk1, f"LN_{tag_k}", lnotes[k], lambda o, v, key=k: o["layer_notes"].__setitem__(key, v))

    ins = en_oia.get("insight")
    if isinstance(ins, dict):
        _add(chunk1, "INS_HEAD", ins.get("headline"), lambda o, v: o["insight"].__setitem__("headline", v))
        _add(chunk1, "INS_BODY", ins.get("body"), lambda o, v: o["insight"].__setitem__("body", v))
    elif isinstance(ins, str) and ins.strip():
        _add(chunk1, "INS_STR", ins, lambda o, v: o.__setitem__("insight", v))

    # ── Chunk 2: theses, tensions, allusion_notes, divergence_notes ──
    for i, th in enumerate(en_oia.get("theses") or []):
        if isinstance(th, dict):
            _add(chunk2, f"THESIS_{i}", th.get("claim"), lambda o, v, idx=i: o["theses"][idx].__setitem__("claim", v))

    for i, ten in enumerate(en_oia.get("tensions") or []):
        if isinstance(ten, dict):
            _add(chunk2, f"TEN_{i}_ISSUE", ten.get("issue"), lambda o, v, idx=i: o["tensions"][idx].__setitem__("issue", v))
            for j, pos in enumerate(ten.get("positions") or []):
                if isinstance(pos, dict):
                    _add(
                        chunk2,
                        f"TEN_{i}_P{j}",
                        pos.get("reading"),
                        lambda o, v, idx=i, pidx=j: o["tensions"][idx]["positions"][pidx].__setitem__("reading", v),
                    )

    for i, al in enumerate(en_oia.get("allusion_notes") or []):
        if isinstance(al, dict):
            _add(chunk2, f"ALLU_{i}", al.get("note"), lambda o, v, idx=i: o["allusion_notes"][idx].__setitem__("note", v))

    for i, dn in enumerate(en_oia.get("divergence_notes") or []):
        if isinstance(dn, dict):
            _add(chunk2, f"DIV_{i}_NOTE", dn.get("note"), lambda o, v, idx=i: o["divergence_notes"][idx].__setitem__("note", v))
            for j, rd in enumerate(dn.get("readings") or []):
                if isinstance(rd, dict):
                    _add(
                        chunk2,
                        f"DIV_{i}_R{j}",
                        rd.get("represents"),
                        lambda o, v, idx=i, ridx=j: o["divergence_notes"][idx]["readings"][ridx].__setitem__("represents", v),
                    )

    # ── Chunk 3: answers, applications, hashtags, glossary ──
    for i, ans in enumerate(en_oia.get("answers") or []):
        if isinstance(ans, dict):
            q_hint = target_questions[i] if i < len(target_questions) else ""
            src_ans = str(ans.get("answer") or "").strip()
            prompt_src = f"（對應問題：{q_hint}） {src_ans}" if q_hint else src_ans
            _add(chunk3, f"ANS_{i}", prompt_src, lambda o, v, idx=i: o["answers"][idx].__setitem__("answer", v))

    for i, app_item in enumerate(en_oia.get("applications") or []):
        if isinstance(app_item, dict):
            _add(chunk3, f"APP_{i}_FOR", app_item.get("for_whom"), lambda o, v, idx=i: o["applications"][idx].__setitem__("for_whom", v))
            _add(chunk3, f"APP_{i}_PRIN", app_item.get("principle"), lambda o, v, idx=i: o["applications"][idx].__setitem__("principle", v))
            _add(chunk3, f"APP_{i}_Q", app_item.get("question"), lambda o, v, idx=i: o["applications"][idx].__setitem__("question", v))

    for i, ht in enumerate(en_oia.get("hashtags") or []):
        if isinstance(ht, dict):
            _add(chunk3, f"HT_{i}_LABEL", ht.get("label"), lambda o, v, idx=i: o["hashtags"][idx].__setitem__("label", v))
            _add(chunk3, f"HT_{i}_WHY", ht.get("why"), lambda o, v, idx=i: o["hashtags"][idx].__setitem__("why", v))

    for i, gl in enumerate(en_oia.get("glossary") or []):
        if isinstance(gl, dict):
            orig_tok = str(gl.get("orig") or "").strip()
            st_tok = str(gl.get("strong") or "").strip()
            en_gloss = str(gl.get("zh") or "").strip()
            gl_hint = f"{orig_tok} ({st_tok}) = {en_gloss}" if orig_tok else en_gloss
            _add(chunk3, f"GL_{i}", gl_hint, lambda o, v, idx=i: o["glossary"][idx].__setitem__("zh", v))

    MAX_ITEMS_PER_CHUNK = 10
    chunks: list[tuple[str, list[tuple[str, str]]]] = []
    for name, items in (("chunk1_core", chunk1), ("chunk2_interp", chunk2), ("chunk3_apply", chunk3)):
        if not items:
            continue
        if len(items) <= MAX_ITEMS_PER_CHUNK:
            chunks.append((name, items))
        else:
            for part_idx in range(0, len(items), MAX_ITEMS_PER_CHUNK):
                sub = items[part_idx : part_idx + MAX_ITEMS_PER_CHUNK]
                chunks.append((f"{name}_p{part_idx // MAX_ITEMS_PER_CHUNK + 1}", sub))
    return chunks, slot_setters


def _parse_tagged_lines(raw_text: str, valid_tags: set[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    cur_tag: str | None = None
    cur_parts: list[str] = []
    for line in (raw_text or "").splitlines():
        m = _TAG_LINE_RE.match(line)
        if m and m.group(1) in valid_tags:
            if cur_tag is not None:
                parsed[cur_tag] = " ".join(p for p in cur_parts if p).strip()
            cur_tag = m.group(1)
            cur_parts = [m.group(2).strip()] if m.group(2).strip() else []
        elif cur_tag is not None:
            s = line.strip()
            if s and not s.startswith("```"):
                cur_parts.append(s)
    if cur_tag is not None:
        parsed[cur_tag] = " ".join(p for p in cur_parts if p).strip()
    return parsed


def _is_still_english(text: str, tag: str) -> bool:
    s = (text or "").strip()
    if not s:
        return True
    cjk = len(re.findall(r"[\u4e00-\u9fff]", s))
    lat = len(re.findall(r"[A-Za-z]", s))
    if tag.startswith("GL_"):
        return cjk == 0
    if len(s) < 2:
        return True
    return cjk == 0 or (cjk < 3 and lat >= 4)


def _call_ollama_plain(
    api_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    timeout: int = 180,
    retries: int = 2,
    think: bool = True,
    num_predict: int = 8000,
) -> tuple[str, int]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "think": think,
        "options": {"temperature": 0.42, "num_predict": num_predict},
    }
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                api_url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data.get("message") or {}
            return str(msg.get("content") or "").strip(), len(str(msg.get("thinking") or ""))
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(2)
    raise RuntimeError(f"plain-think ollama call failed: {last_err!r}")


def _build_chunk_prompt(
    ref: str,
    verses_txt: str,
    items: list[tuple[str, str]],
    *,
    is_chunk3: bool = False,
) -> str:
    numbered = "\n".join(f"[{k}] {v}" for k, v in items)
    extra_c3 = ""
    if is_chunk3:
        extra_c3 = (
            "6. `ANS_*` 請直接作答（不要在答案內重複抄寫「對應問題：……」）。\n"
            "7. `APP_*_Q` 必須是開放反思問句（以「？」結尾），**嚴禁使用「你應該」「你要」「你必須」「你哋要」「請你」「試吓你」「你就要」「務要你」**。\n"
            "8. `GL_*` 只輸出簡潔中文詞義（2–8 個中文字，例：「聖靈」「創造」「定罪」），不要重複原文字或編號。\n"
            "9. `HT_*_LABEL` 輸出簡潔中文標籤名（4–8 字）。\n"
        )
    return f"""你是一位香港資深牧師兼中文文字編輯。請把下方每條英文查經筆記，**完全忘掉英文句式，徹底意譯重寫**成自然流暢、鏗鏘有力的繁體中文（zh-HK 書面語）。

寫作要求（嚴格遵守）：
1. **不要英漢直譯！** 先讀懂神學與經文原意，再用道地中文短句重新表達。
2. **斬斷歐化長定語與論文腔**：絕不用連串「……的……的……」修飾語，不用「本體論基礎／認識論／主觀權威鏈／個體／透過……來引入／神審判的迫近，如何影響……」等翻譯腔；改用具體主詞與動詞帶動短句。
3. **緊貼下方現代繁體和合本經文用詞**（如「神」「起初」「肉體」「聖靈」「使者」）。
4. **純繁體書面語**：嚴禁簡體字、嚴禁「嘅／點樣／唔係」等粵語口語；散文內**禁止殘留英文單字或拉丁音譯**（例如 `vav`, `pneuma`, `logos`, `bərēʾ`）；如原句帶有希臘文或希伯來文原文字（如 `πνεῦμα`、`אֱלֹהִים`），可按需要保留原文字或自然化入中文。
5. **嚴格保留每一行開頭的 `[標籤]`**，每條一行對應輸出，不要漏掉任何一條，不要輸出任何標題或額外說明。
{extra_c3}
## 本段繁體和合本經文（{ref}）
{verses_txt}

## 待意譯重寫條目（共 {len(items)} 條）
{numbered}
"""


def localize_oia_plain_think(
    en_oia: dict[str, Any],
    target_bundle: dict[str, Any],
    *,
    pid: int,
    lang: str = "zh-HK",
    api_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_PLAIN_MODEL,
    timeout: int = 180,
    retries: int = 2,
) -> dict[str, Any]:
    """De-JSONed plain-text + think=True local Stage 2 localizer."""
    t0 = time.time()
    locale = load_locale_pack(lang)
    ref, verses_txt = _extract_verses_text(target_bundle)
    target_qs = _extract_target_questions(target_bundle)
    chunks, slot_setters = _collect_chunks(en_oia, target_qs)

    sys_prompt = (
        "你是精通繁體中文寫作的資深香港聖經教師與文字編輯，擅長把英文查經筆記轉化為清澈自然、"
        "毫無翻譯腔的繁體中文書面語。嚴格按照 `[標籤] 內容` 格式逐條輸出。"
        "內部思考務必簡短精煉（每條一兩句定調即可，切勿在思考內反覆草擬或重寫整段），直接輸出最終譯文。"
    )

    all_translated: dict[str, str] = {}
    chunk_timings: dict[str, float] = {}
    total_think_chars = 0
    retry_tags_count = 0

    for cname, items in chunks:
        ct0 = time.time()
        valid_tags = {k for k, _ in items}
        is_c3 = cname.startswith("chunk3_apply")
        prompt = _build_chunk_prompt(ref, verses_txt, items, is_chunk3=is_c3)
        raw, tchars = _call_ollama_plain(api_url, model, sys_prompt, prompt, timeout=timeout, retries=retries, think=True, num_predict=10000)
        total_think_chars += tchars
        got = _parse_tagged_lines(raw, valid_tags)

        # Retry any missing or still-English tags in small <=5-item batches so they never truncate
        missing = [(k, v) for k, v in items if k not in got or _is_still_english(got[k], k)]
        if missing:
            retry_tags_count += len(missing)
            for m_idx in range(0, len(missing), 5):
                sub_m = missing[m_idx : m_idx + 5]
                p_miss = _build_chunk_prompt(ref, verses_txt, sub_m, is_chunk3=is_c3)
                raw2, tchars2 = _call_ollama_plain(api_url, model, sys_prompt, p_miss, timeout=90, retries=1, think=False, num_predict=2500)
                total_think_chars += tchars2
                got2 = _parse_tagged_lines(raw2, {k for k, _ in sub_m})
                for k, v in got2.items():
                    if not _is_still_english(v, k):
                        got[k] = v

        all_translated.update(got)
        chunk_timings[cname] = round(time.time() - ct0, 1)

    # Final ultra-fast rescue pass (think=False, <=4 tags/batch) for any stubborn missing/English tags
    tag_to_src = {k: v for _, items in chunks for k, v in items}
    missing_pre = [k for k in slot_setters if k not in all_translated or _is_still_english(all_translated[k], k)]
    if missing_pre and len(missing_pre) <= max(12, int(len(slot_setters) * 0.25)):
        retry_tags_count += len(missing_pre)
        for m_idx in range(0, len(missing_pre), 4):
            sub_tags = missing_pre[m_idx : m_idx + 4]
            sub_m = [(k, tag_to_src[k]) for k in sub_tags if k in tag_to_src]
            if not sub_m:
                continue
            is_c3_sub = any(k.startswith(("ANS_", "APP_", "HT_", "GL_")) for k, _ in sub_m)
            p_fast = _build_chunk_prompt(ref, verses_txt, sub_m, is_chunk3=is_c3_sub)
            try:
                raw_f, _ = _call_ollama_plain(api_url, model, sys_prompt, p_fast, timeout=60, retries=1, think=False, num_predict=2048)
                got_f = _parse_tagged_lines(raw_f, {k for k, _ in sub_m})
                for k, v in got_f.items():
                    if not _is_still_english(v, k):
                        all_translated[k] = v
            except Exception:
                pass

    # ZERO-TOLERANCE coverage gate: NEVER let untranslated English slip to oia_sanitizer and become 'to , of' residue!
    missing_final = [k for k in slot_setters if k not in all_translated or _is_still_english(all_translated[k], k)]
    if missing_final:
        return {
            "parsed": None,
            "repaired": False,
            "elapsed_s": round(time.time() - t0, 1),
            "errors": [f"plain_think zero-tolerance missing {len(missing_final)}/{len(slot_setters)} tags: {missing_final[:8]}"],
            "ensemble": {"decision": "plain_think_incomplete", "chunk_timings": chunk_timings},
        }

    # Reassemble into a deep copy of en_oia (100% of locked fields stay intact!)
    out = copy.deepcopy(en_oia)
    for tag, setter in slot_setters.items():
        if tag in all_translated and not _is_still_english(all_translated[tag], tag):
            val = all_translated[tag].strip()
            # Clean any accidental leading/trailing markdown bold or quotes on glossary/labels
            if tag.startswith("GL_"):
                val = re.sub(r"^[「『\"'*•\-\s]+|[」』\"'*\s。\.]+$", "", val)[:24].strip()
                if not val:
                    val = "原文用詞"
            elif (tag.startswith("APP_") and tag.endswith("_FOR")) or (tag.startswith("HT_") and tag.endswith("_LABEL")):
                val = val.rstrip("。.!！ ")
            elif tag.startswith("APP_") and tag.endswith("_Q") and not any(ch in val for ch in "？?"):
                val = val.rstrip("。.") + "？"
            setter(out, val)

    # Deterministic structural lock + locale cleanups + glossary + sanitizer
    out = lock_structure_from_en(out, en_oia, target_bundle, locale)
    out = apply_locale_cleanups(out, locale)
    autofill_missing_glossary(out, target_bundle, lang=lang)
    prune_excess_uncited_glossary(out, bundle=target_bundle)
    out, san_stats = sanitize_oia_before_import(out, pid, lang=lang, bundle=target_bundle)

    elapsed = round(time.time() - t0, 1)
    return {
        "parsed": out,
        "repaired": retry_tags_count > 0,
        "elapsed_s": elapsed,
        "errors": [],
        "san_stats": san_stats,
        "ensemble": {
            "decision": "plain_think_host",
            "winner": "host",
            "mode": "plain_think_3chunk",
            "model": model,
            "chunk_timings": chunk_timings,
            "think_chars": total_think_chars,
            "retried_tags": retry_tags_count,
            "missing_after_retry": len(missing_final),
            "host": {"passed": True, "elapsed_s": elapsed},
            "peer": {"passed": None, "elapsed_s": 0.0},
        },
    }
