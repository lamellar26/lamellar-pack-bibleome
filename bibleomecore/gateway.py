"""Language-Agnostic Three-Layer Gateway Localization Engine + Dual-Machine Parallel Ensemble.

Architecture:
- Layer 1 (Source of Truth): Original Hebrew WLC / Greek OpenGNT + morphology + Strong's + b/c/v coordinates.
- Layer 2 (Gateway Exegesis): Deep verified English OIA anchored to Layer 1 coordinates & Strong's.
- Layer 3 (Any Target Language OIA): Schema-aware, scripture-aligned localization driven strictly by
  thin declarative locale packs (`locales/<lang>.json`) + parallel Host/Peer Ensemble verification:
    1. Host (e.g. Gemma 4) & Peer (e.g. Qwen 27B) localize in parallel over LAN.
    2. Deterministic 5-gate verification + locale script purity filter runs FIRST.
       - Single passing candidate wins immediately with zero judge calls.
    3. When both pass all gates, an anonymized pairwise bilingual judge (A vs B, never rewriting)
       selects the superior candidate verbatim on Exegetical Fidelity, Scripture-Register Alignment,
       and Native Scholarly Fluency.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from .checker import (
    ORIG_TOKEN_RE,
    _iter_prose_strings,
    _token_in_glossary,
    autofill_missing_glossary,
    build_repair_whitelist_hint,
    check_oia_json,
    extract_json_object,
    norm_orig,
)
from .hashtags import localize_hashtags_deterministic

MAX_GLOSSARY_BASE = 14
MAX_UNCITED_GLOSSARY = 6

LATIN_TRANSLIT_RE = re.compile(
    r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF][A-Za-z\u00C0-\u024F\u1E00-\u1EFF'’ʼ`-]{1,}"
)
PAREN_TRANSLIT_RE = re.compile(
    r"[（(]\s*[A-Za-z\u00C0-\u024F\u1E00-\u1EFF][A-Za-z\u00C0-\u024F\u1E00-\u1EFF'’ʼ`\s,;/\-]{1,40}\s*[）)]"
)
ALLOWED_PROSE_LATIN = {
    "OIA", "WLC", "LXX", "MT", "OT", "NT",
    "KJV", "WEB", "YLT", "ASV", "CUT", "CUNP", "NIV", "ESV", "NASB", "NRSV", "NET", "BBE", "RV1909", "SVD",
}
_STRUCTURAL_SKIP_KEYS = {
    "strong", "tradition", "kind", "basis", "principle_type", "trans", "rendering", "orig", "question",
    "slug", "category", "source",
}
_EN_FUNCTION_WORDS = {
    "the", "and", "that", "with", "from", "this", "which", "their", "between",
    "through", "within", "divine", "covenant", "passage", "narrative", "verse",
    "human", "judgment", "rather", "instead", "suggests", "indicates",
}
_DEFAULT_LOCALES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "locales")


def load_locale_pack(lang: str, locales_dir: str | None = None) -> dict[str, Any]:
    """Load declarative locale pack JSON (`locales/<lang>.json`), or synthesize a clean default for any language."""
    code = (lang or "zh-HK").strip()
    ldir = locales_dir or _DEFAULT_LOCALES_DIR
    candidates = [code, code.replace("_", "-"), code.split("-")[0].split("_")[0]]
    for c in candidates:
        fp = os.path.join(ldir, f"{c}.json")
        if os.path.isfile(fp):
            with open(fp, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                data.setdefault("code", code)
                return data
    # Universal fallback for any new language code without a JSON file yet
    low = code.lower()
    is_non_latin = low.split("-")[0] in {"zh", "ja", "ko", "ar", "he", "hi", "th", "ru", "uk", "el", "bn", "ta", "my", "km", "fa", "ur"}
    qmark = "？" if low.startswith(("zh", "ja")) else ("؟" if low.startswith(("ar", "fa", "ur")) else "?")
    return {
        "code": code,
        "native_name": code,
        "direction": "rtl" if low.startswith(("ar", "he", "fa", "ur")) else "ltr",
        "script_family": "non_latin" if is_non_latin else "latin",
        "forbid_latin_prose": is_non_latin,
        "question_mark": qmark,
        "glossary_sep": " / ",
        "glossary_max_parts": 2,
        "min_tension_chars": 30,
        "max_title_hint": "concise scholarly title",
        "default_bible_name": f"Target {code} Bible",
        "style_guidelines": [
            f"Write natural, scholarly {code} biblical exegesis aligned with the attached target Bible verses.",
            "Preserve Hebrew/Greek original script glyphs where cited; avoid English syntax calques.",
        ],
        "terminology_hints": {},
        "regex_replacements": [],
        "style_examples": [],
    }


_SUPPORT_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "b": {"type": "integer"},
        "c": {"type": "integer"},
        "v": {"type": "integer"},
    },
    "required": ["b", "c", "v"],
}

JUDGE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "winner": {"type": "string", "enum": ["A", "B"]},
        "reason": {"type": "string"},
    },
    "required": ["winner", "reason"],
}


def build_oia_json_schema(*, include_insight: bool = True, include_hashtags: bool = False) -> dict[str, Any]:
    """Build a clean, Ollama-GBNF-compatible JSON Schema for 11- or 12-key OIA output."""
    props: dict[str, Any] = {
        "meta": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "principle": {"type": "string"},
                "principle_type": {"type": "string", "enum": ["direct", "abstracted"]},
                "sensitive": {"type": "integer"},
                "genre_frame": {"type": "string"},
            },
            "required": ["title", "principle", "principle_type", "sensitive"],
        },
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "level": {"type": "integer"},
                    "v_start": {"type": "integer"},
                    "v_end": {"type": "integer"},
                    "title": {"type": "string"},
                    "basis": {"type": "string"},
                    "why": {"type": "string"},
                },
                "required": ["level", "v_start", "v_end", "title", "basis", "why"],
            },
        },
        "observations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string"},
                    "point": {"type": "string"},
                    "support": {"type": "array", "items": _SUPPORT_ITEM_SCHEMA},
                },
                "required": ["kind", "point", "support"],
            },
        },
        "layer_notes": {
            "type": "object",
            "properties": {
                "cues": {"type": "string"},
                "seven": {"type": "string"},
                "repeats": {"type": "string"},
            },
            "required": ["cues", "seven", "repeats"],
        },
        "theses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "support": {"type": "array", "items": _SUPPORT_ITEM_SCHEMA},
                },
                "required": ["claim", "support"],
            },
        },
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "answer": {"type": "string"},
                    "support": {"type": "array", "items": _SUPPORT_ITEM_SCHEMA},
                },
                "required": ["question", "answer", "support"],
            },
        },
        "tensions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "issue": {"type": "string"},
                    "positions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "tradition": {"type": "string"},
                                "reading": {"type": "string"},
                                "support": {"type": "array", "items": _SUPPORT_ITEM_SCHEMA},
                            },
                            "required": ["tradition", "reading", "support"],
                        },
                    },
                },
                "required": ["issue", "positions"],
            },
        },
        "applications": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "bridge": {"type": "string"},
                    "for_whom": {"type": "string"},
                    "principle": {"type": "string"},
                    "question": {"type": "string"},
                    "support": {"type": "array", "items": _SUPPORT_ITEM_SCHEMA},
                },
                "required": ["for_whom", "principle", "question", "support"],
            },
        },
        "allusion_notes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ref": _SUPPORT_ITEM_SCHEMA,
                    "note": {"type": "string"},
                },
                "required": ["ref", "note"],
            },
        },
        "divergence_notes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "v": {"type": "integer"},
                    "note": {"type": "string"},
                    "readings": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "trans": {"type": "array", "items": {"type": "string"}},
                                "rendering": {"type": "string"},
                                "represents": {"type": "string"},
                            },
                            "required": ["trans", "rendering", "represents"],
                        },
                    },
                },
                "required": ["v", "note", "readings"],
            },
        },
        "reading_lens": {
            "type": "object",
            "properties": {
                "speaker_addressee": {"type": "string"},
                "expectation_gap": {"type": "string"},
                "trap_alert": {"type": "string"},
            },
        },
        "parallel_comparison": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "parallel_ref": {"type": "string"},
                    "only_here": {"type": "string"},
                    "only_parallel": {"type": "string"},
                    "editorial_shift": {"type": "string"},
                },
                "required": ["parallel_ref", "only_here", "only_parallel", "editorial_shift"],
            },
        },
        "context_insight": {
            "type": "object",
            "properties": {
                "background_lens": {"type": "string"},
                "misreading_cleared": {"type": "string"},
                "source_tags": {"type": "array", "items": {"type": "string"}},
            },
        },
        "glossary": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "orig": {"type": "string"},
                    "strong": {"type": "string"},
                    "zh": {"type": "string"},
                },
                "required": ["orig", "strong", "zh"],
            },
        },
    }
    req = [
        "meta", "segments", "observations", "layer_notes", "theses",
        "answers", "tensions", "applications", "allusion_notes",
        "divergence_notes", "glossary",
    ]
    if include_insight:
        props["insight"] = {
            "type": "object",
            "properties": {
                "headline": {"type": "string"},
                "body": {"type": "string"},
                "support": {"type": "array", "items": _SUPPORT_ITEM_SCHEMA},
            },
            "required": ["headline", "body", "support"],
        }
        req.insert(8, "insight")
    if include_hashtags:
        props["hashtags"] = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "slug": {"type": "string"},
                    "label": {"type": "string"},
                    "source": {"type": "string", "enum": ["application", "insight", "both"]},
                    "why": {"type": "string"},
                },
                "required": ["slug", "label", "source", "why"],
            },
        }
        req.append("hashtags")
    return {"type": "object", "properties": props, "required": req}


def _call_llm(
    caller: Callable[..., str],
    messages: list[dict[str, str]],
    *,
    json_schema: dict[str, Any] | None = None,
) -> str:
    """Invoke a caller, passing Ollama Structured Output `json_schema` only when supported."""
    if json_schema is not None and getattr(caller, "_supports_schema", False):
        return caller(messages, json_schema=json_schema)
    return caller(messages)


def make_llm_caller(
    *,
    api_url: str,
    model: str,
    timeout: int = 360,
    retries: int = 3,
    think: bool = False,
    json_mode: bool = True,
    temperature: float = 0.12,
    max_tokens: int = 8192,
) -> Callable[..., str]:
    """Create a resilient caller for Ollama native /api/chat or OpenAI-compatible /v1/chat/completions.

    Supports per-call Ollama Structured Output `json_schema` with automatic fallback to `"json"` on HTTP 400.
    """
    is_openai = api_url.rstrip("/").endswith("/chat/completions")

    def _call(
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        use_schema = json_schema if (json_mode and not is_openai) else None
        last_err: Exception | None = None
        for attempt in range(retries):
            if is_openai:
                payload: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "stream": False,
                }
                if not think:
                    payload["reasoning_effort"] = "none"
                if json_mode:
                    payload["response_format"] = {"type": "json_object"}
            else:
                payload = {
                    "model": model,
                    "messages": messages,
                    "think": think,
                    "stream": False,
                    "options": {"temperature": temperature, "num_predict": max_tokens},
                }
                if json_mode:
                    payload["format"] = use_schema if use_schema is not None else "json"

            raw_body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                api_url,
                data=raw_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                msg = ((res.get("choices") or [{}])[0].get("message") or {}) if is_openai else (res.get("message") or {})
                return str(msg.get("content") or "").strip()
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as e:
                last_err = e
                # If Ollama rejects a complex JSON schema with HTTP 400, seamlessly fall back to format="json"
                if isinstance(e, urllib.error.HTTPError) and e.code == 400 and use_schema is not None:
                    use_schema = None
                    continue
                if isinstance(e, urllib.error.HTTPError) and e.code not in (429, 500, 502, 503, 504):
                    raise
                if attempt + 1 < retries:
                    time.sleep([5, 15, 30][min(attempt, 2)])
        raise last_err if last_err is not None else RuntimeError("LLM call failed")

    setattr(_call, "_supports_schema", True)
    return _call


def default_llm_call(
    messages: list[dict[str, str]],
    *,
    api_url: str | None = None,
    model: str | None = None,
    timeout: int = 360,
    retries: int = 3,
) -> str:
    url = api_url or os.environ.get("BIBLEOME_GATEWAY_URL", "http://127.0.0.1:11434/api/chat")
    mdl = model or os.environ.get("BIBLEOME_GATEWAY_MODEL", "gemma26-duet:latest")
    return make_llm_caller(api_url=url, model=mdl, timeout=timeout, retries=retries)(messages)


def strip_api_labels(oia: dict[str, Any]) -> dict[str, Any]:
    """Remove read-only display labels added by GET /api/passage/{id}/ai (basis_label, kind_label, tradition_label)."""
    out = copy.deepcopy(oia)
    for seg in (out.get("segments") or []):
        if isinstance(seg, dict):
            seg.pop("basis_label", None)
    for obs in (out.get("observations") or []):
        if isinstance(obs, dict):
            obs.pop("kind_label", None)
    for ten in (out.get("tensions") or []):
        if isinstance(ten, dict):
            for pos in (ten.get("positions") or []):
                if isinstance(pos, dict):
                    pos.pop("tradition_label", None)
    return out


def strip_paren_latin_translits(obj: Any, *, key: str = "") -> Any:
    """Deterministically strip parenthetical Latin transliterations like '(wayyetsê)' or '（waw）' in non-Latin prose."""
    if key in _STRUCTURAL_SKIP_KEYS:
        return obj
    if isinstance(obj, dict):
        return {k: strip_paren_latin_translits(v, key=k) for k, v in obj.items()}
    if isinstance(obj, list):
        return [strip_paren_latin_translits(v, key=key) for v in obj]
    if isinstance(obj, str):
        def _repl(m: re.Match[str]) -> str:
            inner = m.group(0)[1:-1].strip()
            if re.fullmatch(r"[HG]\d+[a-z]?(?:\s*[,、/]\s*[HG]\d+[a-z]?)*", inner, re.I):
                return m.group(0)
            if re.fullmatch(r"v\d+(?:[-–~]\d+)?", inner, re.I):
                return m.group(0)
            if inner.upper() in ALLOWED_PROSE_LATIN:
                return m.group(0)
            return ""
        return PAREN_TRANSLIT_RE.sub(_repl, obj)
    return obj


def apply_locale_cleanups(obj: Any, locale: dict[str, Any], *, key: str = "") -> Any:
    """Apply declarative locale regex replacements + optional parenthetical transliteration stripping."""
    if locale.get("forbid_latin_prose"):
        obj = strip_paren_latin_translits(obj, key=key)
    compiled = [(re.compile(pat, re.I), rep) for pat, rep in (locale.get("regex_replacements") or [])]

    def _walk(node: Any, cur_key: str = "") -> Any:
        if cur_key in _STRUCTURAL_SKIP_KEYS:
            return node
        if isinstance(node, dict):
            return {k: _walk(v, k) for k, v in node.items()}
        if isinstance(node, list):
            return [_walk(v, cur_key) for v in node]
        if isinstance(node, str):
            s = node
            for pat, rep in compiled:
                s = pat.sub(rep, s)
            s = re.sub(r"[ \t]{2,}", " ", s)
            return s.strip()
        return node

    return _walk(obj, key)


def find_stray_latin_tokens(obj: Any, *, path: str = "", key: str = "") -> list[str]:
    """Find leftover English words or Latin transliterations (including diacritics) in non-Latin target prose."""
    if key in _STRUCTURAL_SKIP_KEYS:
        return []
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            hits.extend(find_stray_latin_tokens(v, path=f"{path}.{k}" if path else k, key=k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(find_stray_latin_tokens(v, path=f"{path}[{i}]", key=key))
    elif isinstance(obj, str):
        for tok in LATIN_TRANSLIT_RE.findall(obj):
            clean = tok.strip("'’ʼ`-")
            if len(clean) < 2:
                continue
            if re.fullmatch(r"[HG]\d+[a-z]?", clean, re.I) or re.fullmatch(r"v\d+", clean, re.I):
                continue
            if clean.upper() in ALLOWED_PROSE_LATIN:
                continue
            hits.append(f"{path}: untranslated Latin/English token `{clean}` (translate into target script or use original Hebrew/Greek glyph)")
    return hits


def check_locale_purity(obj: dict[str, Any], locale: dict[str, Any]) -> list[str]:
    """Language-agnostic purity check: strict Latin scan for non-Latin scripts; English-leakage check for Latin scripts."""
    if locale.get("forbid_latin_prose"):
        return find_stray_latin_tokens(obj)
    # For Latin-script non-English locales (es, pt, fr, id, sw, vi...), detect lazy untranslated English blocks
    code = str(locale.get("code") or "").lower()
    if code.startswith("en"):
        return []
    leaks: list[str] = []
    for path, prose in _iter_prose_strings(obj):
        words = [w.lower() for w in re.findall(r"[A-Za-z]{3,}", prose)]
        if len(words) >= 10:
            en_hits = sum(1 for w in words if w in _EN_FUNCTION_WORDS)
            if en_hits / len(words) >= 0.35:
                leaks.append(f"{path}: appears untranslated from English ({en_hits}/{len(words)} English function words)")
    return leaks


def prune_excess_uncited_glossary(data: dict[str, Any], bundle: dict[str, Any] | None = None) -> int:
    """Keep 100% of prose-cited glossary entries (matched by BOTH surface/lemma form AND Strong's ID)
    and trim only genuinely uncited entries within checker caps.
    """
    glossary = data.get("glossary")
    if not isinstance(glossary, list) or not glossary:
        return 0
    # Build norm_orig(surface|lemma) -> Strong's ID map from bundle so inflected Hebrew/Greek surface
    # forms (e.g. וַיֹּ֣אמֶר) never cause their lemma glossary entry (אָמַר / H559) to be misclassified as uncited!
    form_to_strongs: dict[str, set[str]] = {}
    if isinstance(bundle, dict):
        for vd in (bundle.get("verses_detail") or {}).values():
            if not isinstance(vd, dict):
                continue
            for w in (vd.get("words") or []):
                if not isinstance(w, dict):
                    continue
                st = str(w.get("strong") or w.get("s") or "").strip().upper()
                if not st:
                    continue
                for k in ("surface", "w", "lemma", "l"):
                    raw_f = str(w.get(k) or "").strip()
                    if raw_f:
                        nf = norm_orig(raw_f)
                        if nf:
                            form_to_strongs.setdefault(nf, set()).add(st)

    prose_orig_norms: set[str] = set()
    prose_strongs: set[str] = set()
    for _, prose in _iter_prose_strings(data):
        for tok in ORIG_TOKEN_RE.findall(prose):
            nt = norm_orig(tok)
            prose_orig_norms.add(nt)
            if nt in form_to_strongs:
                prose_strongs.update(form_to_strongs[nt])
    cited: list[dict[str, Any]] = []
    uncited: list[dict[str, Any]] = []
    for entry in glossary:
        if not isinstance(entry, dict):
            continue
        orig_w = (entry.get("orig") or "").strip()
        st_e = str(entry.get("strong") or "").strip().upper()
        subs = ORIG_TOKEN_RE.findall(orig_w)
        is_cited = (st_e and st_e in prose_strongs) or any(_token_in_glossary(sub, prose_orig_norms) for sub in subs)
        if is_cited:
            cited.append(entry)
        else:
            uncited.append(entry)
    cap_total = max(MAX_GLOSSARY_BASE, len(cited) + 4)
    allowed_uncited = min(MAX_UNCITED_GLOSSARY, max(0, cap_total - len(cited)))
    kept = cited + uncited[:allowed_uncited]
    if len(kept) > cap_total:
        kept = kept[:cap_total]
    removed = len(glossary) - len(kept)
    if removed > 0:
        data["glossary"] = kept
    return removed


def lock_structure_from_en(
    loc_obj: dict[str, Any],
    en_oia: dict[str, Any],
    target_bundle: dict[str, Any],
    locale: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically enforce structural, coordinate, enum, and Strong's fidelity from verified English OIA."""
    loc = locale or load_locale_pack("zh-HK")
    out = strip_api_labels(loc_obj)
    g = target_bundle.get("group") or {}
    qmark = str(loc.get("question_mark") or "?")
    g_sep = str(loc.get("glossary_sep") or " / ")
    g_max = int(loc.get("glossary_max_parts") or 2)

    # 1. meta enums & clean title (strip appended chapter:verse suffixes in any script)
    if isinstance(out.get("meta"), dict) and isinstance(en_oia.get("meta"), dict):
        if en_oia["meta"].get("principle_type") in ("direct", "abstracted"):
            out["meta"]["principle_type"] = en_oia["meta"]["principle_type"]
        if "sensitive" in en_oia["meta"]:
            out["meta"]["sensitive"] = en_oia["meta"]["sensitive"]
        t_str = str(out["meta"].get("title") or "").strip()
        t_clean = re.sub(
            r"[：:（(]\s*[^\d\s：:（）()]+\s*\d+[:：]\d+(?:\s*[-–—~]\s*\d+)?\s*[）)]?$",
            "",
            t_str,
        ).strip()
        if len(t_clean) >= 4:
            out["meta"]["title"] = t_clean

    # 2. segments geometry & basis enum
    en_segs = en_oia.get("segments") or []
    loc_segs = out.get("segments") or []
    if isinstance(loc_segs, list) and len(loc_segs) == len(en_segs):
        for zs, es in zip(loc_segs, en_segs):
            if isinstance(zs, dict) and isinstance(es, dict):
                for k in ("level", "v_start", "v_end", "basis"):
                    if k in es:
                        zs[k] = es[k]
                zs.pop("basis_label", None)

    # 3. observations kind & support
    en_obs = en_oia.get("observations") or []
    loc_obs = out.get("observations") or []
    if isinstance(loc_obs, list) and len(loc_obs) == len(en_obs):
        for zo, eo in zip(loc_obs, en_obs):
            if isinstance(zo, dict) and isinstance(eo, dict):
                if "kind" in eo:
                    zo["kind"] = eo["kind"]
                if "support" in eo:
                    zo["support"] = copy.deepcopy(eo["support"])

    # 4. theses support
    en_th = en_oia.get("theses") or []
    loc_th = out.get("theses") or []
    if isinstance(loc_th, list) and len(loc_th) == len(en_th):
        for zt, et in zip(loc_th, en_th):
            if isinstance(zt, dict) and isinstance(et, dict) and "support" in et:
                zt["support"] = copy.deepcopy(et["support"])

    # 5. answers: align exact target system question text + lock support
    target_qs = [str(q.get("q") or "") for q in (g.get("questions") or []) if isinstance(q, dict) and q.get("q")]
    en_ans = en_oia.get("answers") or []
    loc_ans = out.get("answers") or []
    if isinstance(loc_ans, list):
        for idx, za in enumerate(loc_ans):
            if not isinstance(za, dict):
                continue
            if idx < len(target_qs):
                za["question"] = target_qs[idx]
            if idx < len(en_ans) and isinstance(en_ans[idx], dict) and "support" in en_ans[idx]:
                za["support"] = copy.deepcopy(en_ans[idx]["support"])

    # 6. tensions: lock tradition IDs & support
    en_ten = en_oia.get("tensions") or []
    loc_ten = out.get("tensions") or []
    if isinstance(loc_ten, list) and len(loc_ten) == len(en_ten):
        for zt, et in zip(loc_ten, en_ten):
            if not (isinstance(zt, dict) and isinstance(et, dict)):
                continue
            zpos = zt.get("positions") or []
            epos = et.get("positions") or []
            if isinstance(zpos, list) and len(zpos) == len(epos):
                for zp, ep in zip(zpos, epos):
                    if isinstance(zp, dict) and isinstance(ep, dict):
                        if "tradition" in ep:
                            zp["tradition"] = ep["tradition"]
                        if "support" in ep:
                            zp["support"] = copy.deepcopy(ep["support"])
                        zp.pop("tradition_label", None)

    # 7. applications: lock support & enforce locale question mark
    en_app = en_oia.get("applications") or []
    loc_app = out.get("applications") or []
    if isinstance(loc_app, list):
        for idx, za in enumerate(loc_app):
            if not isinstance(za, dict):
                continue
            if idx < len(en_app) and isinstance(en_app[idx], dict) and "support" in en_app[idx]:
                za["support"] = copy.deepcopy(en_app[idx]["support"])
            q_s = str(za.get("question") or "").strip()
            if q_s and q_s[-1] not in ("?", "？", "؟"):
                za["question"] = q_s.rstrip("。.!！،") + qmark

    # 7b. insight: lock support coordinates from verified English OIA
    en_ins = en_oia.get("insight")
    loc_ins = out.get("insight")
    if isinstance(en_ins, dict) and isinstance(loc_ins, dict) and "support" in en_ins:
        loc_ins["support"] = copy.deepcopy(en_ins["support"])

    # 7c. hashtags (Project 159 N-language): deterministic vocab lookup for canonical slugs, lock English slug for open tags
    en_ht = en_oia.get("hashtags")
    if isinstance(en_ht, list) and en_ht:
        out["hashtags"] = localize_hashtags_deterministic(
            en_ht,
            out.get("hashtags") if isinstance(out.get("hashtags"), list) else [],
            lang=str(locale.get("code") or "zh-HK"),
        )

    # 8. allusion_notes: lock exact ref coordinates
    en_allu = en_oia.get("allusion_notes") or []
    loc_allu = out.get("allusion_notes") or []
    if isinstance(loc_allu, list) and len(loc_allu) == len(en_allu):
        for za, ea in zip(loc_allu, en_allu):
            if isinstance(za, dict) and isinstance(ea, dict) and "ref" in ea:
                za["ref"] = copy.deepcopy(ea["ref"])

    # 9. glossary: lock exact orig & strong from verified English OIA (works even if counts differ!) + concise gloss formatting
    en_glo = en_oia.get("glossary") or []
    loc_glo = out.get("glossary") or []
    if isinstance(loc_glo, list):
        en_by_strong = {
            str(eg.get("strong") or "").strip().upper(): eg
            for eg in en_glo
            if isinstance(eg, dict) and eg.get("strong")
        }
        en_by_norm = {
            norm_orig(str(eg.get("orig") or "")): eg
            for eg in en_glo
            if isinstance(eg, dict) and eg.get("orig")
        }
        same_len = len(loc_glo) == len(en_glo)
        for idx, zg in enumerate(loc_glo):
            if not isinstance(zg, dict):
                continue
            eg = None
            if same_len and isinstance(en_glo[idx], dict):
                eg = en_glo[idx]
            else:
                st_z = str(zg.get("strong") or "").strip().upper()
                no_z = norm_orig(str(zg.get("orig") or ""))
                eg = en_by_strong.get(st_z) or en_by_norm.get(no_z)
            if isinstance(eg, dict):
                if "orig" in eg:
                    zg["orig"] = eg["orig"]
                if "strong" in eg:
                    zg["strong"] = eg["strong"]
            z_val = str(zg.get("zh") or zg.get("gloss") or "").strip()
            if z_val:
                parts = [p.strip() for p in re.split(r"[、,，;；/／]+", z_val) if p.strip()]
                dedup: list[str] = []
                for p in parts:
                    if p not in dedup:
                        dedup.append(p)
                if dedup:
                    zg["zh"] = g_sep.join(dedup[:g_max])

    # 10. divergence_notes: filter strictly to valid target xt_verses + valid trans codes
    xt_map = {
        int(x["v"]): set((x.get("xt_texts") or {}).keys())
        for x in (g.get("xt_verses") or [])
        if isinstance(x, dict) and "v" in x
    }
    clean_divs = []
    for d in (out.get("divergence_notes") or []):
        if not isinstance(d, dict):
            continue
        dv = d.get("v")
        if not isinstance(dv, int) or dv not in xt_map:
            continue
        valid_tr = xt_map[dv]
        clean_r = []
        for r in (d.get("readings") or []):
            if not isinstance(r, dict):
                continue
            trs = r.get("trans") or []
            if isinstance(trs, str):
                trs = [trs]
            trs = [t for t in trs if t in valid_tr]
            if trs:
                rr = dict(r)
                rr["trans"] = trs
                clean_r.append(rr)
        if len(clean_r) >= 2:
            dd = dict(d)
            dd["readings"] = clean_r
            clean_divs.append(dd)
    out["divergence_notes"] = clean_divs

    return out


def _sanitize_source_quotes(obj: Any, *, key: str = "") -> Any:
    """Replace interior ASCII double-quotes inside source EN prose with single quotes so local models
    (especially Qwen) never copy unescaped ASCII `"` into localized JSON strings.
    """
    if key == "rendering":
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_source_quotes(v, key=k) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_source_quotes(v, key=key) for v in obj]
    if isinstance(obj, str) and '"' in obj:
        return obj.replace('"', "'")
    return obj


def build_localize_prompt(
    en_oia: dict[str, Any],
    target_bundle: dict[str, Any],
    locale: dict[str, Any],
    *,
    en_bundle: dict[str, Any] | None = None,
) -> str:
    """Build a 100% language-agnostic Layer 1+2 -> Layer 3 localization prompt driven by `locale`."""
    g = target_bundle.get("group") or {}
    ref = g.get("ref") or f"pid={target_bundle.get('passage_id')}"
    lang_code = locale["code"]
    native_name = locale.get("native_name") or lang_code
    bible_name = locale.get("default_bible_name") or f"Target {lang_code} Bible"

    # Dynamic Parallel Scripture Alignment (EN <-> Target Bible): eliminates hardcoded proper-noun tables!
    en_vmap = {
        int(v["v"]): str(v.get("text") or "")
        for v in (((en_bundle or {}).get("group") or {}).get("verses") or [])
        if isinstance(v, dict) and "v" in v
    }
    verse_lines = []
    for v in (g.get("verses") or []):
        vn = int(v["v"])
        t_txt = str(v.get("text") or "")
        e_txt = en_vmap.get(vn)
        if e_txt:
            verse_lines.append(f"- {g.get('c')}:{vn}\n  [EN] {e_txt}\n  [{lang_code}] {t_txt}")
        else:
            verse_lines.append(f"- {g.get('c')}:{vn} {t_txt}")
    verses_txt = "\n".join(verse_lines) or "(none)"

    # Original word -> target span alignment hints (when available in bundle)
    span_hints = []
    seen_st: set[str] = set()
    for vd in (target_bundle.get("verses_detail") or {}).values():
        for w in (vd.get("words") or []):
            st = str(w.get("strong") or "").upper()
            sp = str(w.get("zh_span") or w.get("span") or "").strip()
            lm = str(w.get("lemma") or w.get("surface") or "").strip()
            if st and sp and st not in seen_st:
                seen_st.add(st)
                span_hints.append(f"{lm}({st}) -> {sp}")
    span_txt = ", ".join(span_hints[:35]) or "(use parallel verses above)"

    qs = [q["q"] for q in (g.get("questions") or []) if isinstance(q, dict) and q.get("q")]
    qs_txt = "\n".join(f"{i}. {q}" for i, q in enumerate(qs, 1)) or "(none)"

    xts = g.get("xt_verses") or []
    xt_txt = "\n".join(f"- v{xt['v']}: " + json.dumps(xt.get("xt_texts") or {}, ensure_ascii=False) for xt in xts[:6]) or "(none)"

    guidelines = "\n".join(f"- {rule}" for rule in (locale.get("style_guidelines") or []))
    terms = locale.get("terminology_hints") or {}
    terms_txt = "\n".join(f"- `{k}` -> {v}" for k, v in terms.items()) if terms else "(follow parallel scripture terms above)"

    examples = locale.get("style_examples") or []
    ex_blocks = []
    for ex in examples[:3]:
        ex_blocks.append(
            f"- Source EN: {ex.get('english', '')}\n"
            f"  Avoid stiff literal: {ex.get('bad_literal', '')}\n"
            f"  Preferred native {lang_code}: {ex.get('good_native', '')}"
        )
    ex_txt = "\n".join(ex_blocks) if ex_blocks else "(none)"

    latin_rule = (
        f"- **ZERO English words or Latin transliterations in {lang_code} prose**: replace any English terms, biblical place names, Hebrew/Greek grammar words, or Latin transliterations with idiomatic {native_name} or the original Hebrew/Greek script glyph from `glossary`.\n"
        f"- **ZERO unescaped ASCII double-quotes inside prose**: NEVER put straight ASCII `\"` inside {native_name} sentences — always use native quotation marks (e.g. `「」` / `『』`) or single quotes `'` so JSON syntax never breaks.\n"
        f"- **Consistent formal written register**: keep {native_name} consistently scholarly and publication-grade throughout ALL fields (e.g. for `zh-HK`, NEVER mix colloquial Cantonese particles like `嘅`, `點樣`, `啲` into formal Traditional Chinese).\n"
        if locale.get("forbid_latin_prose")
        else f"- **Full localization into {native_name}**: do NOT leave untranslated English clauses; retain original Hebrew/Greek glyphs where cited.\n"
             f"- **JSON quote safety**: NEVER put unescaped ASCII `\"` inside prose strings (use single quotes `'` or typographic quotes).\n"
    )

    return (
        f"You are an expert Biblical exegete and native {native_name} theological editor.\n"
        f"Localize the verified English Gateway OIA JSON below into natural, publication-grade **{native_name} (`{lang_code}`)** OIA JSON.\n\n"
        f"## 1. Parallel Scripture Reference ({ref} — align all quotes, divine names, and proper nouns with {bible_name})\n{verses_txt}\n\n"
        f"## 2. Original Word -> Target Scripture Span Hints\n{span_txt}\n\n"
        f"## 3. Target System Questions (`answers[]` MUST preserve these exact question strings verbatim)\n{qs_txt}\n\n"
        f"## 4. Target Translation Divergences (`xt_verses` — IMPORTANT: when `xt_verses` is non-empty and the source EN OIA has `divergence_notes`, you MUST actively rewrite `divergence_notes` using ONLY the target `v` numbers, verbatim target `rendering` substrings, and target translation codes shown below such as `cut`/`cnv`/`rcuv`/`ccb`/`lxx` — NEVER copy English-only codes like `esv`/`web`/`asv` unless they appear below!)\n{xt_txt}\n\n"
        f"## 5. Terminology Guidance (`{lang_code}`)\n{terms_txt}\n\n"
        f"## 6. Style Examples (Anti-Translationese)\n{ex_txt}\n\n"
        f"## 7. Non-Negotiable Rules\n"
        f"- **Zero structural changes**: keep ALL top-level keys present in the source JSON (`meta`, `segments`, `observations`, `layer_notes`, `theses`, `answers`, `tensions`, `applications`, `insight`, `hashtags`, `allusion_notes`, `divergence_notes`, `glossary`) and preserve every `b/c/v`, `strong`, `orig` Hebrew/Greek token, enum ID (`kind`, `basis`, `tradition`, `principle_type`, `slug`, `source`), `segments` range, and item count.\n"
        f"{latin_rule}"
        f"- **Title**: {locale.get('max_title_hint', 'concise scholarly title')}; NEVER append chapter/verse numbers.\n"
        f"- **Insight (`insight`)**: when present in the source JSON, translate both `headline` and `body` into vivid, concrete, everyday {native_name} that delivers the exact counterintuitive punchline — NEVER use stiff academic translationese (e.g., NO 「本體論」「認識論」「身體解剖」「類型學」「社會病理學」「縱向與橫向」) and NEVER copy romanized transliterations like `hebel`/`chesed` (render into pure {native_name} or use an exact Hebrew/Greek glyph already in `glossary`).\n"
        f"- **Hashtags (`hashtags`)**: when present, preserve every `slug` and `source` verbatim; translate `label` (2-6 crisp natural {native_name} words) and `why` into natural {native_name}.\n"
        f"- **Preserve exegetical depth**: keep every original-language insight and competing theological reading in full (`tensions[].positions[].reading` >= {locale.get('min_tension_chars', 30)} chars).\n"
        f"- **Applications**: open-ended reflective questions ending with `{locale.get('question_mark', '?')}`, zero imperative preaching.\n"
        f"{guidelines}\n"
        f"- **Output ONLY one compact valid JSON object** (single-line or minimal whitespace, no indentation bloat, no markdown fences, no commentary).\n\n"
        f"## 8. Verified English Gateway OIA JSON to Localize\n"
        + json.dumps(_sanitize_source_quotes(strip_api_labels(en_oia)), ensure_ascii=False)
    )


def backfill_missing_sections(
    loc_obj: dict[str, Any],
    en_oia: dict[str, Any],
    target_bundle: dict[str, Any],
    locale: dict[str, Any],
    *,
    llm_call: Callable[[list[dict[str, str]]], str],
) -> list[str]:
    """If an LLM dropped any required top-level section (e.g. `theses`) or wiped `divergence_notes`
    when target `xt_verses` are available, translate/rebuild ONLY missing keys and merge.
    """
    req_keys = ("meta", "segments", "observations", "layer_notes", "theses", "answers", "tensions", "applications", "insight", "hashtags", "glossary")
    missing = {}
    for k in req_keys:
        ev = en_oia.get(k)
        lv = loc_obj.get(k)
        if ev and (lv is None or (isinstance(lv, (list, dict)) and len(lv) == 0)):
            missing[k] = ev
    g = target_bundle.get("group") or {}
    xts = g.get("xt_verses") or []
    if en_oia.get("divergence_notes") and xts and not (loc_obj.get("divergence_notes") or []):
        missing["divergence_notes"] = en_oia["divergence_notes"]
    if not missing:
        return []
    ref = g.get("ref") or f"pid={target_bundle.get('passage_id')}"
    lang_code = locale["code"]
    native_name = locale.get("native_name") or lang_code
    xt_hint = ""
    if "divergence_notes" in missing and xts:
        xt_lines = "\n".join(f"- v{xt['v']}: " + json.dumps(xt.get("xt_texts") or {}, ensure_ascii=False) for xt in xts[:6])
        xt_hint = (
            "\nFor `divergence_notes`, you MUST use ONLY the target `v` numbers, verbatim `rendering` substrings, "
            f"and translation codes from these target `xt_verses` (NEVER use English-only codes not listed here):\n{xt_lines}\n"
        )
    prompt = (
        f"Your previous {native_name} (`{lang_code}`) localization of {ref} omitted these top-level keys: {list(missing.keys())}.\n"
        f"Translate ONLY these missing keys into pure, idiomatic {native_name} (preserving all `b/c/v`, `strong`, `orig` glyphs, and item counts; zero untranslated English words)."
        f"{xt_hint}\n"
        "Output ONLY one valid JSON object containing those exact top-level keys:\n"
        + json.dumps(missing, ensure_ascii=False)
    )
    raw_sub = llm_call([
        {"role": "system", "content": f"Translate the missing OIA JSON sections into pure {native_name} ({lang_code}). Output ONLY one valid JSON object."},
        {"role": "user", "content": prompt},
    ])
    sub_obj, _ = extract_json_object(raw_sub)
    filled: list[str] = []
    if isinstance(sub_obj, dict):
        for k in missing:
            if sub_obj.get(k):
                loc_obj[k] = sub_obj[k]
                filled.append(k)
    return filled


def localize_oia_single(
    en_oia: dict[str, Any],
    target_bundle: dict[str, Any],
    *,
    lang: str = "zh-HK",
    en_bundle: dict[str, Any] | None = None,
    kal_hits: list[dict[str, Any]] | None = None,
    llm_call: Callable[[list[dict[str, str]]], str] | None = None,
    locales_dir: str | None = None,
    max_repairs: int = 2,
    label: str = "single",
) -> dict[str, Any]:
    """Localize verified English Gateway OIA -> target language OIA on one model endpoint with 5-gate verification."""
    t0 = time.time()
    caller = llm_call or default_llm_call
    locale = load_locale_pack(lang, locales_dir=locales_dir)
    bundle_chk = dict(target_bundle)
    if kal_hits:
        bundle_chk["kal_hits"] = kal_hits

    user_prompt = build_localize_prompt(en_oia, target_bundle, locale, en_bundle=en_bundle)
    messages = [
        {
            "role": "system",
            "content": (
                f"You are a precise Biblical exegesis localizer producing strictly valid JSON in "
                f"{locale.get('native_name', lang)} ({lang}). Output ONLY one valid JSON object."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]

    def _postprocess(obj: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
        obj = lock_structure_from_en(obj, en_oia, target_bundle, locale)
        filled = backfill_missing_sections(obj, en_oia, target_bundle, locale, llm_call=caller)
        if filled:
            obj = lock_structure_from_en(obj, en_oia, target_bundle, locale)
        obj = apply_locale_cleanups(obj, locale)
        af = autofill_missing_glossary(obj, bundle_chk, lang=lang)
        prune_excess_uncited_glossary(obj, bundle=bundle_chk)
        rep = check_oia_json(obj, bundle_chk, lang=lang, strict_all_questions=True, require_glossary_coverage=True)
        purity_errs = check_locale_purity(obj, locale)
        if purity_errs:
            rep["passed"] = False
            rep["errors"] = list(rep.get("errors") or []) + purity_errs[:12]
            rep["error_count"] = len(rep["errors"])
        return obj, rep, af

    oia_schema = build_oia_json_schema(
        include_insight=bool(en_oia.get("insight")),
        include_hashtags=bool(en_oia.get("hashtags")),
    )
    raw = _call_llm(caller, messages, json_schema=oia_schema)
    parsed, parse_err = extract_json_object(raw)
    autofilled: list[str] = []

    if isinstance(parsed, dict):
        parsed, report, af0 = _postprocess(parsed)
        autofilled.extend(af0)
    else:
        report = {"passed": False, "error_count": 1, "errors": [f"JSON parse failed: {parse_err}"], "parsed": None}

    best_parsed, best_report = parsed, report
    repaired = False
    last_raw = raw
    for rep_round in range(max_repairs):
        if best_report["passed"]:
            break
        repaired = True
        errs_txt = "\n".join(f"- {e}" for e in (best_report.get("errors") or [])[:12])
        wl_hint = build_repair_whitelist_hint(bundle_chk)
        repair_msg = (
            f"Your {locale.get('native_name', lang)} (`{lang}`) OIA JSON failed verification (repair round {rep_round + 1}). "
            f"Fix every issue below and output the complete single valid JSON object:\n{errs_txt}\n\n"
            "Strict reminders:\n"
            "- Preserve ALL top-level keys present in the source JSON (never drop `theses`, `observations`, `tensions`, `applications`, or `insight`).\n"
            "- Do NOT leave untranslated English words, grammar terms, or Latin transliterations (like `hebel`, `chesed`) in non-Latin prose; keep `insight` concrete and free of stiff academic jargon.\n"
            "- Never alter `b/c/v` coordinates, Strong's IDs, or verified Hebrew/Greek tokens.\n"
            f"{wl_hint}\n"
            "Output ONLY the corrected single valid JSON object."
        )
        cur_msgs = [
            messages[0],
            messages[1],
            {"role": "assistant", "content": (json.dumps(best_parsed, ensure_ascii=False) if isinstance(best_parsed, dict) else last_raw)[:14000]},
            {"role": "user", "content": repair_msg},
        ]
        raw_next = _call_llm(caller, cur_msgs, json_schema=oia_schema)
        last_raw = raw_next
        parsed_next, parse_err_next = extract_json_object(raw_next)
        if isinstance(parsed_next, dict):
            parsed_next, report_next, af_next = _postprocess(parsed_next)
            autofilled.extend(af_next)
            # Keep strictly best candidate (never overwrite a lower-error result with a regression!)
            if (
                best_parsed is None
                or report_next.get("passed")
                or int(report_next.get("error_count") or 999) <= int(best_report.get("error_count") or 999)
            ):
                best_parsed, best_report = parsed_next, report_next
        elif best_parsed is None:
            best_report = {"passed": False, "error_count": 1, "errors": [f"Repair JSON parse failed: {parse_err_next}"], "parsed": None}

    parsed, report = best_parsed, best_report

    return {
        "label": label,
        "lang": lang,
        "passed": bool(report.get("passed")),
        "error_count": int(report.get("error_count") or 0),
        "errors": report.get("errors") or [],
        "repaired": repaired,
        "autofilled_glossary": autofilled,
        "elapsed_s": round(time.time() - t0, 1),
        "parsed": parsed,
    }


def _compact_for_judge(oia: dict[str, Any]) -> dict[str, Any]:
    """Extract the prose-bearing fields (including `insight`) for fast, focused anonymized pairwise evaluation."""
    out: dict[str, Any] = {
        "meta": oia.get("meta"),
        "layer_notes": oia.get("layer_notes"),
        "observations": [x.get("point") for x in (oia.get("observations") or []) if isinstance(x, dict)],
        "theses": [x.get("claim") for x in (oia.get("theses") or []) if isinstance(x, dict)],
        "tensions": [
            {"issue": t.get("issue"), "readings": [p.get("reading") for p in (t.get("positions") or []) if isinstance(p, dict)]}
            for t in (oia.get("tensions") or []) if isinstance(t, dict)
        ],
        "applications": [
            {"for_whom": a.get("for_whom"), "question": a.get("question")}
            for a in (oia.get("applications") or []) if isinstance(a, dict)
        ],
        "glossary": [(g.get("orig"), g.get("zh")) for g in (oia.get("glossary") or [])[:8] if isinstance(g, dict)],
    }
    if oia.get("insight"):
        ins = oia["insight"]
        out["insight"] = (
            {"headline": ins.get("headline"), "body": ins.get("body")}
            if isinstance(ins, dict) else ins
        )
    return out


def judge_localized_pair(
    en_oia: dict[str, Any],
    cand_host: dict[str, Any],
    cand_peer: dict[str, Any],
    target_bundle: dict[str, Any],
    locale: dict[str, Any],
    *,
    judge_call: Callable[..., str],
    rng: random.Random | None = None,
) -> tuple[str, str]:
    """Anonymized pairwise bilingual judge (never rewrites). Returns (winner 'host'|'peer', reason)."""
    r = rng or random.Random()
    swap = r.choice([False, True])
    cand_a = cand_peer if swap else cand_host
    cand_b = cand_host if swap else cand_peer
    map_slot = {"A": "peer" if swap else "host", "B": "host" if swap else "peer"}

    g = target_bundle.get("group") or {}
    verses_snip = "\n".join(f"- {g.get('c')}:{v['v']} {v['text']}" for v in (g.get("verses") or [])[:12])
    lang_code = locale["code"]
    native_name = locale.get("native_name") or lang_code

    prompt = (
        f"You are a blind bilingual Biblical exegesis judge comparing two already-verified {native_name} (`{lang_code}`) "
        f"localizations (Candidate A vs Candidate B) of the same English OIA study.\n"
        "Both candidates already passed all structural and citation checks. Choose the BETTER localization strictly on:\n"
        "1. **Exegetical Fidelity & Accuracy**: preserves exact theological polarity, original-language nuances, and balanced multi-tradition arguments (HEAVILY PENALIZE any reversed meaning or dropped nuance).\n"
        "2. **Scripture-Register Alignment & Formal Consistency**: aligns wording, divine names, and biblical terms naturally with the target Bible verses below (e.g., authentic Chinese Union Version terms), maintaining a consistent formal written register (PENALIZE mixing colloquial particles like `嘅`/`點樣` into formal prose).\n"
        "3. **Insight Punch & Vivid Plain Language**: compare `insight` (when present) and prose clarity — REWARD vivid, concrete, everyday language that delivers the counterintuitive exegetical punchline; **HEAVILY PENALIZE pretentious academic jargon** (such as `本體論`, `認識論`, `身體解剖`, `類型學`, `社會病理學`, `縱向與橫向`, `ontological`, `epistemic`, `somatic`). Do NOT reward fancy philosophy buzzwords!\n"
        f"4. **Native Fluency**: reads like a gifted native {native_name} Bible teacher, free of awkward English syntax calques or untranslated Latin terms.\n\n"
        f"## Target Scripture ({g.get('ref', '')})\n{verses_snip}\n\n"
        "## Source English OIA (compact)\n" + json.dumps(_compact_for_judge(en_oia), ensure_ascii=False) + "\n\n"
        "## Candidate A\n" + json.dumps(_compact_for_judge(cand_a), ensure_ascii=False) + "\n\n"
        "## Candidate B\n" + json.dumps(_compact_for_judge(cand_b), ensure_ascii=False) + "\n\n"
        'Output ONLY one JSON object: {"winner": "A" or "B", "reason": "one concise sentence explaining why"}'
    )
    try:
        raw = _call_llm(
            judge_call,
            [
                {"role": "system", "content": "You are an impartial blind judge. Output ONLY valid JSON: {\"winner\": \"A\" or \"B\", \"reason\": \"...\"}."},
                {"role": "user", "content": prompt},
            ],
            json_schema=JUDGE_JSON_SCHEMA,
        )
        obj, _ = extract_json_object(raw)
        if isinstance(obj, dict):
            w = str(obj.get("winner") or "").strip().upper()
            if w in ("A", "B"):
                return map_slot[w], str(obj.get("reason") or "").strip()[:240]
    except Exception as exc:
        return "host", f"judge_fallback_host: {exc!r}"[:200]
    return "host", "judge_parse_fallback_host"


def localize_oia_ensemble(
    en_oia: dict[str, Any],
    target_bundle: dict[str, Any],
    *,
    lang: str = "zh-HK",
    en_bundle: dict[str, Any] | None = None,
    kal_hits: list[dict[str, Any]] | None = None,
    host_call: Callable[[list[dict[str, str]]], str],
    peer_call: Callable[[list[dict[str, str]]], str] | None = None,
    judge_call: Callable[[list[dict[str, str]]], str] | None = None,
    locales_dir: str | None = None,
    max_repairs: int = 1,
) -> dict[str, Any]:
    """Dual-Machine Parallel Ensemble Localization (Layer 2 EN -> Layer 3 <lang>).

    Runs Host & Peer concurrently -> deterministic 5-gate filter first -> anonymized pairwise judge on ties.
    Falls back cleanly to single-machine Host if `peer_call` is None or raises an error.
    """
    t0 = time.time()
    locale = load_locale_pack(lang, locales_dir=locales_dir)

    if peer_call is None:
        res = localize_oia_single(
            en_oia, target_bundle, lang=lang, en_bundle=en_bundle, kal_hits=kal_hits,
            llm_call=host_call, locales_dir=locales_dir, max_repairs=max(2, max_repairs), label="host",
        )
        res["ensemble"] = {"mode": "single_host", "winner": "host", "decision": "peer_disabled"}
        return res

    def _run_side(side: str, caller: Callable[[list[dict[str, str]]], str]) -> dict[str, Any]:
        try:
            return localize_oia_single(
                en_oia, target_bundle, lang=lang, en_bundle=en_bundle, kal_hits=kal_hits,
                llm_call=caller, locales_dir=locales_dir, max_repairs=0, label=side,
            )
        except Exception as exc:
            return {
                "label": side, "lang": lang, "passed": False, "error_count": 99,
                "errors": [f"{side}_exception: {exc!r}"], "repaired": False,
                "autofilled_glossary": [], "elapsed_s": round(time.time() - t0, 1), "parsed": None,
            }

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_host = pool.submit(_run_side, "host", host_call)
        f_peer = pool.submit(_run_side, "peer", peer_call)
        r_host = f_host.result()
        r_peer = f_peer.result()

    # If neither passed pass-1 and repairs are allowed, repair only the closer candidate (avoids doubling latency when either side already passed!)
    h_ok = r_host["passed"] and isinstance(r_host.get("parsed"), dict)
    p_ok = r_peer["passed"] and isinstance(r_peer.get("parsed"), dict)
    if not h_ok and not p_ok and max_repairs > 0:
        pick_peer_rep = isinstance(r_peer.get("parsed"), dict) and (
            not isinstance(r_host.get("parsed"), dict) or r_peer["error_count"] < r_host["error_count"]
        )
        if pick_peer_rep:
            r_peer = _run_side("peer", peer_call) if r_peer.get("parsed") is None else localize_oia_single(
                en_oia, target_bundle, lang=lang, en_bundle=en_bundle, kal_hits=kal_hits,
                llm_call=peer_call, locales_dir=locales_dir, max_repairs=max_repairs, label="peer",
            )
            p_ok = r_peer["passed"] and isinstance(r_peer.get("parsed"), dict)
        else:
            r_host = localize_oia_single(
                en_oia, target_bundle, lang=lang, en_bundle=en_bundle, kal_hits=kal_hits,
                llm_call=host_call, locales_dir=locales_dir, max_repairs=max_repairs, label="host",
            )
            h_ok = r_host["passed"] and isinstance(r_host.get("parsed"), dict)

    if h_ok and not p_ok:
        winner_side, decision, reason = "host", "gate_only_host", f"peer failed ({r_peer['error_count']} errs)"
        win_res = r_host
    elif p_ok and not h_ok:
        winner_side, decision, reason = "peer", "gate_only_peer", f"host failed ({r_host['error_count']} errs)"
        win_res = r_peer
    elif h_ok and p_ok:
        j_caller = judge_call or host_call
        winner_side, reason = judge_localized_pair(
            en_oia, r_host["parsed"], r_peer["parsed"], target_bundle, locale, judge_call=j_caller
        )
        decision = f"judge_{winner_side}"
        win_res = r_host if winner_side == "host" else r_peer
    else:
        # Neither passed: pick candidate with valid dict and fewest errors
        h_valid = isinstance(r_host.get("parsed"), dict)
        p_valid = isinstance(r_peer.get("parsed"), dict)
        if p_valid and (not h_valid or r_peer["error_count"] < r_host["error_count"]):
            winner_side, decision, reason = "peer", "both_failed_pick_peer", "peer had fewer errors"
            win_res = r_peer
        else:
            winner_side, decision, reason = "host", "both_failed_pick_host", "host had fewer errors"
            win_res = r_host

    out = dict(win_res)
    out["elapsed_s"] = round(time.time() - t0, 1)
    out["ensemble"] = {
        "mode": "parallel_ensemble",
        "winner": winner_side,
        "decision": decision,
        "reason": reason,
        "host": {
            "passed": r_host["passed"], "error_count": r_host["error_count"],
            "elapsed_s": r_host["elapsed_s"], "repaired": r_host["repaired"],
            "errors": (r_host.get("errors") or [])[:5],
        },
        "peer": {
            "passed": r_peer["passed"], "error_count": r_peer["error_count"],
            "elapsed_s": r_peer["elapsed_s"], "repaired": r_peer["repaired"],
            "errors": (r_peer.get("errors") or [])[:5],
        },
    }
    return out


# Backward-compatible convenience alias
def translate_en_oia_to_zh(
    en_oia: dict[str, Any],
    zh_bundle: dict[str, Any],
    *,
    en_bundle: dict[str, Any] | None = None,
    kal_hits: list[dict[str, Any]] | None = None,
    llm_call: Callable[[list[dict[str, str]]], str] | None = None,
) -> dict[str, Any]:
    return localize_oia_single(
        en_oia, zh_bundle, lang="zh-HK", en_bundle=en_bundle, kal_hits=kal_hits, llm_call=llm_call
    )
