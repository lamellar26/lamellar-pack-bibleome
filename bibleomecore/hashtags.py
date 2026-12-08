"""Native N-language situation-hashtag vocabulary, normalizer, and deterministic localizer (Project 159 / BH0).

Design principles:
- Language-agnostic English kebab-case `slug` is the single source of truth across ALL languages.
- Canonical vocabulary (`data/hashtag_vocab.json`) stores `labels: {lang: label}` (NEVER hardcoded `_en`/`_zh` columns).
- Adding a new language N only requires adding `labels[lang]` entries (or letting Stage 2 localize open tags) with ZERO schema change.
- Generic Sunday-school fluff (`god`, `bible`, `faith`, `love`, `obedience`, ...) is hard-blacklisted so every hashtag
  genuinely sharpens real-life situation & insight discovery.
"""

from __future__ import annotations

from functools import lru_cache
import json
import os
import re
from typing import Any

from .lang_profiles import ZH_SIMPLIFIED_STRICT, get_profile

VALID_HASHTAG_SOURCES: frozenset[str] = frozenset({"application", "insight", "both"})

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")
_CJK_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
_MIN_TAGS = 2
_MAX_TAGS = 5
_MAX_OPEN_TAGS = 2


def _default_vocab_path() -> str:
    return os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "hashtag_vocab.json")
    )


@lru_cache(maxsize=4)
def load_hashtag_vocab(path: str | None = None) -> dict[str, Any]:
    """Load and index canonical N-language hashtag vocabulary."""
    vp = path or _default_vocab_path()
    with open(vp, encoding="utf-8") as f:
        raw = json.load(f)

    tags_by_slug: dict[str, dict[str, Any]] = {}
    alias_to_slug: dict[str, str] = {}
    label_to_slug: dict[str, str] = {}
    categories = raw.get("categories") or {}

    for item in raw.get("tags") or []:
        slug = normalize_slug(item.get("slug", ""))
        if not slug:
            continue
        rec = {
            "slug": slug,
            "category": str(item.get("category") or "general"),
            "labels": dict(item.get("labels") or {}),
            "aliases": [normalize_slug(a) for a in (item.get("aliases") or []) if normalize_slug(a)],
            "is_canonical": True,
        }
        tags_by_slug[slug] = rec
        alias_to_slug[slug] = slug
        for a in rec["aliases"]:
            alias_to_slug.setdefault(a, slug)
        for lbl in rec["labels"].values():
            norm_lbl = str(lbl).strip().lower()
            if norm_lbl:
                label_to_slug.setdefault(norm_lbl, slug)

    blacklist = frozenset(normalize_slug(w) for w in (raw.get("blacklist") or []) if normalize_slug(w))
    return {
        "version": raw.get("version", "1.0.0"),
        "categories": categories,
        "tags_by_slug": tags_by_slug,
        "alias_to_slug": alias_to_slug,
        "label_to_slug": label_to_slug,
        "blacklist": blacklist,
    }


def normalize_slug(raw: str) -> str:
    """Normalize any hashtag/slug string into lowercase ASCII kebab-case without leading '#'."""
    s = str(raw or "").strip().lstrip("#").lower()
    s = s.replace("'", "").replace("’", "")
    s = _SLUG_CLEAN_RE.sub("-", s).strip("-")
    return s[:48].strip("-")


def resolve_slug(raw: str, *, vocab: dict[str, Any] | None = None) -> tuple[str, bool]:
    """Resolve raw tag/alias/label to `(canonical_or_normalized_slug, is_canonical)`."""
    vb = vocab or load_hashtag_vocab()
    text = str(raw or "").strip().lstrip("#")
    if not text:
        return "", False
    # Exact localized label lookup (works for any language in labels[lang])
    lbl_hit = vb["label_to_slug"].get(text.lower())
    if lbl_hit:
        return lbl_hit, True
    slug = normalize_slug(text)
    if not slug:
        return "", False
    hit = vb["alias_to_slug"].get(slug)
    if hit:
        return hit, True
    return slug, False


def is_blacklisted_slug(slug: str, *, vocab: dict[str, Any] | None = None) -> bool:
    vb = vocab or load_hashtag_vocab()
    s = normalize_slug(slug)
    return (not s) or (s in vb["blacklist"])


def get_hashtag_label(
    slug: str,
    lang: str = "en",
    *,
    fallback: str = "en",
    vocab: dict[str, Any] | None = None,
) -> str:
    """Deterministically return the localized label for a canonical slug with N-language fallback."""
    vb = vocab or load_hashtag_vocab()
    canon, is_canon = resolve_slug(slug, vocab=vb)
    if is_canon:
        labels = vb["tags_by_slug"][canon].get("labels") or {}
        if lang in labels and labels[lang]:
            return str(labels[lang])
        # Try language prefix fallback (e.g., zh-TW -> zh-HK, en-US -> en)
        prefix = str(lang or "").split("-")[0].lower()
        for k, v in labels.items():
            if k.split("-")[0].lower() == prefix and v:
                return str(v)
        if fallback in labels and labels[fallback]:
            return str(labels[fallback])
        for v in labels.values():
            if v:
                return str(v)
    # Open tag fallback: Title Case from kebab-case slug
    return " ".join(w.capitalize() for w in (canon or normalize_slug(slug)).split("-") if w)


def get_category_label(category: str, lang: str = "en", *, vocab: dict[str, Any] | None = None) -> str:
    vb = vocab or load_hashtag_vocab()
    cat = (vb.get("categories") or {}).get(category) or {}
    labels = cat.get("labels") or {}
    if lang in labels and labels[lang]:
        return str(labels[lang])
    prefix = str(lang or "").split("-")[0].lower()
    for k, v in labels.items():
        if k.split("-")[0].lower() == prefix and v:
            return str(v)
    return str(labels.get("en") or category)


def normalize_hashtags_list(
    items: Any,
    *,
    lang: str = "en",
    drop_blacklisted: bool = True,
    max_items: int = _MAX_TAGS,
    vocab: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Normalize, resolve aliases, deduplicate, and attach deterministic labels for a hashtag list."""
    if not isinstance(items, list):
        return []
    vb = vocab or load_hashtag_vocab()
    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    for raw_item in items:
        if isinstance(raw_item, str):
            raw_slug = raw_item
            source = "both"
            why = ""
            provided_label = ""
        elif isinstance(raw_item, dict):
            raw_slug = str(raw_item.get("slug") or raw_item.get("tag") or raw_item.get("label") or "")
            source = str(raw_item.get("source") or "both").strip().lower()
            why = str(raw_item.get("why") or "").strip()
            provided_label = str(raw_item.get("label") or "").strip().lstrip("#")
        else:
            continue

        slug, is_canon = resolve_slug(raw_slug, vocab=vb)
        if not slug and provided_label:
            slug, is_canon = resolve_slug(provided_label, vocab=vb)
        if not slug or slug in seen:
            continue
        if drop_blacklisted and is_blacklisted_slug(slug, vocab=vb):
            continue
        if source not in VALID_HASHTAG_SOURCES:
            source = "both"

        if is_canon:
            label = get_hashtag_label(slug, lang=lang, fallback="en", vocab=vb)
            category = vb["tags_by_slug"][slug]["category"]
        else:
            # Open tag: keep provided localized label if present, else title-cased slug
            label = provided_label if provided_label else get_hashtag_label(slug, lang=lang, fallback="en", vocab=vb)
            category = "open"

        seen.add(slug)
        out.append({
            "slug": slug,
            "label": label,
            "category": category,
            "is_canonical": is_canon,
            "source": source,
            "why": why,
        })
        if len(out) >= max_items:
            break
    return out


def localize_hashtags_deterministic(
    en_hashtags: list[dict[str, Any]] | None,
    loc_hashtags: list[dict[str, Any]] | None,
    *,
    lang: str,
    vocab: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically align localized Stage 2 hashtags with verified English Stage 1.5 slugs.

    - Canonical slugs ALWAYS use `vocab.labels[lang]` (0 LLM drift, 0 hallucination).
    - Open slugs keep the exact verified English `slug` while preserving the Stage 2 localized `label` and `why`.
    """
    vb = vocab or load_hashtag_vocab()
    en_norm = normalize_hashtags_list(en_hashtags or [], lang="en", drop_blacklisted=True, vocab=vb)
    if not en_norm:
        return normalize_hashtags_list(loc_hashtags or [], lang=lang, drop_blacklisted=True, vocab=vb)

    loc_by_slug: dict[str, dict[str, Any]] = {}
    loc_list = loc_hashtags if isinstance(loc_hashtags, list) else []
    for item in loc_list:
        if isinstance(item, dict):
            s, _ = resolve_slug(str(item.get("slug") or item.get("tag") or ""), vocab=vb)
            if s:
                loc_by_slug[s] = item

    aligned: list[dict[str, Any]] = []
    for idx, eh in enumerate(en_norm):
        slug = eh["slug"]
        is_canon = eh["is_canonical"]
        lh = loc_by_slug.get(slug)
        if lh is None and idx < len(loc_list) and isinstance(loc_list[idx], dict):
            lh = loc_list[idx]

        # Canonical tag -> deterministic dictionary lookup for target language (with graceful fallback)
        if is_canon:
            has_lang_label = bool(
                (vb["tags_by_slug"][slug].get("labels") or {}).get(lang)
            )
            if has_lang_label:
                label = get_hashtag_label(slug, lang=lang, fallback="en", vocab=vb)
            elif isinstance(lh, dict) and str(lh.get("label") or "").strip():
                label = str(lh["label"]).strip().lstrip("#")
            else:
                label = get_hashtag_label(slug, lang=lang, fallback="en", vocab=vb)
            category = vb["tags_by_slug"][slug]["category"]
        else:
            label = (
                str(lh.get("label") or "").strip().lstrip("#")
                if isinstance(lh, dict) and str(lh.get("label") or "").strip()
                else eh["label"]
            )
            category = "open"

        why = (
            str(lh.get("why") or "").strip()
            if isinstance(lh, dict) and str(lh.get("why") or "").strip()
            else eh["why"]
        )
        aligned.append({
            "slug": slug,
            "label": label,
            "category": category,
            "is_canonical": is_canon,
            "source": eh["source"],
            "why": why,
        })
    return aligned


def format_hashtag_vocab_for_prompt(*, vocab: dict[str, Any] | None = None) -> str:
    """Compact grouped slug reference for Stage 1.5 / Grok prompts (~380 tokens)."""
    vb = vocab or load_hashtag_vocab()
    by_cat: dict[str, list[str]] = {}
    for slug, rec in vb["tags_by_slug"].items():
        by_cat.setdefault(rec["category"], []).append(slug)
    lines = ["Canonical situation slugs (prefer these; up to 2 concise kebab-case open slugs allowed if genuinely distinct):"]
    for cat, slugs in by_cat.items():
        cat_lbl = get_category_label(cat, "en", vocab=vb)
        lines.append(f"- {cat_lbl}: {', '.join(slugs)}")
    lines.append(
        "FORBIDDEN generic fluff tags (NEVER use): god, jesus, bible, faith, love, hope, peace, grace, "
        "mercy, sin, salvation, obedience, trust, prayer, worship, christian, church, gospel, truth, wisdom."
    )
    return "\n".join(lines)


def validate_hashtags(
    items: Any,
    *,
    lang: str = "en",
    require: bool = False,
    vocab: dict[str, Any] | None = None,
) -> list[str]:
    """Deterministic hard gate for `hashtags` (N-language aware; backward-compatible when `require=False`)."""
    if items is None:
        if require:
            return ["缺少頂層欄位 `hashtags`（須為 2–5 個具體人生處境／洞見標籤陣列）"]
        return []
    if not isinstance(items, list):
        return ["hashtags 必須係陣列（每項含 slug、source、why）"]

    vb = vocab or load_hashtag_vocab()
    errs: list[str] = []
    if not (_MIN_TAGS <= len(items) <= _MAX_TAGS):
        errs.append(f"hashtags 數量不合規（目前 {len(items)} 個，須為 {_MIN_TAGS}–{_MAX_TAGS} 個具體處境標籤）")

    seen: set[str] = set()
    open_cnt = 0
    prof = get_profile(lang)
    is_en = str(lang).lower().startswith("en")
    is_trad_zh = str(lang).lower() in ("zh-hk", "zh-tw")

    for idx, it in enumerate(items):
        if not isinstance(it, dict):
            errs.append(f"hashtags[{idx}] 必須為物件（含 slug, source, why）")
            continue
        raw_slug = str(it.get("slug") or "").strip()
        slug, is_canon = resolve_slug(raw_slug, vocab=vb)
        if not slug or len(slug) < 3:
            errs.append(f"hashtags[{idx}].slug 無效或過短（{raw_slug!r}，須為小寫英文 kebab-case）")
            continue
        if is_blacklisted_slug(slug, vocab=vb):
            errs.append(f"hashtags[{idx}].slug「{slug}」屬過於空泛嘅萬能詞，請改用具體人生處境／張力標籤")
            continue
        if slug in seen:
            errs.append(f"hashtags[{idx}].slug「{slug}」重複，請去重")
            continue
        seen.add(slug)
        if not is_canon:
            open_cnt += 1

        src = str(it.get("source") or "").strip().lower()
        if src not in VALID_HASHTAG_SOURCES:
            errs.append(f"hashtags[{idx}].source「{src}」非法（僅容許 application / insight / both）")

        why = str(it.get("why") or "").strip()
        if len(why) < (12 if is_en else 6):
            errs.append(f"hashtags[{idx}].why 過短或為空（須簡潔說明同本段應用或洞見嘅具體關聯）")

        lbl = str(it.get("label") or "").strip()
        if is_en:
            if _CJK_RE.search(why) or _CJK_RE.search(lbl) or _CJK_RE.search(raw_slug):
                errs.append(f"hashtags[{idx}] 英文輸出含非法 CJK 字元")
        elif is_trad_zh:
            bad_s = [ch for ch in (lbl + why) if ch in ZH_SIMPLIFIED_STRICT]
            if bad_s:
                errs.append(f"hashtags[{idx}] 含簡體字「{''.join(dict.fromkeys(bad_s))}」，必須使用繁體中文（{prof.code}）")

    if open_cnt > _MAX_OPEN_TAGS:
        errs.append(f"hashtags 開放自訂標籤過多（{open_cnt} 個，最多 {_MAX_OPEN_TAGS} 個；請優先選用標準處境詞表 slug）")

    return errs
