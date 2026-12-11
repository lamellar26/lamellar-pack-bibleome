"""Controlled vocabularies matching Bibleome production schema (prompt_ver 8)."""

TRADITIONS = {
    "reformed":        {"zh-HK": "改革宗", "en": "Reformed"},
    "arminian":        {"zh-HK": "亞米念主義", "en": "Arminian"},
    "lutheran":        {"zh-HK": "信義宗", "en": "Lutheran"},
    "catholic":        {"zh-HK": "天主教", "en": "Roman Catholic"},
    "orthodox":        {"zh-HK": "東正教", "en": "Eastern Orthodox"},
    "anabaptist":      {"zh-HK": "重浸派／和平教會", "en": "Anabaptist"},
    "dispensational":  {"zh-HK": "時代論", "en": "Dispensational"},
    "covenant":        {"zh-HK": "聖約神學", "en": "Covenant theology"},
    "pentecostal":     {"zh-HK": "五旬宗／靈恩", "en": "Pentecostal / Charismatic"},
    "patristic":       {"zh-HK": "早期教父", "en": "Patristic"},
    "jewish":          {"zh-HK": "猶太釋經傳統", "en": "Jewish interpretation"},
    "critical":        {"zh-HK": "歷史批判學界", "en": "Historical-critical scholarship"},
    "evangelical":     {"zh-HK": "福音派主流", "en": "Mainstream evangelical"},
    "new_perspective": {"zh-HK": "新保羅觀", "en": "New Perspective on Paul"},
    "wesleyan":        {"zh-HK": "衛斯理宗", "en": "Wesleyan"},
    "other":           {"zh-HK": "其他傳統", "en": "Other"},
}

OBS_KIND = {
    "repeat":    {"zh-HK": "重複", "en": "Repetition"},
    "contrast":  {"zh-HK": "對比", "en": "Contrast"},
    "order":     {"zh-HK": "次序／推進", "en": "Sequence"},
    "actor":     {"zh-HK": "人物動作", "en": "Actors"},
    "place":     {"zh-HK": "地點", "en": "Place"},
    "time":      {"zh-HK": "時間", "en": "Time"},
    "grammar":   {"zh-HK": "語法形態", "en": "Grammar"},
    "structure": {"zh-HK": "結構", "en": "Structure"},
    "quote":     {"zh-HK": "引用舊約", "en": "OT quotation"},
    "omission":      {"zh-HK": "刻意不提", "en": "Notable omission"},
    "voice_silence": {"zh-HK": "語態與沉默", "en": "Voice & Silence"},
    "parallel_diff": {"zh-HK": "平行差異", "en": "Parallel Diff"},
    "lexical_trap":  {"zh-HK": "用詞與譯差", "en": "Lexical & Translation"},
    "macro_frame":   {"zh-HK": "文體與結構", "en": "Genre & Frame"},
}

SEG_BASIS = {
    "semantic":  {"zh-HK": "語意轉折", "en": "Semantic shift"},
    "genre":     {"zh-HK": "文體轉換", "en": "Genre shift"},
    "rhetoric":  {"zh-HK": "修辭結構", "en": "Rhetorical structure"},
    "grammar":   {"zh-HK": "語法標記", "en": "Grammatical marker"},
    "topic":     {"zh-HK": "主題轉換", "en": "Topic change"},
    "scene":     {"zh-HK": "人物／場景轉換", "en": "Scene or actor change"},
    "chiasm":    {"zh-HK": "對稱結構", "en": "Chiastic structure"},
    "inclusio":  {"zh-HK": "首尾呼應", "en": "Inclusio"},
    "speech":    {"zh-HK": "說話者轉換", "en": "Change of speaker"},
    "time":      {"zh-HK": "時間推進", "en": "Temporal progression"},
}

REQUIRED_TOP_KEYS = (
    "meta",
    "segments",
    "observations",
    "layer_notes",
    "theses",
    "answers",
    "tensions",
    "applications",
    "allusion_notes",
    "divergence_notes",
    "glossary",
)

# Preachy / imperative clichés banned in applications[].question and principle
PREACHY_PATTERNS = (
    "我們應該",
    "我們必須",
    "我們要常常",
    "我們當",
    "我們務必",
    "信徒應該",
    "信徒必須",
    "信徒當",
    "你應該",
    "你必須",
    "務必要",
    "要常常",
    "一定要",
    "不可忘記要",
    "應當每天",
    "we must ",
    "we should ",
    "you must ",
    "you should ",
)

# Verdict / dogmatism phrases banned in tensions[].positions[].reading
VERDICT_PATTERNS = (
    "這節顯然是",
    "顯然是指",
    "唯一正確的理解",
    "正確的理解是",
    "毫無疑問是",
    "毫無疑問指",
    "無庸置疑",
    "obviously means",
    "undoubtedly means",
    "the only correct interpretation",
)

# Authoritative 66-book OSIS slug map matching Bibleome /api/books (book_no 1..66 -> /api/verse/{slug}/...)
BOOK_SLUGS = {
    1: "gen", 2: "exod", 3: "lev", 4: "num", 5: "deut",
    6: "josh", 7: "judg", 8: "ruth", 9: "1sam", 10: "2sam",
    11: "1kgs", 12: "2kgs", 13: "1chr", 14: "2chr", 15: "ezra",
    16: "neh", 17: "esth", 18: "job", 19: "ps", 20: "prov",
    21: "eccl", 22: "song", 23: "isa", 24: "jer", 25: "lam",
    26: "ezek", 27: "dan", 28: "hos", 29: "joel", 30: "amos",
    31: "obad", 32: "jonah", 33: "mic", 34: "nah", 35: "hab",
    36: "zeph", 37: "hag", 38: "zech", 39: "mal",
    40: "matt", 41: "mark", 42: "luke", 43: "john", 44: "acts",
    45: "rom", 46: "1cor", 47: "2cor", 48: "gal", 49: "eph",
    50: "phil", 51: "col", 52: "1thess", 53: "2thess", 54: "1tim",
    55: "2tim", 56: "titus", 57: "phlm", 58: "heb", 59: "jas",
    60: "1pet", 61: "2pet", 62: "1john", 63: "2john", 64: "3john",
    65: "jude", 66: "rev",
}
