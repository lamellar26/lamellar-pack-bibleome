"""Language profiles for lamellar-pack-bibleome.

Keeps core O/I/A validation and signal extraction 100% language-agnostic while
isolating script whitelists, simplified-Chinese guards, Latin-in-prose rules,
glossary checks, and prose lint patterns into thin per-language profiles.
"""

from __future__ import annotations

from dataclasses import dataclass

# Universal script ranges always allowed in any language's O/I/A output:
# ASCII printable, General Punctuation, Arrows, Combining Marks, Greek, Hebrew
UNIVERSAL_SCRIPT_RANGES: tuple[tuple[int, int], ...] = (
    (0x0009, 0x000D),  # tab/newlines
    (0x0020, 0x007E),  # ASCII printable
    (0x00A0, 0x00FF),  # Latin-1 Supplement (punctuation/accents like «», ·, —)
    (0x0100, 0x024F),  # Latin Extended-A/B
    (0x02B0, 0x02FF),  # Spacing Modifier Letters (e.g. ʼ in translit)
    (0x0300, 0x036F),  # Combining Diacritical Marks
    (0x0370, 0x03FF),  # Greek and Coptic
    (0x0590, 0x05FF),  # Hebrew
    (0x1E00, 0x1EFF),  # Latin Extended Additional
    (0x1F00, 0x1FFF),  # Greek Extended
    (0x2000, 0x206F),  # General Punctuation (—, …, ‘’, “”)
    (0x2190, 0x21FF),  # Arrows (→, ←)
    (0x2460, 0x24FF),  # Enclosed Alphanumerics (①②③)
    (0x2500, 0x257F),  # Box Drawing
    (0xFE00, 0xFE0F),  # Variation Selectors
)

CJK_RANGES: tuple[tuple[int, int], ...] = (
    (0x3000, 0x303F),  # CJK Symbols and Punctuation
    (0x3400, 0x4DBF),  # CJK Unified Ideographs Extension A
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0xF900, 0xFAFF),  # CJK Compatibility Ideographs
    (0xFE30, 0xFE4F),  # CJK Compatibility Forms
    (0xFF00, 0xFFEF),  # Halfwidth and Fullwidth Forms
)

JA_EXTRA_RANGES: tuple[tuple[int, int], ...] = (
    (0x3040, 0x309F),  # Hiragana
    (0x30A0, 0x30FF),  # Katakana
    (0x31F0, 0x31FF),  # Katakana Phonetic Extensions
)

KO_EXTRA_RANGES: tuple[tuple[int, int], ...] = (
    (0x1100, 0x11FF),  # Hangul Jamo
    (0x3130, 0x318F),  # Hangul Compatibility Jamo
    (0xAC00, 0xD7AF),  # Hangul Syllables
)

ARABIC_RANGES: tuple[tuple[int, int], ...] = (
    (0x0600, 0x06FF),  # Arabic
    (0x0750, 0x077F),  # Arabic Supplement
    (0x08A0, 0x08FF),  # Arabic Extended-A
    (0xFB50, 0xFDFF),  # Arabic Presentation Forms-A
    (0xFE70, 0xFEFF),  # Arabic Presentation Forms-B
)

DEVANAGARI_RANGES: tuple[tuple[int, int], ...] = (
    (0x0900, 0x097F),  # Devanagari
)

CYRILLIC_RANGES: tuple[tuple[int, int], ...] = (
    (0x0400, 0x04FF),  # Cyrillic
)

def _is_big5(ch: str) -> bool:
    try:
        ch.encode("big5")
        return True
    except UnicodeEncodeError:
        return False


# High-precision unambiguous Simplified-Chinese-only characters.
# Mathematically filtered to EXCLUDE every character valid in Big5 (Traditional Chinese),
# guaranteeing zero false positives on zh-HK / zh-TW prose!
_RAW_SIMPLIFIED_CANDIDATES = (
    "这为国发经义说时后会学来对从进动实开问体种当关过现让给应还点机样头产无长门间题"
    "与业东两严个临举么乐习书买乱亲亿仅们价众优传伤伦伪侦侧侨属节圣灵祷赎弥赛犹马"
    "亚匮仆彻层岁币师帐广庙废战拥择损换据显晓构权欢归毁济渎烦独献玛电画疗疯瘫确礼"
    "称笔粮纪纲纹线练组细织绊绘络继绩续维综绿缓编缘缚缝缩缴罗翘职聪胀脸芦范荣药获"
    "营萧萨虚虽虾蝇衬裤观规览觉誉计订认讨议讯记讲许论设访证评识诉诊词译试诗诚话诞"
    "询该详语误诱诲诵请诸诺读课谁调谅谈谊谋谎谐谒谓谚谜谢谣谦谨谬谭谱贝贞负贡财责"
    "贤败账货质贩贪贫贬购贯贱贴贵贷贸费贺贼贾贿赁赂赃资赊赋赌赏赐赔赖赞赠赢赵赶趋"
    "跃践踊踪车轨轩转轮软轰轻载较辅辆辈辉辑输辖辩边达迁迈运近返远违连迟迹适选逊递"
    "途通逛逝速造逢逻逼逾遇遍遗遥遭遮遵避邀邓郑邻郁酿释鉴针钉钓钞钟钢钥钦钧钮钱钳"
    "钻铁铅铭铬银铸铺链销锁锄锅锋错锡锦键锯镇镜闪闭闯闲闷闸闹闻阀阁阅阐队阶阻附际"
    "陆陈降限陕院除险陪阴阵陶陷隆随隐隔障难雏雕雾霸韦韩韵页顶项顺须顽顾顿颁颂预领"
    "颇颈频颗题额颜愿颠风飘飞饥饭饮饰饱饲饶饺饼养饵餐驱驳驴驶驼驾骂骄验骏骑骗骚骤"
    "鱼鲁鲜鲤鲸鸟鸡鸣鸦鸭鸿鹅鹊鹏鹰麦齐齿龄龙龟"
)
ZH_SIMPLIFIED_STRICT: frozenset[str] = frozenset(
    ch for ch in _RAW_SIMPLIFIED_CANDIDATES if not _is_big5(ch)
)


@dataclass(frozen=True)
class LanguageProfile:
    code: str
    api_lang: str
    translation_key: str
    allowed_script_ranges: tuple[tuple[int, int], ...]
    forbid_simplified: bool
    ban_latin_in_prose: bool
    glossary_gloss_mode: str  # "cjk" | "latin" | "hangul"
    rules_subdir: str
    preachy_patterns: tuple[str, ...]
    verdict_patterns: tuple[str, ...]
    dual_stance_patterns: tuple[tuple[str, str], ...]
    empty_layer_patterns: tuple[str, ...]

    def char_allowed(self, ch: str) -> bool:
        cp = ord(ch)
        for lo, hi in UNIVERSAL_SCRIPT_RANGES:
            if lo <= cp <= hi:
                return True
        for lo, hi in self.allowed_script_ranges:
            if lo <= cp <= hi:
                return True
        return False


_PROFILES: dict[str, LanguageProfile] = {
    "zh-HK": LanguageProfile(
        code="zh-HK",
        api_lang="zh-HK",
        translation_key="cut",
        allowed_script_ranges=CJK_RANGES,
        forbid_simplified=True,
        ban_latin_in_prose=True,
        glossary_gloss_mode="cjk",
        rules_subdir="zh-HK",
        preachy_patterns=(
            "我們應該", "我們必須", "我們要", "務必要", "務必", "切記",
            "要常常", "應該常常", "不可忘記", "一定要", "信徒應當", "信徒應該",
            "信徒當", "你應該", "你要", "試吓",
        ),
        verdict_patterns=(
            "顯然是", "無疑是", "毫無疑問", "唯一正確", "正確理解是",
            "其實就是", "這證明了", "絕對是",
        ),
        dual_stance_patterns=(
            ("一種讀法", "另一種讀法"),
            ("一種解讀", "另一種解讀"),
            ("一方面認為", "另一方面認為"),
        ),
        empty_layer_patterns=(
            "包含人物、地點、時間",
            "包含人物、地點、時間、對話",
            "涵蓋了人物、地點、時間",
            "列出本段的人物、地點與時間",
        ),
    ),
    "zh-TW": LanguageProfile(
        code="zh-TW",
        api_lang="zh-HK",
        translation_key="cut",
        allowed_script_ranges=CJK_RANGES,
        forbid_simplified=True,
        ban_latin_in_prose=True,
        glossary_gloss_mode="cjk",
        rules_subdir="zh-HK",
        preachy_patterns=(
            "我們應該", "我們必須", "我們要", "務必要", "務必", "切記",
            "要常常", "應該常常", "不可忘記", "一定要", "信徒應當", "信徒應該",
            "信徒當", "你應該", "你要",
        ),
        verdict_patterns=(
            "顯然是", "無疑是", "毫無疑問", "唯一正確", "正確理解是",
            "其實就是", "這證明了", "絕對是",
        ),
        dual_stance_patterns=(
            ("一種讀法", "另一種讀法"),
            ("一種解讀", "另一種解讀"),
        ),
        empty_layer_patterns=(
            "包含人物、地點、時間",
            "涵蓋了人物、地點、時間",
        ),
    ),
    "zh-CN": LanguageProfile(
        code="zh-CN",
        api_lang="zh-CN",
        translation_key="cus",
        allowed_script_ranges=CJK_RANGES,
        forbid_simplified=False,
        ban_latin_in_prose=True,
        glossary_gloss_mode="cjk",
        rules_subdir="zh-HK",
        preachy_patterns=(
            "我们应该", "我们必须", "我们要", "务必要", "务必", "切记",
            "要常常", "应该常常", "不可忘记", "一定要", "信徒应当", "信徒应该",
            "你应该", "你要",
        ),
        verdict_patterns=(
            "显然是", "无疑是", "毫无疑问", "唯一正确", "正确理解是",
            "其实就是", "这证明了", "绝对是",
        ),
        dual_stance_patterns=(
            ("一种读法", "另一种读法"),
            ("一种解读", "另一种解读"),
        ),
        empty_layer_patterns=(
            "包含人物、地点、时间",
            "涵盖了人物、地点、时间",
        ),
    ),
    "en": LanguageProfile(
        code="en",
        api_lang="en",
        translation_key="web",
        allowed_script_ranges=(),
        forbid_simplified=False,
        ban_latin_in_prose=False,
        glossary_gloss_mode="latin",
        rules_subdir="en",
        preachy_patterns=(
            "we should ", "we must ", "you should ", "you must ",
            "be sure to ", "never forget to ", "believers must ", "believers should ",
        ),
        verdict_patterns=(
            "obviously ", "clearly means ", "undoubtedly ", "the only correct ",
            "without question ", "proves beyond doubt ",
        ),
        dual_stance_patterns=(
            ("one reading", "another reading"),
            ("one view", "another view"),
        ),
        empty_layer_patterns=(
            "includes characters, places, and time",
            "contains people, places, and time",
        ),
    ),
    "ja": LanguageProfile(
        code="ja",
        api_lang="ja",
        translation_key="web",
        allowed_script_ranges=CJK_RANGES + JA_EXTRA_RANGES,
        forbid_simplified=False,
        ban_latin_in_prose=True,
        glossary_gloss_mode="cjk",
        rules_subdir="en",
        preachy_patterns=("すべきである", "しなければならない"),
        verdict_patterns=("明らかに", "疑いなく"),
        dual_stance_patterns=(),
        empty_layer_patterns=(),
    ),
    "ko": LanguageProfile(
        code="ko",
        api_lang="ko",
        translation_key="web",
        allowed_script_ranges=CJK_RANGES + KO_EXTRA_RANGES,
        forbid_simplified=False,
        ban_latin_in_prose=True,
        glossary_gloss_mode="hangul",
        rules_subdir="en",
        preachy_patterns=("해야 합니다", "반드시 해야"),
        verdict_patterns=("분명히", "의심할 여지 없이"),
        dual_stance_patterns=(),
        empty_layer_patterns=(),
    ),
    "es": LanguageProfile(
        code="es",
        api_lang="es",
        translation_key="rv1909",
        allowed_script_ranges=(),
        forbid_simplified=False,
        ban_latin_in_prose=False,
        glossary_gloss_mode="latin",
        rules_subdir="en",
        preachy_patterns=("debemos ", "tenemos que ", "los creyentes deben "),
        verdict_patterns=("obviamente ", "sin duda alguna ", "la única interpretación correcta "),
        dual_stance_patterns=(),
        empty_layer_patterns=(),
    ),
    "pt": LanguageProfile(
        code="pt",
        api_lang="pt",
        translation_key="web",
        allowed_script_ranges=(),
        forbid_simplified=False,
        ban_latin_in_prose=False,
        glossary_gloss_mode="latin",
        rules_subdir="en",
        preachy_patterns=("devemos ", "temos que "),
        verdict_patterns=("obviamente ", "sem dúvida "),
        dual_stance_patterns=(),
        empty_layer_patterns=(),
    ),
    "fr": LanguageProfile(
        code="fr",
        api_lang="fr",
        translation_key="web",
        allowed_script_ranges=(),
        forbid_simplified=False,
        ban_latin_in_prose=False,
        glossary_gloss_mode="latin",
        rules_subdir="en",
        preachy_patterns=("nous devons ", "il faut toujours "),
        verdict_patterns=("évidemment ", "sans aucun doute "),
        dual_stance_patterns=(),
        empty_layer_patterns=(),
    ),
    "id": LanguageProfile(
        code="id",
        api_lang="id",
        translation_key="web",
        allowed_script_ranges=(),
        forbid_simplified=False,
        ban_latin_in_prose=False,
        glossary_gloss_mode="latin",
        rules_subdir="en",
        preachy_patterns=("kita harus ", "kita wajib "),
        verdict_patterns=("jelas sekali ", "tanpa ragu "),
        dual_stance_patterns=(),
        empty_layer_patterns=(),
    ),
    "sw": LanguageProfile(
        code="sw",
        api_lang="sw",
        translation_key="web",
        allowed_script_ranges=(),
        forbid_simplified=False,
        ban_latin_in_prose=False,
        glossary_gloss_mode="latin",
        rules_subdir="en",
        preachy_patterns=("lazima tu", "tunapaswa "),
        verdict_patterns=("bila shaka ",),
        dual_stance_patterns=(),
        empty_layer_patterns=(),
    ),
    "vi": LanguageProfile(
        code="vi",
        api_lang="vi",
        translation_key="web",
        allowed_script_ranges=(),
        forbid_simplified=False,
        ban_latin_in_prose=False,
        glossary_gloss_mode="latin",
        rules_subdir="en",
        preachy_patterns=("chúng ta phải ", "chúng ta nên "),
        verdict_patterns=("rõ ràng là ",),
        dual_stance_patterns=(),
        empty_layer_patterns=(),
    ),
    "ar": LanguageProfile(
        code="ar",
        api_lang="ar",
        translation_key="ar_svd",
        allowed_script_ranges=ARABIC_RANGES,
        forbid_simplified=False,
        ban_latin_in_prose=True,
        glossary_gloss_mode="any",
        rules_subdir="en",
        preachy_patterns=("يجب علينا ", "ينبغي أن "),
        verdict_patterns=("بلا شك ", "من الواضح تماما "),
        dual_stance_patterns=(),
        empty_layer_patterns=(),
    ),
    "hi": LanguageProfile(
        code="hi",
        api_lang="hi",
        translation_key="web",
        allowed_script_ranges=DEVANAGARI_RANGES,
        forbid_simplified=False,
        ban_latin_in_prose=True,
        glossary_gloss_mode="any",
        rules_subdir="en",
        preachy_patterns=(),
        verdict_patterns=(),
        dual_stance_patterns=(),
        empty_layer_patterns=(),
    ),
    "ru": LanguageProfile(
        code="ru",
        api_lang="ru",
        translation_key="web",
        allowed_script_ranges=CYRILLIC_RANGES,
        forbid_simplified=False,
        ban_latin_in_prose=True,
        glossary_gloss_mode="any",
        rules_subdir="en",
        preachy_patterns=(),
        verdict_patterns=(),
        dual_stance_patterns=(),
        empty_layer_patterns=(),
    ),
}


def get_profile(lang: str | None = "zh-HK") -> LanguageProfile:
    key = (lang or "zh-HK").strip()
    if key in _PROFILES:
        return _PROFILES[key]
    low = key.lower()
    for k, prof in _PROFILES.items():
        if k.lower() == low:
            return prof
    prefix = low.split("-")[0].split("_")[0]
    if low.startswith("zh-cn") or low.startswith("zh_cn") or low == "zh-hans":
        return _PROFILES["zh-CN"]
    if prefix == "zh":
        return _PROFILES["zh-HK"]
    if prefix in _PROFILES:
        return _PROFILES[prefix]
    return _PROFILES["en"]
