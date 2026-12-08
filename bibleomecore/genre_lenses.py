"""OPT6: Genre-Specific Exegetical Lenses (9 biblical genres × 3 sharp probes, multilingual).

Instead of stuffing every possible exegetical warning into one bloated generic rules file
(which dilutes 26B/27B attention), we dynamically attach ONLY the 3 highest-leverage
genre-specific probes for the current passage's exact book/genre.
"""

from __future__ import annotations

from typing import Any

# Deterministic mapping from canonical book_no (1..66) -> 9 exegetical lens keys
BOOK_TO_LENS: dict[int, str] = {
    # 1. OT Narrative & History (16 books)
    1: "ot_narrative", 2: "ot_narrative", 4: "ot_narrative",
    6: "ot_narrative", 7: "ot_narrative", 8: "ot_narrative",
    9: "ot_narrative", 10: "ot_narrative", 11: "ot_narrative", 12: "ot_narrative",
    13: "ot_narrative", 14: "ot_narrative", 15: "ot_narrative", 16: "ot_narrative",
    17: "ot_narrative", 32: "ot_narrative",
    # 2. Law / Covenant Code (2 books)
    3: "law", 5: "law",
    # 3. Psalms & Lament / Song (3 books)
    19: "poetry_psalm", 22: "poetry_psalm", 25: "poetry_psalm",
    # 4. Wisdom Literature (3 books)
    18: "wisdom", 20: "wisdom", 21: "wisdom",
    # 5. Prophecy (14 books)
    23: "prophecy", 24: "prophecy", 26: "prophecy", 28: "prophecy", 29: "prophecy",
    30: "prophecy", 31: "prophecy", 33: "prophecy", 34: "prophecy", 35: "prophecy",
    36: "prophecy", 37: "prophecy", 38: "prophecy", 39: "prophecy",
    # 6. Gospels (4 books)
    40: "gospel", 41: "gospel", 42: "gospel", 43: "gospel",
    # 7. Church History / Acts (1 book)
    44: "acts",
    # 8. Epistles (21 books)
    **{b: "epistle" for b in range(45, 66)},
    # 9. Apocalyptic (2 books)
    27: "apocalyptic", 66: "apocalyptic",
}

LENS_DB: dict[str, dict[str, Any]] = {
    "law": {
        "zh-HK": {
            "name": "律法與立約文體鏡頭",
            "probes": [
                "先辨識「恩典在先、律法在後」：規條建基於邊個救贖事實或盟約關係，唔好當成脫離立約背景嘅孤立道德守則。",
                "區分「直述絕對律（不可…）」與「案例法（若…就…）」；並留意神對弱勢者／潔淨界線嘅神學原則（A 層必屬 abstracted 提煉原則，勿生搬禮儀）。",
                "核對同章／跨卷立約祝福與咒詛結構（如申命記心靈受割禮 vs 條文順服之張力）。",
            ],
        },
        "en": {
            "name": "Law & Covenant Lens",
            "probes": [
                "Check covenant grace before command: identify the redemptive premise grounding the statute rather than reading isolated moralism.",
                "Distinguish apodictic commands from casuistic case-law, and extract the enduring theological principle (meta.principle_type='abstracted' for ceremonial/civil statutes).",
                "Track covenant blessing/curse polarity and inner-heart vs external obedience tension.",
            ],
        },
    },
    "ot_narrative": {
        "zh-HK": {
            "name": "舊約敘事與歷史鏡頭",
            "probes": [
                "嚴守「描述（Descriptive）不等於規範（Prescriptive）」：人物講嘅嘢同做嘅嘢未必係神贊同嘅榜樣，要睇敘事者嘅留白、對比同後果。",
                "追蹤「主角動作轉換」同「敘事反轉」：邊句對話係全段轉捩點？邊個詞（如 `בַּיִת` 殿宇/家室、`שׁוּב` 回去/回轉）喺角色口中暗藏雙關或反諷？",
                "睇清楚「神喺場景入面係直接出場定刻意隱身」——留白本身往往係最關鍵嘅 O 層觀察。",
            ],
        },
        "en": {
            "name": "OT Narrative & History Lens",
            "probes": [
                "Separate description from prescription: human speeches and actions are not automatically endorsed by God; watch narrator framing and outcomes.",
                "Trace turning-point dialogue and Leitwort wordplay (e.g., shifted senses of a repeated Hebrew root across speakers).",
                "Notice where God acts directly versus remains conspicuously silent/behind the scenes.",
            ],
        },
    },
    "poetry_psalm": {
        "zh-HK": {
            "name": "詩歌與哀歌鏡頭",
            "probes": [
                "先拆「希伯來平行體」：上下行係同義疊加、反義對照，定係漸進加劇（A，而且更甚係 B）？意象唔好當成字面科學或單一神學公式。",
                "捉緊「情緒與人稱轉折點（turning_verse）」：詩人喺邊一節由哀告／控訴轉向信靠／讚美，或由第三身講「神」轉成第二身直呼「你」？",
                "若有原題注（superscription），先核對題注歷史背景同詩文內部情緒／神學張力點樣呼應。",
            ],
        },
        "en": {
            "name": "Poetry & Psalms Lens",
            "probes": [
                "Identify Hebrew parallelism (synonymous, antithetic, or synthetic/intensifying) before making theological claims from imagery.",
                "Locate the emotional/grammatical turning point (e.g., lament to trust, or 3rd-person talk about God shifting to 2nd-person address).",
                "If a superscription is present, inspect how its historical frame interacts with the poem's internal tension.",
            ],
        },
    },
    "wisdom": {
        "zh-HK": {
            "name": "智慧文學鏡頭",
            "probes": [
                "區分「常規原則（Proverb）」與「無條件應許（Promise）」；若屬約伯記／傳道書，必先核對「邊個講緊嘢」（約伯朋友嘅報應神學、日光之下觀察、定神嘅回應）。",
                "留意「報應神學與現實苦難」嘅張力：文本係確認秩序，定係刻意挑戰簡單嘅善惡因果公式？",
                "拆解雙聯句中嘅「反差意象／價值天平」（「勝過」「不如」「愚昧 vs 智慧」），提煉跨時代辨識原則。",
            ],
        },
        "en": {
            "name": "Wisdom Literature Lens",
            "probes": [
                "Distinguish general wisdom maxims from unconditional promises; in Job/Ecclesiastes, strictly identify the speaker's perspective (friends vs Job vs God; 'under the sun').",
                "Watch the tension between moral order (retribution) and lived suffering/mystery.",
                "Analyze contrastive imagery and 'better-than' value scales in couplets.",
            ],
        },
    },
    "prophecy": {
        "zh-HK": {
            "name": "先知書與反諷鏡頭",
            "probes": [
                "高度警惕「先知反諷與說話者切換」：段內係咪引述緊百姓表面敬虔／廉價悔改嘅台詞，緊接住被神拆穿？（切忌將虛假悔改誤當正面榜樣！）",
                "辨識「盟約訴訟（Rîb）結構」：控告罪狀 → 審判宣告 → 餘民／復興應許，睇清審判同慈愛之間嘅神學張力。",
                "區分當時歷史處境（亞述／巴比倫／被擄歸回）與終末／彌賽亞遠景，多傳統對「應驗層次」有真分歧時必並列呈現。",
            ],
        },
        "en": {
            "name": "Prophetic & Irony Lens",
            "probes": [
                "Watch closely for speaker shifts and prophetic irony (e.g., quoted superficial repentance immediately exposed by YHWH — never mistake ironic quotes for endorsed piety).",
                "Track covenant-lawsuit structure (indictment -> judgment -> restoration promise) and the tension between holiness and mercy.",
                "Distinguish immediate historical horizon from eschatological/messianic fulfillment, surfacing real multi-tradition tensions where debated.",
            ],
        },
    },
    "gospel": {
        "zh-HK": {
            "name": "四福音敘事與比喻鏡頭",
            "probes": [
                "盯緊「聽眾分層＋衝突現場」：耶穌呢番話係對法利賽人、門徒定群眾講？係點樣反轉聽眾原本對國度／潔淨／彌賽亞嘅預期？",
                "若為比喻或神蹟：捉住「核心反轉點（驚訝位）」，避免逐個細節過度寓意化（allegorizing），並留意行動與教導嘅呼應。",
                "留意福音書作者嘅神學剪裁、舊約迴響（`allusions`）以及耶穌點樣透過行動、代價與接納顯明天父心腸。",
            ],
        },
        "en": {
            "name": "Gospels & Parables Lens",
            "probes": [
                "Track audience and conflict setting (Pharisees vs disciples vs crowds) and how Jesus overturns their expectations of kingdom/purity/Messiah.",
                "For parables and signs, focus on the central surprise/reversal rather than over-allegorizing minor props.",
                "Trace how OT allusions, the evangelist's framing, and Jesus' costly actions/welcome reveal both Christological identity and the Father's heart.",
            ],
        },
    },
    "acts": {
        "zh-HK": {
            "name": "使徒行傳教會歷史鏡頭",
            "probes": [
                "嚴分「一次過嘅救贖歷史轉折（如五旬節／外邦歸主）」與「常規教會典範」——唔好將敘事細節自動當成今日必然複製嘅命令。",
                "留意「聖靈主導推展＋地理／族群破界」：邊個原本嘅界線被打破？講章入面點樣引用舊約重讀耶穌復活？",
                "若段內有初代教會做法爭議（如掣籤、凡物公用、割禮），以 `tensions` 客觀呈現各傳統點判斷規範性。",
            ],
        },
        "en": {
            "name": "Acts / Early Church History Lens",
            "probes": [
                "Distinguish unique redemptive-historical milestones from normative church patterns (avoid turning descriptive details into blanket commands).",
                "Track Spirit-driven expansion across geographic/ethnic boundaries and how apostolic speeches reinterpret OT texts around the resurrection.",
                "Where normative vs descriptive status is debated across traditions, present competing views fairly in tensions.",
            ],
        },
    },
    "epistle": {
        "zh-HK": {
            "name": "書信論說與語篇邏輯鏡頭",
            "probes": [
                "先畫「語篇推理骨架（`discourse`／連接詞鏈）」：分清邊句係結論（`ἄρα`/`οὖν`）、邊句係根據（`γάρ`/`ὅτι`）、邊句係目的（`ἵνα`）或條件（`εἰ`），唔好將層層推理讀成並列散句。",
                "嚴格區分「直述句（Indicative：神因恩慈與大愛已經成就嘅救贖事實，留意 `διὰ`/`ὅτι` 動機從句）」同「祈使句（Imperative：信徒嘅回應）」嘅先後次序，並留意人稱轉換（我們→你們）。",
                "留意當時教會面對嘅具體處境／假設反對者，以及高頻核心神學詞（如 `πνεῦμα`/`σάρξ`/`νόμος`）喺段內嘅語義推進或爭議。",
            ],
        },
        "en": {
            "name": "Epistle Argument & Discourse Lens",
            "probes": [
                "Map the discourse logic chain first (inference vs grounds vs purpose vs condition) instead of flattening layered reasoning into parallel slogans.",
                "Distinguish indicative (what God has accomplished — including explicit divine motive clauses like `διὰ`/`ὅτι` of mercy and love) from imperative (how believers respond), and track person shifts (we -> you).",
                "Watch the occasional pastoral situation, rhetorical interlocutor, and semantic shifts of key theological terms across verses.",
            ],
        },
    },
    "apocalyptic": {
        "zh-HK": {
            "name": "啟示文學與異象鏡頭",
            "probes": [
                "以「舊約象徵詞庫（但以理／以西結／撒迦利亞／出埃及）」解讀異象符號（數字、獸、寶座、印），切忌用現代新聞時事強行對號入座。",
                "捉緊「天庭視角對受苦群體嘅牧養目的」：異象係點樣透過揭示神嘅主權，顛覆地上帝國睇落無敵嘅表象？",
                "涉及末世時間線／千禧年／符號字面 vs 象徵讀法時，必須於 `tensions` 並列歷史派、未來派、靈意派、過去派或聖約／時代論等多傳統視角。",
            ],
        },
        "en": {
            "name": "Apocalyptic Vision Lens",
            "probes": [
                "Decode symbols (numbers, beasts, throne, seals) via OT intertextual background (Daniel, Ezekiel, Exodus) rather than speculative modern-news mapping.",
                "Identify the pastoral purpose for a pressured/suffering community: how the heavenly throne-room perspective subverts earthly imperial power.",
                "Where interpretive frameworks diverge (preterist, historicist, futurist, idealist; covenant vs dispensational), lay out genuine multi-tradition positions in tensions.",
            ],
        },
    },
}


def resolve_lens_key(book_no: int, genre: str | None = None) -> str:
    b = int(book_no or 0)
    if b in BOOK_TO_LENS:
        return BOOK_TO_LENS[b]
    g = (genre or "").strip()
    if "律法" in g:
        return "law"
    if "啟示" in g:
        return "apocalyptic"
    if "先知" in g:
        return "prophecy"
    if "詩" in g or "智慧" in g:
        return "poetry_psalm"
    if "論說" in g:
        return "epistle"
    return "ot_narrative"


def format_genre_lens(book_no: int, genre: str | None = None, lang: str = "zh-HK") -> str:
    """Return a concise, high-signal genre lens markdown block for build_o_layer_prompt."""
    key = resolve_lens_key(book_no, genre)
    is_en = (lang or "zh-HK").lower().startswith("en")
    entry = LENS_DB[key]["en" if is_en else "zh-HK"]
    hdr = f"### 文體專屬查經鏡頭（{entry['name']}）" if not is_en else f"### Genre-Specific Exegetical Lens ({entry['name']})"
    lines = [hdr]
    for i, p in enumerate(entry["probes"], 1):
        lines.append(f"{i}. {p}")
    return "\n".join(lines)
