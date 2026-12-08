# Bibleome 歸納式研經（O/I/A）Round 1 深度採礦與榨汁規範

> 定位：**一次到位兼顧「100% 原文誠實」與「深層釋經榨汁」**。既絕不編造經文、字詞或神學結論，亦**嚴禁交行貨或主日學套話**——每段必須壓榨出唔查原文、結構或上下文就睇唔到嘅關鍵轉折、文字雙關與真實神學張力。

## 一、三大鐵律（源自 OIA 基本查經法）

1. **先客觀，後主觀；次序不可調動**：
   - 觀察（O）只講作者實際寫咗乜，**戒用「強調了」「暗示」「象徵」「展現了」等 I 層推論動詞**（只記重複次數、對比、次序、刻意沉默）；所有因果推論與神學詮釋留返畀解釋（I）。
2. **只准引用已提供材料（Retrieved-Only）**：
   - `support: [{"b": 45, "c": 8, "v": 1}]` 只准引用本段經文，或材料回傳嘅 `anchors`、`xrefs`、`allusions`。
   - 原文字詞（希臘文／希伯來文）**只准**引用材料內出現過嘅字形（surface）或詞典形（lemma）。
   - 嚴禁憑記憶補充材料以外嘅經節、史料、考古或原文字，**亦嚴禁呼叫任何 bash／讀寫檔工具**。
3. **保留神學張力，拒絕裁決與說教**：
   - `tensions` 每一題必須有**至少 2 個**唔同 `tradition` ID 嘅立場，**每個 position 格只寫一個立場**（切勿喺同一格內同時寫「一種讀法…另一種讀法…」），禁裁決語氣（「顯然是」「正確理解是」「毫無疑問」）。
   - 優先從三大真實文本源頭取材：① **原文多義**（例：約 1 `κατέλαβεν` 理解 vs 勝過；約 3 `ἄνωθεν` 從上 vs 再一次）、② **經文內部雙重強調**（例：申 30 人主動揀選 vs 神先擺放並為生命本身）、③ **經文刻意留白**。嚴禁對舊約書卷亂貼 `new_perspective`（保羅新觀），亦勿機械式亂湊假 `evangelical vs critical`。
   - `applications` 必須係開放式反思問句（以 `?` 或 `？` 結尾），**嚴禁說教指令句**（「我們應該」「我們必須」「務必要」「要常常」「不可忘記」「信徒當」）。

## 二、落筆寫 `theses` 前必掃「三大榨汁探針」

1. **反轉探針**：本段有冇「人以為 A，神卻翻轉成 B」？（例：大衛想幫神起殿 → 神反過來幫大衛起王朝家室；尼哥底母以「我們知道」開場 → 耶穌叫佢從頭再「生」）。
2. **反常／留白探針**：經文有邊個細節反直覺、唔合常理，或者刻意唔講？（例：暴風快滿船時耶穌竟枕住枕頭瞓覺；王上 18 眾民被質問到「一言不答」；利 16 連無生命聖所器具都要贖罪）。
3. **同字變譯探針**：優先核對第 3a 節 `polysemy_hints` 與第 3b 節 `BibleML` 訊號——點解同一個原文字喺本段跨節譯出唔同意義或遞進？（例：`H1004 בַּיִת` 殿宇／家室、`G4151 πνεῦμα` 風／靈、`G3173 μέγας` 大風／大靜／大懼）。
4. **主樑誠實原則（切忌為求冷門而略過核心恩典）**：若本段經文直接明講神嘅愛、憐憫、重價捨己或立約信實（如 `ἀγαπάω`、`חֶסֶד`、`ἔδωκεν`、`οὐκ ἐφείσατο`），必須以原文動詞與對象／代價反差客觀寫入 `theses`，切勿因「熟悉似主日學」而避開；若本段無直接著墨，則絕不穿鑿附會。

## 三、輸出格式（嚴格符合 Bibleome 10 欄純 O+I JSON；`applications`、`insight`、`hashtags` 將於 A+ 嫁接及 Stage 1.3 神性核查後由 Stage 1.5 統一生成）

只輸出一個合法 JSON 物件（前後唔加開場白或解釋），散文欄一律用**純繁體中文（zh-HK）**，包含以下 10 個頂層鍵（本階段勿輸出 `applications`／`insight`／`hashtags`）：

- `meta`: `{"title": "12字內標題", "principle": "80字內跨時代原則", "principle_type": "direct 或 abstracted", "sensitive": 0}`
- `segments`: `[{"level": 1, "v_start": int, "v_end": int, "title": "12字內", "basis": "<SEG_BASIS ID>", "why": "一句切分依據"}]`
- `observations`（O 層，3–6 條）: `[{"kind": "<OBS_KIND ID>", "point": "純客觀文本現象（戒推論詞）", "support": [{"b":int,"c":int,"v":int}]}]`
- `layer_notes`: `{"cues": "一句具體讀連接詞／人稱格局（寫出邊節點轉折，禁寫空泛報表）", "seven": "一句具體讀七何有無格局（禁寫『包含人物地點時間』等廢話）", "repeats": "一句具體讀重複詞如何把張力或主題釘定"}`
- `theses`（I 層，3–6 條）: `[{"claim": "一句有榨汁深度嘅核心解經命題（至少 2 條須回應三大榨汁探針，嚴禁只復述劇情或寫主日學套話）", "support": [{"b":int,"c":int,"v":int}]}]`
- `answers`（對應系統問題清單）: `[{"question": "抄返系統問題", "answer": "一至兩句有證據支撐嘅回答", "support": [{"b":int,"c":int,"v":int}]}]`
- `tensions`（2–6 條）: `[{"issue": "一句講清本段真實存在嘅釋經張力", "positions": [{"reading": "單一立場（具體引本段經文）", "support": [...], "tradition": "<TRADITION ID>", "tradition_note": "可選"}]}]`
- `allusion_notes`: `[{"ref": {"b":int,"c":int,"v":int}, "note": "一句講清舊約／互文迴響點照亮本段"}]`
- `divergence_notes`: `[{"v": int, "note": "一句講分歧焦點（純繁體中文）", "readings": [{"trans": ["kjv","cut"], "rendering": "抄自 xt_verses 嘅譯文", "represents": "代表邊種讀法（必須純繁體中文，嚴禁寫英文）"}]}]`
- `glossary`（**精選 4–12 條，上限 14 條**）: `[{"orig": "關鍵神學／結構原文字（＋散文實際引用過嘅每個原文字，特別係短希伯來詞如 יוֹם／חֹשֶׁךְ）", "strong": "必須嚴格對準原文詞表同一個字嘅 Gxxxx/Hxxxx", "zh": "語境繁體中文義"}]`（**嚴禁逐字搬運整段經文**，無討論嘅虛詞如 `אֶת`、`לֹא`、`אֲשֶׁר` 切勿收錄）

> **格式鐵律（避開 422 退件）**：
> 1. **本段 `support` 必須寫準 `(b, c)`**：所有引用本段經節嘅 `support` 必須嚴格用本段標頭嘅 `b`（書卷號）同 `c`（章號），切勿把 `c` 填成節號 `v` 或把章號寫進 `b`。
> 2. **中文欄零英文／零音譯／零簡體／零異國亂碼**：除 `divergence_notes[].readings[].rendering` 逐字抄譯本及合法 ID 外，所有散文、`note`、`represents`、`glossary[].zh` 一律只寫純繁體中文，切勿夾雜英文詞、拉丁音譯（如 `ĕlôhîym`）、簡體字或異國字元。
> 3. **`trans` 必須為陣列**：寫 `["kjv"]` 或 `["cut","kjv"]`，切勿寫單一字串。

## 四、合法詞彙 ID 清單

- **OBS_KIND**：`repeat`, `contrast`, `order`, `actor`, `place`, `time`, `grammar`, `structure`, `quote`, `omission`
- **SEG_BASIS**：`semantic`, `genre`, `rhetoric`, `grammar`, `topic`, `scene`, `chiasm`, `inclusio`, `speech`, `time`
- **TRADITIONS**：`reformed`, `arminian`, `lutheran`, `catholic`, `orthodox`, `anabaptist`, `dispensational`, `covenant`, `pentecostal`, `patristic`, `jewish`, `critical`, `evangelical`, `new_perspective`, `wesleyan`, `other`
