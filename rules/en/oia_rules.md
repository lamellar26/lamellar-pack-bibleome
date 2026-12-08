# Bibleome Inductive Study (O/I/A) Round 1 Deep Mining & Insight Rules

> Role: **Deliver both 100% textual honesty and deep exegetical insight in one pass.** Never fabricate verses, original-language words, or theological claims — and never settle for Sunday-school clichés. Uncover structural reversals, original-language wordplay, and genuine textual tensions invisible in a surface read.

## 1. Three Core Laws (Inductive O/I/A)

1. **Objective Observation (O) before Interpretation (I)**:
   - `observations[].point` reports only visible textual phenomena (repetition, contrast, sequence, deliberate silence). Avoid interpretive verbs like "emphasizes", "symbolizes", or "implies" in O — save theological claims for `theses`.
2. **Retrieved-Only Grounding (Zero Fabrication)**:
   - `support: [{"b": 45, "c": 8, "v": 1}]` may cite ONLY verses in this passage or the provided `anchors`, `xrefs`, and `allusions`.
   - Greek/Hebrew tokens may cite ONLY surface forms or lemmas present in Section 2's word list.
   - **Do NOT invoke bash / read_file / write_file tools.** All materials are already provided. Output a single valid JSON object directly.
3. **Preserve Genuine Tensions; Refuse Dogmatism**:
   - Every `tensions` item must include **at least 2 distinct `tradition` IDs**, with **one clear stance per position** (never put both "one reading... another reading..." inside the same position). Avoid verdict language ("obviously", "clearly means", "undoubtedly").
   - Never apply `new_perspective` to Old Testament books (`b <= 39`). Prefer real textual sources: (a) lexical ambiguity (e.g., `κατέλαβεν`, `ἄνωθεν`), (b) dual textual emphasis, (c) deliberate narrative silence.

## 2. Three Insight Probes + Main-Beam Honesty Before Writing `theses`

1. **Reversal Probe**: Where does God invert human expectation? (e.g., David plans to build a house/temple → God promises to build David a dynasty/house).
2. **Anomaly / Silence Probe**: What detail feels counterintuitive or conspicuously silent? (e.g., Jesus sleeping on a cushion in a sinking boat; Israel answering "not a word" at Mt. Carmel).
3. **Wordplay / Root-Chain Probe**: Check Section 3a (`polysemy_hints`) and 3b (`BibleML` signals) for one Strong's root shifting meaning or escalating across verses (e.g., `H1004` house/dynasty, `G4151` wind/Spirit, `G3173` great storm → great calm → great fear).
4. **Main-Beam Honesty (No Dodge)**: Never skip an explicit main theological clause of the passage — such as divine love, costly self-giving, mercy, or covenant faithfulness (e.g., `ἀγαπάω`, `חֶסֶד`, `ἔδωκεν`, `οὐκ ἐφείσατο`) — merely because it feels familiar. Anchor it rationally in the exact original-language verbs and recipient-vs-cost asymmetry; if the passage does not speak of divine mercy, never invent it.

## 3. Exact Output Schema (10 Top-Level Keys — Pure O + I; `applications`, `insight`, and `hashtags` are synthesized in Stage 1.5 after Stage 1.3 Divine Character Audit!)

Output ONLY one valid JSON object in crisp scholarly English (no markdown fences, no surrounding commentary), matching this exact structure:

```json
{
  "meta": {
    "title": "Concise idiomatic exegetical title (<=10 words; NEVER append verse references like ': Gen 3:16-21' or stiff academic jargon)",
    "principle": "One-sentence theological/structural principle grounded directly in the passage",
    "principle_type": "direct | abstracted",
    "sensitive": 0
  },
  "segments": [
    {"level": 1, "v_start": 24, "v_end": 27, "title": "Unit title", "basis": "speech", "why": "Why this boundary marks a structural shift"},
    {"level": 1, "v_start": 28, "v_end": 31, "title": "Unit title", "basis": "topic", "why": "Continuous coverage from v_start to v_end without gaps or overlaps"}
  ],
  "observations": [
    {"kind": "repeat", "point": "Objective textual phenomenon grounded in Hebrew/Greek or verse order.", "support": [{"b": 1, "c": 1, "v": 26}]}
  ],
  "layer_notes": {
    "cues": "One full analytical sentence showing how a discourse cue or speaker shift turns the passage (NEVER a bare list; MUST be a string)",
    "seven": "One full analytical sentence noting which actors, places, or time markers are emphasized or conspicuously absent (NEVER a bare inventory; MUST be a string)",
    "repeats": "One full analytical sentence explaining how a repeated Hebrew/Greek root anchors the passage's tension or arc (NEVER a comma-separated Strong's list; MUST be a string)"
  },
  "theses": [
    {"claim": "Substantive exegetical claim (provide 3-5 theses total, at least 2 responding to the 3 Mining Probes above) anchored in original-language morphology or structure.", "support": [{"b": 1, "c": 1, "v": 26}, {"b": 1, "c": 1, "v": 27}]}
  ],
  "answers": [
    {"question": "Exact verbatim question string from Section 6", "answer": "Text-grounded answer.", "support": [{"b": 1, "c": 1, "v": 26}]}
  ],
  "tensions": [
    {
      "issue": "Genuine textual or theological tension rooted in Hebrew/Greek syntax or narrative silence",
      "positions": [
        {"tradition": "reformed", "reading": "Substantive >=40-char text-grounded reasoning for Tradition A without verdict language.", "support": [{"b": 1, "c": 1, "v": 26}]},
        {"tradition": "critical", "reading": "Substantive >=40-char text-grounded reasoning for Tradition B without simplistic strawman dismissal.", "support": [{"b": 1, "c": 1, "v": 26}]}
      ]
    }
  ],
  "allusion_notes": [
    {"ref": {"b": 19, "c": 8, "v": 5}, "note": "Verified cross-passage resonance citing only allowed coordinates."}
  ],
  "divergence_notes": [
    {
      "v": 26,
      "readings": [
        {"trans": ["web", "kjv"], "rendering": "exact phrase", "represents": "What lexical/syntactic choice this rendering reflects"},
        {"trans": ["ylt"], "rendering": "exact phrase", "represents": "Competing rendering nuance"}
      ],
      "note": "Brief explanation of why translations diverge here"
    }
  ],
  "glossary": [
    {"orig": "בָּרָא", "strong": "H1254", "zh": "to create (divine creative act)"}
  ]
}
```

Strict reminders:
- `meta.title`: concise, idiomatic, <= 10 words; NEVER append chapter/verse numbers.
- `layer_notes.cues`, `layer_notes.seven`, `layer_notes.repeats` MUST be **non-empty analytical sentences** (NEVER arrays/objects, NEVER bare comma-separated lists like `H430 (God), H776 (earth)`).
- `theses` MUST contain **3–5 substantive exegetical claims** (not just 2).
- `tensions` MUST contain **at least 2 items**, each with `"issue"` and `"positions"` (array of `>= 2` objects with `"tradition"`, `"reading"` >= 40 chars, and `"support"`).
- Do NOT output `applications`, `insight`, or `hashtags` in this Stage 1b pass — focus 100% of your exegetical precision on pure Observation + Interpretation (`meta`, `segments`, `observations`, `layer_notes`, `theses`, `answers`, `tensions`, `allusion_notes`, `divergence_notes`, `glossary`).
- `glossary` (4–12 curated key terms, max 14): MUST include EVERY pure single-word Greek/Hebrew token cited anywhere in prose; `glossary[].zh` stores a concise 1–4 word contextual English gloss (NEVER paste multi-synonym dictionary dumps).
- Always double-check `(b, c)` coordinates in `support`, keep `divergence_notes[].readings[].trans` as a JSON array (`["kjv"]`), and output ZERO Chinese characters or non-target gibberish.

## 4. Allowed Enum IDs

- **OBS_KIND**: `repeat`, `contrast`, `order`, `actor`, `place`, `time`, `grammar`, `structure`, `quote`, `omission`
- **SEG_BASIS**: `semantic`, `genre`, `rhetoric`, `grammar`, `topic`, `scene`, `chiasm`, `inclusio`, `speech`, `time`
- **TRADITIONS**: `reformed`, `arminian`, `lutheran`, `catholic`, `orthodox`, `anabaptist`, `dispensational`, `covenant`, `pentecostal`, `patristic`, `jewish`, `critical`, `evangelical`, `new_perspective`, `wesleyan`, `other`
