# Bibleome Project 166 — Historical Realia & Cultural Codes Editorial Constitution

## Six Non-Negotiable Objectivity Firewalls

1. **Physical Isolation from Pure O (`stage1a_pure_o.py`)**:
   - `historical_realia` is NEVER imported or queried in Stage 1a.
   - `observations[]` remains 100% single-passage textual observation.
2. **Mandatory Verifiable Primary Provenance**:
   - Every atom must cite at least one verifiable primary source (ancient text/inscription/ORACC/Perseus/Josephus/Philo/Dead Sea Scrolls/museum accession/biblical cross-verse evidence) and license status (`CC0`, `CC-BY-4.0`, `Public Domain`, or `Scholarly Consensus`).
   - Zero verbatim copying from copyrighted modern commentaries.
3. **Strict Consensus Tiering (`tier_1` vs `tier_2`; `tier_3` rejected)**:
   - `tier_1`: High scholarly consensus backed by contemporary primary evidence or direct archaeological excavation.
   - `tier_2`: Mainstream hypothesis with scholarly debate, OR contextual parallel derived from later Rabbinic sources (Mishnah/Talmud AD 200–500). Prompt ALWAYS injects conditional framing ("scholarly hypothesis / later parallel — do not state as proven fact").
   - `tier_3`: Speculative legends, apologetic hype, or outdated 19th-century guesses — REJECTED at validation.
4. **Anti-Myth Guard (`category='anti_myth'`)**:
   - Actively blocks popular folk archaeology myths (e.g., "Eye of the Needle small gate", "folded napkin means I'm coming back", "Saul became Paul at conversion") when triggered on target passages.
5. **Anti-Parallelomania (Mandatory for `category='cultural_code'`)**:
   - Every cultural atom MUST fill `shared_vs_contrast_en/zh` explicitly distinguishing (a) Shared Cultural World vs (b) Biblical Textual Contrast/Subversion. Never flatten Scripture into mere borrowing or forced polemic.
6. **Anti-Anachronism (First-Century vs Late Rabbinic Firewall)**:
   - Never treat AD 200–500 Mishnah/Talmud material as automatically descriptive of 1st-century Judea unless corroborated by contemporary 1st-century sources (Josephus, Philo, Qumran/DSS, archaeology, NT itself). Uncorroborated late-Rabbinic atoms MUST be `tier_2` and explicitly note the chronological gap.

## Dual-Channel OIA Injection Contract (0% GPU)
- **Stage 1b (I-Layer)**: Receives ONLY `material_fact` + `shared_vs_contrast` + `modern_misreading_trap` + `provenance` (+ `tier_2` caution / `anti_myth` prohibition). Max 2 atoms per passage.
- **Stage 1.5 (A-Layer `applications[].bridge`)**: Receives ONLY `social_mechanism` (functional equivalent bridging ancient institution to modern life without copying ancient customs literally).
- **Guardrail (`OC1.7`)**: Flags O-layer realia leaks, anti-myth strings, and `tier_2` absolute assertions.
