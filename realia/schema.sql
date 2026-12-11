-- Project 166 (bibleome 考古與時代背景): Structured Historical Realia & Cultural Codes Corpus
-- Strictly read-only 0% GPU lookup table for Stage 1b (I-layer), Stage 1.5 (A-layer bridge), and Public API.
-- NEVER queried by Stage 1a Pure O (stage1a_pure_o.py).

CREATE TABLE IF NOT EXISTS bibleome.historical_realia (
  atom_id                    VARCHAR(80)  NOT NULL PRIMARY KEY,
  category                   ENUM('realia','inscription','institution','cultural_code','anti_myth') NOT NULL,
  culture_sphere             ENUM('egyptian','ane_mesopotamian','canaanite_israelite','persian','second_temple_jewish','greco_roman','general') NOT NULL DEFAULT 'general',
  title_en                   VARCHAR(180) NOT NULL,
  title_zh                   VARCHAR(180) NOT NULL,
  -- triggers JSON: {"strongs": ["H8179"], "eras": ["pentateuch","monarchy","exile"], "books": [5,10], "refs": [{"b":41,"c":10,"v_start":23,"v_end":27}], "keywords_en": ["needle"]}
  triggers_json              JSON         NOT NULL,
  priority                   TINYINT      NOT NULL DEFAULT 50,
  material_fact_en           TEXT         NOT NULL,
  material_fact_zh           TEXT         NOT NULL,
  -- Mandatory for category='cultural_code' (Anti-Parallelomania: Shared World vs Textual Contrast)
  shared_vs_contrast_en      TEXT         NULL,
  shared_vs_contrast_zh      TEXT         NULL,
  modern_misreading_trap_en  TEXT         NOT NULL,
  modern_misreading_trap_zh  TEXT         NOT NULL,
  -- Functional equivalent feeding ONLY Stage 1.5 applications[].bridge
  social_mechanism_en        TEXT         NOT NULL,
  social_mechanism_zh        TEXT         NOT NULL,
  consensus_tier             ENUM('tier_1','tier_2') NOT NULL DEFAULT 'tier_1',
  -- provenance JSON: {"primary_sources": [...], "museum": "...", "accession_no": "...", "license": "CC0|CC-BY-4.0|Public Domain", "era_note": "..."}
  provenance_json            JSON         NOT NULL,
  -- Optional CC0/Public-Domain museum artifact metadata for website card
  image_url                  VARCHAR(500) NULL,
  image_credit               VARCHAR(260) NULL,
  status                     ENUM('active','retired') NOT NULL DEFAULT 'active',
  updated_at                 TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  INDEX idx_realia_cat_sphere (category, culture_sphere, status),
  INDEX idx_realia_tier (consensus_tier, status),
  INDEX idx_realia_prio (priority, status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
