# Menu Layout Grouping, 3-Layer Storage & Contextual OCR Recovery

Date: 2026-12-02  
Status: **Stage 1–3 Core Engines & Offline Validation COMPLETE** (`src/layout/`, `term_categories` populated, Category Bias passed `11.67:1` gate, Price-Column Bias passed `22:0` gate with `0/500` adversarial false conversions). **Next remaining stages: Interactive Inspector UI wiring & iOS/Dart port (`1.5.0` IPA).**

---

## 0. Current Stage & Remaining Work Tracker

| Stage / Component | Status | Evidence / Artifact | What Is Left |
| :--- | :---: | :--- | :--- |
| **A. Along-Axis Font-Size Splitter** | **DONE** (Python + Dart) | `src/detection/seg_polygons.py`, `ppv6_postprocess.dart`, `8/8` Py tests, `0.95%` surgical rate on `5,166` crops (`fontsize_split_inspection.html`) | Visual review of `fontsize_split_inspection.html` + bundle in next iOS IPA. |
| **B. 3-Layer Storage & 12-Category Schema** | **DONE** | `src/layout/schema.py`, `term_categories_db.py`, `ConfirmedLayoutStore` | Wire inspector UI save/load to `ConfirmedLayoutStore`. |
| **C. Offline VLM Term Categorization** | **DONE** (`24,651` terms) | `29,385` rows in `culinary_menu_v4_20261202.db` (`term_categories`) + `lexicon_index_v4_20261202.json.gz`, `0` failed batches | None (re-run only when new cohorts are added to lexicon). |
| **D. Tilt-Invariant Item & Section Grouping** | **DONE** (Python) | `src/layout/item_grouping.py`, `5/5` unit tests, 12-page visual audit (`menu_grouping_inspection.html`) | Tune edge thresholds after reviewing `menu_grouping_inspection.html`; port Level 1 (`dish↔price`) to Dart for iOS popup cards. |
| **E. Exact CTC-Forward Fuzzy Recovery** | **DONE** (Python) | `src/layout/ctc_fuzzy_recovery.py`, unit tested | Wire top-3 suggestion chips into Inspector UI; offline Top-1/Top-3 recall audit on `Clean Held-Out v2`. |
| **F. Uncertainty-Gated Category Decoding Bias** | **DONE & GATE PASSED** (`11.67:1`!) | `src/layout/contextual_bias_decoder.py`, `3/3` unit tests, **2,000-crop held-out benchmark PASSED** (`35` repaired vs `3` regressed, `-0.23 pp` CER, `+0.80 pp` exact) | Wire into Inspector side-by-side view (`Greedy / CharLM v3 / Category-Biased / Fuzzy`) + optional Dart port for iOS. |
| **F2. Layout-Inferred Price-Column Bias** | **DONE & GATE PASSED** (`22:0`!) | `src/layout/price_bias_decoder.py`, `3/3` unit tests, **2,199 true-price + 500 adversarial benchmark PASSED** (`22` repaired / `0` regressed, `-0.237 pp` CER, `+0.591 pp` exact, `0/500` adversarial false conversions) | Wire into Inspector side-by-side view & optional Dart port for iOS. |
| **G. Interactive Labeling Inspector UI** | **NOT STARTED** | — | Add editable role colors, drag-editable `dish↔price` links, manual section boxes, side-by-side 4-mode outputs, and `ConfirmedLayoutStore` persistence to `src/recognition/menu_inspector.py`. |
| **H. Next iPhone IPA (`1.5.0`)** | **READY TO BUILD** | `L4_v11` packaged, `lexicon_index_v4` + `culinary_menu_v4` ready, font-size splitter in Dart | Build & download `L4v11-PPv6-1.5.0` IPA (optional: include Dart port of Level 1 grouping & category bias). |
| **I. Restaurant Context Prior (Optional)** | **DEFERRED** | — | Only consider after Inspector UI confirms real-world labeling bottleneck. |

---

## 1. Purpose & Core Principles

This subsystem adds **layout understanding**, **menu item & section grouping**, and **CTC-rescored fuzzy lexicon suggestions** around the existing OCR pipeline (`PP-OCRv6_small_det` + `L4` Conformer-2 + `CharLM v3` + `lexicon_index_v4` / `culinary_menu_v4`).

**Non-negotiable design invariants:**
1. **Never merge OCR crops:** Dish names, descriptions, and prices remain separate OCR crops (preserving `L4`'s `H=64` scaling, `Conv2d(4,1)` vertical alignment, and `≤512px` `CharLM v3` coverage).
2. **Never overwrite raw visual evidence:** Greedy logits, unbiased `CharLM v3` predictions, context-assisted suggestions, and fuzzy alternatives are kept separate; the original crop stays visible at all times.
3. **Candidate-only suggestions vs. confirmed ground truth:** Layout grouping and VLM/lexicon suggestions are **never** treated as automatic ground truth. User-confirmed labels are stored in a separate file with explicit `confirmation_source` provenance and an append-only audit log.
4. **Zero val/test leakage:** Only `split == "train"` pages and terms populate reusable `term_categories` / co-occurrence priors.

---

## 2. Three-Layer Storage Architecture

| Layer | Storage Path | Mutability | Responsibility |
| :--- | :--- | :--- | :--- |
| **Layer 1: Immutable OCR Crops** | `labeled_crops.jsonl` / `clean_heldout_v2.jsonl` | Immutable | Owns `crop_id`, `polygon`, `orientation_flag`, `crop_policy_version`, raw OCR outputs, and optional `logits_ref`. Referenced strictly by `crop_id`. |
| **Layer 2: Layout & Grouping Suggestions** | `data/processed/layout/<cohort>/layout_suggestions_v1.jsonl` | Re-generable (`candidate_only: true`) | One JSON object per `page_id` storing `region_roles`, `sections`, `item_groups`, `edge_margin`, `needs_review`, and `provenance` (`geometry_algo`, `page_tilt_deg`, `vlm_model`). |
| **Layer 3: User-Confirmed Truth** | `reviews/menu_layout_confirmed.json` + `reviews/menu_layout_audit.jsonl` | Append-audited human truth | Stores confirmed `confirmed_items`, `confirmed_sections`, and `confirmed_texts` with mandatory `confirmation_source` (`visual_typed`, `accepted_greedy`, `accepted_charlm`, `accepted_context_suggestion`, `accepted_fuzzy_suggestion`). |

### Reusable Offline Term Categories (`culinary_menu_v4_20261202.db`)
Rather than trapping VLM category tags inside per-page JSONs, reusable term-to-category mappings are stored canonically in SQLite (`src/layout/term_categories_db.py`):

```sql
CREATE TABLE IF NOT EXISTS term_categories (
    canonical_jp TEXT NOT NULL,
    category TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 1.0,
    source TEXT NOT NULL DEFAULT 'vlm_train',
    PRIMARY KEY (canonical_jp, category)
);
```

This enables `< 1 ms` read-only category voting in both the Python inspector and future offline iPhone builds with zero runtime VLM calls.

---

## 3. Canonical 12-Category Menu Taxonomy

Defined in `src/layout/schema.py` (`MENU_CATEGORIES`):
1. `sashimi_seafood` (刺身・お造り・寿司・海鮮)
2. `yakitori_grill` (焼き物・串焼き・焼肉・鉄板)
3. `fried_tempura` (揚げ物・天ぷら・唐揚げ・フライ)
4. `noodles` (ラーメン・うどん・そば・パスタ)
5. `rice_donburi` (ご飯物・丼・チャーハン・お食事)
6. `soup_nabe` (鍋・汁物・おでん・煮物)
7. `appetizer_salad` (前菜・一品・おつまみ・サラダ)
8. `alcohol_sake_shochu` (日本酒・地酒・焼酎・梅酒)
9. `alcohol_beer_cocktail` (ビール・サワー・ハイボール・ワイン)
10. `soft_drink_cafe` (ソフトドリンク・お茶・コーヒー)
11. `dessert` (デザート・甘味・アイス)
12. `course_set_modifier` (コース・定食・ランチ・トッピング)
*(plus `other` fallback)*

---

## 4. Tilt-Invariant 5-Stage Item & Section Grouping (`src/layout/item_grouping.py`)

`group_menu_page(regions, page_id=..., term_categories=...)` executes deterministically in `< 1 ms` per page:

1. **Role Pre-Tagging (`_classify_roles`):**
   - `price`: strict currency/numeric regex (`¥`, `円`, `税込`, `税抜`, `3–5` digits) with no dish noun.
   - `tier_token`: short `1–4` char tier markers (`並`, `上`, `特上`, `小/中/大`, `S/M/L`, `グラス/ボトル`, `1合/2合`, `単品/セット`).
   - `heading`: pure category keywords (`PURE_SECTION_HEADINGS`) or visually prominent headings (`short_side >= 1.25 × page_median`), plus uniform-price section headers (`全品380円`). Normal-size dish/drink items (`生ビール`, `ハイボール`, `ラーメン`) stay `dish_name`.
   - `description`: smaller `short_side < 0.80 × parent.short_side` positioned directly below (`H`) or to the left (`V`) of a dish.
2. **Tilt & Perspective Handling (Zero Image Warping):**
   - **Local OBB Basis `(u_d, v_d)`:** Every candidate edge `(dish d, price p)` is projected onto `d`'s own rotated reading axis `u_d` and cross-axis normal `v_d`, with bidirectional ray alignment (`cross_d` and `cross_p`), local scale consistency (`≤ 2.6×`), and angle consistency (`≤ 18°` mod 90°).
   - **Virtual Page Deskew:** Computes the length-weighted circular median angle `θ_page` (mod 90°) and rotates coordinates by `-θ_page` purely for 2D section/column math.
3. **Asymmetric Line-of-Sight Edge Scoring:**
   - Horizontal (`ori == 0`): same-line right (`dish → price`) or photo-card below (`dish ↓ price`).
   - Vertical (`ori == 1`): same-column below (`dish ↓ price`) or traditional R→L left (`price ← dish`).
   - Hard line-of-sight check rejects any edge blocked by an intervening `dish` or `heading`.
4. **Global Assignment & 1-to-Many Expansion:**
   - **Exact Hungarian min-cost bipartite matching** (`_hungarian_min_cost`) assigns each price to at most one dish without cross-column stealing.
   - **1-to-many tier expansion** attaches collinear sibling prices (`並 / 上 / 特上`, `グラス / ボトル`) to the same `ItemGroup.price_ids` and maps nearby `tier_token` boxes into `tier_map`.
   - **Wrapped-name merge** joins unpriced line-1 + priced same-size line-2 into `name_ids`.
5. **Margin Confidence & 2D Section Voting:**
   - Computes `edge_margin = second_best_cost - best_cost` (`needs_review = true` when `margin < 0.35` or dish is unpriced on a priced menu).
   - Assigns items to nearest 2D heading in deskewed space; if a section has no lexical heading category, votes using `term_categories` from `culinary_menu_v4.db`.

---

## 5. Exact CTC-Forward Fuzzy Lexicon Recovery (`src/layout/ctc_fuzzy_recovery.py`)

`rescore_fuzzy_candidates(...)` avoids pure edit-distance hallucinations:
1. Retrieves top-`K` (`15`) bounded edit-distance neighbors from `lexicon_index_v4` (`max_ed = 1` for `≤ 3`-char strings, `2` for longer strings).
2. Computes exact **CTC Forward Log-Probability** `ctc_forward_logprob(logp_tc, target_ids)` directly against `L4`'s `[valid_T, 2327]` log-probs.
3. Surfaces only candidates within `ctc_nll_margin` (`3.5`) of greedy log-prob, ranked by `-ctc_logprob`, with `auto_replace_allowed = False` (suggestion-only).

---

## 6. Uncertainty-Gated Category Decoding Bias (`src/layout/contextual_bias_decoder.py`)

`decode_with_category_bias(...)` runs unbiased `CharLM v3` first, then applies a bounded category `CategoryPrefixTrie` bonus (`bonus_per_char=0.22`, `max_bonus=0.90`) **only** when all hard guards pass:
- Skips `≤2`-char crops (`short_string_guard`), numeric/price crops (`numeric_price_guard`), and visually confident crops (`mean_peak_prob >= 0.92 && min_margin >= 2.0`).
- Rejects any biased hypothesis whose exact CTC-forward visual NLL drops by more than `1.60` nats vs. unbiased (`visual_nll_guard_reject`).

### Verified Offline Benchmark (`2,000` Real Held-Out `Clean Held-Out v2` Crops, `L4_v11` EMA)
Report: `outputs/layout/contextual_bias_bench_20261202/contextual_bias_bench_report.json`

| Metric | Unbiased `CharLM v3` | **Category-Biased `CharLM v3`** | Delta / Ratio |
| :--- | :---: | :---: | :---: |
| **CER (`16,304` truth chars)** | `19.80%` | **`19.57%`** | **`-0.23 pp`** |
| **Exact Match (`2,000` crops)** | `46.60%` | **`47.40%`** | **`+0.80 pp`** |
| **Crops Repaired vs. Regressed** | — | **`35` repaired / `3` regressed** (`5` neutral) | **`11.67 : 1`** (Gate `≥ 3.0` **PASSED**) |
| **Char Edits Repaired vs. Introduced** | — | **`40` repaired / `3` introduced** | **`13.33 : 1`** |
| **Safety Guards Triggered** | — | `644` confident skip, `32` NLL-drop reject, `32` price guard, `24` short guard | Zero wild hallucinations |

---

## 6b. Layout-Inferred Price-Column Decoding Bias (`src/layout/price_bias_decoder.py`)

When 2D layout evidence (`compute_price_layout_confidence`) indicates a crop aligns with ≥2 other prices in a column/row or sits in a clean `dish → price` slot (`p_price >= 0.65`), `decode_with_price_bias(...)` applies a **bounded** (`<= +2.0` logit cap, scaled by `p_price`) per-character bias toward price symbols (`¥`, `￥`, `$`, `円`, `税込`, `税抜`, digits `0–9`, kanji digits `〇一二三四五六七八九十百千万`, and punctuation `,.()-/~`) during CTC beam decoding.

**5 hard safety guardrails:**
1. **No-op on already-valid prices** (`already_valid_price`) and price-column text allowlist (`時価`, `無料`, `売切`, `各`, etc.).
2. **Visual-confidence skip:** skips non-price text when `mean_peak_prob >= 0.90 && min_margin >= 1.8`.
3. **Bounded logit cap (`+2.0`):** never overrides clear non-price strokes.
4. **Post-decode price-grammar gate:** rejects any biased hypothesis that does not form a valid price string (`invalid_price_grammar_reject`).
5. **Exact CTC-forward visual NLL drop guard (`<= 2.2` nats):** rejects edits that contradict visual log-probabilities.

### Verified Offline Benchmark (`2,199` True Price + `500` Adversarial Non-Price Held-Out Crops, `L4_v11` EMA)
Report: `outputs/layout/price_bias_bench_20261202/price_bias_bench_report.json`

| Split & Metric | Unbiased `CharLM v3` | **Price-Biased `CharLM v3`** | Delta / Gate |
| :--- | :---: | :---: | :---: |
| **True Price CER (`2,199` crops / `9,280` chars)** | `6.940%` | **`6.703%`** | **`-0.237 pp`** |
| **True Price Exact Match (`2,199` crops)** | `83.220%` | **`83.811%`** | **`+0.591 pp`** |
| **True Price Repaired vs. Regressed** | — | **`22` repaired / `0` regressed** (`5` neutral) | **`22 : 0` (∞)** (Gate `≥ 5.0` **PASSED**) |
| **True Price Char Edits Repaired vs. Introduced** | — | **`22` repaired / `0` introduced** | **`22 : 0`** |
| **Adversarial Non-Price (`500` dish/note crops @ `p_price=0.90`)** | — | **`0 / 500` false conversions** (`0.00%`) | **`0.00%`** (`294` unchanged, `163` confident skip, `40` grammar reject, `2` already valid, `1` allowlist) |

Sample verified repairs: `九八◎ → 九八〇`, `五〇種 → 五〇円`, `¥ユ50 → ¥250`, `(税込Y 660) → (税込¥ 660)`, `78o → 780`, `60。 → 600`, `赤五〇 → 六五〇`, `4石0円 → 450円`, `120] → 120円`, `6O5 → 605`, `(12g) → (128)`, `¥ ,100 → ¥ 1,100`.

---

## 7. Along-Axis Font-Size Splitting & Evaluation Isolation

- **Implementation:** `split_mixed_fontsize_polygon` in `src/detection/seg_polygons.py` (Python) and `_splitMixedFontSize` in `apps/menu_camera_flutter/lib/pipeline/ppv6_postprocess.dart` (Dart/iOS).
- **Empirical Audit (130 verified R3–5 menu pages, `5,166` baseline crops):** Fires surgically on **`49 / 5,166` (`0.95%`)** of crops (`1.00%` on Retty B6, `0.27%` on GenAI 101–130). Visual audit: `outputs/detection/fontsize_split_audit_20261202/fontsize_split_inspection.html`.
- **Historical & Future Evaluation Isolation:**
  - Frozen crop-level benchmarks (`data/processed/recognition/clean_heldout_v2_20261201/clean_heldout_v2.jsonl`, `13,269` crops) remain untouched for apples-to-apples recognizer evaluation.
  - Detector/splitter changes are evaluated on an **End-to-End Page-Level Track** (merged page CER & dish recall), and new cropped cohorts record an explicit `crop_policy_version`.
  - VLM content-addressed caching (`src/data/vlm_efficiency.py`) hashes decoded crop pixels + polygon geometry, preventing any cache collision between unsplit and split crops.

---

## 8. Code & Verification Pointers

- **Modules:**
  - `src/layout/schema.py` — 3-layer dataclasses, 12-category taxonomy, `ConfirmedLayoutStore`
  - `src/layout/item_grouping.py` — tilt-invariant 5-stage grouping engine + Hungarian matcher
  - `src/layout/ctc_fuzzy_recovery.py` — exact CTC forward log-prob fuzzy rescoring
  - `src/layout/term_categories_db.py` — `term_categories` SQLite schema & read-only loader
  - `src/layout/contextual_bias_decoder.py` — uncertainty-gated category prefix-trie decoder
  - `src/layout/price_bias_decoder.py` — layout-inferred price-column bias decoder
- **Tests (`11/11` passing):** `tests/layout/test_menu_layout_grouping.py`, `tests/layout/test_contextual_bias_decoder.py`, `tests/layout/test_price_bias_decoder.py`
  ```powershell
  .venv-recognition\Scripts\python.exe -m pytest tests/layout/ -q
  ```
- **Phased Rollout Gates:**
  1. **Phase 1 (Inspector UI):** Render colored roles, editable `name ↔ desc ↔ price[]` links, manual section categories, and `ConfirmedLayoutStore` persistence.
  2. **Phase 2 (CTC Fuzzy Suggestions):** Measure Top-1 / Top-3 recall and false-suggestion rate on `Clean Held-Out v2`.
  3. **Phase 3 (Category-Biased Decoding):** Tag `lexicon_index_v4` terms into the 12 categories via text-only VLM, gate bias on visual uncertainty, and require `errors_repaired / errors_introduced >= 3.0` before enabling by default.
