> This report consolidates the entire **L2 (Lineage 2, H4 `h4_k41`)** recognition family from random initialization (`L2_v01`) through promoted **`L2_v08`** and **`L2_v09` candidate** (`2026-11-28`). For older H2/mean-pooling lineages, see [V60–V75](v60_v75_dataset_training_summary.md) and [current status](current_status.md).

# L2_v01–L2_v09: datasets, purpose and weight setup

All L2 models share the **`h4_k41`** architecture: **MobileNetV4 Conv Small** → learned `Conv2d(960, 256, kernel=(4,1))` height collapse (encoder height `H=4`, delayed horizontal stride `4`) → orientation conditioning (`0` horizontal, `1` native vertical rotated 90° CCW) → two residual depthwise-separable temporal Conv1d blocks → **one packed residual BiLSTM (128 hidden units per direction)** → CTC classifier. **L2 means Lineage 2, not two BiLSTM layers.**

- **Main weight lineage:** `Random init` → `L2_v01 (P1→P2)` → `L2_v02` → `L2_v03` → `L2_v04` → `L2_v05` → `L2_v06` *(promoted 2026-11-19, 1,779 chars)* → `Dishlex50` → `1901` → `2012/2170` *(Retty300/Mag/Batch3)* → `2250` *(Batch 4 `per_crop_std`)* → `Phase 1+2 Recrop` → **`L2_v07`** *(64px/128px short focus)* → **`L2_v08`** *(promoted 2026-11-28, fixed orientation + hand-drawn underline)* → **`L2_v09` candidate** *(Batch 5 `200×7` mixed-batch)*.
- **Vocabulary evolution (append-only, blank `0` preserved):** `1,779` (`L2_v01–L2_v06`) → `1,901` → `2,012` → `2,170` → **`2,250`** (`L2_v07–L2_v09`).
- **Preprocessing evolution:** `L2_v01–L2_v06` used ImageNet mean/std and width buckets `128/256/384/512`. From `l2_mix25_25_45_5` (`2026-11-26`) onward, all runs use **`per_crop_std`** (`std_floor=0.05`, `valid_only=True`). From **`L2_v07`** (`2026-11-27`) onward, width buckets are **`64/128/256/384/512`**.

---

## L2_v01–L2_v06: glyph foundation, YOLO transfer, and hard-pair replay (1,779 chars)

### Dataset and purpose

| Version | Training dataset (per epoch) | Purpose and actual training |
|---|---|---|
| **L2_v01 Phase 1** *(former H4 V81)* | **160,000 synthetic:** 40% single-char (64k); 15% each random 2/3/4/5-char strings (24k each). **80k H / 80k V.** 15 font binaries, 6 procedural backgrounds; 25% clean, 35% mild, 20% erode, 20% dilate. Zero real crops. | Learn glyph identity and CTC alignment from random weights before menu-language structure. **2 epochs / 5,004 updates / 320,000 presentations.** |
| **L2_v01 Phase 2** | **160,000 synthetic:** 70% V71-style menu sequences (112k), 10% single-char (16k), 20% random 2–4 char strings (32k). **80k H / 80k V; 521/521 curated terms.** 43% clean, 42% mild, 15% morphology. Zero real crops. | Integrate menu sequences while retaining explicit glyph replay. **8 epochs / 20,016 updates / 1,280,000 presentations.** |
| **L2_v02** | **128,000 synthetic:** 15% digits (19.2k), 15% kanji-numerals (19.2k; 7,922 `〇`, 3,696 `零`), 35% random strings lengths 1–16 (44.8k), 35% dish vocab (44.8k). **64k H / 64k V; 521/521 curated terms.** Zero real crops. | Strengthen numbers, Japanese numerals, and short text. **5 epochs / 10,005 updates / 640,000 presentations.** |
| **L2_v03** | **21,900:** 40% old YOLO real menu crops (8,760 = 2,920 unique parents ×3 from 225 train menus) + 60% synthetic replay (13,140). | First real-menu domain transfer on L2 lineage. **5 epochs / 3,435 updates / 109,500 presentations.** |
| **L2_v04** | **58,400:** 20% YOLO real crops (11,680) + 80% synthetic (46,720: hard phrases, 1-char, digits/numerals/random replay; 50/50 H/V). | Broaden real-menu generalization with hard-pair synthetic replay. **5 epochs / 4,575 updates / 292,000 presentations.** |
| **L2_v05** | Same **58,400** hard-pair + 20% YOLO mix as L2_v04, continued for a longer schedule. | Extended convergence on hard pairs and YOLO crops. **10 epochs / 9,150 updates / 584,000 presentations.** |
| **L2_v06** *(promoted 2026-11-19)* | **58,400:** 20% YOLO real crops (11,680) + 40% mined within-5% probability pair lines (`p5pct_pair_line`, 23,360) + 40% general synthetic replay (23,360). | Resolve top confusion pairs while preserving real-menu accuracy. **4 epochs / 3,660 updates / 233,600 presentations.** Selected **epoch 2 EMA** (`d1592d6b…`). |
| **Dishlex50** *(1,779 bridge)* | **120,000:** 20% old YOLO (24k) + 20% standalone dish terms (24k) + 20% menu phrases (24k) + 40% broad synthetic replay (48k; 50/50 H/V). | Expand meaningful dish lexicon coverage prior to vocab expansion. **5 epochs / 9,385 updates / 600,000 presentations.** Selected **epoch 5 RAW** (`359fb52c…`). |

### Starting weights, trainability and BN policy (`L2_v01–L2_v06`)

| Version | Starting checkpoint / state | BN running buffers (`147` buffers) | Base LR (encoder / others) |
|---|---|---|---|
| **L2_v01 P1 / P2** | Fully random init → P1 ep02 RAW | **Update** | `3e-4 / 3e-4` |
| **L2_v02** | L2_v01 P2 ep08 EMA | **Frozen** (bit-identical) | `2e-6 / 5e-6` |
| **L2_v03** | L2_v02 ep04 RAW (`ff9c019f…`) | **Frozen** | `2e-6 / 5e-6` |
| **L2_v04 / L2_v05 / L2_v06** | L2_v03 ep05 RAW → L2_v04 ep04 RAW → L2_v05 ep10 RAW | **Frozen** | `1e-6 / 2.5e-6` |
| **Dishlex50** | L2_v06 ep02 EMA (`d1592d6b…`) | **Frozen** | `5e-7 / 1e-6` |

---

## Vocabulary expansion & PP-OCRv6 transition (`1,779 → 1,901 → 2,170 → 2,250` chars)

### Dataset and purpose

| Stage / Experiment | Vocab | Training dataset (per epoch) | Purpose and actual training |
|---|---:|---|---|
| **1901 Expansion & Digit Recovery** (`L2_menu1901_digit_recovery`) | `1,901` | **Stage A.1/A.2:** 100k (80k synth + 20k old YOLO). **Digit Recovery A:** 100k = 20% YOLO (13.5k old + 6.5k new Tabelog 542 parents) + 24% digit/price synth + 56% other synth (with old-only teacher KL). | Append 122 characters (`1779→1830→1901`) and recover digits/parentheses. Selected **Digit A ep03 RAW** (`7fcf4b34…`, research candidate). |
| **Retty300 / Magazine / Retty Batch 3** (`l2_retty_batch3_ppv6_20261126`) | `2,170` | **PP-OCRv6_small_det poly960** replaces legacy YOLO for new real crops: Retty300, Magazine pages, and Retty Batch 3 (`300` restaurants) + heavy upsample/low-contrast synth + **5–10% verified blank negatives** (real gap/texture + procedural + border-ink blanks). | Transition to PP-OCRv6 polygon crops, add verified blank-negative rejection, and expand vocab to `2,170` chars via two-stage Stage A (new rows) → Stage B (full model, frozen BN). |
| **Retty Batch 4 (`100×7`) & `per_crop_std` Mix** (`l2_mix25_25_45_5_lr1e4_5e4_20261126`) | `2,250` | **64,800/epoch:** Retty Batch 4 (`100` restaurants × 7 photos) + Batch 3 + prior real menus + Magazine TRAIN + **10% verified blanks** (`real_gap_texture`, `real_texture`, `textured`, `border_ink`) + heavy low-contrast & new-char synthetic. | Expand vocab to **`2,250` chars** (`2,251` classes), switch input normalization from ImageNet to **`per_crop_std(std_floor=0.05, valid_only=True)`**, and validate higher adaptation LRs (`1e-4 / 5e-4`). |
| **Phase 1+2 Hardened PP-OCRv6 Recrop** (`l2_phase1_phase2_5ep_lr1e4_3e4_20261127`) | `2,250` | **64,800/epoch:** **45% fresh real menus (29,160):** `14,580` Phase 1 (`7,882` unique crops from 544 selected Retty+Tabelog pages) + `14,580` Phase 2 (`9,830` unique crops from 640 Retty B3+B4 pages), all re-cropped with hardened PP-OCRv6 (OBB `w/h<0.85`, border/blur/thin-strip gates, anisotropic multi-line split) & re-labeled with `gemini-3.8-flash` Rule 12 (`thinking_budget=0`, `0` 504s) + **45% synthetic replay** + **10% verified blanks (6,480)**. | Train on clean, orientation-fixed, Rule 12 real-menu crops. **5 epochs / 5,070 updates / 324,000 presentations.** Selected **ep05 EMA** (`dcf1f55e…`). |

---

## L2_v07 → L2_v08 (Promoted) → L2_v09 Candidate (`2,250` chars, `per_crop_std`, `64–512 px` buckets)

### Dataset and purpose

| Version | Training dataset (per epoch) | Purpose and actual training |
|---|---|---|
| **L2_v07** (`l2_short64_128_focus_2ep` → `ep3_4`) | **64,800/epoch:** **24.7% short-text focus (16,000):** `8,000` 1-char crops in new **`64 px` bucket** (all 2,250 vocab chars ≥3×, H & V, 12 fonts) + `8,000` 2-char crops in `128 px` bucket (50% real 2-char menu terms, 50% random vocab pairs) + **45% all real menu replay (29,160: Phase 1 + Phase 2)** + **20.3% general synthetic replay (13,160)** + **10% verified blanks (6,480)**. | Eliminate single- and two-character weakness without real-menu regression. **4 total epochs / 4,060 updates** (`2ep` at `3e-5/1e-4` + `2ep` polish at `1.5e-5/5e-5`). Packaged as `checkpoints/l2_v07/epoch_04.pt` (`40ed774b…`, EMA). |
| **L2_v08 Orientation-Fix Bridge** (`l2_v08_fixed_real30_2ep`) | **64,800/epoch:** **30% fixed real menus (19,440: 9,720 Phase 1 + 9,720 fixed Phase 2** after `0° vs 180°` CTC confidence guard flipped 11 upside-down VLM-rotated pages / 109 TRAIN crops) + **25% short 64/128px focus (16,200)** + **35% general synthetic replay (22,680)** + **10% verified blanks (6,480)**. | Remove upside-down real-crop misalignment while preserving short-text & HFR gains. **2 epochs / 2,030 updates.** (`03933171…`, EMA). |
| **L2_v08** *(promoted 2026-11-28, active registry)* (`l2_underline_focus_2ep`) | **64,800/epoch:** **20% hand-drawn colored underline & crossing-line synthetic (12,960:** disjoint 8,783 menu terms rendered via `ImageDraw` wobbly polylines crossing character strokes across 8 opaque pen colors & 5 translucent highlighters, 65% H / 35% V) + **45% all real menu replay (29,160: Phase 1 + Fixed Phase 2)** + **12.5% short 64/128px replay (8,100)** + **12.5% general synthetic replay (8,100)** + **10% verified blanks (6,480)**. | Fix `+25–38 pp` collapse on hand-drawn underlines, colored highlights, and table/menu rules crossing glyphs. **2 epochs / 2,030 updates.** Promoted **ep02 EMA** (`cbb0186b…`; beat 4-epoch polish on 11/12 real cohorts & Blk25). |
| **L2_v09 Candidate** *(not yet promoted)* (`l2_retty_batch5_200x7_20261128`) | **80,000/epoch:** **50% all real menu replay (40,000):** `20,000` **NEW Retty Batch 5** (`200` new restaurants × 7 photos → `1,075` MENU pages → `9` upside-down pages caught by `0°/180°` guard pre-VLM → **`17,600` unique eligible TRAIN crops** across all 5 buckets including `64 px`) + `10,000` Fixed Phase 2 (`9,830` unique) + `10,000` Phase 1 (`7,882` unique) = **`35,312` unique real crops total**; plus **15% hand-drawn underline (12,000)** + **12.5% short 64/128px focus (10,000)** + **12.5% general synthetic replay (10,000)** + **10% verified blanks (8,000)**. Verified `97.6%` (`1,222/1,252`) mixed real+synthetic batches. | Double real-menu diversity to close the `~22 pp` train→test generalization gap. **4 epochs / 5,008 updates / 320,000 presentations** (`batch_size=64`). Candidate **ep04 EMA** (`7448c590…`). |
| **L2_v09 + Radical-Fish 1,000** *(diagnostic)* (`l2_v09_radical_fish_1000`) | **64,000 (1 epoch):** **40% all real menu replay (25,600: 12.8k Batch 5 + 6.4k Phase 2 + 6.4k Phase 1)** + **30% high-stroke & shared-radical 1–2 char Kanji (19,200:** 45% fish-radical `魚` [25 Kanji] + 55% `酉/竹/鳥/金/虫/草/雨/麺` [71 Kanji] + contrast pairs with mild low-res 22–38px / blur / tilt aug) + **30% other replay (19,200: 10% blanks + 10% underline + 10% general/short synth)**. | Probe targeted improvement on `≥16`-stroke & shared-radical Kanji (`+2.91 pp` real recall, `-5.75 pp` low-res synthetic, but `+4.84 pp` HFR `len_1` drift due to 30% concentration on 96 Kanji). **1 epoch / 1,000 updates.** (`6aacc6cf…`). |

### Starting weights, optimization and BN policy (`Phase 3 → L2_v09`)

| Version | Starting checkpoint / state | Base LR (encoder / head) | Batch / Updates / EMA | BN policy |
|---|---|---|---|---|
| **Phase 3 Recrop** | `l2_mix25_25_45_5` ep05 RAW | `1e-4 / 3e-4` | `64` / `5,070` / `0.999` | 147 buffers frozen (`0.0` diff) |
| **L2_v07** (`ep1–2` → `ep3–4`) | Phase 3 ep05 EMA → ep02 RAW | `3e-5/1e-4` → `1.5e-5/5e-5` | `64` / `4,060` / `0.999 → 0.998` | 147 buffers frozen (`0.0` diff) |
| **L2_v08 Bridge (`real30`)** | L2_v07 ep04 EMA (`40ed774b…`) | `1.5e-5 / 5e-5` | `64` / `2,030` / `0.998` | 147 buffers frozen (`0.0` diff) |
| **L2_v08** *(promoted)* | `real30` ep02 EMA (`03933171…`) | `3e-5 / 1e-4` | `64` / `2,030` / `0.998` | 147 buffers frozen (`0.0` diff) |
| **L2_v09 Candidate** | **L2_v08 ep02 EMA** (`cbb0186b…`) | `5e-5 / 1.5e-4` | `64` / `5,008` / `0.999` | 147 buffers frozen (`0.0` diff) |
| **L2_v09 + Radical-1000** | L2_v09 ep04 EMA (`7448c590…`) | `3e-5 / 1e-4` | `64` / `1,000` / `0.996` | 147 buffers frozen (`0.0` diff) |

All `Phase 3 → L2_v09` runs used local RTX 3070 via `src.recognition.pipeline` / `trainer_v2.run_training()`, fresh AdamW with cosine decay to `0.1×`, BF16 forward with FP32 canonical CTC + valid-frame blank NLL, zero teacher KL, `per_crop_std(std_floor=0.05, valid_only=True)`, and all 147 BN running buffers verified bit-identical (`max_bn_diff == 0.0`).

---

## Comparable Results Progression (`EMA`, FP32 Canonical Greedy CER ↓)

| Benchmark | Phase 3 (`ep05`) | **L2_v07** (`ep04`) | **L2_v08** *(promoted)* | **L2_v09 Candidate** (`ep04`) | L2_v09 + Radical-1000 |
|---|---:|---:|---:|---:|---:|
| **HFR Overall (`3,600`)** | `6.568%` | `3.707%` | `3.298%` | **`2.783%`** (`2.751%` RAW) | `3.321%` |
| **HFR `len_1` (`600`)** | `37.83%` | `12.00%` | `10.83%` | **`4.83%`** (`4.67%` RAW) | `9.67%` |
| **HFR `len_2` (`672`)** | `24.03%` | `6.03%` | `4.61%` | **`3.12%`** | `5.88%` |
| **GenAI 101–130 (`404`)** | `2.015%` | `1.612%` | `1.773%` | **`1.330%`** (`93.56%` ex) | `1.450%` |
| **Underline `pen_bottom` / `double`** | — | `29.23%` / `43.68%` | `9.48%` / `16.19%` | **`7.16%`** / **`11.81%`** | — |
| **Blk25 / BdrBlk200 FPR** | `24.0%` / `5.5%` | `24.0%` / `5.0%` | `24.0%` / `8.5%` | `24.0%` / `7.5%` | **`20.0%`** / **`6.5%`** |
| **Batch5_VAL (`2,347`, NEW)** | — | — | `30.70%` | **`27.99%`** | `28.09%` |
| **Batch5_TEST (`2,447`, NEW)** | — | — | `29.23%` | `26.39%` | **`26.29%`** |
| **Phase1_VAL / TEST** | `33.72%` / `30.95%` | `33.60%` / `30.75%` | `32.73%` / `30.68%` | **`28.93%`** / `27.88%` | `29.14%` / **`27.73%`** |
| **Phase2_VAL / TEST (fixed)** | `31.80%` / `31.19%`* | `31.99%` / `30.07%` | `31.32%` / `29.67%` | `29.02%` / **`27.27%`** | **`28.45%`** / `27.43%` |
| **RettyB4_VAL / TEST** | `28.82%` / `34.32%` | `29.26%` / `33.82%` | `28.48%` / `32.88%` | `25.95%` / **`30.74%`** | **`25.85%`** / `30.96%` |
| **Retty300_VAL / TEST** | `37.35%` / `30.71%` | `36.73%` / `30.64%` | `37.19%` / `30.06%` | **`32.36%`** / **`26.68%`** | `33.05%` / `26.94%` |
| **Mag_VAL / TEST** | `39.89%` / `46.50%` | `40.64%` / `46.76%` | `38.94%` / `45.71%` | **`37.05%`** / **`43.81%`** | `37.24%` / `44.20%` |

*\*Phase 3 `Phase2_TEST` (`31.19%`) was measured prior to flipping the 2 upside-down VLM-rotated TEST pages (which cut `Phase2_TEST` by `-1.09 pp`).*

---

## Evidence and artifact locations

| Version | Packaged checkpoint / experiment root | Key evidence |
|---|---|---|
| **L2_v01–L2_v06** | `checkpoints/l2_v01/` .. `checkpoints/l2_v06/` | `outputs/recognition/training_runs/h4_k41_l2_v01_*` .. `h4_k41_l2_v06_p5pct_pairs_ep04/` |
| **L2_menu1901** | `checkpoints/l2_menu1901_digit_recovery/` | `outputs/recognition/training_runs/l2_1901_digits4_real40_1000/` |
| **Phase 3 Recrop** | `outputs/recognition/training_runs/l2_phase1_phase2_5ep_lr1e4_3e4_20261127/` | `evaluation/report_phase3_final.json`, `report_hfr_genai_blk25.json` |
| **L2_v07** | `checkpoints/l2_v07/epoch_04.pt` (`ema`) | `outputs/recognition/training_runs/l2_short64_128_focus_ep3_4_20261127/evaluation/report_ep3_4_final.json` |
| **L2_v08 (Promoted)** | `checkpoints/l2_v08/epoch_02.pt` (`ema`) · `src/recognition/current_model.json` | `outputs/recognition/training_runs/l2_underline_focus_2ep_20261128/evaluation/report_underline_focus_final.json` |
| **L2_v09 Candidate** | `outputs/recognition/training_runs/l2_retty_batch5_200x7_20261128/downloads/batch5_4ep/epoch_04.pt` | `evaluation/report_batch5_v09_final.json`, `manifests/batch_mixing_audit.json`, `candidates/char_lm_batch5_candidates.json` |
| **Radical-1000** | `outputs/recognition/training_runs/l2_v09_radical_fish_1000_20261128/downloads/radical_1000/epoch_01.pt` | `evaluation/report_complex_kanji.json`, `evaluation/report_radical_1000_final.json` |
