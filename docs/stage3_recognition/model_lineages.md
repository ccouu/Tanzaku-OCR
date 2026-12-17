# Recognition Model Lineages Registry

This document maintains a strict separation between all recognition model lineages so architectures, vocabularies, normalization schemes, and checkpoints are never mixed up.

---

## Summary Table of Lineages

| Lineage | Arch Key (`src/recognition/model.py`) | `stage_strides` (5 downsamplers) | `expected_h` / `height_pool` | `bilstm_layers` | Params (`2,326` chars) | Active / Latest Checkpoint | Status |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **L1 (`V60–V75`)** | `v60_ref` / `v60_delay_s4_random10` | `((2,2),(2,2),(2,1),(2,1),(2,1))` | `2` / `conv2d` | `1` | `~3.4M` | Archived (`V60–V75`) | Legacy / Superseded |
| **L2 (`L2_v01–L2_v15b`)** | `h4_k41` | `((2,2),(2,1),(2,1),(2,1),(1,2))` | `4` / `conv2d_h4` | `1` | `3,505,783` | Archived (`L2_v14`) | Superseded by L4/L5 |
| **L3A (`Arch A`)** | `l3a_s21222_h4_b1` | `((2,2),(1,1),(2,1),(2,1),(2,2))` | `4` / `conv2d_h4` | `1` | `3,505,783` | Archived | Abandoned (`+3.77 pp` worse) |
| **L3B (`Arch B`)** | `l3b_s12222_h4_b1` | `((1,1),(2,2),(2,1),(2,1),(2,2))` | `4` / `conv2d_h4` | `1` | `3,505,783` | Archived | Abandoned |
| **L4 (`L4_v5` → `L4_v19`)** | `l4_h4_conformer2` | `((2,2),(2,1),(2,1),(2,1),(1,2))` | `4` / `conv2d_h4` | **`0`** (`2×` 1D Conformer, zero BiLSTM) | `4,628,343` | Archived (`L4_v19`, `14.62%` Clean v3) | Superseded by L5 |
| **L4B (`ColAttn+Conformer`)** | `l4b_h4_colattn_conformer2` | `((2,2),(2,1),(2,1),(2,1),(1,2))` | `4` / `conv2d_h4` | **`0`** (`ColumnAttention4x4` + `2×` 1D Conformer) | `5,386,167` | Archived | Ablation (Superseded) |
| **L5 (`L5_v01` → `L5_v12`)** | `l5_mnv4m_h4_conformer2` | `((2,2),(2,1),(2,1),(2,1),(1,2))` (MNv4-Med) | `4` / `conv2d_h4` | **`0`** (`2×` 1D Conformer, zero BiLSTM; opt. `AuxSpatialStrokeHead`) | `~10.6M` (`2,362` chars) | **`checkpoints/l5_v09/epoch_03.pt`** (`L5_v12` ep01 candidate) | **Pinned Production (`v1.22.1`, `9.94%` Held-Out DBNet)** |
| **L6 (`L6-Base`, `L6A–L6D`)** | `l6_mnv4m_2d_conformer2` (`_alibi`, `_aux2d`) | `((2,2),(2,1),(2,1),(2,1),(1,2))` (MNv4-Med) | `4` / 2D Conformer → `4→1` collapse | **`0`** (`2×` **2D Conformer** with 2D RoPE + opt. horizontal **ALiBi-X** + `DWConv2d(3,7)`, zero BiLSTM) | `10.11M` (`2,362` chars) | **`L6D-ALiBi-SelKL-R2` (`S2e1/S2e2`, `12.62%` Gold12 HW / `13.45%` `val_3ch`)** & `L6A-NoKL-Best` (`13.24%` `val_3ch`) | **Active R&D (Dual-Model iOS L6 Candidate)** |

> **Separation Policy:** `L3A` and `L3B` are completely isolated under `outputs/recognition/training_runs/l3_arch_ab_20261201/` (and if ever packaged, under `checkpoints/l3a_*` / `checkpoints/l3b_*`). Neither `L3A` nor `L3B` modifies `checkpoints/l2_*` or `src/recognition/current_model.json` without explicit user promotion.

---

## Semantic Sub-Lineage Registry (`L5` & `L6`)

All future evaluations use the permanent standard suite **`scripts/recognition/eval_standard_suite.py`** (1–2 char synth Rand/Real × Clean/Heavy-HW/Aug, `heavy_hw_dist_900`, Golden HW `3,140` + Held-Out R5 Real `823` broken down by width bucket `W<=64..W>512`, and `1,000` blanks).

### `L5` Sub-Lineages (`MNv4-Med` + 1D Conformer)

| Semantic ID | Legacy Run ID | Parent | Key Recipe / Role | `val_3ch` (1,010) | `heavy_hw_dist` (900) |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **`L5A-Prod-DBNet`** | `L5_v09` | `L5_v08` | **Pinned production (`v1.18–v1.22.1`)**: 100% DBNet rebase + Aux2D | **11.34%** (61.6% ex) | 7.29% (74.1% ex) |
| `L5B-Default50` | `L5_v10` | `L5A-Prod-DBNet` | Standing default 50/50 real/synth finetune recipe | — | — |
| `L5B-Real90-AuxGate` | `L5_v11` | `L5A-Prod-DBNet` | 90/10 real + Aux2D gate probe | — | — |
| **`L5B-HeavyHW50`** | `L5_v12 ep01` | `L5A-Prod-DBNet` | 50% DBNet real + 50% Heavy-HW Calligraphic Brush | 11.36% (**62.6% ex**) | 3.15% (87.4% ex) |
| **`L5B-Clean-CTCSlice`** | `l5b_vs_l6d_clean` `ep10` | `L5B-HeavyHW50` | Denoised (`-1,692`) + `L5B>30%` `1×` cap + R5 `L5B<20%` 1–2ch slices + 16k fresh variable-blend Dish/Fish synth (`2.5e-4/5e-4`, 10 ep, no KL); **`12.73%` Gold12 (`12.05%` `W>512`!)**, `92.5%` Blanks | 15.42% (53.8% ex) *(needs low-LR cooldown)* | **1.93%** (**92.3% ex**) |
| **`L5B-Clean-Cooldown`** | `l5b_clean_cooldown_4ep` `ep04` | `L5B-Clean-CTCSlice` | **4-ep low-LR cool-down (`5e-5/1e-4`, `blank_w=1.35`)** + 75% denoised real (25% `heavy_real`) + 10% R5 slices + 10% 12k fresh Dish/Fish synth + 5% blanks; `11.71%` cleaned `Gold12`, `10.99%` cleaned `val_3ch`, `92.6%` Blanks | 10.99% *(clean 976)* | **1.67%** (**93.0% ex**) |
| **`L5B-HWv2`** | `l5b_hwv2_4ep` `ep04` | `L5B-Clean-Cooldown` | **Realistic HW v2 (`11k` Dish/Fish + `5k` Freq NonVocab, `4 ep`, `5e-5/1e-4`, `blank_w=1.35`)**: **ALL-TIME BEST `Gold12` (`11.71%`, `W>512 = 11.47%`!)**, **ALL-TIME BEST `HW Freq-MultiStyle` (`10.75%` / `65.2%` ex; `NonVocab 20.31%`!)**, **ALL-TIME BEST `Blanks` (`94.30%`, `57 FP`!)**, `MenuFreq HW+Aug 16.25% (80% ex)`, `+1.96 pp` gap | **10.40%** (`62.4%` ex, *clean 976*) | 2.30% (90.2% ex) |

### `L6` Sub-Lineages (`MNv4-Med` + 2D Conformer, Zero `ResidualBiLSTM`)

| Semantic ID | Legacy Run ID | Parent | Attention / Aux2D / Aug | `val_3ch` (1,010) | `Gold86` Gap | `heavy_hw_dist` (900) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **`L6-Base-S1-Clean`** | `L6_v02 S1 ep10` | Random init | RoPE, 180k Clean Synth (0% real) | — *(1.83% clean)* | — | — |
| **`L6-Base-S2-Aug`** | `L6_v02 S2 ep10` | `L6-Base-S1` | RoPE, 180k Aug Synth (0% real, **root parent of L6A & L6D**) | — *(3.75% Rand 1–2ch)* | — | — |
| `L6A-LiveBN-KL` | `L6_v03` | `L6-Base-S2` | RoPE, live BN + `L5A` KL (50k real cap) | 24.67% | — | 5.51% |
| `L6A-AllDBNet-KL` | `L6_v04` | `L6A-LiveBN-KL` | RoPE, frozen BN + all 135k DBNet + `L5A` KL | 15.54% | +7.12 pp | 4.23% |
| `L6A-HardHW-KL` | `L6_v05` | `L6A-AllDBNet-KL` | RoPE + 24k Hardest Heavy-HW + `L5A` KL | 14.08% | +6.68 pp | 3.02% |
| `L6A-Real85-KL` | `L6_v06` | `L6A-HardHW-KL` | RoPE, 85% real + `L5A` KL (`5e-5/1e-4` S4D) | 13.71% | +6.41 pp | 3.06% |
| **`L6A-NoKL-Best`** | `L6_v07 S3E ep08` | `L6A-Real85-KL` | RoPE, **NO KL** + fresh real-dish HW (**best `L6` real**) | **13.24%** (**61.2% ex**) | **+6.02 pp** | 2.41% (90.3% ex) |
| `L6B-DeLex-Aux2D` | `L6_v08 Aux4F ep03` | `L6A-NoKL-Best` | RoPE + 5-ep uniform-rand DeLex → Packed 2–3 Crop **Aux2D** | 13.65% (58.1% ex) | +6.32 pp | 2.04% (92.2% ex) |
| `L6B-FreqNV-Aux2D` | `L6_v09 S2 ep04` | `L6A-NoKL-Best` | RoPE + real 1–2ch ×4 + freq non-vocab HW + **Aux2D** | 14.62% (56.4% ex) | +7.10 pp | 1.74% (**92.3% ex**) |
| `L6C-ALiBi-FreqNV-Aux2D` | `L6_v10 S2 ep02/03` | `L6A-NoKL-Best` | **ALiBi-X ON** + real 1–2ch ×4 + freq non-vocab + **Aux2D** | 14.92% (`11.08%` R5_Std) | +7.18 pp | **1.71%** (92.2% ex) |
| `L6C-ALiBi-Polish` | `L6_v11` | `L6C-ALiBi-FreqNV` | *(Cancelled early)* 5-ep real polish | — | — | — |
| `L6D-RoPE-HeavyAug` | `L6_v12 ep06` | **`L6-Base-S2`** | RoPE, **`heavy_real` spatial aug** + `drop=0.2` + `WD=1e-3` + `Gold86×2` + **Aux2D** (6 ep, no KL) | 21.06% (40.2% ex) | +7.79 pp | 3.54% (86.4% ex) |
| **`L6D-ALiBi-HeavyAug`** | `L6_v13 ep06` | **`L6-Base-S2`** | **ALiBi-X ON** exact A/B of `L6D-RoPE` (beat `L6D-RoPE` every epoch; **`22.64%` Real 2-ch**) | **20.60%** (40.5% ex) | **+7.28 pp** | **3.15%** (87.3% ex) |
| `L6D-ALiBi-KL-Polish` | `L6_v14 S1e05` *(stopped)* | `L6D-ALiBi-HeavyAug` | **ALiBi-X ON** + `drop=0.2` + `WD=1e-3` + 100% `heavy_real` + `L5A` KL (`1e-4/2e-4`, over-regularized) | 20.14% (43.5% ex) | +6.93 pp | 3.47% (86.8% ex) |
| **`L6D-ALiBi-CTCSlice`** | `l6d_alibi_ctcslice` `S2e04` (`S2e02` best `Gold12`) | `L6D-ALiBi-HeavyAug` | **ALiBi-X ON** + `drop=0.10` + `WD=1e-4` + 50% `heavy_real` + **20% Virtual Real CTC 1–2ch Slices (`77,023`)** + **Aux2D** (`3e-4/6e-4 → 1e-4/2e-4`, no KL); **`14.38%` MenuFreq 1–2ch Clean**, `16.06%` `Gold12` Held-Out | 17.90% (47.5% ex) | +8.39 pp | 2.80%–2.99% (88.1% ex) |
| **`L6D-ALiBi-SelKL-CTCSlice`** | `l6d_alibi_selkl_ctcslice` `ep10` | `L6D-ALiBi-CTCSlice` | **ALiBi-X ON** + **Selective KL=0.25** (`teacher_pred == y_true` & `P_blank < 0.90`) + **`76,697` Disjoint CTC 1–2ch Slices** (`2.5e-4/5.0e-4`, 10 ep); **`12.95%` `Gold12` Held-Out HW (best `L6` HW, ties `L5B` `12.90%`!)**, `38.46%` Real 1-ch, `90.9%` Blanks | 14.71% (54.3% ex) | +7.22 pp | 2.97% (87.8% ex) |
| **`L6D-ALiBi-SelKL-Polish`** | `l6d_alibi_selkl_polish` `ep06` | `L6D-ALiBi-SelKL-CTCSlice` | **ALiBi-X ON** + Zero-KL Polish (`1e-4/2e-4`, 6 ep) + `86% <=256` / `14% >256` + **`140,961` R3 Disjoint 1–2ch Slices**; `14.59%` `val_3ch`, `26.25%` MenuFreq Clean+Aug, `12.33%` `Gold12 W<=256` | 14.59% (54.5% ex) | +7.10 pp | 2.84% (89.1% ex) |
| **`L6D-ALiBi-SelKL-R2`** | `l6d_alibi_selkl_r2_l5b` `S2e1` / `S2e2` | `L6D-ALiBi-SelKL-CTCSlice` | **ALiBi-X ON** + **`L5B-HeavyHW50` Selective KL=0.20** (`8 ep × 250k`, `1.5e-4/3e-4`, `blank_w=1.25`) → **`2 ep` Zero-KL Cool-Down** (`5e-5/1e-4`) + `140,961` R3 Disjoint Slices; **`12.62%` `Gold12` Held-Out HW (ALL-TIME BEST across L5 & L6!)**, **`12.50%` MenuFreq Clean / `25.00%` Clean+Aug (ALL-TIME BEST!)**, `92.6%` (`S1e8`) / `91.3%` (`S2e2`) Blanks | **13.45%** (`56.8%` ex; `S2e1`: `13.51%`, **`57.0%` ex**) | +6.37 pp | 2.30% (`S1e6`) / 2.67% (`S2e1`) |
| **`L6D-Clean-Drop25`** | `l5b_vs_l6d_clean` `ep10` | `L6D-ALiBi-SelKL-R2` | **ALiBi-X ON + `dropout=0.25`** + Denoised (`-1,692`) + `L5B>30%` `1×` cap + R5 `L5B<20%` slices + 16k fresh variable-blend Dish/Fish synth (`2.5e-4/5e-4`, 10 ep, no KL); **`7.06%` (`89.0%` ex) 1–2ch Real HW+Aug**, **`29.38%` (`66%` ex) MenuFreq HW+Aug**, beat `L5B-Clean` head-to-head on `val_3ch` (`-0.68 pp`) & `R5_Std` (`-1.89 pp`) | 14.74% (55.3% ex) *(needs low-LR cooldown)* | **+5.62 pp** | **1.93%** (**92.4% ex**) |
| **`L6D-Clean-Drop25-CD`** | `l6d_clean_drop25_cooldown_4ep` `ep04` | `L6D-Clean-Drop25` | **4-ep low-LR cool-down (`5e-5/1e-4`, `blank_w=1.35`, `dropout=0.25`)** on identical clean+fresh mix; `11.55%` cleaned `val_3ch`, `13.21%` cleaned `Gold12`, `17.25%` `HW Freq-MultiStyle`, `5.88%` `1–2ch Real HW+Aug`, `90.3%` Blanks | 11.55% *(clean 976)* | +3.29 pp | 1.95% (`91.9%` ex) |
| **`L6D-D25-SelKL-HWv2`** | `l6d_d25_selkl_hwv2` `S2e1` / `S2e2` | `L6D-Clean-Drop25-CD` | **ALiBi-X + `drop=0.25` + `L5B-CD-e04` Selective KL=0.20 (`4 ep`) → Zero-KL Cool-Down (`2 ep`) + 16k Realistic HW v2**; **`12.62%` cleaned `Gold12` (`W<=64 = 0.00%`, `W<=256 = 12.04%`!)**, **`11.86%` `HW Freq-MultiStyle` (`NonVocab 22.18%`)**, **ALL-TIME BEST `1–2ch MenuFreq Clean` (`5.00%` / `92%` ex) & `HeavyHW` (`11.25%` / `86%` ex)**, `R5_Std 5.80% (78.4% ex)`, `91.2%` Blanks | **11.49%** (`60.9%` ex `S2e2`, *clean 976*) | +3.29 pp | 2.34% (`90.4%` ex) |

---

## Architectural Differences (`L2` vs `L3A` vs `L3B`)

All three H4 lineages use `mobilenetv4_conv_small.e2400_r224_in1k` with `expected_h=4`, `height_pool='conv2d_h4'` (`Conv2d(960, 256, kernel=(4,1))`), orientation conditioning (`0`=horizontal, `1`=native vertical rotated 90° CCW), 2 residual temporal Conv1d blocks, 1 packed residual BiLSTM (`128` hidden/direction), and total stride `(H/16, W/4)` (`T = W // 4` across buckets `64, 128, 256, 384, 512`).

They differ strictly in **where the 5 spatial downsamplers place height and width strides**:
- **`L2` (`h4_k41`)**: `((2,2), (2,1), (2,1), (2,1), (1,2))` — downsamples height in stages 0–3, holds height at stage 4 (`1,2`).
- **`L3A` (`l3a_s21222_h4_b1`)**: `((2,2), (1,1), (2,1), (2,1), (2,2))` — keeps `32×W/2` spatial resolution through stage 1 (`(1,1)`), deferring one height downsample to stage 4 (`(2,2)`).
- **`L3B` (`l3b_s12222_h4_b1`)**: `((1,1), (2,2), (2,1), (2,1), (2,2))` — keeps full `64×W` input resolution through the stem (`(1,1)`), deferring the first `(2,2)` downsample to stage 1 and keeping `(2,2)` at stage 4.

---

## Lineage 3 (`L3A` & `L3B`) Shared Training Curriculum (`2026-12-01`)

Both `L3A` and `L3B` are trained from deterministic random initialization (`pretrained=False`, `2,326` chars matching `L2_v14`, buckets `64/128/256/384/512`, `per_crop_std(std_floor=0.05, valid_only=True)`, `H=64`) on the **exact same 3-phase dataset**:

1. **Phase 1 — Clean Synthetic Foundation (Epochs 1–10, `100,000` samples/epoch):**
   - 100% clean synthetic (`appearance="clean"`) across all 15 training fonts (strictly disjoint from HFR held-out fonts), 50% H / 50% V.
   - **42% 1-char & 2-char lines** (`21,000` 1-char in `64px` bucket covering all `2,326` chars + `21,000` 2-char in `128px` bucket).
   - **20% dedicated digit & price lines** (plus digit boost inside 1–2 char lines).
   - **38% TRAIN-only menu terms & random 3–8 char vocab strings**.
   - BN running stats live (`freeze_bn_buffers=False`), `lr=3e-4` (matching `L2_v01`), cosine decay to `0.1×`, `ema_decay=0.999`.
2. **Phase 2 — Appearance Curriculum (Epochs 11–15, `100,000` samples/epoch):**
   - **55% clean** (`55,000`) : **30% mild augmentation** (`30,000`: `mild`/`dilate`/`erode`) : **15% heavy augmentation** (`15,000`: `heavy_blur`, `heavy_combined`, `heavy_low_contrast`, `heavy_menu_glare`, `heavy_uneven_bg`).
   - Starts from Phase 1 `epoch_10.pt` (`ema`), BN live (`freeze_bn_buffers=False`), `encoder=5e-5`, `head/temporal/recurrent=1e-4`.
3. **Phase 3 — Real Menu Transfer (Epochs 16–20, `160,000` samples/epoch):**
   - **40% Real Crops** (`64,000`, sampled proportionally from `L2_v14`'s `125,794` R3–5 `3×/2×/1×` pool across Phase 1 + Phase 2 + Batch 5 + Batch 6, `eff_px_per_char >= 18.0`, `vw <= 512`).
   - **60% Replay** (`96,000` = `16,000` verified blanks [`10%`] + `80,000` synthetic replay incl. Phase 2 `55/30/15`, underline, short `64/128`, unique OOV76, and low-contrast/general replay).
   - Starts from Phase 2 `epoch_05.pt` (`ema`), **all 147 BN buffers frozen (`freeze_bn_buffers=True`)**, `encoder=3e-5`, `head/temporal/recurrent=1e-4`, `blank_nll_weight=0.5`.

---

## Verified Benchmark Comparison (`EMA`, `overlap512`, `2,326` chars, `2026-12-01`)

| Metric | `L2_v14` (Active `h4_k41`) | `L2_v15b` (Gentler Stage B) | `L3A` (`20 ep`) | `L3B` (`20 ep`) | **`L4` (`Conformer2`, `20 ep`)** | `L4B` (`ColAttn+Conf2`, `20 ep`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Params / BN Buffers** | `3.51M` / `147` | `3.51M` / `147` | `3.51M` / `147` | `3.51M` / `147` | **`4.63M` / `135`** | `5.39M` / `135` |
| **GPU `bs=32` `W=256 / 512`** | `14.68 / 26.25 ms` | `14.68 / 26.25 ms` | `19.33 / 36.19 ms` | `20.00 / 39.47 ms` | **`14.68 / 27.17 ms`** | `17.49 / 32.26 ms` |
| **Checkpoint SHA-256** | `abafc02f...` | `260421be...` | `c6669d3d...` | `e02706d1...` | `91b86961...` | `4aecb69f...` |
| **HFR Overall / `len1` / `len2`** | `2.677%` | `2.935%` / `4.83%` / `4.24%` | `3.109%` / `1.83%` / **`0.67%`** | `3.404%` / `7.83%` / `2.98%` | **`2.833%` / `1.50%` / `1.04%`** | `4.751%` / `12.00%` / `1.56%` |
| **GenAI 101–130 (CER / Exact)** | `0.927%` / `95.30%` | `0.967%` / `95.54%` | `1.128%` / `94.80%` | `1.773%` / `92.82%` | **`0.564%` / `98.02%`** | `0.967%` / `95.30%` |
| **Blank25 / BorderBlank200 FPR** | `0.0%` / `8.0%` | `0.0%` / `8.0%` | `0.0%` / `9.0%` | `0.0%` / `10.5%` | `0.0%` / `36.0%` | `0.0%` / `18.0%` |
| **Combined 13,414 — Greedy** | `26.85%` (`40.55%` ex) | `27.01%` (`40.43%` ex) | `30.62%` (`37.05%` ex) | `32.87%` (`32.36%` ex) | **`26.53%` (`42.18%` ex)** | `26.98%` (`41.75%` ex) |
| ↳ `≤512px` / `>512px` (Greedy) | `27.15%` / `24.47%` | `27.33%` / `24.51%` | `30.87%` / `28.62%` | `33.22%` / `30.11%` | **`26.91%` / `23.54%`** | `27.33%` / `24.22%` |
| ↳ R5 Standard (5,063) — Greedy | `16.09%` (`52.28%` ex) | `16.34%` (`51.97%` ex) | `18.74%` (`48.39%` ex) | `21.07%` (`43.20%` ex) | **`15.55%` (`54.79%` ex)** | `16.12%` (`53.25%` ex) |
| **Combined 13,414 — CharLM v3** | **`24.79%`** (`44.85%` ex) | **`24.79%`** (`44.74%` ex) | `28.95%` (`41.37%` ex) | `30.89%` (`36.76%` ex) | `24.99%` (**`46.56%` ex**) | `25.42%` (`45.47%` ex) |
| ↳ `≤512px` / `>512px` (CharLM v3) | `25.14%` / `21.99%` | `25.13%` / `22.10%` | `29.26%` / `26.55%` | `31.33%` / `27.47%` | `25.42%` / **`21.65%`** | `25.81%` / `22.35%` |
| ↳ R5 Standard (5,063) — CharLM v3 | `15.00%` | `15.06%` | `18.10%` | `19.78%` | **`14.82%`** (`14.78%` RAW) | `15.47%` |
| **OOV76 Held-Out (17) — Greedy** | `4/17` (`40.71%`) | `7/17` (`37.17%`) | `9/17` (`35.40%`) | `6/17` (`41.59%`) | **`9/17` (`27.43%`, `17.65%` ex)** | **`9/17` (`27.43%`)** |
| **OOV76 Held-Out (17) — CharLM v3** | `4/17` (`37.17%`) | `7/17` (`35.40%`) | `8/17` (`30.09%`) | `5/17` (`41.59%`) | **`8/17` (`28.32%`)** | `7/17` (`27.43%`) |

### Key Conclusions
1. **`L4` (`l4_h4_conformer2`) is a breakthrough new lineage:** On the exact same 20-epoch curriculum (only 5 real epochs!), `L4` crushed `L3A` by **`-4.09 pp` Combined Greedy** (`26.53%` vs `30.62%`) and ALREADY beat our mature `L2_v14` production model on **Combined Greedy (`26.53%` vs `26.85%`, `+1.63 pp` exact)**, **R5 Std (`15.55%` Greedy / `14.82%` CharLM v3)**, **`>512px` (`23.54%` Greedy / `21.65%` CharLM v3)**, **GenAI (`0.564%` / `98.02%` exact!)**, **HFR `len_1` (`1.50%`)**, and **OOV76 (`9/17`, `27.43%` CER)** — at virtually identical GPU speed to `L2` (`14.68 ms` at `W=256`, `27.17 ms` at `W=512`). Only `BorderBlank200 FPR` (`36.0%` vs `8.0%`) needs a short border-blank polish before production consideration.
2. **`L4` beat `L4B` (`ColumnAttention4x4`):** Adding `4×4` column attention before `Conv2d(4,1)` cut `BorderBlank200 FPR` in half (`36.0% → 18.0%`), but regressed Combined Greedy (`+0.45 pp`), `CharLM v3` (`+0.43 pp`), GenAI (`+0.40 pp`), and especially HFR (`2.833% → 4.751%`, `len_1 1.50% → 12.00%`) while adding `+758K` params and `+19%` latency. Keep **`L4`** clean without `ColumnAttention4x4`.
3. **`L2_v14` remains the active production model** (`src/recognition/current_model.json` untouched).

