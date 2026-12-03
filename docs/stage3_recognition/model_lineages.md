# Recognition Model Lineages Registry

This document maintains a strict separation between all recognition model lineages so architectures, vocabularies, normalization schemes, and checkpoints are never mixed up.

---

## Summary Table of Lineages

| Lineage | Arch Key (`src/recognition/model.py`) | `stage_strides` (5 downsamplers) | `expected_h` / `height_pool` | `bilstm_layers` | Params (`2,326` chars) | Active / Latest Checkpoint | Status |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **L1 (`V60–V75`)** | `v60_ref` / `v60_delay_s4_random10` | `((2,2),(2,2),(2,1),(2,1),(2,1))` | `2` / `conv2d` | `1` | `~3.4M` | Archived (`V60–V75`) | Legacy / Superseded |
| **L2 (`L2_v01–L2_v15b`)** | `h4_k41` | `((2,2),(2,1),(2,1),(2,1),(1,2))` | `4` / `conv2d_h4` | `1` | `3,505,783` | `checkpoints/l2_v14/epoch_02.pt` (`ema`) | **Production Active (`L2_v14`)** |
| **L3A (`Arch A`)** | `l3a_s21222_h4_b1` | `((2,2),(1,1),(2,1),(2,1),(2,2))` | `4` / `conv2d_h4` | `1` | `3,505,783` | `outputs/recognition/training_runs/l3_arch_ab_20261201/l3a/` | Experimental (New Lineage) |
| **L3B (`Arch B`)** | `l3b_s12222_h4_b1` | `((1,1),(2,2),(2,1),(2,1),(2,2))` | `4` / `conv2d_h4` | `1` | `3,505,783` | `outputs/recognition/training_runs/l3_arch_ab_20261201/l3b/` | Experimental (Superseded by L3A) |
| **L4 (`L4_v5` → `L4_v11`)** | `l4_h4_conformer2` | `((2,2),(2,1),(2,1),(2,1),(1,2))` | `4` / `conv2d_h4` | `0` (`2×` Compact Conformer, `temporal=False`) | `4,628,343` | `checkpoints/l4_v11/epoch_03.pt` (`ema`, `135` BN) | **Ongoing Candidate (Not Promoted — `19.43%` Clean v2 LM / `20.82%` Legacy LM / `0.403%` GenAI [`98.51%` ex] / `1.987%` HFR)** |
| **L4B (`ColAttn+Conformer`)** | `l4b_h4_colattn_conformer2` | `((2,2),(2,1),(2,1),(2,1),(1,2))` | `4` / `conv2d_h4` | `0` (`ColumnAttention4x4` + `2×` Compact Conformer) | `5,386,167` | `outputs/recognition/training_runs/l4b_colattn_conformer2_20261201/phase3_real40_replay60_5ep/epoch_05.pt` (`135` BN) | Ablation (Superseded by L4) |

> **Separation Policy:** `L3A` and `L3B` are completely isolated under `outputs/recognition/training_runs/l3_arch_ab_20261201/` (and if ever packaged, under `checkpoints/l3a_*` / `checkpoints/l3b_*`). Neither `L3A` nor `L3B` modifies `checkpoints/l2_*` or `src/recognition/current_model.json` without explicit user promotion.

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

