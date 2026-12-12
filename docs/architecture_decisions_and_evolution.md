# Japanese Menu OCR & Translation — Architecture Decisions & Engineering Evolution

> **Portfolio & Technical Interview Reference**  
> An end-to-end, fully offline iPhone mobile OCR and translation system for real-world Japanese restaurant menus (printed, curved, vertical, mixed-font, and heavily handwritten), built with PyTorch, Core ML, Swift, and Flutter/Dart.

---

## 1. End-to-End Mobile System Architecture

The production iPhone app (**zero** cloud APIs, **zero** Python/JS runtime on device) executes a fully offline shutter-triggered **and** Live Spotlight pipeline using **Swift + Core ML** for vision inference/SQLite and **AOT-compiled Dart** for postprocessing, decoding, semantic slot-tagged translation, and layout grouping:

```mermaid
flowchart LR
    A["iPhone Camera (AVFoundation Macro + Live Spotlight ROI)"] --> B["Detector @960 (Shipped: PP-OCRv6 | Next: MNv4-Med 2-ch DBNet + EmbedHead v3)"]
    B --> C["DBNet Poly + V-Tail H-Price / Slab / Font-Size Splitters"]
    C --> D["Single-Pass CGImage Rectify + Unified FP16 Conformer-2 (N=8 Batch + Top-K=12)"]
    D --> E["Confidence-Gated Adaptive CharLM v6-strict Beam (Dart)"]
    E --> F["Space-Insensitive 3-Stage Lexicon + Semantic Slot-Tagging Parser (5 Langs)"]
    F --> G["Dish-to-Price Matcher v2 + Page-Batched SQLite + Interactive Overlay"]
```

| Metric / Milestone | Baseline (`L2_v14` / Early Mobile) | Current (`L5_v09` Unified FP16 + `D_outer=4px` All-169 MNv4-Med DBNet) | Improvement |
|---|---:|---:|---:|
| **Detector (Human Gold Test / Rank-5 Test)** | `PP-OCRv6` / `3teacher_15ep` (`76.59%` Gold Val) | **`MNv4-Med 2-ch DBNet` (`D_outer=4px` + 169 Gold):** **`88.47%` HW1 Test F1** (`99.42%` Ori) · **`72.01%` R5 Test F1** (`99.79%` Ori) | **`+1.05 pp`** R5 Test F1 over All-86 (`70.96%`); caps giant-box `D_outer` at `4.0 px` |
| **Crop-Level Stroke Supervision (`AuxSpatialStrokeHead`, `16.5K` params)** | Page-level `4-ch RGB+M` (`L5_v06`: `20.36%` HW) | **Crop-level `16×W/2` 2D Stroke/Distractor Head + Residual Gate** (`L5_v08`/`L5_v09`, `0.0 ms` when dropped) | Cuts messy HW CER by **`-0.65 pp`** (`17.17% → 16.52%`) with zero DBNet risk |
| **Recognizer (`L4` → `L5_v08` → `L5_v09` 100%-DBNet Rebase)** | `26.87%` (`L2_v14`) / `11.32%` DBNet (`L5_v08`) | **`L5_v09` (`2,362` chars, 165K DBNet/Gold):** **`9.94%` Held-Out DBNet CER** (`53.34%` exact; `>512 px` **`8.37%`**) · **`16.52%` Old Golden HW** | **Sub-10% DBNet CER (`-1.37 pp` / `+2.98 pp` exact vs `L5_v08`)** |
| **On-Device Core ML Recognition (`160` lines)** | Split FP16 + Dart `log_softmax` (`~6.79 s`, `sumCrop 4,170 ms`) | **Unified FP16 `MenuRecUnified`** (`N=8` batch + fused `log_softmax` + Top-K=`12`) | Eliminated `~2.2 s` Dart unpack/`log_softmax` + `N=1` conformer bottleneck |
| **CharLM Beam Decoding Speed (`13,269` crops)** | `52.01 s` (`8.85M` LM calls) | **`16.72 s` (`3.06M` LM calls)** | **`3.11×` faster** (`-84.5%` frames) |
| **Fuzzy Lexicon Lookup (`275` wrong R5 crops)** | `22,074` Trie nodes (`23.8 ms/crop`) | **`17.5` Trie nodes (`0.25 ms/crop`)**, space-insensitive | **`1,261×` fewer nodes** / **`93.1×` faster** |
| **Dish-to-Price Matching (`37045053` real menu)** | `17.6%` dish match rate (pre-polish) | **`72.0%`** dish match rate (`36/50` dishes, `34/34` prices) + `18/18` unit tests | Handles V-dish→H-price, inline, multi-price & `D+P+D` splits |

---

## 2. Architecture Decisions & Rationale

### Decision 1 — Text Detection: YOLO11n-OBB → `PP-OCRv6_small_det` Polygon (`poly960`)
- **Problem:** Oriented Bounding Boxes (OBB) from YOLO11n-OBB are rigid rectangles. On curved/warped handheld menu photos, OBB either clipped strokes at the ends or included neighboring lines; tightly packed multi-line blocks merged into unreadable multi-row boxes.
- **Change:** Migrated offline training cropping and on-device iOS detection to `PP-OCRv6_small_det` (`box_type='poly'`, `max_side=960`, `thresh=0.20`, `box_thresh=0.45`) with:
  - **Curved-line unwrapping** via paired-boundary arc-length sampling and in-bounds OBB fallback clipping (`BORDER_REPLICATE` artifacts eliminated).
  - **OBB aspect-ratio orientation (`w/h < 0.85` → vertical):** replaced axis-aligned bbox ratio with `cv2.minAreaRect` to stop misclassifying tilted 2-character vertical strips as horizontal.
  - **Anisotropic cross-axis DBNet `prob_map` splitting:** hooks the raw DBNet probability map to cut weak bridges between tightly stacked rows/columns without splitting wide horizontal word spaces.
  - **Border-touch & ultra-thin filtering** (offline training) while relaxing long/thin aspect ratios during mobile inference so narrow *tanzaku* strips are preserved.
- **Outcome:** Rescued `43` flipped `H→V` crops on held-out RettyB3/B4 (`0` `V→H` regressions), cutting CER on flipped crops from **`94.17% → 80.00%` (`-14.17 pp`)** and exact match from **`20.93% → 37.21%`**. Eliminated border-clipped defects (`27.6%` non-OK rate in training) and deployed cleanly on iOS Core ML (`~4 MB`).

---

### Decision 2 — Mixed-Font Inline Box Splitting via DBNet `prob_map` Height Profile
- **Problem:** Japanese menus frequently place a large-font dish name inline with a small-font description or price (e.g., `20px` main title + `10px` subtitle/price). Scaling one combined box to `H=64` either stretches the small font into a blurry low-resolution band or creates an extreme aspect ratio.
- **Change:** Implemented a reading-axis **foreground height envelope** analyzer directly on DBNet's raw `prob_map` (in both Python and Dart `ppv6_postprocess.dart`):
  - Measures per-column (or per-row for vertical text) active probability height along the box.
  - Splits when a sustained step-change in height ratio is detected, while explicitly guarding against false splits on brief small-kana/punctuation dips (`っ`, `ー`, `・`) and very short boxes.
- **Outcome:** Cleanly separates mixed-font horizontal and vertical menu boxes into properly proportioned H64 strips with zero false splits on uniform lines (verified by 4 dedicated unit tests in `detector_diagnostics_test.dart` and shipped in iOS `1.5.0+`).

---

### Decision 3 — Recognizer Architecture: Mean-Pool BiLSTM (`V27/V43`) → Learned `Conv2d` Height Collapse (`L2`) → Compact Conformer-2 (`L4`)
- **Problem:**
  - Early `V27/V43` models used spatial mean-pooling along the height axis, erasing vertical stroke distinctions in dense kanji.
  - Pure BiLSTM (`L2`, `h4_k41`) had slower sequential inference and weaker long-range contextual disambiguation on cursive/handwritten brush menus.
- **Change:**
  - **Height preservation (`H4`):** Kept MobileNetV4 encoder at width stride `4` (`4 px/frame` at `H=64`) with a learned `Conv2d` height-collapse projection (`h4_k41`), plus explicit **orientation conditioning** (`0 = horizontal`, `1 = native vertical rotated 90° CCW`).
  - **Compact Conformer-2 (`l4_h4_conformer2`)** replaces the L2 temporal Conv1d and residual BiLSTM sequence stack with 2 Conformer blocks. L4 retains the MobileNetV4 encoder, learned H4 projection, orientation conditioning and CTC classifier. The Core ML head package retains the historical `RecognizerRecurrentHead` filename. [Model implementation](../src/recognition/model.py) · [Lineage comparison](stage3_recognition/model_lineages.md)
  - **Input normalization & long-line inference:** Switched to valid-pixel-only `per_crop_std` (`std_floor=0.05`) with replicated-edge width bucketing (`[64, 128, 256, 384, 512]`) and `overlap512` (`overlap=100 px`) midpoint-owned frame stitching for strips `>512 px`.
- **Outcome:**
  - Slashed `Clean Held-Out v2` CER from **`26.87%` (`L2_v14` legacy)** → **`18.12%` (`L4_v13`)** → **`17.09%` (`L4_v15` + `CharLM v4`)**, with `R5_std` reaching **`9.19%`** (sub-10% real-world menu CER) and `GenAI 101–130` reaching **`0.443%` (`98.02%` exact)**.
  - **Pure FP16 compatibility:** Unlike `L2` (which suffered FP16 logit drift of `0.569` and failed long-line parity), `L4` Conformer-2 achieved **`+0.0000 pp` CER delta (`0` NaN/Inf, `99.15%` exact agreement)** in pure FP16 on 2,000 real crops and passed Mac Core ML FP16 `.predict()` parity (`32/32` cases, `0` greedy mismatches).

---

### Decision 4 — Training Stability & Curriculum Engineering (Stage A/B Gate, Frozen BN, 5% Blank Negatives, Hard-Partial Mining)
- **Problem:** Expanding a CTC vocabulary to new kanji and fine-tuning on real restaurant crops caused catastrophic forgetting on rare kanji/digits, blank-frame false positives on menu borders, and BatchNorm running-stat drift.
- **Change:**
  - **Mandatory New-Character Stage A/B Gate** compares the `TRAIN`-only character inventory against the exact parent vocabulary. Stage A adapts only the appended classifier rows and emits a checksummed receipt that Stage B verifies before full-model adaptation. The L2 A4+B2 recipe used 4 row-only epochs and 2 full-model epochs with `147/147` BN buffers frozen. Recipes with a verified zero-addition ledger explicitly skip Stage A. [Unified training pipeline](stage3_recognition/unified_training_pipeline.md)
  - **Standing 5% Verified Blank Negatives:** Dedicated valid-frame mean blank NLL on verified text-free backgrounds/borders (zero teacher KL on negatives).
  - **Rank-5 Hard-Partial Mining (`5×`) + Synthetic Digit/Replay Mix (`60%` synth / `40%` real):** Mined hard partial-error Rank-5 crops (`5,077` crops in `L4_v15`) paired with synthetic digit/price, bordered-font, and underline-stress streams using `FrozenAwareEMA`.
- **Outcome:** Adding Batch 7 (`+9,335` clean `TRAIN` crops, `0` OOV) improved `L4_v15` over `L4_v13` across **every** benchmark simultaneously: `-0.66 pp` greedy CER on `Clean Held-Out v2`, `-1.12 pp` on heavily handwritten crops, `-2.07 pp` greedy on Batch 7 held-out, **`0.0%` `Blk25` FPR**, and **`-5.0 pp`** lower `BdrBlk200` border FPR (`31% → 26%`).

---

### Decision 5 — Token-Efficient VLM Data Labeling & Split-Safe Asset Generation
- **Problem:** Transcribing tens of thousands of real restaurant crops individually with vision-language models is costly, slow, and prone to boilerplate hallucinations on blurry crops.
- **Change:**
  - **Coarse-to-Zoom Screening:** Screen EXIF-upright source photos at `768 px`, escalating to `1536 px` only on ambiguous `REVIEW` cases; enforce strict restaurant-grouped `80/10/10` splits (plus dHash near-duplicate grouping) before any paid API calls.
  - **Numbered Crop Canvases (25 crops/canvas) + Rule 12:** Submit each canvas **once** for strict slot-bijective CTC transcription (`OK | TRUNCATED | NOISE | UNCERTAIN`), with content-addressed SHA-256 caching and targeted slot-only repair (`--repair-rounds 1`).
  - **Image-Free Text Enrichment:** Deduplicate accepted `TRAIN` text and run text-only term extraction, semantic splitting, and English translation to build versioned `CharLM`, `Lexicon`, and SQLite DB candidates with zero train/val/test leakage.
- **Outcome:** Processed Retty Batch 7 (`460` Rank 4–5 menus → `12,132` OK CTC crops + `3,638` extracted/translated terms → `Lexicon v5` `26,376` entries, `culinary_menu_v5.db` `61,704` rows, `CharLM v4`) at a fraction of single-crop VLM cost and zero split leakage.

---

### Decision 6 — Decoding: Canonical Greedy → Digit-Neutral 4-Gram `CharLM` Beam (`R1`) → Confidence-Gated Adaptive `CharLM` Beam
- **Problem:**
  1. Pure greedy CTC missed contextual disambiguation on handwritten kanji/kana.
  2. Standard `CharLM` initially degraded prices because flat `log(0.1)` digit smoothing ignored n-gram context (causing `七〇〇円 → 七00円` and `円円円 → 3円円`).
  3. On mobile, fixed `CharLM` beam (`beam=5, topk=6`) ran an `O(2326 log 2326)` sort on **every** CTC frame — including 99.5%-blank frames and 99.9%-confident crops — making `decodeMs` a primary latency bottleneck.
- **Change:**
  - **Canonical parenthesis pooling** before CTC collapse + **R1 short-greedy routing** (`<=2` chars stay greedy).
  - **Exact context-aware `digit_neutral` smoothing:** Replaced flat `log(0.1)` with `P_neutral(d | ctx) = (1/10) Σ_{k=0..9} P(k | ctx)` in both Python and Dart (preserving digit neutrality across `0–9` while respecting whether a digit belongs in that context).
  - **Zero-allocation fixed top-K scan + persistent cross-crop `lmCache` + `_BeamState(p3, p2, p1)`** (eliminating `~4.6M` `MapEntry` allocations and `pref.runes.toList()` thrash per menu).
  - **Confidence-Gated Adaptive `CharLM` Beam Search** (grounded in our `L4_v15` Rank-5 audit showing correct-char margin `7.63` vs. substitution margin `1.43` and correct-crop `min_prob 0.899` vs. wrong-crop `0.508`):
    - **Tier 0 (`min_prob >= 0.92 & min_margin >= 4.0`):** Skip beam search completely (`33.4%` of crops including R1 short).
    - **Tier 1 (moderate):** Standard `CharLM` beam (`beam=5, topk=6`) with frame-adaptive blank skipping (`P(blank) > 99.5%`) and `topk=1` on confident frames (`margin >= 4.0`).
    - **Tier 2 (`min_prob < 0.60 | min_margin < 1.5`):** Deep `CharLM` beam (`beam=8, topk=10`) with blank-margin deletion rescue (`blank_logit - top1_nb < 2.5`).
- **Outcome:**
  - `CharLM v4` cut `L4_v15` `Clean Held-Out v2` CER from `18.88%` (greedy) → **`17.09%` (`-1.79 pp`, `+4.21 pp` exact)**; fixing `digit_neutral` added `-0.058 pp` CER and eliminated digit-context hallucinations.
  - **Adaptive `CharLM` Beam** ran **`3.11×` faster** (`52.01s → 16.72s`, **`-84.5%` expanded frames**, **`-65.4%` LM calls**) while **further improving** CER on every menu stratum (`17.089% → 17.017%` overall, `R5_std 9.187% → 9.123%`, `R5_hw 26.299% → 26.160%`).

---

### Decision 7 — Lexicon Lookup: Blind `ed=2` Levenshtein DFS → 3-Stage Top-10 Logit-Constrained Trie + CTC Pitch Deletion Rescue → Bounded `ed=1` Fallback
- **Problem:**
  - Whenever exact DP segmentation left an unmatched character, the app ran **blind text-only Levenshtein `ed=2` DFS** over the `26,376`-entry Japanese Trie — fanning out across **`22,074` Trie nodes/crop** (`23.8 ms/crop`) and emitting `15.8` noisy candidates before post-hoc CTC rescoring.
  - Sequential per-crop `await` SQLite MethodChannel calls added `80–120` Dart↔Swift round-trips per menu.
- **Change:** Replaced blind `ed=2` DFS with a **3-stage confidence- & logit-guided cascade** + **page-batched SQLite prefetch**:
  - **Stage 1 (Exact Prefix-Trie + DP):** Kept as-is (`len²` compound bonus, protected prices, particle preservation); skip fuzzy completely on Tier-0 high-confidence OCR (`min_prob >= 0.92 & min_margin >= 4.0`).
  - **Stage 2 (Top-10 Logit-Constrained Trie + CTC Pitch-Guided Deletion Rescue):**
    - Confident positions (`prob >= 0.90 & margin >= 3.0`) follow only `{top1}`; uncertain positions follow **`top-10` non-blank CTC logit characters** directly through existing Trie edges; low-confidence positions (`prob < 0.70`) allow 1 skip.
    - **CTC Pitch-Guided Deletion Rescue:** Estimates the line's character pitch `P = median(Δt)` across confident non-narrow peaks (`prob >= 0.90`); inside double-wide blank gaps (`Δt >= 1.5 × P`) that show a blank-logit dip (`blank_logit - top1_nb < 3.5`), injects an optional Trie branch using that gap frame's `top-3` non-blank logits.
  - **Stage 3 (Bounded `ed=1` Fallback):** Triggered *only* when Stage 2 returns `0` hits, capped at `maxEditDistance = 1` and `4,000` node visits with reusable depth row buffers.
  - **Page-Batched SQLite Prefetch + Dart Cache:** Fetches all exact terms across the entire page in **1** Swift SQLite call and caches results in Dart.
- **Outcome (paired benchmark on `275` wrong Rank-5 crops in `lexicon_v5`):**
  - Stage 2 alone cut mean Trie visits from **`22,074 → 17.5` (`1,261×` fewer nodes)**, wall time from **`6.536 s → 0.070 s` (`93.1×` faster, `0.25 ms/crop`)**, and noisy candidates from **`15.84 → 1.29` (`12×` cleaner)**.
  - CTC Pitch Deletion Rescue added **`+0.00 ms` overhead** (`+2.0` visits/crop) while lifting deletion recall from **`0.0% → 25.6%`**, `ed=2` recall **`+10.8 pp`**, and solving **`21.1%` of `ed=3` multi-error dishes** that blind `ed=2` can never find.
  - Cascading Stage 2 → Stage 3 (`ed=1`) recovers single-char overconfident/missed-threshold errors without ever incurring the `22,000`-node `ed=2` explosion.

---

### Decision 8 — On-Device iOS / Core ML Runtime, Layout Bias & Zero-Trust CI
- **Problem:**
  - Core ML cannot export PyTorch `pack_padded_sequence` BiLSTM directly without running backward recurrence through artificial right-padding.
  - Per-crop MethodChannel PNG transfers re-decoded the full photo `40×` per menu; unaligned Dart `Float32List` views and non-contiguous `MLMultiArray` strides caused silent tensor corruption on iOS.
  - Early CI workflows extracted dispatch archives directly into the repo checkout under `contents: write` and used unrestricted `torch.load(..., weights_only=False)`.
- **Change:**
  - **Split Core ML Recognizer Export** runs `RecognizerFeatureExtractor` (`EnumeratedShapes` buckets `64..512`), slices the temporal features in Swift to `valid_T = ceil(valid_W / 4)`, then runs `RecognizerRecurrentHead` (`RangeDim(1..128)`). This protected the L2 backward BiLSTM from padded frames and gives the L4 Conformer head the same valid-prefix interface. The FP16 app export uses a FLOAT16 `mlprogram` with FP32 I/O tensors.
  - **Batched Native Inference & Safe Tensor Transport:** Single `runRecognizerBatch` MethodChannel call + single `CGImage` decode + Core ML `predictions(fromBatch:)` (`MLArrayBatchProvider`) + `ByteData.sublistView` alignment-safe Float32 decoding + background pre-warming + multi-camera macro auto-focus & tap-to-focus.
  - **Optional Layout Grouping, Price-Column Bias & Category Section Voting:** Pairs dish↔price regions geometrically and applies bounded price-column bias (`22:0` repairs/regressions on `2,199` true prices, `0/500` adversarial false conversions).
  - **Zero-Trust Release CI & Code Architecture:** Split download-only fetch (`stage4_fetch_release_assets.yml`, numeric repo asset URLs only) from a read-only macOS build job; isolated staging (`src/deployment/release_assets.py`) verifies every archive member against checked-in `configs/deployment/ios_release_assets.json`; restricted `torch.load` deserialization; all shared inference/evaluation code consolidated under `src/` with zero executable imports from `outputs/`.
- **Outcome:** Reproducible `38.37 MB` FP16 iOS IPA (`32/32` Mac Core ML `.predict()` parity, `0` greedy mismatches, `33/33` Flutter unit tests, `0` analyzer issues, per-stage `detect / post / rec / lm / lookup` millisecond telemetry).

---

### Decision 9 — Normalization and Blank Robustness: ImageNet Statistics → Valid-Pixel Per-Crop Statistics
- **Problem** Early L2 checkpoints inherited ImageNet mean and standard deviation. Per-crop standardization improved magazine and degraded-print recognition but a `0.001` standard-deviation floor let low-contrast background texture produce false characters. Live BN also changed the behavior of the pretrained encoder during short adaptation runs.
- **Change** Measured normalization floors with the same parent, mix and frozen BN policy. Compute mean and variance separately for each RGB channel over valid crop pixels, then replicate the normalized edge for width padding. Continue training at `std_floor=0.05` with verified real, procedural and border-ink blank negatives, and track real-photo blanks independently of procedural blanks. [L2 preprocessing and training lineage](stage3_recognition/l2_v01_v09_dataset_training_summary.md)
- **Outcome** In the five-epoch frozen-BN floor comparison, real-blank development FPR was `37.0%` at `0.001`, `15.2%` at `0.05`, and `10.9%` at `0.08`. The `0.05` arm was selected on validation for the follow-up because it had lower MagVAL and degraded-confusion CER than `0.08`. Replacing part of the procedural texture stream with verified real textures reduced held-out real-blank FPR from `9/52` to `6/52` in the paired follow-up. This was a small-cohort research result, and the ImageNet parent still had lower false-positive rates on those real blanks.

---

### Decision 10 — Recrop and Relabel Selected Menus Before Fine-Tuning
- **Problem** A recognizer could fit a bad crop or noisy label even when the source page contained clear text. Legacy YOLO crops and earlier PP-OCRv6 crops included orientation mistakes, clipped borders and packed lines. Comparing old and new crops against the old YOLO labels gave mixed signals.
- **Change** Recropped only manually selected or VLM-approved menu pages. Rebuilt legacy YOLO crops first, then regenerated Retty Batch 3 and 4 PP crops after the geometry audit showed both batches were affected. Froze source-page splits, kept old crops and labels for comparison, wrote new crops to a separate review bundle, and obtained fresh Rule 12 transcriptions before the five-epoch Stage B continuation. [Recrop and evaluation workflow](stage3_recognition/unified_training_pipeline.md) · Selected-menu review bundle (local `outputs/recognition/curation/selected_menu_recrop_20261127/manual_review/index.html`)
- **Outcome** Phase 1 yielded `10,381` accepted labels and Phase 2 yielded `13,266`. After Stage B, EMA CER moved from `36.15% → 30.95%` on Phase 1 TEST, `35.19% → 31.51%` on Retty Batch 3 TEST, and `52.00% → 46.50%` on Magazine TEST. These are combined recrop, relabel and training results. The run kept all `147` L2 BN buffers bit-identical. Final evaluation report (local `outputs/recognition/training_runs/l2_phase1_phase2_5ep_lr1e4_3e4_20261127/evaluation/report_phase3_final.json`)

---

### Decision 11 — Shared Training and Evaluation Code With Versioned Run Artifacts
- **Problem** Per-run copies of trainers, inference helpers and Colab controllers made it difficult to verify which preprocessing, model state and metric code actually ran. Active tools also depended on executable files inside generated outputs.
- **Change** Put training behind `src.recognition.pipeline`, `trainer_v2.run_training()` and `src.recognition.colab_runner --config`. Give each run a recipe, manifests, vocabulary and checkpoint pins. Smoke-test the unpacked bundle through render, applicable Stage A and Stage B, then verify the remote runtime and first optimizer update. Request Colab A100 first and retry on L4 if A100 allocation fails. Share preprocessing, CTC window ownership, inference and cohort evaluation under `src/recognition/`. Evaluate with pinned checkpoint state, vocabulary, crop and label identities, including the human-selected Retty cohort. [Training runbook](stage3_recognition/unified_training_pipeline.md) · [Evaluation cohorts](stage3_recognition/evaluation_default_cohorts.md)
- **Outcome** Training artifacts live under `outputs/recognition/training_runs/`, one-off evaluations under `evaluation/ad_hoc/`, and packaging under `deployment/`. The workspace path map resolves historical references and lets iOS staging install verified reference archive members under current paths. YOLO crop and review code moved to `archive/yolo_legacy/` and retired V40–V50 launchers and magazine jobs moved to `archive/recognition_legacy/`. The PP pipeline produced `52` crops and `3` canvases from a real Retty photo on GPU with legacy imports blocked. The installed Paddle CPU runtime failed on a oneDNN operator. [Workspace path map](../workspace_paths.json) · [PP-OCRv6 runbook](data/ppocrv6_crop_canvas_pipeline.md) · [Recognition archive](../archive/recognition_legacy/README.md)

---

### Decision 12 — Traceable Menu Inspection and Local Review
- **Problem** A final OCR string concealed whether an error came from page orientation, the detector, rectification, CTC windowing or the language model. The manual review tools also duplicated handlers and trusted too much client-supplied state.
- **Change** The `src.recognition.menu_inspector` web tool runs the shared PP crop worker and displays clickable source polygons, upright crops and recognition strips. Each crop exposes greedy and CharLM outputs, raw and canonical CTC top-five scores by frame, and downloadable logits with window ownership. Inspection mode retains flagged low-score and long/thin proposals for diagnosis while the crop builder's standard training filters remain in effect. Shared manual review handlers verify the loopback request and session write capability, take photo identity from the server inventory, and persist checked decisions. [Inspector runbook](stage3_recognition/l4_menu_inspector.md) · [Security and refactoring handover](security_refactoring_handover.md)
- **Outcome** Reviewers can trace a prediction back to a source polygon and specific CTC frames. Saved inspection images have their own output directory, with storage admission checks and explicit request limits. Local review tests verified denied writes without authorization and successful saves with a session capability.

---

### Decision 13 — Page-Level Spatial Crop Grouping, Price-Column Clustering & Category Section Voting
- **Problem:** Isolated per-crop OCR ignores menu layout structure: aligned price columns (`680円`, `1,200`) and vertical *tanzaku* price tags suffer digit/kanji confusions (`円↔内`, `0↔〇`) when decoded alone, dishes in the same menu section (e.g., `sashimi_seafood`, `drinks_alcohol`, `yakitori_skewers`, `ramen_noodles`) share strong domain vocabulary, and users want linked dish↔price pairs in the tap popup.
- **Change:** Implemented geometric page-level layout clustering and optional Pass-2 contextual biasing in Dart ([layout_grouping.dart](../apps/menu_camera_flutter/lib/pipeline/layout_grouping.dart), [contextual_price_bias.dart](../apps/menu_camera_flutter/lib/pipeline/contextual_price_bias.dart), documented in [menu_layout_grouping_and_storage.md](deployment/menu_layout_grouping_and_storage.md)):
  - **Level-1 Dish↔Price Spatial Grouping & Column Clustering:** Groups crops by reading orientation (horizontal rows vs. vertical *tanzaku* columns), scores aligned price columns (`priceLayoutConfidence`), and links each dish crop to its nearest paired price(s) for popup display.
  - **Bounded Price-Column Decoding Bias:** When `priceLayoutConfidence >= 0.65`, applies a bounded numeric/price contextual bias in Pass-2 decoding with strict rollback guards so non-price lines are never corrupted.
  - **12-Category Section Clustering & Prefix-Trie Bias:** Votes across neighboring dishes via `term_categories` (`31,408` tags in `culinary_menu_v5.db`) to infer each spatial cluster's menu sector (`sectionCategory`) and optionally boosts matching category prefixes (`CategoryPrefixTrie`) in Pass-2 beam search.
- **Outcome:** Passed the `>= 5:1` repair-to-regression gate on `Clean Held-Out v2` (`2,199` true price crops + `500` adversarial non-price crops) with **`22:0` repairs/regressions** (**`-0.237 pp` CER**, **`+0.591 pp` exact match** on prices) and **`0/500` (`0.00%`)** false conversions on adversarial non-price crops. Shipped in iOS `1.5.0+` with independent Settings toggles for **Layout Grouping + Price Bias** and **Category-Biased Decoding + Section Voting**.

---

### Decision 14 — Live Spotlight Mode, Progressive Reticle Batching & Native Shutter Frame Cache (`1.7.1 → 1.7.4-fp16`)
- **Problem:** Shutter-only OCR requires taking a photo and waiting for full-page detection; meanwhile, naive live camera polling burns battery, triggers redundant full-frame PNG encode/decode overhead, resets on minor hand tremor, and stalls after translating the first batch of lines.
- **Change:** Implemented a zero-PNG native live pipeline in `Stage4NativeCamera.swift`, `CoreMLMenuPlugin.swift`, `Stage4CoreMLInference.swift`, and `ios_coreml_backend.dart`:
  - **Native Shutter Frame Cache & Push `watchRun(runId)`:** Cached shutter `CGImage`s natively in Swift (hardware JPEG display, zero Dart PNG round-trip) and replaced 250 ms polling with push `Stream<PageRun>` callbacks.
  - **Live Spotlight Motion & Stability Gating:** Samples `64×64` grayscale ROI directly from `32BGRA` `CVPixelBuffer` (`sampleRoiGrayFromBuffer`), deduplicates frames via `latestFrameGeneration`, tracks hand motion with `128×128` Vision `VNTranslationalImageRegistrationRequest` + scaled MAD tolerance (`14 + thresh * 200`), and exposes a persisted **Stillness Tolerance slider (`2%–15%`, default `6%`)** with `500 ms` hold-still dwell.
  - **Progressive vs. All-at-Once Reticle Draining:** Runs single-shot PP-OCRv6 detection on the ROI (up to `60` boxes) and either drains all boxes in one batch (`All at Once`) or progressively (`3 → 4 → 4 → …` every `150 ms` while held still) with `ValueNotifier` repaint isolation so camera preview stays locked at smooth frame rate.
- **Outcome:** Shipped in `1.7.4-fp16` (`36.70 MB` IPA, `36/36` Flutter parity/widget tests passing, `0` analyzer issues).

---

### Decision 15 — High-CER Crop Triage (`Clean Held-Out v3` / `L4_v16`), Text-Only Retty `CharLM v5`, and Dynamic Neighbor-Contour Overlap Masking (`L4_v17`)
- **Problem:**
  1. Residual `>80% CER` crops in both held-out and `TRAIN` contained rotated crops (`180°`/`270°`) and noisy/misaligned labels.
  2. Menu vocabulary coverage still showed `~53%` unseen dish novelty across new restaurants, but image-scraping + VLM labeling is slow and costly.
  3. On tightly packed or diagonal menu lines, wrapping a DBNet contour in a 4-corner OBB pulls intruding strokes from adjacent lines into the crop.
- **Change:**
  - **Interactive Grid Triage & Rotation Correction:** Built local selector/rotator tools (`serve_high_cer_crop_selector.py`, `serve_crop_rotation_corrector.py`) to curate `Clean Held-Out v3` (`13,033` rows: `236` noisy rows quarantined, `47` rotated crops fixed) and `L4_v16` cleaned `TRAIN` (`233,200` rows: `476` noisy base crops / `1,207` rows quarantined).
  - **Zero-Image Retty Menu Text Scraping (`retty_menu_text_scraper.py`):** Scraped `1,000 / 1,000` Retty restaurants' `__NUXT_DATA__` menu text (`0` blocks, `0` images), strictly excluded all `151` overlapping held-out restaurant IDs (`9,985` rows), and built candidate **`lexicon_index_v6_20261204.json.gz`** (`26,376 → 56,117`, `+29,741` new menu items) and **`char_lm_4g_v5_2326.json.gz`** (`+32,524` unique in-vocab menu items, cap-5 weighted).
  - **Dynamic Neighbor-Contour Overlap Masking (`src/data/overlap_mask.py`):** Evaluated 4 masking/normalization variants on `Batch 7 Held-Out` (`L4_v16` + `CharLM v5`): masking `neighbor_OBB & ~self_contour` clipped own margins (`+0.08 pp` CER regression), and excluding masked pixels from `per_crop_std` drifted from training stats (`+0.37 pp` vs standard norm), whereas **`neighbor_contour & ~self_contour` + Hard Mask + Head/Tail Mean Fill + Standard `per_crop_std`** cut CER by **`-0.34 pp`** across all `716` overlapping crops and **`-0.82 pp`** on heavy (`>=5%`) overlaps. Applied to `4,074` overlapping Batch 6/7 `TRAIN` crops to train **`L4_v17`** (`233,200` rows, 100% label-aligned with `L4_v16`) and queued for iOS `1.8.0-fp16`.
- **Outcome:**
  - **`CharLM v5`** beat **`CharLM v4` 4-for-4** across both `L4_v15` and `L4_v16` on `Clean Held-Out v3` and `Batch 7 Held-Out` with zero held-out restaurant leakage.
  - **`L4_v17` + `CharLM v5`** set new all-time bests on **both unmasked and overlap-masked held-out benchmarks**: `Clean Held-Out v3` **`15.791%` CER / `57.646%` exact**, `Batch 7 Held-Out` (raw) **`15.562%` CER / `58.366%` exact**, `GenAI 101–130` **`0.443%` / `98.27%` exact**, and on the `716` overlapping Batch 7 held-out crops cut Greedy CER by **`-0.30 pp`** (`23.20% → 22.91%`, `0.00 pp` exact drop) and heavy-overlap (`>=5%`) `CharLM v5` CER by **`-0.89 pp`** (`21.86% → 20.97%`, `54.08%` exact — closing the `+2.15 pp` exact-match gap seen before overlap-masked training).

---

### Decision 16 — Custom MobileNetV4-Conv-Medium 2-Channel DBNet (`P_h / P_v`), Synthetic Stressor Diagnosis & Hard-Price Polish (2026-12-09)
- **Problem:** Single-channel `PP-OCRv6_small_det` relies on post-hoc box aspect ratio for orientation, merges packed vertical price columns (`33867763` with `1–2 px` gaps + dark `税込` sub-columns), misses micro-scale low-contrast coral-red prices (`≤ 8 px` + blur/JPEG), and absorbs horizontal price tags sitting at the tail of vertical dish columns (`37045053`).
- **Change (`src/detection/db_mobilenetv3.py`):**
  - Built **2-Channel DBNet (`DBMobileNetV4ConvMedium`)**: `MobileNetV4-Conv-Medium` backbone (`timm`) → `LightweightFPN` (`128 ch`) → `TwoChannelDBHead` outputting native **Horizontal (`P_h`) and Vertical (`P_v`)** probability maps (`2×960×960`).
  - **Controlled Synthetic Stressor Audit (`eval_mnv4_detector_stressors*.py`):** Proved misses were driven by the interaction of **micro-scale (`≤ 8 px`) × low-contrast coral-red × blur/JPEG** (not low contrast alone), and merges were driven by `1–2 px` packed gaps (`税込` sub-columns) and `≤ 12 px` horizontal price spacing.
  - **Hard-Price Polish on Colab L4 (`6 epochs`, `629.8 s`, warm-started from `3teacher_15ep`):** Mixed `600` Rank-5 3-teacher pages + `450` Human Gold (`6×`) + `400` hard-price synthetic pages (`63,467` GT polygons).
  - **Targeted Post-Processing Splitters (`decode_2ch_dbnet`):** Added toggleable `split_vertical_tail_horizontal_prices()` (`prob_h` peak `> 0.25` at the tail of vertical crops, `pad_x = max(8, 0.32·w)`) and `split_merged_vertical_slabs()` (1D `prob_v` valley-splitter carving merged vertical price slabs into individual columns).
- **Outcome (`outputs/detection/db_mnv4_medium_960_hardprice_polish_20261209/best_val_f1.pt`):**
  - **Human Gold Val / Test:** Val F1 **`76.59% → 83.20% (+6.61 pp)`** · **Test F1 `88.54%`** (`P 92.00%`, `R 85.33%`, **`Ori 99.51%`**).
  - **Rank-5 Test (`165` pages):** F1 **`70.41% → 71.24% (+0.83 pp)`**, Recall **`80.92% → 82.69% (+1.77 pp)`**.
  - **Hard Stressors:** `D4 Red338 8px Light + Blur + JPEG` **`41.7% → 100.0%`**; `P4 Black 9px + TaxSub gap=2px` **`4.2% → 100.0%`**; `C7 H-Prices gap=12px` **`0.0% → 100.0%`**.
  - **Real `37045053`:** Detected horizontal prices jumped **`17 → 46`**; dish-to-price match rate jumped **`17.6% → 72.0%`**.

---

### Decision 17 — Level-2 `StrokeSimilarityEmbedHead` (PAN-Style Pixel Similarity Embeddings for Packed Handwritten Menus)
- **Problem:** Even with 2-channel DBNet, tightly packed handwritten brush menus (`a.jpg`, `37045053`) have crossing black/red strokes and colored brush highlights behind text that rigid polygons cannot cleanly isolate for the recognizer.
- **Change (`src/detection/db_mobilenetv3.py`, `scripts/detection/generate_embed_stroke_synth.py`):**
  - Added a lightweight **`StrokeSimilarityEmbedHead`** (`77,560` params, `< 1%` of detector) alongside `PHead` and `THead`:
    - **Stride-4 (`240×240`):** Concatenates `FPN (128)` + detached bilinearly downsampled `P (2)` & `T (2)` + `CoordConv (x, y) (2)` (`134 ch`) → `3×3` proj (`48 ch`) → residual directional **`1×11` + `11×1` depthwise strip convs + `3×3 (d=2)`** (`~88 px` line receptive field).
    - **Stride-2 (`480×480`):** Upsamples context (`48 ch`) + raw `RGB (3)` + `CoordConv (2)` → `3×3 → 1×1` → `D=8` pixel-level stroke similarity vectors.
  - **Evolution:**
    - **v1 (`D=4`, frozen FPN, no CoordConv):** `sep_ratio 4.76×`, `stroke_nn_acc 67.7%` (color drifted along long lines).
    - **v2 (`D=8`, CoordConv + StripConv + joint FPN `lr=5e-5`, `15 ep` on Colab L4):** **`intra_dist 0.347`**, **`near_inter_dist 4.194`**, **`sep_ratio 12.01×`**, **`99.0%`** 60-way page-wide `stroke_nn_acc` (`best_embed_l2_v2.pt`).
    - **v3 (Distractor Prototype Separation):** Adds `DISTRACTOR_INST_ID = 65535` synthetic orange/coral brush highlights, top recommendation circles, and borders behind text + dedicated `μ_bg` pull & prototype/pixel push loss in `DiscriminativeEmbedLoss` so decorative highlights peel cleanly off black text.
  - Interactive diagram: [detector_architecture.html](../outputs/detection/db_mnv4_embed_head_l2_20261210/detector_architecture.html).

---

### Decision 18 — Unified FP16 Core ML Recognizer (`MenuRecUnified`), True `N=8` Batching, Per-Frame Top-K (`K=12`) & `L5_v03`/`L5_v05` Polishes
- **Problem:**
  1. On dense 160-line iPhone menus, wall time was `6.79 s` while `detectMs (200 ms)` + `sumCrop (4,170 ms)` left `~2,000+ ms` unaccounted for: Dart was allocating `16.8M` boxed `List<List<double>>` logits and running `foldParenthesisAndLogSoftmax` on the main isolate, while the split Core ML head ran the Conformer at `N=1`.
  2. Single-character fish kanji (`魚`-radical varieties like `鯵`, `鰯`, `鮭`, `鯖`, `鰹`) were disproportionately confused with high-frequency `鯛`; rare blank/border false positives persisted.
- **Change:**
  - **Unified FP16 Core ML (`MenuRecUnified`):** Fused `RecognizerFeatureExtractor` + `Conformer-2` body into a single unified `mlpackage` with shared `EnumeratedShapes` (`N ∈ {1, 8}`, `W ∈ {64, 128, 256, 384, 512}`), eliminating `N=1` Conformer loops.
  - **Fused `log_softmax` + Per-Frame Top-K (`K=12`):** Moved parenthesis folding + `log_softmax` + Top-K extraction into Core ML / native flat buffers (keeping full compatibility with Top-10 Logit-Constrained Trie + CTC Pitch Deletion Rescue while eliminating `~2.2 s` of Dart boxing/`exp`/`log` overhead).
  - **Targeted `L5` Polishes & `CharLM v6-strict`:** Ran blank-focused polish (`L5_v03`: `8%` synth blank + `7%` real menu background + `50%` Rank 4–5 + `35%` synth replay) and fish-variety hard-negative polish (`L5_v05`: synthetic confusion-matrix hard-negative pairs placed on the same line to break `鯛` dominance).

---

### Decision 19 — Semantic Slot-Tagging Rule-Based Translation (`v1.15.1+`), Space-Insensitive Lookup & Fish/Offal Enrichment
- **Problem:**
  1. Dynamic horizontal spacing on menus broke 2-character lexicon lookups into single characters.
  2. Left-to-right word-by-word compositional assembly produced unnatural English word order on multi-modifier dishes (e.g., `マッシュポテトのスモークチーズ焼き` → `"Mashed potatoes grilled smoked cheese"`, `燻製刺身2種盛り` → `"smoked sashimi 2 varieties assorted platter"`, `冷製ローストビーフの燻製` → `"chilled preparation smoked Roast Beef"`).
  3. Several common fish varieties (`オジサン`, etc.) and offal terms (`肝`) were missing from the lexicon.
- **Change (`apps/menu_camera_flutter/lib/pipeline/lexicon_lookup.dart`, `docs/stage4_translation/multilingual_translation_and_rules.md`):**
  - **Space-Insensitive Lexicon Lookup:** Strips spurious OCR inter-character spaces before prefix-Trie / DP segmentation so dynamic menu spacing never fragments multi-character culinary terms.
  - **6-Role Semantic Slot-Tagging Parser (`[HEAD]`, `[PREP]`, `[MOD]`, `[TOPPING]`, `[COUNT]`, `[PARTICLE]`):** Tags each matched token and reorders English compositional assembly naturally (e.g., `[MOD] [PREP] [HEAD] with [TOPPING] ([COUNT])`), plus dedicated rules for `〆` attached to fish (`〆鯖` → cured/vinegared mackerel vs. standalone finishing dish).
  - **Lexicon Gap-Fill Pipeline:** Ran DeepSeek 2-stage extraction & 5-language translation (`$0.56` total → `1,023` `high_conf_ready` terms + `2,085` local `sake_brands` overlaps + `240` genuinely uncertain items queued for a single atomic DB merge after Gemini `fish_profiles` enrichment).

---

### Decision 20 — Dish-to-Price Matching Engine v2 (`src/layout/dish_price_matcher.py`) & GPU-Batched Live Inspector (`8776`)
- **Problem:** Real menus frequently pair vertical dishes with horizontal tail prices (`37045053`), embed prices inline (`生ビール 550円`, `1,280円(税込1,408円)`), merge adjacent price tags into one box (`500 500 450`), or merge `Dish + Price + Dish` on one line; meanwhile, geometric `heading`/`description` pre-filtering falsely dropped bold *tanzaku* dishes (`金目鯛煮付け`) and smaller dishes (`沖縄パイン`, `世界一の烏龍茶`), and loose matching forced unaligned far prices onto unrelated dishes.
- **Change (`src/layout/dish_price_matcher.py`, `scripts/layout/serve_dish_price_inspector.py`):**
  - **Pre-Matching Box Splitters:** `_split_multi_price_regions` splits merged multi-price boxes before assignment; `_split_dish_price_dish_regions` splits `Dish + Price + Dish` lines at the embedded price boundary.
  - **Expanded Pattern Coverage:** Handles vertical dish → horizontal price (`v_below_h_price` with exact projected half-extents), inline/embedded prices (Kanji numerals, `時価`, trailing-dash `¥700-`, unit guards against `3種盛り`/`300g`/`180ml`), exact JP 8%/10% (±2 yen) tax-pair fusion, and standalone `各XXX円` (`is_each=True`, tightened `3.5×s` same-orientation radius).
  - **Simplified Role Logic & Precision-First Gates:** Removed fragile geometric `heading` & `description` pre-filtering before Hungarian matching (retaining only pure notices + `PURE_SECTION_HEADINGS` pre-match, moving small-font description attachment post-match) and enforced strict alignment/proximity + line-of-sight gates (`max_cost=2.05`) so unaligned prices stay isolated rather than wrongly attached.
  - **In-Process GPU-Batched Live Inspector (`http://127.0.0.1:8776`):** Runs `MNv4-Med @960` (polished `best_val_f1.pt`) + `L5_v05` in-process on local RTX 3070 (`~1.0–1.5 s`/page, `~3 ms` cached) with `Split V-Tail H-Prices` toggle and `18/18` passing unit tests (`tests/test_dish_price_matcher.py`, `tests/test_dbnet_v_tail_split.py`).

---

## 3. Notable Negative Results & Trade-Offs (Interview Talking Points)

1. **Per-character hard-locking in `ed = 2` Levenshtein Trie (Rejected):**
   - *Hypothesis:* Locking confident characters (`prob >= 0.95`) during `ed = 2` Levenshtein DFS would prune the Trie.
   - *Result:* Only `1.01×` visit reduction (`22,133 → 21,998`) while losing `-15 pp` recall (`100% → 85%`), because `curr_row[0] = depth` still permits 1–2 leading insertions before `query[0]` across all ~20,000 depth-1/2 prefixes.
   - *Pivot:* Replaced with **Top-10 Logit-Constrained Trie** (`1,261×` fewer visits, `93.1×` faster).
2. **OOD Receipt / Handwritten Document Mix (`L4_v14`, Kept Diagnostic):**
   - *Result:* Adding `jawildtext` receipts + handwritten documents cut OOD receipt CER `23.83% → 18.16%` and HW doc CER `49.80% → 43.49%`, but slightly regressed target menu CER (`18.12% → 18.32%`). Kept `L4_v13` as the clean menu base for `L4_v15`.
3. **Orphan Lexicon Entries & `tier_allowed` Audit:**
   - *Discovery:* Auditing missing translations (like `五点盛り`) revealed `1,307` entries in `lexicon_v5` without a SQLite English row and a Python `LexiconIndex.tier_allowed()` filter that silently dropped `vlm_train_extracted` terms during Python evaluation.
   - *Fix:* Backfilled all `1,307` missing rows into `culinary_menu_v5.db` (`63,011` rows, `0` orphans remaining in `1.7.0-fp16`, e.g., `五点盛り → "5-Item Assorted Platter"`) and enabled `vlm_train_extracted` in `src/recognition/lexicon_lookup/index.py`.
4. **Earlier Spatial Downsampling Changes and Column Attention**
   - *Result* Delaying MobileNetV4 downsampling in L3A/L3B raised combined greedy CER to `30.62%` and `32.87%` under the matched curriculum, versus `26.53%` for the compact Conformer-2 model. L4B column attention halved border-blank FPR from `36%` to `18%` but was slower at W512 and raised held-out-font CER from `2.833%` to `4.751%`.
   - *Pivot* Kept the simpler L4 height projection and used targeted blank and real-menu training to improve its failure cases. [Matched lineage benchmark](stage3_recognition/model_lineages.md)
5. **OCR Agreement as a Pseudo-Label Filter**
   - *Result* PaddleOCR-VL-1.6 and L2_v11 agreed exactly on `31.1%` of the 2,000-crop sample. Accepted agreements had `1.09%` CER and `95.66%` exact accuracy against reference labels. Qwen3-VL-4B and L2_v11 agreed on `27.5%` of a separate 200-crop sample at `1.08%` CER. Paddle agreement fell to `8.0%` on the heavily handwritten slice.
   - *Pivot* Treat exact agreement as a selective pseudo-label signal with measured coverage. Use VLM transcription and human adjudication for unresolved crops and held-out reference labels. PaddleOCR-VL benchmark (local `outputs/recognition/training_runs/l2_v11_clean_singleline_2ep_20261130/evaluation/eval_paddleocr_vl_16_2000.json`) · Qwen3-VL benchmark (local `outputs/recognition/training_runs/l2_v11_clean_singleline_2ep_20261130/evaluation/benchmark_qwen3vl4b_200.json`)
6. **In-Sample Fit and Real-Menu Generalization**
   - *Result* L2_v08 EMA scored `7.973%` CER and `82.35%` exact on `17,712` Phase 1 and 2 TRAIN menu crops. The larger held-out errors motivated a same-crop, same-label evaluation across TRAIN, VAL and TEST with disjoint source-page groups.
   - *Interpretation* The recognizer could fit much of the exposed data. The gap alone could not establish held-out label validity or an architectural ceiling. TRAIN evaluation (local `outputs/recognition/training_runs/l2_underline_focus_2ep_20261128/evaluation/report_l2_v08_real_train.json`) · Held-out evaluation (local `outputs/recognition/training_runs/l2_underline_focus_2ep_20261128/evaluation/report_underline_focus_final.json`)
