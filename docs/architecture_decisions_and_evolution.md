# Japanese Menu OCR & Translation — Architecture Decisions & Engineering Evolution

> **Portfolio & Technical Interview Reference**  
> An end-to-end, fully offline iPhone mobile OCR and translation system for real-world Japanese restaurant menus (printed, curved, vertical, mixed-font, and heavily handwritten), built with PyTorch, Core ML, Swift, and Flutter/Dart.

---

## 1. End-to-End Mobile System Architecture

The production iPhone app (`38.37 MB` IPA, **zero** cloud APIs, **zero** Python/JS runtime on device) executes a fully offline, shutter-triggered pipeline using **Swift + Core ML** for vision inference/SQLite and **AOT-compiled Dart** for postprocessing, decoding, and dictionary lookup:

```mermaid
flowchart LR
    A["iPhone Camera (AVFoundation Multi-Camera Macro)"] --> B["PP-OCRv6_small_det 960 (Core ML FP32)"]
    B --> C["DBNet Poly + ProbMap Font-Size Splitter (Dart)"]
    C --> D["Single-Pass CGImage Rectify + Split Conformer-2 (Core ML FP16 Batch)"]
    D --> E["Confidence-Gated Adaptive CharLM v4 Beam (Dart)"]
    E --> F["3-Stage Lookup: Exact DP -> Top-10 Logit Trie + Pitch Rescue -> ed=1 (Dart)"]
    F --> G["Page-Batched SQLite Translation + Interactive Overlay (Swift + Flutter)"]
```

| Metric / Milestone | Baseline (`L2_v14` / Early Mobile) | Current (`L4_v15` FP16 + Adaptive Pipeline) | Improvement |
|---|---:|---:|---:|
| **Clean Held-Out v2 CER** (`13,269` real menu crops) | `26.87%` (legacy) / `18.12%` (`L4_v13`) | **`17.02%`** (`56.33%` exact) | **`-9.85 pp`** vs L2 / **`-1.10 pp`** vs `L4_v13` |
| **Rank-5 Printed Menus (`R5_std`, `5,033` crops)** | `16.12%` (`L2_v14`) / `10.38%` (`L4_v13`) | **`9.12%`** (`68.73%` exact) | **Sub-10% real-world menu CER** |
| **Rank-5 Handwritten (`R5_hw`, `1,299` crops)** | `30.52%` (`L4_v13` overall HW) | **`26.16%`** (`R5_hw`) / `29.14%` (all HW) | **`-1.38 pp`** HW CER gain |
| **GenAI 101–130 / HFR / Blank FPR** | `0.927%` / `2.677%` / `8%` border | **`0.443%` (`98.0%` ex) / `1.932%` / `0.0%` `Blk25`** | Zero catastrophic menu collapses (`0/594` menus `>=100%` CER) |
| **CharLM Beam Decoding Speed (`13,269` crops)** | `52.01 s` (`8.85M` LM calls) | **`16.72 s` (`3.06M` LM calls)** | **`3.11×` faster** (`-84.5%` frames) **and `-0.072 pp` better CER** |
| **Fuzzy Lexicon Lookup (`275` wrong R5 crops)** | `22,074` Trie nodes (`23.8 ms/crop`) | **`17.5` Trie nodes (`0.25 ms/crop`)** | **`1,261×` fewer nodes** / **`93.1×` faster** |
| **iOS IPA Package Size (with `Lexicon v5` + `CharLM v4`)** | `44.24 MB` (FP32, `1.5.0`) | **`38.37 MB` (FP16, `1.6.0`)** | **`-5.87 MB`** smaller with `+1,725` more terms |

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

### Decision 3 — Recognizer Architecture: Mean-Pool BiLSTM (`V27/V43`) → Learned `Conv2d` Height Collapse (`L2`) → Hybrid Conformer-2 + BiLSTM (`L4`)
- **Problem:**
  - Early `V27/V43` models used spatial mean-pooling along the height axis, erasing vertical stroke distinctions in dense kanji.
  - Pure BiLSTM (`L2`, `h4_k41`) had slower sequential inference and weaker long-range contextual disambiguation on cursive/handwritten brush menus.
- **Change:**
  - **Height preservation (`H4`):** Kept MobileNetV4 encoder at width stride `4` (`4 px/frame` at `H=64`) with a learned `Conv2d` height-collapse projection (`h4_k41`), plus explicit **orientation conditioning** (`0 = horizontal`, `1 = native vertical rotated 90° CCW`).
  - **Hybrid Conformer-2 + BiLSTM (`l4_h4_conformer2`):** Inserted 2 Conformer blocks (multi-head self-attention + depthwise-separable convolution) before the packed residual BiLSTM head.
  - **Input normalization & long-line inference:** Switched to valid-pixel-only `per_crop_std` (`std_floor=0.05`) with replicated-edge width bucketing (`[64, 128, 256, 384, 512]`) and `overlap512` (`overlap=100 px`) midpoint-owned frame stitching for strips `>512 px`.
- **Outcome:**
  - Slashed `Clean Held-Out v2` CER from **`26.87%` (`L2_v14` legacy)** → **`18.12%` (`L4_v13`)** → **`17.09%` (`L4_v15` + `CharLM v4`)**, with `R5_std` reaching **`9.19%`** (sub-10% real-world menu CER) and `GenAI 101–130` reaching **`0.443%` (`98.02%` exact)**.
  - **Pure FP16 compatibility:** Unlike `L2` (which suffered FP16 logit drift of `0.569` and failed long-line parity), `L4` Conformer-2 achieved **`+0.0000 pp` CER delta (`0` NaN/Inf, `99.15%` exact agreement)** in pure FP16 on 2,000 real crops and passed Mac Core ML FP16 `.predict()` parity (`32/32` cases, `0` greedy mismatches).

---

### Decision 4 — Training Stability & Curriculum Engineering (Stage A/B Gate, Frozen BN, 5% Blank Negatives, Hard-Partial Mining)
- **Problem:** Expanding a CTC vocabulary to new kanji and fine-tuning on real restaurant crops caused catastrophic forgetting on rare kanji/digits, blank-frame false positives on menu borders, and BatchNorm running-stat drift.
- **Change:**
  - **Mandatory New-Character Stage A/B Gate:** Strictly detects new characters from `TRAIN`-only VLM CTC labels; runs Stage A (4 epochs, new classifier rows only, old weights & `147/147` BN buffers bit-identically frozen) before Stage B (2 epochs, all student weights trainable, `147/147` BN buffers still frozen), verified by checksummed receipts.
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
  - **Split Core ML Recognizer Export:** `RecognizerFeatureExtractor` (`EnumeratedShapes` buckets `64..512`) → Swift host stride-aware `valid_T = ceil(valid_W / 4)` prefix slice → `RecognizerRecurrentHead` (`RangeDim(1..128)`), exported in **Core ML FLOAT16 `mlprogram`** with FP32 I/O tensors.
  - **Batched Native Inference & Safe Tensor Transport:** Single `runRecognizerBatch` MethodChannel call + single `CGImage` decode + Core ML `predictions(fromBatch:)` (`MLArrayBatchProvider`) + `ByteData.sublistView` alignment-safe Float32 decoding + background pre-warming + multi-camera macro auto-focus & tap-to-focus.
  - **Optional Layout Grouping, Price-Column Bias & Category Section Voting:** Pairs dish↔price regions geometrically and applies bounded price-column bias (`22:0` repairs/regressions on `2,199` true prices, `0/500` adversarial false conversions).
  - **Zero-Trust Release CI & Code Architecture:** Split download-only fetch (`stage4_fetch_release_assets.yml`, numeric repo asset URLs only) from a read-only macOS build job; isolated staging (`src/deployment/release_assets.py`) verifies every archive member against checked-in `configs/deployment/ios_release_assets.json`; restricted `torch.load` deserialization; all shared inference/evaluation code consolidated under `src/` with zero executable imports from `outputs/`.
- **Outcome:** Reproducible `38.37 MB` FP16 iOS IPA (`32/32` Mac Core ML `.predict()` parity, `0` greedy mismatches, `33/33` Flutter unit tests, `0` analyzer issues, per-stage `detect / post / rec / lm / lookup` millisecond telemetry).

---

## 3. Notable Negative Results & Trade-Offs (Interview Talking Points)

1. **Per-character hard-locking in `ed = 2` Levenshtein Trie (Rejected):**
   - *Hypothesis:* Locking confident characters (`prob >= 0.95`) during `ed = 2` Levenshtein DFS would prune the Trie.
   - *Result:* Only `1.01×` visit reduction (`22,133 → 21,998`) while losing `-15 pp` recall (`100% → 85%`), because `curr_row[0] = depth` still permits 1–2 leading insertions before `query[0]` across all ~20,000 depth-1/2 prefixes.
   - *Pivot:* Replaced with **Top-10 Logit-Constrained Trie** (`1,261×` fewer visits, `93.1×` faster).
2. **OOD Receipt / Handwritten Document Mix (`L4_v14`, Kept Diagnostic):**
   - *Result:* Adding `jawildtext` receipts + handwritten documents cut OOD receipt CER `23.83% → 18.16%` and HW doc CER `49.80% → 43.49%`, but slightly regressed target menu CER (`18.12% → 18.32%`). Kept `L4_v13` as the clean menu base for `L4_v15`.
3. **Orphan Lexicon Entries & `tier_allowed` Audit:**
   - *Discovery:* Auditing missing translations (like `五点盛り`) revealed `1,303` entries in `lexicon_v5` with `db_id = None` (no SQLite English row) and a Python `LexiconIndex.tier_allowed()` filter that silently dropped `vlm_train_extracted` terms during Python evaluation (fixed in `src/recognition/lexicon_lookup/index.py`).
