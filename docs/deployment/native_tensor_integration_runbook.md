# Native Core ML tensor integration and recovery runbook

Updated 2026-12-01. **AGY: read this document before changing the Flutter/iOS inference bridge or preparing another IPA.** Also read [the implementation plan](implementation_plan.md), [device diagnostics](iphone_detector_diagnostics.md), and [Windows installation instructions](windows_free_apple_id_installation.md).

## Next Deployment Handover Notes (2026-12-03 — `decodeMs + lookupMs` Speedups)

Apply these pure-Dart optimizations before building the next iOS IPA (`1.7.0+`):
1. **Confidence-Gated Adaptive `CharLM` Beam Search + fixed top-k scan ([canonical_ctc_decoder.dart](../../apps/menu_camera_flutter/lib/pipeline/canonical_ctc_decoder.dart)):** Eliminate per-frame `2,326`-element `MapEntry` sort via fixed top-K scan; route Tier 0 high-confidence crops (`min_prob >= 0.92 & min_margin >= 4.0`) to greedy skip, Tier 1 to standard `CharLM` beam (`beam=5, topk=6`) with frame-adaptive pruning, and Tier 2 (`min_prob < 0.60 | min_margin < 1.5`) to deep `CharLM` beam (`beam=8, topk=10`) with blank-margin deletion rescue.
2. **3-Stage Top-10 Logit Trie + CTC Pitch Deletion Rescue → `ed = 1` Fallback ([lexicon_lookup.dart](../../apps/menu_camera_flutter/lib/pipeline/lexicon_lookup.dart)):** Stage 1 exact Trie+DP (skip fuzzy on Tier-0 crops) → Stage 2 Top-10 logit-constrained Trie (`prob < 0.90`, `skip < 0.70`) + CTC inter-peak pitch deletion rescue (`gap >= 1.5 × P`, blank dip `< 3.5`) → Stage 3 bounded `ed = 1` fallback (`4,000` node cap, reusable depth buffers) only when Stage 2 returns 0 hits.
3. **Page-batched SQLite lookup + cache ([lexicon_lookup.dart](../../apps/menu_camera_flutter/lib/pipeline/lexicon_lookup.dart), [ios_coreml_backend.dart](../../apps/menu_camera_flutter/lib/services/ios_coreml_backend.dart)):** Pre-fetch all page terms in a single Swift SQLite MethodChannel call and cache results in Dart.
4. **Cross-crop `lmCache` & `_BeamState` context chars ([canonical_ctc_decoder.dart](../../apps/menu_camera_flutter/lib/pipeline/canonical_ctc_decoder.dart)):** Reuse a bounded `lmCache` across crops and store `(p3, p2, p1)` on `_BeamState` instead of calling `pref.runes.toList()` per beam per frame.

## Next Deployment Handover Notes (2026-12-01)

Before building/deploying the next iOS IPA, implement these three user-requested upgrades:

1. **Relaxed Inference Crop Tolerance ([ppv6_postprocess.dart](../../apps/menu_camera_flutter/lib/pipeline/ppv6_postprocess.dart)):**
   - **Keep detector score thresholds unchanged:** `thresh = 0.20`, `boxThresh = 0.45` (lines 419–420, 496).
   - **Allow much longer and thinner crop ratios:** relax/remove the ultra-thin long-strip filter at lines 549–552 (`shortSide < 24.0 && (longSide / math.max(1.0, shortSide)) > 9.5`) and lower `minShortPx` at lines 424 & 546 (currently `16.0`) so thin, long menu lines flow into H64 scaling + `overlap512` recognition.
2. **Batched Crop Inference ([ios_coreml_backend.dart](../../apps/menu_camera_flutter/lib/services/ios_coreml_backend.dart) & [Stage4CoreMLInference.swift](../../apps/menu_camera_flutter/ios/Runner/Stage4CoreMLInference.swift)):**
   - Stop re-sending/re-decoding full-page PNG bytes per crop across `MethodChannel` (currently lines 622–640 in Dart). Cache the decoded `CGImage` in Swift per capture and send all crop polygons in a single `runRecognizerBatch` call.
   - Use Core ML `predictions(fromBatch:)` (`MLArrayBatchProvider`) for pipelined execution, and consider exporting `RecognizerFeatureExtractor_fp32` with dynamic batch `B ∈ [1..16]` grouped by width bucket (`64..512`) while preserving exact `valid_T` prefix slicing.
3. **Camera Auto-Focus & Close-Up / Macro Support ([Stage4NativeCamera.swift](../../apps/menu_camera_flutter/ios/Runner/Stage4NativeCamera.swift)):**
   - Replace hardcoded `.builtInWideAngleCamera` (line 121) with fallback discovery `.builtInTripleCamera` → `.builtInDualWideCamera` → `.builtInWideAngleCamera` so iOS automatically switches to the Ultra-Wide macro lens at close menu distances.
   - Lock the capture device and explicitly configure `focusMode = .continuousAutoFocus`, `autoFocusRangeRestriction = .near`, `isSmoothAutoFocusEnabled = true`, and `exposureMode = .continuousAutoExposure`, plus wire tap-to-focus (`focusPointOfInterest`) from the Flutter preview.
4. **Background Pre-Warming on App Launch ([CoreMLMenuPlugin.swift](../../apps/menu_camera_flutter/ios/Runner/CoreMLMenuPlugin.swift), [Stage4CoreMLInference.swift](../../apps/menu_camera_flutter/ios/Runner/Stage4CoreMLInference.swift), [ios_coreml_backend.dart](../../apps/menu_camera_flutter/lib/services/ios_coreml_backend.dart)):**
   - Immediately after `initialize()` returns `"ready"`, asynchronously run `warmupModelsIfNeeded()` on the serial `inferenceQueue` (loading all 3 Core ML models + 1 tiny dummy `.predict()` per model to pre-compile ANE/GPU plans) and fire-and-forget `_ensureTextAssetsLoaded()` on Dart (deduplicated via `_textAssetsLoadFuture`) so the first shutter capture runs at steady-state speed.

Update Flutter unit tests accordingly and verify on `menu-101.jpg` + long/thin polygon cases before shipping the next IPA.

## Outcome and limits of the evidence

The first functional IPA compiled, contained the correct assets, and passed Mac Core ML model parity, but the user reported that phone processing finished without boxes. Diagnostic version **1.0.1, build 2**, commit **82a66ad**, added safer tensor transfer and diagnostics. After installing it, the user confirmed that **OCR also works on the iPhone**.

This is qualitative confirmation of working phone inference, not an accuracy, latency, orientation or thermal benchmark. Several fixes shipped together; **we have not isolated which caused the original failure**. Do not describe byte alignment or tensor strides as a proven root cause without a failing device report or a controlled reproduction. Do not retrain the model to fix an unverified integration failure.

## 1. Flutter byte views: do not assume Float32 alignment

Native predictions cross the MethodChannel as `FlutterStandardTypedData` bytes and arrive as a Dart `Uint8List`. The list may be a view into a larger message buffer with an arbitrary `offsetInBytes`.

The previous YOLO and OCR readers used:

```dart
bytes.buffer.asFloat32List(bytes.offsetInBytes, bytes.lengthInBytes ~/ 4)
```

This requires an offset aligned to four bytes. A valid typed-byte message does not guarantee that alignment. Treating an arbitrary subview as an aligned Float32 view can throw before boxes or OCR results become visible.

Reuse **`decodeNativeFloat32Bytes`** in [ios_coreml_backend.dart](../../apps/menu_camera_flutter/lib/services/ios_coreml_backend.dart). It:

1. Rejects byte counts not divisible by four.
2. Uses `ByteData.sublistView(bytes)` to respect the exact received view.
3. Reads each IEEE754 Float32 with `getFloat32(i * 4, Endian.little)` into an owned Float32List.

The current Swift/iPhone wire format is little-endian Float32, including when the source Core ML output has another numerical type. Both `raw_obb_f32` and `logits_f32` use this shared decoder. Do not reintroduce direct aligned views in another consumer or silently reinterpret different numerical types.

Regression: `test/detector_diagnostics_test.dart` constructs a Float32 payload at byte offset **3**, verifies positive/negative values, and rejects a partial float. Keep this test when optimizing copies. An optimization must retain the safe fallback for unaligned views.

## 2. Core ML arrays: shape does not imply contiguous storage

An `MLMultiArray` has a **shape, data type and strides**. Its logical elements need not occupy consecutive memory locations. `dataPointer[i]` is valid for logical index `i` only after verifying that the actual layout is contiguous and the pointer type matches the element type.

Reuse **`multiArrayToContiguousFloat32Data`** in [Stage4CoreMLInference.swift](../../apps/menu_camera_flutter/ios/Runner/Stage4CoreMLInference.swift). It visits logical row-major coordinates and computes the storage offset:

```text
offset = sum(coordinate[axis] * strides[axis])
```

For Float32 storage it reads the pointer at that offset. For other types it uses coordinate-based MLMultiArray access and converts to Float32. It serializes the resulting contiguous Float array. The current implementation requires the requested count to equal the product of the dimensions.

The feature-to-BiLSTM boundary also changed. It now reads `tempFeats[[0, c, t]]` through coordinate indexing instead of assuming a physical row begins at `c * Tphysical`. Preserve this during refactoring.

Keep the model semantics unchanged:

- Feature extraction runs on the physical H64 bucket canvas: widths 128/256/384/512.
- Host computes `validT = ceil(validW / 4)` for the current architecture.
- Host copies only `[1, 256, :validT]` into the recurrent model, respecting feature strides.
- Backward BiLSTM must never run through the artificial right-padding frames.
- Current detector output is `[1, 7, 21504]`; serialized channels are `cx, cy, w, h, class0, class1, angle`.
- Current recognizer output is `[validT, 1, 2106]`, meaning 2,105 characters plus blank0. Future bundles must update model/vocabulary/interface metadata together, without truncating or remapping IDs.

## 3. Isolate failures before the full pipeline

`loadDetectorIfNeeded` loads the detector independently. Normal recognition still loads the two OCR models through `loadModelsIfNeeded`. **Detection-only diagnostics must not depend on the recognizer, vocabulary, CharLM, lexicon or SQLite loading successfully.**

`runDetectorDiagnostic` in [CoreMLMenuPlugin.swift](../../apps/menu_camera_flutter/ios/Runner/CoreMLMenuPlugin.swift) runs the same native detector path with diagnostics enabled. It accepts a photo or loads bundled `menu-101.jpg`, and supports requested `.all` versus `.cpuOnly` compute units. Native calls remain serialized on the inference queue. The Dart API performs safe byte decoding and the shared rotated NMS, returning a JSON-safe report even on failure.

The screen at [detector_diagnostic_screen.dart](../../apps/menu_camera_flutter/lib/screens/detector_diagnostic_screen.dart) shows source boxes, the actual detector-input pixels, metrics and errors. Copy/Save JSON omits image previews by default; no report or photo is uploaded automatically.

The ordinary capture screen now visibly displays terminal **`run.error`** with its stage. Never interpret an exception converted into an empty crop list as a successful zero-detection page. A detector that completes successfully with no passing boxes must also remain distinguishable from a load/parse/inference failure.

## 4. What the diagnostics can establish

Use this order on the physical phone:

1. Run bundled menu-101 at confidence 0.35, compute units `.all`. The Python/Mac reference has **15 boxes**.
2. Inspect the actual 1024x1024 input, dimensions, UIImage orientation, RGB statistics, output shape/strides/type, finite counts and maximum confidence.
3. Compare pre-NMS candidate counts with post-NMS boxes and inspect their source-image coordinates. Count agreement alone does not prove geometric parity.
4. Repeat with CPU-only if needed. A difference is evidence to investigate, not proof that a specific Neural Engine kernel ran or failed.
5. Run the current photo. If the bundled sample works but the photo fails, investigate capture orientation, resolution, framing, text size and preprocessing before changing weights.
6. Export the report. Preserve app/build version and settings so reports cannot be confused across IPAs.

The model parity validator supplies prepared arrays to Core ML from Python. **It does not exercise Swift camera/image preprocessing, MethodChannel byte handling, Dart postprocessing or Flutter overlays.** Model conversion parity, Swift compilation, mocked UI tests and physical device tests are separate gates.

## 5. Preserve the validated precision

This app ships **FP32** models and reports `precision: fp32`. In native Mac run 45235938635:

| Check | FP32 | FP16 |
|---|---:|---:|
| Worst synthetic OCR logit difference | 0.0000687 | 0.568827 |
| Worst OCR golden-fixture logit difference | 0.0000591 | 0.351212 |
| Short golden prediction mismatches | 0 | 0 |
| Long-line merged output matches reference | Yes | No |
| Reference detector boxes matched within 8px | 15/15 | 15/15 |

FP16 failed the predefined numerical and long-line gates. Its report is retained as an **unshipped diagnostic**. Do not relax thresholds merely to produce an FP16 IPA. A future FP16 or mixed-precision build requires its own evidence. Model filenames, compiled resources and reported precision must agree.

No training, model weights, vocabulary IDs, production registry, geometric preprocessing or decoder settings were changed for the diagnostic recovery build. The new tensor readers change how existing outputs are transported/interpreted.

## 6. Repeatable verification and publication

Reuse the shared modules and workflow rather than cloning per-build inference code:

- `test/detector_diagnostics_test.dart`: byte alignment, detection-only bridge, failure-stage preservation.
- `test/detector_diagnostic_test.dart`: controls, success/failure reports, navigation and visible full-pipeline errors.
- Existing `test/ios_pipeline_parity_test.dart` and widget tests: decoder, lookup, geometry and capture flow.
- `scripts/deployment/verify_coreml_runtime_parity.py`: actual Mac model prediction parity; mandatory for the shipped FP32 assets.
- `.github/workflows/stage4_ios_unsigned_ipa.yml`: Flutter analysis/tests, native ARM64 release build, compiled-model/resource inventory and unsigned IPA packaging.

Before publication, run Dart analysis, the Flutter suite, the Stage4 workflow-contract test, and `git diff --check`. Windows may require `flutter test --no-pub` after existing dependencies are available; do not modify Developer Mode or system security settings automatically. The diagnostic build had **19 passing Flutter tests** and clean Dart analysis. macOS CI also completed successfully.

Use an isolated worktree and an explicit file allowlist to preserve unrelated project changes. Update app version/build, commit the scoped changes, and push using the authorized GitHub CLI authentication. Do not add model/data archives to the git tree. The existing approved draft-release bundles can be reused unchanged while their checksums match.

The functional CI job uses owner-approved `contents: write` solely for access to unpublished draft-release assets; compile-only defaults remain read-only and checkout does not persist credentials. Do not publish the draft, broaden permissions further, add credentials or upload a different sensitive payload without appropriate authorization.

After CI succeeds, download the **functional** artifact, verify its SHA-256 against `SHA256SUMS.txt`, inspect `Payload/Runner.app/Info.plist`, confirm all three FP32 `.mlmodelc` resources, language assets, Flutter framework and bundled sample, and save an artifact-verification receipt. The IPA is unsigned: the user signs/installs on Windows using their own account. GitHub cannot perform the physical phone test.

## Evidence pointers

- First functional FP32 IPA: [run 45236826635](https://github.com/ccouu/Tanzaku-OCR/actions/runs/45236826635), commit `4b07e68`.
- Diagnostic recovery: [run 45245720677](https://github.com/ccouu/Tanzaku-OCR/actions/runs/45245720677), commit `82a66ad`, app **1.0.1 (2)**.
- Diagnostic IPA SHA-256: `c8f98aad261b068a52d454878134556daefd79c8f0dfe98b17e34093ce65e12a`.
- Local receipt: `outputs/deployment/ios_detection_diagnostic/build_45245720677/VERIFICATION.json`.
- UI handover: `outputs/deployment/ios_detection_diagnostic/UI_HANDOVER.md`.
- User subsequently confirmed working iPhone OCR; full phone quality/speed benchmarks and an isolated root-cause reproduction remain outstanding.
