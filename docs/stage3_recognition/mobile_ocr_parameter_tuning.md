# Mobile menu OCR parameter tuning

Tune crop geometry first for coverage and accuracy. Tune Spotlight scheduling to reduce inference while scanning. Compare CharLM settings after the crops are fixed, so a detector change cannot be mistaken for a decoder improvement.

The defaults below describe the workspace source checked on December 3, 2026. An installed IPA can have different defaults. Record the app build, model checkpoint, vocabulary, CharLM and lexicon versions with each experiment.

## Detection and crop geometry

| Parameter | Baseline and control | Sweep and trade-off |
| --- | --- | --- |
| Box score cutoff | iPhone `0.35` through the **YOLO Detection Confidence** setting. The PP-OCRv6 inspector uses `0.45`. | Try `0.30 / 0.35 / 0.45` on the iPhone. Lower cutoffs can recover faint lines and increase false boxes and recognition work. |
| DBNet pixel confidence cutoff | `0.20`. Adjustable in the inspector. | Try `0.15 / 0.20 / 0.25`. Lower values include more pixels and can bridge separate lines. Higher values can tighten contours and remove weak strokes. |
| Box expansion (`unclip`) | `1.40`. Adjustable in the inspector. | Try `1.0 / 1.2 / 1.4`. Lower values tighten margins. Higher values protect edge strokes and can admit neighboring ink. Tight boxes can also start failing minimum-size filters. |
| Packed-line and mixed-font splitting | Enabled. Tune in code. | Measure split and merge errors on stacked rows, vertical columns and dish names beside small prices. Aggressive splitting can create extra recognition jobs or split a valid line. |
| Minimum crop size and rejection filters | Code-controlled. Measure offline and iPhone paths separately. | Check short prices and narrow vertical text before strengthening size, border, or blur rejection. |
| Detector resolution and Spotlight reticle | `960` detector input. Reticle `72% × 34%` of the camera frame. Tune in code or export. | Keep 960 for the baseline. Compare a narrower reticle to limit crop count. Detector runtime stays tied to its input tensor size. A lower-resolution detector export needs its own small-text benchmark. |

The pixel cutoff forms contours, the box score cutoff accepts proposals, and OCR confidence reflects the recognition output. Use the inspector heatmap to see which strokes remain inside a contour, then examine the matching crop and logits. The inspector and iPhone can differ in postprocessing, so confirm geometry changes on both paths before drawing conclusions about shipped accuracy. [Inspector controls](l4_menu_inspector.md) · [App settings](../../apps/menu_camera_flutter/lib/models/contracts.dart) · [App PP-OCRv6 postprocessing](../../apps/menu_camera_flutter/lib/pipeline/ppv6_postprocess.dart)

## Recognition, decoding, and lookup

| Parameter | Baseline and control | Sweep and trade-off |
| --- | --- | --- |
| Decoder and CharLM weight `α` | CharLM R1, `α=0.30`. Both are in Settings. | Compare Canonical Greedy with CharLM `0.15 / 0.30 / 0.45` on identical crops. Higher weight can resolve common dish names and bias rare names or prices. CharLM at zero weight still runs beam search. |
| Adaptive beam confidence gates, beam width and top-K | Standard beam `5` and top-K `6`. Deep beam `8`. Tune in code. | Sweep the confidence gates before reducing beam size. Use separate short-text, handwritten, and price slices, including a deletion count. |
| Layout grouping, price-column bias and category bias | Both Settings switches default to off. | Enable each switch in a separate run. Measure exact prices, wrong dish substitutions, and the extra lookup or decoding time. |
| Lexicon edit and visit budgets | Edit-distance-one fallback, capped at `4,000` node visits. Tune in code. | Measure the recovery of missing characters alongside false corrections. Track latency on uncertain lines. |
| Recognition width buckets, overlap and precision | H64 input, widths `64/128/256/384/512`, `100 px` overlap for long strips, FP16 release path. Tune in runtime or export. | Profile crop counts by bucket and long-line window count first. Changing overlap trades boundary context for repeated frames. Check export parity and long-line accuracy before shipping a precision or shape change. |

[Decoder UI](../../apps/menu_camera_flutter/lib/widgets/settings_sheet.dart) · [Adaptive beam implementation](../../apps/menu_camera_flutter/lib/pipeline/canonical_ctc_decoder.dart) · [Lexicon implementation](../../apps/menu_camera_flutter/lib/pipeline/lexicon_lookup.dart) · [Native recognition](../../apps/menu_camera_flutter/ios/Runner/Stage4CoreMLInference.swift)

## Live Spotlight latency and thermals

| Parameter | Baseline and control | Sweep and trade-off |
| --- | --- | --- |
| Lightweight tracking tick | Approximately `50 ms`. Tune in code. | Try `50 / 75 / 100 ms` and measure overlay smoothness and tracker cost. The tick is independent of detection cadence. |
| Stability dwell and stillness tolerance | `500 ms` dwell in code. `6%` drift tolerance, adjustable `2–15%` in Settings. | Compare `4 / 6 / 8%` at fixed dwell, then `500 / 750 / 1000 ms`. Check both hand jitter and slow pans into a new target. |
| Recognition batch mode and gap | **Progressive** or **All at once** in Settings. `150 ms` between completed progressive batches. Tune the gap in code. | Compare the two modes on the same menu. Progressive publishes early and can stop between batches. All at once can reduce per-batch overhead. Measure first and complete translation separately. |
| Maximum crop count | Latest source caps Spotlight at `60`. Tune in code. | Compare caps of `10` and `20` against the current cap on dense menus. Record how many visible lines were translated. |
| Tracking loss and reacquisition | Current motion safety threshold is `18%` of the reticle dimensions. Tune in code. | Test a smaller threshold against stale translations and detector calls per minute. A drained stable target should remain idle until a reacquisition condition is met. |

[Capture screen and tracking tick](../../apps/menu_camera_flutter/lib/screens/capture_home_screen.dart) · [Spotlight scheduler](../../apps/menu_camera_flutter/lib/services/ios_coreml_backend.dart) · [Native tracking](../../apps/menu_camera_flutter/ios/Runner/CoreMLMenuPlugin.swift)

## Model training

Adjust the real-menu mix and hard-example sampling first. Track printed and handwritten menus, horizontal and vertical crops, short lines, prices, and verified blanks separately. After measuring those effects, compare encoder and head learning rates, Stage B duration, frozen BN, and blank loss weight. Changes to normalization, vocabulary, or the sequence head belong in separate checkpoint experiments with matching export and evaluation settings. [Training configuration](../../src/recognition/strategies.py) · [Unified training runbook](unified_training_pipeline.md)

## First comparison

1. Compare iPhone box score `0.35` versus `0.45`, then expansion `1.2` versus `1.4` at the chosen geometry baseline. Change one variable at a time. Record missed lines, false or merged boxes, matched-crop CER, and price exact match. Include missed lines as deletions in a separate end-to-end CER so lower detection recall cannot make the recognizer look better.
2. On the same saved crops and logits, compare CharLM `0.15` versus `0.30` and Canonical Greedy. Use fixed reference labels and report printed, handwritten, vertical and price slices separately.
3. On-device, compare Spotlight batch modes while holding still and while scanning into adjacent menu regions. Record median and p95 time to first translation, time to all visible translations, recognition and detector calls, dropped frames, and sustained thermal or power measurements. Use the same phone, build, menus and test duration for both modes.
