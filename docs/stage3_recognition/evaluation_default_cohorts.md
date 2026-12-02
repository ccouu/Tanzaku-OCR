# Default recognition evaluation cohorts

Standing user requirement, 2026-11-22: every future recognition checkpoint evaluation includes all required cohorts below unless the user explicitly requests a narrower exception. These are reporting requirements, not new promotion thresholds.

## Heldout-font synthetic resizing: three length groups

Use fixed, versioned synthetic line manifests and supporting font binaries disjoint by SHA from the evaluated lineage's training fonts. Reuse the established heldout-font resizing evaluator and compatible frozen records where possible. Audit training-text overlap separately; font holdout does not imply unseen phrases. Never call a reused development cohort fresh blind evidence.

Report these groups by canonical ground-truth character count, not canvas width or predicted length:

| Group | Characters per line |
|---|---|
| Short | 1–2; also report 1 and 2 separately |
| Medium | 3–7 |
| Long | 8+; also report 11–14 and 15+ when present |

Include paired clean/reference, resize-only and resize-plus-mild-augmentation views using the same base lines and recorded seeds. Proportional native H64 preprocessing, normal replicate buckets and valid lengths; no glyph clipping or width-driven height padding. Report each length group by view and H/V, with counts, reference characters, CER, exact-line accuracy and D/I/S. Disclose any empty group or missing view rather than implying full coverage. If regeneration is necessary, freeze assets before evaluating candidates and compare source and candidate on identical tensors.

## GenAI menus 101–130

Use all lines from menu IDs101 through130, not only line01. Established starting cohort: data/processed/gemini_banana_mobile_menus_50_crops/crops_display, with existing labels/provenance recorded in outputs/recognition/evaluation/v63_menus101_130 (historically413 total,404 eligible OK:375H/29V,9 excluded). Verify actual hashes/counts and report changes rather than force these historical totals.

Report overall, H/V, the same length groups, per-menu results, OOV/exclusions, CER/exact/D/I/S, and traceable predictions/review links. Audit historical training exposure for each lineage: some menu crops have appeared in old YOLO replay. Distinguish known TRAIN/in-sample, historical heldout and unknown; this cohort is not automatically unseen. Keep provisional VLM-label and reused-development disclosures explicit.

## Human-selected Retty crops (required 2026-11-26)

The user's “Betty selected crops” is interpreted as the existing **Retty selected crops** cohort. Pin outputs/recognition/review/retty_all_menus_selection/selection_manifest.json revision/hash and derived crop/label/split hashes. Include all eligible Keep-photo validation/test crops under frozen restaurant/near-duplicate groups; report selected TRAIN/exposed crops separately. Exclude rejected photos and never use heldout labels for training, term extraction or dictionaries.

Report counts, source coverage, CER/exact/D/I/S, H/V, OOV/exclusions and traceable predictions/review links per split. Select on validation only; test is final report-only, with repeated inspection disclosed. Missing selected Retty crops/labels mean incomplete evaluation; do not substitute arbitrary unselected Retty images.

## Common controls

Pin checkpoint SHA/state, matching vocabulary, cohort/image/label/font hashes, geometry and decoder/precision. Default FP32 canonical greedy for paired architecture/weight comparisons; label LM/trie variants separately. Verify source parity and frozen BN/state immutability. Use shared inference, once-only native-vertical rotation and label-independent overlap512/H64 handling when required. Never fill a missing result with a historical score from another checkpoint.

Existing real-menu validation/test and retention probes remain in addition to these cohorts. Select checkpoints on declared validation only; repeated diagnostic cohorts are development evidence. No automatic collection, training, promotion or gate relaxation is authorized by this reporting default.
