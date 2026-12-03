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

**Shared implementation, provisioning & data boundary (2026-12-03):**
- **Reusable modules under `src/`:** Active evaluators import preprocessing, overlap-window ownership, batched inference, cohort loading, and standing/lineage evaluation from `src/recognition/` (`preprocessing.py`, `long_line_inference.py`, `menu_inference.py`, `evaluation_cohorts.py`, `standing_evaluation.py`, `lineage_evaluation.py`). Supported evaluation tools must import **no** executable code from `outputs/`.
- **Restricted checkpoint loading:** `src/recognition/checkpointing.py` uses restricted deserialization for inference and resume; continue supplying pinned checkpoint and vocabulary SHA-256 digests.
- **Checksum-based CharLM provisioning:** Lineage evaluation reads the pinned CharLM v3 from `data/resources/recognition/char_lm_4g_v3_2326.json.gz`. On a fresh checkout, provision it via `python -m src.recognition.recognition_assets PATH_TO_SUPPLIED_CHARLM_GZ` (which verifies the SHA-256 digest before atomic replacement). Historical CharLM builders still emit candidate files in their experiment directories.
- **Data dependencies vs. code:** Removing executable imports from `outputs/` does **not** make `outputs/` disposable. Active cohort defaults still reference historical manifests, images, and the new-character ledger there; preserve those data assets and historical reproduction paths until a separate inventory and restore check supports relocating them.
- **Canonical output layout:** Keep each run's own evaluation under `outputs/recognition/training_runs/<run>/`; place standalone evaluations under `outputs/recognition/evaluation/` and one-off studies under `outputs/recognition/evaluation/ad_hoc/<study>/` (including `eval_ood_100_l4v13_20261202`), reviews/recrop data under `outputs/recognition/inspection/` and `outputs/recognition/curation/`, and consult [workspace_paths.json](../../workspace_paths.json) for older paths.

Existing real-menu validation/test and retention probes remain in addition to these cohorts. Select checkpoints on declared validation only; repeated diagnostic cohorts are development evidence. No automatic collection, training, promotion or gate relaxation is authorized by this reporting default.
