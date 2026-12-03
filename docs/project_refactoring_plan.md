# Project cleanup and refactoring plan — 2026-12-03

**Start with the evaluation path.** A clean checkout should be able to run the supported evaluator when supplied with its documented model and dataset assets. Today the 40-crop inspection builder imports `stitch_window_logps` from a dated experiment under `outputs/`. That makes executable code look like disposable output, and makes cleanup risky. Fix that dependency before archiving anything. [Inspection builder](../scripts/recognition/build_40crop_inspection_page.py) · [Lineage evaluator](../scripts/recognition/eval_lineage_checkpoint.py)

| Order | Change | Evidence of completion |
| --- | --- | --- |
| 1 | Identify active entrypoints, consumers and artifact ownership. Correct navigation and registry references. | Each supported command points to its implementation, environment and asset manifest. A fresh reader can distinguish promoted, experimental and shipped models. |
| 2 | Move shared inference semantics into importable recognition modules. | Inspection and evaluation run from a clean checkout with supplied assets and reproduce the pinned reference outputs. |
| 3 | Split large review and runtime modules at existing boundaries. | Existing CLI paths, HTTP contracts, saved decisions and native parity checks still work. |
| 4 | Consolidate artifact and archive policy after removing executable dependencies on outputs. | A dry-run inventory identifies the owner, consumers and retention class of each proposed move. |

### 1. Repair the map before moving files

The root README identifies L2_v06 as production and links to a missing `docs/reorganization.md`. The checked-in recognition registry identifies L2_v14. Desktop, inspector and iOS builds can legitimately pin different candidates. Give each target a separate row in the implementation map, linking to its actual manifest or workflow. Keep experiment metrics in lineage records. Make the README a short navigation page and link the collection contract, training contract, evaluation cohorts and deployment instructions from it. Add a local link check and validate model references against the corresponding target manifest. [README](../README.md) · [Recognition registry](../src/recognition/current_model.json) · [Implementation map](implementation_plan.md) · [L4 iOS build](../.github/workflows/stage4_ios_l4_ipa.yml)

Inventory commands invoked by docs, workflows, Colab bundles and scripts. Classify each as supported CLI, reusable library, experiment recipe or historical reproduction. Record both imports and data paths. A packaged worker may use an entrypoint without importing it anywhere in the checkout.

### 2. Share the inference contract across consumers

The inspector imports image normalization from the training loop. Window and bucket helpers already live in `long_line_inference.py`, while the inspection builder imports probability stitching from a dated evaluator. Move the exact valid-width, per-channel normalization helper into a lightweight recognition preprocessing module. Place the canonical window ownership and log-probability stitching beside the existing window helpers. Keep forwarding imports at old public paths during migration. Convert the active evaluator and inspector one at a time. Distinguish token-level stitching from probability-level stitching in names and fixtures. [Inspector](../src/recognition/menu_inspector.py) · [Window helpers](../src/recognition/long_line_inference.py) · [Training loop](../src/recognition/trainer_v2.py)

Before extraction, freeze a small fixture covering padding, a blank crop, vertical text, an overlapping long line, and RAW/EMA model selection. Compare valid frame counts, stitched probabilities within the existing numerical tolerance, and exact greedy and CharLM strings. Run a supported CLI with experiment output directories absent and fixture assets supplied explicitly. Preserve the single `trainer_v2.run_training()` loop, existing recipe format, Stage A/B gates and Colab package entrypoint. [Unified training contract](stage3_recognition/unified_training_pipeline.md)

### 3. Split by responsibility where there is an existing seam

| Area | Proposed boundary | Compatibility check |
| --- | --- | --- |
| Data review | Extract the embedded selection UI from `menu_selection_review.py` into a packaged static resource. Keep decision storage, HTTP routing and provider adapters separately testable. | Existing links work, old decisions reopen, and the same manual exclusions survive export/import. Include the UI resource in packaged tools. |
| Desktop runtime | Separate the HTTP handler, capture-job state and inference adapter in `desktop_backend.py`. Reuse small request-validation helpers where policies match. | Preserve loopback, token and CORS checks, capture lifecycle, response schema and Flutter integration. |
| Recognition | Keep historical evaluators readable. Move only shared behavior used by active tools into the library. Represent new experiment differences in recipes and cohort manifests. | Run an existing recipe through the shared preflight and isolated training smoke before altering packaging. |
| Layout and contextual suggestions | Extend the existing `src/layout` schema, grouping and bias modules. Pass crop IDs and OCR candidates through their interfaces. | Preserve original OCR records, editable candidate links, and independently confirmed labels. Use held-out pages to count both corrected and newly incorrect suggestions. |

Relevant boundaries already exist in the [selection reviewer](../src/data/menu_selection_review.py), [desktop backend](../src/deployment/desktop_backend.py), [layout schema](../src/layout/schema.py) and [grouping implementation](../src/layout/item_grouping.py). Keep Paddle cropping, Torch recognition, and macOS Core ML export as distinct execution environments. Their interface can be a versioned manifest with explicit preprocessing, detector profile, vocabulary and checkpoint identity.

### 4. Make cleanup reversible

Keep maintained source under `src/`, supported command wrappers under `scripts/`, recipes under `configs/`, and generated reports and scratch runs under `outputs/`. For new artifacts, record schema version, producer, source identities, consuming commands and rebuild instructions. Distinguish replaceable caches from unique manual reviews, original photos, frozen splits, validated labels and checkpoint receipts. Some existing output trees contain the only referenced implementation or model asset.

Before proposing moves, scan Python imports, recipe strings, manifests, workflow paths and documentation links. Produce an old-to-new mapping with checksums and a rollback procedure. Migrate one consumer at a time and keep compatibility wrappers for supported commands. Defer pruning until a clean-checkout run and restore check succeed. Handle the build extraction and model-loading trust boundaries as distinct security fixes with their own verification. [Security review](security_review.md)
