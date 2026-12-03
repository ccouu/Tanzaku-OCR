# L4_v11 menu inspection tool

Start from the repository root in PowerShell:

```powershell
.venv-recognition\Scripts\python.exe -m src.recognition.menu_inspector
```

Open **http://127.0.0.1:8768**. Upload a PNG, JPEG, WebP or BMP image, optionally select a clockwise page rotation, then click **Detect text regions**. EXIF orientation is applied first. The tool does not infer whole-page rotation or call a VLM.

Click a polygon or its numbered crop button. The detail panel displays:

- Native upright display crop and the actual H64 recognition strip.
- Greedy and CharLM v3 predictions, plus the decoder route used.
- Every valid CTC frame with its top five candidates, including blank. Raw mode shows network logits and full-vocabulary softmax probabilities. Canonical mode shows parenthesis-pooled scores and probabilities used by decoding.
- The uncollapsed top-1 frame sequence. Hover/click a row to mark its approximate four-pixel input-strip position.
- Separate windows for long lines, with non-owned overlap frames faded.
- Downloadable `.npz` containing each raw `[T, classes]` logit matrix, stitched canonical log-probabilities, vocabulary (blank at index 0), source window ranges and owned frame slices.

### PP-OCRv6 heatmap and crop controls

**Show heatmap** overlays the raw DBNet text probabilities on the rotated source photo. Color uses the same 0–1 scale for every upload. **Pixel confidence cutoff** controls which pixels seed DBNet contours. Raise it to include fewer pixels. **Box expansion** controls how far the detector expands those contours. Lower it for tighter margins.

When you release either slider, the inspector replays postprocessing from the saved probability map and rebuilds the crops. It automatically reruns greedy, CharLM and CTC logits for the best-overlapping version of the selected box. A removed box requires a new selection. Other crops remain available on click. Each adjustment saves its own crop revision. Box score, multiline splitting and the remaining geometry filters still apply, so tighter regions can disappear.

### Flagged proposals (inspection only)

The inspector now passes `--inspection-mode` to the crop worker. Long/thin proposals (`short <24px` and `long/short >9.5`) and proposals below the usual 0.80 acceptance score are retained, marked `inspection_only`, and carry `inspection_flags`. They appear as dashed amber polygons and numbered flag buttons. **Show flagged** toggles their visibility. Selecting one still runs greedy/CharLM inspection and shows why the standard filter would reject it. Existing detector postprocessing still controls which proposals exist; this does not recover regions the detector never proposed.

Border, invalid/tiny, duplicate and blur/contrast rejection remains active. Aspect ratio alone is a review flag here, not evidence of unreadable text. Long regions use the existing overlap-window recognizer; this change does not implement dotted-leader name/price splitting. Default crop-builder behaviour outside the explicit inspection mode is unchanged, and these crops are not training labels.

## Pinned model and shared mechanics

The default model is `checkpoints/l4_v11/epoch_03.pt`, **EMA**, architecture `l4_h4_conformer2`. Checkpoint filenames are resolved from the model manifest, rather than assuming epoch 2. The tool verifies checkpoint and vocabulary SHA-256 against `checkpoints/l4_v11/manifest.json` and loads weights via restricted deserialization (`src/recognition/checkpointing.py`); it does not read or change the production registry. Preprocessing, overlap-window ownership, and inference are imported from shared modules under `src/recognition/` (`preprocessing.py`, `long_line_inference.py`, `menu_inference.py`) with no executable imports from `outputs/`. Forward passes use FP32 with TF32 disabled. Input normalization is per crop **per channel**, valid pixels only, standard-deviation floor 0.05, H64, replicated edge padding, ceil(valid width / 4).

Cropping invokes the current `src.data.ppocrv6_magazine_crops` builder in `.venv-ppocrv6`: PP-OCRv6 small polygon 960, anisotropic multi-line splitting, OBB orientation, clipped/curved rectification, and explicit inspection mode as described above. Excluded regions from the remaining filters have no clickable box. The worker also creates its standard canvas and audit artifacts; no labeling is invoked. This is deliberately the existing crop pipeline, not a second inspector-specific crop implementation.

Strips wider than 512 use shared overlap-100 window ranges. Midpoint-owned frame slices reproduce the lineage CharLM evaluator before both greedy and LM decoding. Raw matrices remain separate by window, so overlap frames are not presented as independent additional evidence.

CharLM defaults to the pinned stable asset at `data/resources/recognition/char_lm_4g_v3_2326.json.gz`. On a fresh checkout, provision it via `.venv-recognition\Scripts\python.exe -m src.recognition.recognition_assets PATH_TO_SUPPLIED_CHARLM_GZ`, which verifies the expected SHA-256 before atomic replacement (the historical `L2_v14` builder still writes candidate outputs to its experiment directory). Its SHA is exposed in provenance. Settings match lineage evaluation: alpha 0.30, beam width 5, top-k 6, digit-neutral, R1 short-greedy fallback for predicted lengths at most two. Thus short predictions may deliberately have identical greedy and CharLM output without running the LM beam.

## Runtime and saved images

The existing RTX 3070 environments require no new packages. Recognition uses CUDA when available; Paddle detection defaults to `gpu:0` when CUDA is available. The installed Paddle CPU/oneDNN path failed during testing; use the GPU runtime on this machine. Paddle and PyTorch remain in separate processes/environments.

Options include `--port`, `--device`, `--paddle-device`, `--paddle-python`, `--model-dir`, `--char-lm`, `--out-dir`, and `--storage-budget-mib` (default `4096`). The server binds only to localhost. Uploads are limited to 32 MB and 25 megapixels; strips above 16,384 pixels produce an explicit error rather than truncation. The inspector limits concurrent request-body reads/decodes, enforces a read timeout, and checks disk usage before admitting new uploads and detail generation.

**Storage budget semantics (`--storage-budget-mib`, default `4096`):** This is an **admission threshold**, not a hard mid-request cap. New uploads and detail-generation requests are rejected once existing usage reaches the budget, while in-flight work is allowed to finish above it. Retained manual inspection images under `outputs/recognition/inspection/l4_v11/<session-id>/` are **never automatically purged**.

Images, source coordinates, crop manifests, worker logs, details and logits are saved separately under `outputs/recognition/inspection/l4_v11/<session-id>/`. The last eight sessions are available in server memory; older files remain on disk. Inspection input uses the builder's `test` split solely to satisfy its existing audit schema; this directory is not added to training or evaluation manifests. Existing datasets, checkpoints and registries are untouched.

## Validation

```powershell
.venv-recognition\Scripts\python.exe -m pytest tests/recognition/test_menu_inspector.py -q
```

Tests cover upload geometry and limits, full-vocabulary top-five probabilities, ownership equivalence to the lineage evaluator, padding-frame exclusion, long strips, and HTTP upload/detail/error responses. Actual model/crop smoke evidence is stored separately in `outputs/recognition/inspection/l4_v11/smoke_result.json`.
