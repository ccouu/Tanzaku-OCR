# Menu inspector

The local menu inspector shows how PP-OCRv6 finds text regions and how the L4 recognizer reads each crop. Use it to diagnose missed lines, clipped strokes, neighboring ink, and differences between greedy and CharLM decoding.

## Start the inspector

The Windows working directory is `D:\profolio\japanese_translation`. Launch the Python module `src.recognition.menu_inspector` from that directory:

```powershell
Set-Location -LiteralPath 'D:\profolio\japanese_translation'
.venv-recognition\Scripts\python.exe -m src.recognition.menu_inspector --paddle-device gpu:0
```

Open [the local inspector](http://127.0.0.1:8768). The default recognizer is **L4_v11 EMA** with **CharLM v3**. Use `--model-dir` to choose a different compatible checkpoint directory with a pinned manifest. The PP-OCRv6 worker runs in the separate `.venv-ppocrv6` environment. [Runtime and asset setup](../stage3_recognition/l4_menu_inspector.md)

## Inspect a menu

1. Upload a PNG, JPEG, WebP, or BMP image. Choose a clockwise page rotation if needed, then click **Detect text regions**.
2. Turn on **Show heatmap** to see the raw PP-OCRv6 DBNet probability map over the source photo. Click a polygon or its numbered button to open the crop detail.
3. Compare the **upright crop** with the **H64 recognition strip** and the **Greedy** and **CharLM** predictions. The strip is the image the recognizer processes. It is the best view for checking whether rectification clipped a character or included a neighboring line.
4. Read the top-five CTC candidates for each frame. Switch between the raw logits and the canonical scores used for decoding. Hover over a frame to locate it on the strip. On long crops, faded frames show overlap that belongs to a neighboring window.
5. Use **Download full logits (.npz)** to keep the raw window tensors, stitched canonical log probabilities, vocabulary, and frame ownership for later analysis.

## Read the heatmap and tune the boxes

The heatmap shows confidence that a pixel belongs to the **interior of a text region**. DBNet learns from text polygons that are shrunk inward during training. A bright stripe down the middle with cooler tops and bottoms is therefore common, even when the final crop contains the whole line. Low scores are also drawn more transparently. The percentage of a character that appears cool varies by image. [DBNet training targets and box formation](https://ojs.aaai.org/index.php/AAAI/article/download/6812/6666#page=4)

| Control | Default | Effect |
| --- | --- | --- |
| **Pixel confidence cutoff** | `0.20` | Pixels above the cutoff form connected regions. Raising the cutoff can break weak bridges between lines and can fragment faint text. Lowering it can recover weak pixels and join adjacent lines. |
| **Box expansion** | `1.40` | Offsets each accepted contour outward. Lower values tighten margins. Higher values can recover clipped strokes and bring adjacent ink into the crop. |
| **Box score cutoff** | `0.45` in the inspector | Decides whether a proposed contour is accepted based on its score. The two inspector sliders leave this threshold fixed. |

PP-OCRv6 traces and simplifies contours from the thresholded mask. It then expands the polygon by an outward distance of approximately `contour area × box expansion ÷ contour perimeter`, measured at detector-map scale. A `100 × 20 px` contour with expansion `1.40` grows by roughly `12 px` per side. The outline can therefore extend well beyond the brightest pixels.

Releasing either slider reuses the saved probability map, reruns contour processing and rectification, and opens fresh greedy, CharLM, and CTC results for the best-overlapping version of the selected crop. If the selected box disappears, choose another. Each adjustment saves a separate crop revision. [Probability map caching and replay](../../src/detection/dbnet_inspection.py)

## Why a crop can include ink outside its outline

The source overlay shows the **final detector polygon** after expansion and any multiline splitting. For a straight crop, the builder fits a minimum-area rotated rectangle around that polygon and warps the rectangle into the crop image. The upright preview adds padding on each side of `max(3 px, 10% of the rectangle's short side)`. The straight H64 recognition strip uses `max(2 px, 10%)` before rescaling. Both paths sample the original photo across their rectangles, including pixels between the polygon and the rectangle. A neighboring stroke in that extra area can therefore appear in the crop while remaining outside its on-screen outline. [Display crop builder](../../src/data/ppocrv6_magazine_crops.py) · [Recognition rectification](../../src/detection/seg_polygons.py)

When the curved path succeeds, the recognizer instead follows the two sides of the polygon and resamples the region between them into an H64 strip. For either path, inspect the actual strip before attributing an error to recognition.

An alternative for straight crops is **polygon masking**. Warp a polygon mask alongside the image and fill the pixels outside the mask with a color estimated from the local menu background. This keeps the recognizer's rectangular input and removes neighboring ink that falls outside the polygon. A mask still retains neighboring ink already inside the expanded polygon. That case needs tighter or neighbor-aware expansion, or a better multiline split. Compare masked and current crops on light, dark, and textured menus because the fill and the mask edge can affect the recognizer's per-crop normalization.

## Diagnose packed lines

1. Hold **Pixel confidence cutoff** fixed and lower **Box expansion** toward `0`. Small proposals can drop out because the crop filters still apply.
2. If the rows have separate contours at low expansion, increase expansion only until both crop previews contain their full strokes. Two contours separated by `10 px` overlap by about `2 px` if each grows `6 px` into the gap. Overlap over blank background is usually less important than shared ink.
3. If one region still covers both rows, raise **Pixel confidence cutoff** slightly and inspect the valley between them. The pipeline also attempts cross-axis splitting when the map shows enough separation.
4. Judge each result on its own rectified strip. Watch for clipped tops or bottoms, duplicated text, missing boxes, and characters pulled in from the next line.

The slider currently applies a uniform offset. A future neighbor-aware crop policy could preserve padding at the ends of a line and reduce padding on the side facing a nearby line. That policy would preserve the detected cores and control only the margins around them.

## Troubleshooting

- **Heatmap or sliders are disabled after upload.** Restart the inspector, refresh the page, and upload the image again. The controls become available when the current upload has a saved probability map.
- **A box disappears when the crop gets tighter.** The new polygon may fail the score, geometry, or size checks. Try an intermediate setting and compare the crop previews.
- **A long or thin proposal is outlined in amber.** The inspector retained it for review. Toggle **Show flagged** to compare with the standard view.
- **The Paddle worker fails on CPU.** The installed Windows Paddle CPU runtime failed on a oneDNN operator during verification. Use `--paddle-device gpu:0` on the tested workstation.

For systematic sweeps, change one parameter at a time and record missed lines, split or merged regions, matched-crop CER, and exact prices. [Mobile OCR tuning guide](../stage3_recognition/mobile_ocr_parameter_tuning.md)

## Maintainer handoff for AGY

| To change | Edit here |
| --- | --- |
| Launch options, HTTP routes, upload handling, revisions, and recognition requests | [`src/recognition/menu_inspector.py`](../../src/recognition/menu_inspector.py). Entry point `main()`, routes in `make_handler()`, crop jobs in `Inspector.crop_job()`, threshold revisions in `Inspector.recrop()`, and logits in `Recognizer.inspect()`. |
| Heatmap toggle, slider ranges and labels, SVG boxes, selected-crop matching, and CTC table | [`src/recognition/menu_inspector.html`](../../src/recognition/menu_inspector.html). Look for `syncDetectorControls()`, `recrop()`, `matchingCrop()`, `renderBoxes()`, and `selectCrop()`. Update the matching server-side validation ranges if you change slider bounds. |
| Raw map capture and final polygon splitting | [`src/detection/seg_teacher.py`](../../src/detection/seg_teacher.py). `_install_prob_map_hook()` captures DBNet output before Paddle postprocessing. `probability_snapshot()` exposes it and `finalize_polygons()` applies the shared splitting pass. |
| Heatmap colors and threshold or expansion replay | [`src/detection/dbnet_inspection.py`](../../src/detection/dbnet_inspection.py). `save_dbnet_snapshot()` saves the map, source geometry, and resolved detector settings. `replay_dbnet_snapshot()` calls PaddleX postprocessing on that saved map. |
| Crop acceptance, rectification, inspector flags, or shared PP-OCRv6 geometry | [`src/data/ppocrv6_magazine_crops.py`](../../src/data/ppocrv6_magazine_crops.py) and [`src/detection/seg_polygons.py`](../../src/detection/seg_polygons.py). Detector-wide behavior belongs in these shared modules. Keep inspection-only behavior behind the existing `--inspection-mode` and map-cache options. |
| Window boundaries, valid-frame ownership, and input preparation | [`src/recognition/long_line_inference.py`](../../src/recognition/long_line_inference.py) and [`src/recognition/preprocessing.py`](../../src/recognition/preprocessing.py). Preserve parity with shared recognition evaluation when making changes here. |

### Request and artifact flow

1. The browser uploads to `POST /api/jobs`. The server saves `source.png` and starts `python -m src.data.ppocrv6_magazine_crops` using `.venv-ppocrv6/Scripts/python.exe` with `--inspection-mode --inspection-dbnet-cache <directory>`.
2. The worker saves `dbnet/probability.npy`, `dbnet/config.json`, `dbnet/heatmap.png`, and the crop manifest. The page reads job status from `GET /api/jobs/<id>` and the overlay from `GET /api/jobs/<id>/heatmap`. The source photo, map, and polygons share the same post-rotation coordinate frame.
3. Moving a slider calls `POST /api/jobs/<id>/recrop?threshold=…&expansion=…`. The server creates a new job ID and uses the saved map with `--inspection-settings`. The page fetches `GET /api/jobs/<new-id>/detail/<index>` for fresh predictions and logits. Keep crop details keyed to their revision so a late response cannot replace the current selection.

The default output directory is `outputs/recognition/inspection/l4_v11/`. Each job writes its crop audit and `crop.log` beneath its own directory. Set `--out-dir` to a workspace-local location for a separate test run. The server snapshots the HTML at startup, so restart it after editing either the Python server or the HTML, then refresh and upload again.

### Verify changes

```powershell
.venv-recognition\Scripts\python.exe -m pytest -q tests/recognition/test_menu_inspector.py
```

For changes to the map or geometry, also run a fresh upload through local PP-OCRv6 on GPU. Check that the heatmap aligns with the photo, a replay with default slider values reproduces the original polygons, and changing a slider updates the crop preview and its top-five CTC scores. [Inspector regression tests](../../tests/recognition/test_menu_inspector.py)
