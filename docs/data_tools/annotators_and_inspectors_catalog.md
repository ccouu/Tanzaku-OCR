# Annotators & Inspectors Catalog

Master reference of all interactive web annotators, live model inspectors, and static review builders in this repository. Use this catalog before building any new UI tool — most workflows only need a CLI flag or minor extension on an existing server.

---

## Quick Port & Role Map

| Default Port | Tool | Category | Script | Primary Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **`8768`** | **End-to-End Menu Inspector** | Live Inspector | `src/recognition/menu_inspector.py` (+ `menu_inspector.html`) | Upload/inspect full menu → MNv4-Med DBNet + PAN `M(p)` mask → `L5_v06` 4-ch `RGB+M` OCR → CharLM + Lexicon + Translation |
| **`8776`** | **Dish-to-Price Layout Inspector** | Live Inspector | `scripts/layout/serve_dish_price_inspector.py` | Inspect DBNet boxes, multi-price splitting, dish↔price pairing, and isolated/unmatched diagnostics |
| **`8777`** | **EmbedHead PCA-RGB & Distractor Inspector** | Live Inspector | `scripts/detection/serve_embed_pca_inspector.py` | Inspect PAN `EmbedHead` (`v2/v3/v4/v5/v6`) PCA-RGB clusters, `DistractorHead` probability maps, and click-to-probe L2 stroke masking |
| **`8773`** | **DBNet Gold Polygon Annotator** | Annotator | `scripts/detection/serve_det_annotator.py` | Human-verify/draw/edit/split/delete text-line polygons & orientation (`H/V`) for DBNet gold datasets |
| **`8778`** | **Pixel Stroke & Distractor Annotator** | Annotator | `scripts/detection/serve_pixel_stroke_annotator.py` | CIE-Lab color-pick + brush/eraser pixel-level stroke (`1..K`) and distractor (`65535`) mask annotation (`uint16` PNGs) |
| **`8780` / `8781`** | **Menu Keep/Exclude Selection Review** | Annotator / Filter | `scripts/data/serve_menu_selection_review.py` | Non-destructive Keep/Exclude curation of scraped Retty (`8780`) or Tabelog (`8781`) menu images |
| *(dynamic)* | **High-CER Crop Multi-Selector** | Annotator / Filter | `scripts/recognition/serve_high_cer_crop_selector.py` | Paginated grid with Shift+Click multi-select to curate `>80%` CER crops (`R5 → R4 → R3`) |
| *(dynamic)* | **Crop Rotation Corrector** | Annotator | `scripts/recognition/serve_crop_rotation_corrector.py` | Click-to-rotate (`0°/90°/180°/270°`) grid for selected crops; saves atomic JSON without modifying raw images |
| *(dynamic)* | **Quarantine Review Server** | Inspector | `scripts/recognition/serve_quarantine_review.py` | Read-only visual audit of OOV (`oov_1779`) and overlap-quarantined crops |

---

## 1. Live Model Inspectors

### 1.1 End-to-End Menu Inspector (`:8768`)
- **Files:** `src/recognition/menu_inspector.py`, `src/recognition/menu_inspector.html`
- **What it does:**
  - Runs full pipeline on uploaded images: **MNv4-Med 2-ch DBNet** (or `--detector ppocrv6` fallback) → optional neighbor polygon masking → **PAN `EmbedHead` `M(p)` affinity strip** (`/pan_mask/<idx>`) → **`L5_v06` 4-ch `RGB+M` (or 3-ch `L5_v05`)** → **CharLM beam decode** → **Dish/Price & Translation**.
  - Supports interactive controls for DBNet box expansion, neighbor masking (`was_masked`/`masked_frac`/`masked_pixels`), polarity-aware ink-anchored `μ_k(x)`, and red-chalk distractor bypass guard.
- **Launch:**
  ```powershell
  .venv-recognition\Scripts\python.exe -m src.recognition.menu_inspector `
    --port 8768 `
    --model-dir checkpoints/l5_v06 `
    --det-checkpoint outputs/detection/db_mnv4_embed_head_l2_20261210/best_embed_l2_v5.pt
  ```
- **Key CLI flags:** `--port`, `--device`, `--model-dir`, `--char-lm`, `--detector {mnv4_med_dbnet,ppocrv6}`, `--det-checkpoint`, `--out-dir`.

### 1.2 Dish-to-Price Layout & Pairing Inspector (`:8776`)
- **File:** `scripts/layout/serve_dish_price_inspector.py`
- **What it does:**
  - Visualizes full-menu DBNet boxes, multi-price box splitting, dish+price+dish splitting, strict alignment/distance gating, and dish↔price pairing links (with isolated dishes/prices clearly highlighted).
  - Ideal for debugging layout grouping regressions on real Retty/Tabelog menus without re-running recognition training.
- **Launch:**
  ```powershell
  .venv-recognition\Scripts\python.exe scripts/layout/serve_dish_price_inspector.py --port 8776
  ```

### 1.3 EmbedHead PCA-RGB & Distractor Inspector (`:8777`)
- **File:** `scripts/detection/serve_embed_pca_inspector.py`
- **What it does:**
  - Serves `2,623+` real menus with live model toggle (`v5 / v4 / v3 / v2`, expandable to `v6`).
  - Views: **PCA-RGB Ink Map** (polarity-aware `MORPH_CLOSE` on light paper / `MORPH_OPEN` on dark chalkboards), **Distractor Mask (`DistractorHead` probability)**, and **Click-to-Probe L2 Stroke Masking** (click any stroke to see its L2 affinity cluster across the menu).
  - Includes live `Ink Thresh` slider.
- **Launch:**
  ```powershell
  .venv-recognition\Scripts\python.exe scripts/detection/serve_embed_pca_inspector.py --port 8777
  ```

---

## 2. Human Annotation & Curation Tools

### 2.1 DBNet Gold Polygon Annotator (`:8773`)
- **File:** `scripts/detection/serve_det_annotator.py`
- **What it does:**
  - Pre-populates any folder of menu images with live **MNv4-Med 2-ch DBNet** polygon proposals.
  - Interactive editing: draw new polygons, drag vertices, split/merge/delete boxes, toggle Horizontal (`0`) vs. Vertical (`1`) orientation, mark `ignore` regions, and save verified gold JSON atomically.
  - Used to produce both `reviews/det_gold_hw100_clean.json` (`100` HW1 menus) and `reviews/det_gold_hw2_retty_selected.json` (`86` HW2 menus).
- **Launch (custom folder):**
  ```powershell
  .venv-recognition\Scripts\python.exe scripts/detection/serve_det_annotator.py `
    --port 8773 `
    --images-dir data/raw/retty_selected `
    --save-path reviews/det_gold_hw2_retty_selected.json `
    --det-checkpoint outputs/detection/db_mnv4_medium_960_hardprice_polish_20261209/best_val_f1.pt
  ```
- **Key CLI flags:** `--port`, `--images-dir`, `--save-path`, `--det-checkpoint`.

### 2.2 Pixel Stroke & Distractor Color-Pick Annotator (`:8778`)
- **File:** `scripts/detection/serve_pixel_stroke_annotator.py`
- **What it does:**
  - Produces exact pixel-level `uint16` instance maps (`0 = background`, `1..K = text line IDs`, `65535 = distractor`) and updates `outputs/detection/real_pixel_gold_inst_maps/manifest.json`.
  - **Modes & Features:**
    - Exact-pixel **CIE-Lab Color-Pick** with live `ΔE` tolerance and `Min CC Area` (`default=3`) noise filter + `(N dropped by cc)` counter.
    - **Auto-Stroke ALL Polygons (`1..K`)**: applies color-picked stroke mask inside every verified polygon at once; multiple colors can be added to the same stroke group.
    - **Page-Wide Distractor (`65535`)**: color-picks or paints non-text decorations (gray washes, red circles, borders, stamps) across the whole page.
    - **Photoshop-style Brush & Mode-Scoped Eraser**: zoom-accurate cursor radius ring; eraser only erases the active mode (Stroke *or* Distractor, never both).
    - **Zoom (`40%–500%`)**, persistent layer list reload on refresh, and `💾` saved-menu badges.
- **Launch:**
  ```powershell
  .venv-recognition\Scripts\python.exe scripts/detection/serve_pixel_stroke_annotator.py --port 8778
  ```
- **Key CLI flags:** `--port`, `--det-checkpoint`.

### 2.3 Menu Keep/Exclude Selection Review (`:8780` / `:8781`)
- **File:** `scripts/data/serve_menu_selection_review.py` (core in `src/data/menu_selection_review.py`)
- **What it does:**
  - Builds a deduplicated catalog of scraped Retty or Tabelog menus and serves a fast Keep/Exclude review UI.
  - Non-destructive: records decisions in a JSON store under `outputs/recognition/review/<provider>_all_menus_selection/`.
- **Launch:**
  ```powershell
  .venv-recognition\Scripts\python.exe scripts/data/serve_menu_selection_review.py --provider retty --port 8780
  # Optional single-batch scope:
  .venv-recognition\Scripts\python.exe scripts/data/serve_menu_selection_review.py --provider retty --raw-dir data/raw/<batch> --port 8780
  ```

### 2.4 High-CER Crop Multi-Selector
- **File:** `scripts/recognition/serve_high_cer_crop_selector.py`
- **What it does:**
  - Scores held-out crops with a recognition checkpoint + CharLM, caches candidates, and serves a dense paginated grid (`Rank 5 → 4 → 3`) with Click / `Shift+Click` multi-select and loopback session-token auth.
  - Outputs kept crop IDs atomically (default `reviews/high_cer_gt80_l4v15_kept_20261203.json`).

### 2.5 Crop Rotation Corrector
- **File:** `scripts/recognition/serve_crop_rotation_corrector.py`
- **What it does:**
  - Loads selected crop IDs and serves a grid to assign clockwise rotations (`0°`, `90°`, `180°`, `270°`) atomically to JSON without altering original image files.

### 2.6 Quarantine Review Server
- **File:** `scripts/recognition/serve_quarantine_review.py`
- **What it does:**
  - Read-only side-by-side audit of OOV (`oov_1779`) and overlap-quarantined crops with their parent menu polygons and neighbor boxes.

---

## 3. Static HTML Inspector Builders (No Server Needed)

These scripts generate standalone HTML audit pages under `outputs/recognition/` for offline inspection:
- `scripts/recognition/build_consensus_inspector.py` — Visualizes 3-model consensus vs. VLM conflict crops.
- `scripts/recognition/build_gemini38_ok_sample100_inspector.py` — 100-crop quality audit of VLM-verified labels.
- `scripts/recognition/build_multiline_quarantine_inspector.py` — Audits multi-line quarantined crops.
- `scripts/detection/build_hw_heldout_crop_embed_inspector.py` — Builds a self-contained HTML inspector showing aligned `RGB` / `EmbedHead v6 M(p)` / `RGB×M` strips + 3-teacher predictions for the 16 HW held-out menus (`val_real` + `hw2_val`).

---

## 4. Reuse Guidelines
1. **New dataset of menus to annotate polygons?** Reuse `serve_det_annotator.py --images-dir <dir> --save-path <json> --det-checkpoint <ckpt>`.
2. **New real menus for pixel-level stroke/distractor masks?** Reuse `serve_pixel_stroke_annotator.py` (point it at the verified polygon JSON if adding a new batch).
3. **New `EmbedHead` checkpoint (`v6+`) to compare?** Add one entry to the model registry dict in `serve_embed_pca_inspector.py` rather than creating a new script.
4. **Always run with `.venv-recognition\Scripts\python.exe`** on Windows PowerShell 5.1.
