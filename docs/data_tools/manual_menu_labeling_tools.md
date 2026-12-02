# Manual Menu Inspection & Rotation Labeling Tools

This repository includes two fast, keyboard-first localhost web tools (`127.0.0.1`) for triaging scraped Japanese restaurant menu images before cropping, pseudo-labeling, or training. Both tools save every keystroke atomically to JSON (safe against browser refresh or crash) and leave `data/raw/` files untouched.

---

## Tool 1: 1–5 Quality, Rotation (`R`), and Handwriting (`H`) Labeling Server

- **Primary reusable script (any folder of raw/oriented images):**
  `scripts/data/menu_batch6_label_server.py`
- **Multi-cohort manifest variant (for combined `pages_manifest.jsonl` pools):**
  `scripts/data/menu_2259_label_server.py`

### Launch Command (PowerShell)

```powershell
& "D:\profolio\japanese_translation\.venv-recognition\Scripts\python.exe" `
  "D:\profolio\japanese_translation\scripts\data\menu_batch6_label_server.py" `
  --host 127.0.0.1 --port 8765 `
  --img-dir "D:\profolio\japanese_translation\data\raw\<your_batch_folder>\accepted" `
  --labels-json "D:\profolio\japanese_translation\reviews\<your_batch>_manual_labels.json" `
  --audit-jsonl "D:\profolio\japanese_translation\reviews\<your_batch>_manual_labels_audit.jsonl"
```

Open **`http://127.0.0.1:8765/`** in your browser.

### Keyboard Shortcuts & Features

| Key | Action |
| :--- | :--- |
| `1` – `5` | Save quality rating (`1` = unusable/abandon, `2` = poor/abandon, `3` = usable, `4` = good, `5` = best/crisp) and auto-advance to next image |
| `R` | Toggle `rotated: true/false` flag (marks menu for Tool 2; can be combined with `1`–`5`) |
| `H` | Toggle `heavily_handwritten: true/false` flag (brush calligraphy / dense handwritten menus) |
| `←` / `Backspace` / `A` | Go back to previous image to revise |
| `→` / `D` / `Space` | Next image without changing label |
| `J` | Jump to first unlabeled image |
| `Z` (or click image) | Toggle 100% zoom |
| `0` / `Delete` | Clear current image's label and flags |

- **Filters:** Filter by `All`, `Unlabeled Only`, `Labeled Only`, `Rotated (r) Only`, `Heavily Handwritten (h) Only`, or specific rating `1`–`5`.
- **Live Reload:** Click **Reload List** if a scraper is still adding new photos into `--img-dir`.
- **Preloading:** Preloads the next 3 images in browser memory for instant triage.

### Output JSON Schema (`*_manual_labels.json`)

```json
{
  "updated_at_utc": "2026-11-30T15:10:00+00:00",
  "total_labeled": 1400,
  "labels": {
    "batch6__retty_100000007260_39200583": {
      "uid": "batch6__retty_100000007260_39200583",
      "cohort": "batch6",
      "page_id": "retty_100000007260_39200583",
      "restaurant_id": "100000007260",
      "image_rel": "data/raw/.../retty_100000007260_39200583.jpg",
      "label": "5",
      "rotated": true,
      "heavily_handwritten": false,
      "updated_at_utc": "2026-11-30T15:02:11+00:00"
    }
  }
}
```

---

## Tool 2: Live Visual Rotation-Angle Tool (`0° / 90° / 180° / 270° CW`)

- **Script:** `scripts/data/menu_44_rotation_server.py`
- **Purpose:** Automatically loads **only** the images flagged `"rotated": true` from Tool 1's JSON, lets you rotate each image live on screen until it looks upright, and saves the exact clockwise degrees (`fix_rotate_cw_deg` in `{0, 90, 180, 270}`) needed to fix it.

### Launch Command (PowerShell)

```powershell
& "D:\profolio\japanese_translation\.venv-recognition\Scripts\python.exe" `
  "D:\profolio\japanese_translation\scripts\data\menu_44_rotation_server.py" `
  --host 127.0.0.1 --port 8766 `
  --labels-json "D:\profolio\japanese_translation\reviews\<your_batch>_manual_labels.json" `
  --out-json "D:\profolio\japanese_translation\reviews\<your_batch>_rotation_angles.json"
```

Open **`http://127.0.0.1:8766/`** in your browser.

### Keyboard Shortcuts

| Key | Action |
| :--- | :--- |
| `E` / `R` | Preview +90° clockwise (`90° CW`) |
| `Q` / `L` | Preview -90° counter-clockwise (`270° CW`) |
| `F` | Preview 180° flip |
| `0` | Reset preview to `0°` |
| `Enter` / `Space` | Confirm & atomically save `fix_rotate_cw_deg`, then advance to next rotated menu |
| `←` / `Backspace` / `→` | Navigate between rotated menus |

### Output JSON Schema (`*_rotation_angles.json`)

```json
{
  "updated_at_utc": "2026-11-30T15:12:20+00:00",
  "schema_note": "fix_rotate_cw_deg is clockwise degrees (0, 90, 180, 270) to apply to upright_png_rel to make it upright.",
  "total_marked": 22,
  "counts_by_cw_deg": { "0": 0, "90": 3, "180": 0, "270": 19 },
  "rotations": {
    "batch6__retty_100000007260_39200583": {
      "page_id": "retty_100000007260_39200583",
      "upright_png_rel": "data/raw/.../retty_100000007260_39200583.jpg",
      "fix_rotate_cw_deg": 270
    }
  }
}
```

---

## Recommended End-to-End Workflow for Future Batches

1. **Scrape raw menus** into `data/raw/<batch>/accepted/`.
2. **Run Tool 1 (`:8765`)** to mark `1`–`5`, `R` (rotated), and `H` (heavily handwritten).
3. **Run Tool 2 (`:8766`)** on the `R`-flagged menus to record exact `fix_rotate_cw_deg` (`90 / 180 / 270`).
4. **Apply lossless rotations** to `oriented_sources/*.png` (keeping `data/raw/` untouched) using PIL `Transpose` (`90° CW → ROTATE_270`, `180° → ROTATE_180`, `270° CW → ROTATE_90`) — see `scripts/data/apply_batch6_rotations.py`.
   - *If crops were already extracted before rotation,* either re-crop the rotated pages or apply the exact 2×3 crop-orientation fix table in `scripts/data/apply_44_rotation_fixes_and_eval_categories.py`:
     - `180°`: keep `orientation_flag`, flip valid region `[0:valid_width]` 180° (re-pad right edge).
     - `90° CW`: `ori 0 → (ori 1, no flip)`; `ori 1 → (ori 0, flip 180°)`.
     - `270° CW`: `ori 0 → (ori 1, flip 180°)`; `ori 1 → (ori 0, no flip)`.
5. **Filter & Train:** Keep Rating `3`–`5` (e.g., `3×` Rating-5 orig+mild-aug, `1×` Rating-4, `1×` Rating-3), abandon Rating `1`–`2`, retain heavily handwritten (`H`) menus, and apply the TRAIN-only `eff_px_per_char >= 18.0` filter.
