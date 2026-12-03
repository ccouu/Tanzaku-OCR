from __future__ import annotations

import hashlib
import json
import math
import pathlib
import shutil
from datetime import datetime, timezone
from typing import Any

from PIL import Image, ImageDraw, ImageOps

WORKSPACE = pathlib.Path(r"D:\profolio\japanese_translation").resolve()
RAW_DIR = WORKSPACE / "data/raw/real_mangazine/drive-download-20261124T211046Z-1-001"
OLD_DS_DIR = WORKSPACE / "data/processed/recognition/magazine_ppv6_20261124"
NEW_DS_DIR = WORKSPACE / "data/processed/recognition/magazine_ppv6_corrected_20261124"
NEW_EXP_DIR = WORKSPACE / "outputs/recognition/training_runs/l2_magazine_corrected_ppv6_real40_3x_bn_frozen4"
CLEANUP_DIR = NEW_EXP_DIR / "cleanup"
PREP_DIR = NEW_EXP_DIR / "prep"

MAX_PIXELS_12MP = 12_000_000


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash64(img: Image.Image) -> str:
    g = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    px = list(g.getdata())
    bits = 0
    for r in range(8):
        for c in range(8):
            bits = (bits << 1) | (1 if px[r * 9 + c] > px[r * 9 + c + 1] else 0)
    return f"{bits:016x}"


def hamming_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def main() -> None:
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    pages_dir = NEW_DS_DIR / "pages_12mp_upright"
    pages_dir.mkdir(parents=True, exist_ok=True)

    before_inv = json.loads((CLEANUP_DIR / "source_inventory_before.json").read_text(encoding="utf-8"))
    after_inv = json.loads((CLEANUP_DIR / "source_inventory_after.json").read_text(encoding="utf-8"))
    repl_by_pid = {r["page_id"]: r for r in after_inv["replacements"]}

    new_rows: list[dict[str, Any]] = []
    thumbs: list[tuple[str, Image.Image]] = []

    for old_row in before_inv["pages"]:
        pid = old_row["page_id"]
        dst_png = pages_dir / f"{pid}.png"

        if pid not in repl_by_pid:
            # Unchanged page: verify raw file SHA + copy verified upright PNG from old dataset
            raw_path = RAW_DIR / old_row["source_filename"]
            cur_sha = sha256_file(raw_path)
            assert cur_sha == old_row["original_sha256"], f"SHA mismatch on unchanged {pid}"
            old_upright = OLD_DS_DIR / "pages_12mp_upright" / f"{pid}.png"
            assert old_upright.exists(), f"Missing unchanged upright PNG: {old_upright}"
            assert sha256_file(old_upright) == old_row["upright_sha256"], f"Upright SHA mismatch on {pid}"
            shutil.copy2(old_upright, dst_png)

            row = dict(old_row)
            row["dataset_version"] = "magazine_ppv6_corrected_20261124"
            row["is_replacement"] = False
            row["upright_png_rel"] = str(dst_png.relative_to(WORKSPACE)).replace("\\", "/")
            new_rows.append(row)
        else:
            # Replacement v_IMG_*.jpg: decode JPEG/EXIF once, proportional <=12MP (no upscale)
            rep = repl_by_pid[pid]
            raw_path = RAW_DIR / rep["replacement_filename"]
            with Image.open(raw_path) as im_raw:
                exif = im_raw.getexif()
                exif_orient = int(exif.get(274, 1)) if exif else 1
                raw_wh = list(im_raw.size)
                im = ImageOps.exif_transpose(im_raw).convert("RGB")
            transposed_wh = list(im.size)
            w, h = im.size
            if w * h > MAX_PIXELS_12MP:
                scale = math.sqrt(MAX_PIXELS_12MP / float(w * h))
                nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                im = im.resize((nw, nh), Image.Resampling.LANCZOS)
                resized = True
            else:
                nw, nh = w, h
                resized = False
            im.save(dst_png, format="PNG")
            dh = dhash64(im)
            dst_sha = sha256_file(dst_png)

            # Thumbnail for visual orientation verification
            th = im.copy()
            th.thumbnail((420, 420), Image.Resampling.LANCZOS)
            thumbs.append((f"{pid} ({rep['replacement_filename']})\nraw={raw_wh} exif={exif_orient} out={[nw,nh]} split={old_row['split']}", th))

            row = {
                "dataset_version": "magazine_ppv6_corrected_20261124",
                "page_id": pid,
                "is_replacement": True,
                "replaced_old_filename": rep["old_filename"],
                "replaced_old_sha256": rep["old_sha256"],
                "source_filename": rep["replacement_filename"],
                "source_ext": raw_path.suffix.lower(),
                "source_rel": str(raw_path.relative_to(WORKSPACE)).replace("\\", "/"),
                "original_sha256": rep["replacement_sha256"],
                "upright_png_rel": str(dst_png.relative_to(WORKSPACE)).replace("\\", "/"),
                "upright_sha256": dst_sha,
                "upright_wh": [nw, nh],
                "dhash64": dh,
                "decode_meta": {"exif_orientation": exif_orient, "raw_wh": raw_wh, "exif_transposed_wh": transposed_wh},
                "resize_meta": {"resized": resized, "max_pixels": MAX_PIXELS_12MP, "out_wh": [nw, nh]},
                "group_id": old_row["group_id"],
                "group_size": old_row["group_size"],
                "split": old_row["split"],
                "rotation_correction_cw_degrees": 0,  # User-corrected v_IMG_*.jpg; visually verified via contact sheet
                "domain_type": old_row.get("domain_type", "magazine_editorial"),
                "page_decision": "KEEP_USER_CORRECTED",
            }
            new_rows.append(row)

    # Cross-check pairwise dhash across all 38 pages for duplicate/near-duplicate leakage across splits
    near_dups = []
    for i in range(len(new_rows)):
        for j in range(i + 1, len(new_rows)):
            dist = hamming_hex(new_rows[i]["dhash64"], new_rows[j]["dhash64"])
            if dist <= 10:
                near_dups.append({
                    "a": new_rows[i]["page_id"],
                    "a_split": new_rows[i]["split"],
                    "b": new_rows[j]["page_id"],
                    "b_split": new_rows[j]["split"],
                    "hamming": dist,
                })

    manifest_path = NEW_DS_DIR / "magazine_pages_manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in new_rows) + "\n",
        encoding="utf-8",
    )

    # Build 4x2 visual verification sheet for the 8 replacement v_IMG_*.jpg pages
    cols, rows_n = 4, 2
    cell_w, cell_h = 460, 500
    sheet = Image.new("RGB", (cols * cell_w, rows_n * cell_h), (24, 28, 36))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, th) in enumerate(thumbs):
        r, c = divmod(idx, cols)
        x0, y0 = c * cell_w, r * cell_h
        ox = x0 + (cell_w - th.width) // 2
        oy = y0 + 52 + (cell_h - 60 - th.height) // 2
        sheet.paste(th, (ox, oy))
        draw.text((x0 + 10, y0 + 8), label, fill=(240, 240, 240))
    sheet_path = PREP_DIR / "v_replacements_verify.jpg"
    sheet.save(sheet_path, format="JPEG", quality=92)

    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_pages": len(new_rows),
        "unchanged_pages": sum(1 for r in new_rows if not r["is_replacement"]),
        "replacement_pages": sum(1 for r in new_rows if r["is_replacement"]),
        "splits": {s: sum(1 for r in new_rows if r["split"] == s) for s in ["train", "val", "test"]},
        "near_duplicates_hamming_le_10": near_dups,
        "verify_sheet": str(sheet_path.resolve()),
    }
    (PREP_DIR / "corrected_pages_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("[prep_pages] AUDIT:", json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
