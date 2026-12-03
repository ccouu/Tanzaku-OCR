"""Real RAW (DNG) + JPEG photo preparation, ~12MP lossless PNG derivation, duplicate-group 80/10/10 split & contact sheet.

Runs in isolated `.venv-ppocrv6` (with `rawpy==0.28.0` / `libraw`).
Never modifies original raw files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import rawpy


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = ROOT / "data/raw/real_mangazine/drive-download-20261124T211046Z-1-001"
DEFAULT_PROCESSED_DIR = ROOT / "data/processed/recognition/magazine_ppv6_20261124"
DEFAULT_EXP_DIR = ROOT / "outputs/recognition/training_runs/l2_magazine_ppv6_real40_2x_full4"
MAX_12MP_PIXELS = 4032 * 3024  # 12,192,768 px reference


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_dhash64(im: Image.Image) -> int:
    g = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    px = list(g.get_flattened_data()) if hasattr(g, "get_flattened_data") else list(g.getdata())
    bits = 0
    for r in range(8):
        row = px[r * 9 : (r + 1) * 9]
        for c in range(8):
            bits = (bits << 1) | (1 if row[c] > row[c + 1] else 0)
    return bits


def _hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _cap_to_12mp(im: Image.Image, max_pixels: int = MAX_12MP_PIXELS) -> tuple[Image.Image, dict[str, Any]]:
    w, h = im.size
    px = w * h
    if px <= max_pixels:
        return im, {"resized": False, "scale": 1.0, "src_size": [w, h], "dst_size": [w, h]}
    scale = math.sqrt(float(max_pixels) / float(px))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    return resized, {"resized": True, "scale": round(scale, 6), "src_size": [w, h], "dst_size": [nw, nh]}


def _decode_source_photo(src_path: Path) -> tuple[Image.Image, dict[str, Any]]:
    ext = src_path.suffix.lower()
    if ext == ".dng":
        with rawpy.imread(str(src_path)) as raw:
            flip = int(raw.sizes.flip)
            raw_wh = [int(raw.sizes.raw_width), int(raw.sizes.raw_height)]
            rgb_np = raw.postprocess(
                use_camera_wb=True,
                output_color=rawpy.ColorSpace.sRGB,
                output_bps=8,
                no_auto_bright=False,
                user_flip=None,  # Respect LibRaw native RAW orientation once; no double rotation
            )
        im = Image.fromarray(rgb_np, mode="RGB")
        return im, {
            "decoder": "rawpy",
            "rawpy_version": rawpy.__version__,
            "libraw_version": list(rawpy.libraw_version),
            "settings": {"use_camera_wb": True, "output_color": "sRGB", "output_bps": 8, "no_auto_bright": False, "user_flip": None},
            "stored_raw_flip": flip,
            "raw_sensor_wh": raw_wh,
            "decoded_wh": [im.width, im.height],
        }
    with Image.open(src_path) as raw_im:
        exif_ori = raw_im.getexif().get(274, 1) if hasattr(raw_im, "getexif") else 1
        im = ImageOps.exif_transpose(raw_im).convert("RGB")
    return im, {
        "decoder": "pillow_exif_transpose",
        "exif_orientation": int(exif_ori),
        "decoded_wh": [im.width, im.height],
    }


def _build_contact_sheets(records: list[dict[str, Any]], out_dir: Path, cols: int = 4, rows: int = 3) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cell_w, cell_h = 360, 460
    per_sheet = cols * rows
    sheet_paths: list[str] = []
    for s_idx in range(0, len(records), per_sheet):
        chunk = records[s_idx : s_idx + per_sheet]
        canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (18, 20, 26))
        draw = ImageDraw.Draw(canvas)
        for i, rec in enumerate(chunk):
            r, c = divmod(i, cols)
            x0, y0 = c * cell_w, r * cell_h
            with Image.open(ROOT / rec["derived_png_rel"]) as im:
                im.thumbnail((cell_w - 16, cell_h - 68), Image.Resampling.BILINEAR)
                canvas.paste(im, (x0 + (cell_w - im.width) // 2, y0 + 8))
            lbl1 = f"{rec['page_id']} [{rec['split'].upper()}] grp={rec['group_id']}"
            lbl2 = f"{rec['derived_wh'][0]}x{rec['derived_wh'][1]} ({rec['source_ext']}) flip={rec['decode_meta'].get('stored_raw_flip', rec['decode_meta'].get('exif_orientation', 0))}"
            draw.text((x0 + 8, y0 + cell_h - 54), lbl1, fill=(235, 240, 250))
            draw.text((x0 + 8, y0 + cell_h - 32), lbl2, fill=(160, 175, 195))
        sp = out_dir / f"contact_sheet_{s_idx // per_sheet + 1:02d}.jpg"
        canvas.save(sp, format="JPEG", quality=88)
        sheet_paths.append(str(sp.relative_to(ROOT).as_posix()))
    return sheet_paths


def prepare_magazine_photos(
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    exp_dir: Path = DEFAULT_EXP_DIR,
    seed: int = 20261124,
) -> dict[str, Any]:
    raw_dir = Path(raw_dir).resolve()
    processed_dir = Path(processed_dir).resolve()
    exp_dir = Path(exp_dir).resolve()
    pages_12mp_dir = processed_dir / "pages_12mp"
    prep_out_dir = exp_dir / "prep"
    pages_12mp_dir.mkdir(parents=True, exist_ok=True)
    prep_out_dir.mkdir(parents=True, exist_ok=True)

    # Load existing menu inventory SHAs/dHashes for zero-overlap cross-check
    old_shas: set[str] = set()
    old_dhashes: list[int] = []
    old_inv = ROOT / "data/processed/detection/stage2_seg_l1_v01/pages_inventory.jsonl"
    if old_inv.is_file():
        for ln in old_inv.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                old_shas.add(str(r.get("original_sha256", "")))
                if r.get("dhash64"):
                    old_dhashes.append(int(r["dhash64"], 16))

    src_files = sorted(p for p in raw_dir.iterdir() if p.is_file())
    records: list[dict[str, Any]] = []
    unreadable: list[dict[str, Any]] = []

    for idx, src in enumerate(src_files):
        orig_sha = _sha256_file(src)
        pid = f"mag_{src.stem.lower()}"
        try:
            im_dec, dec_meta = _decode_source_photo(src)
        except Exception as exc:
            unreadable.append({"file": src.name, "sha256": orig_sha, "error": str(exc)})
            continue

        im_12mp, cap_meta = _cap_to_12mp(im_dec, MAX_12MP_PIXELS)
        dst_png = pages_12mp_dir / f"{pid}.png"
        im_12mp.save(dst_png, format="PNG", compress_level=4)
        derived_sha = _sha256_file(dst_png)
        dh = _compute_dhash64(im_12mp)
        old_sha_overlap = orig_sha in old_shas
        old_near_dup = any(_hamming64(dh, od) <= 6 for od in old_dhashes)

        records.append(
            {
                "page_id": pid,
                "source_filename": src.name,
                "source_ext": src.suffix.lower(),
                "source_rel": str(src.relative_to(ROOT).as_posix()),
                "original_sha256": orig_sha,
                "derived_png_rel": str(dst_png.relative_to(ROOT).as_posix()),
                "derived_sha256": derived_sha,
                "derived_wh": [im_12mp.width, im_12mp.height],
                "dhash64": f"{dh:016x}",
                "decode_meta": dec_meta,
                "resize_meta": cap_meta,
                "overlap_existing_sha": old_sha_overlap,
                "overlap_existing_near_dup": old_near_dup,
            }
        )
        print(f"[mag_prep] {idx + 1}/{len(src_files)} {src.name} -> {im_12mp.width}x{im_12mp.height} (flip={dec_meta.get('stored_raw_flip', dec_meta.get('exif_orientation'))})", flush=True)

    # Group exact/perceptual duplicates (SHA match OR dHash Hamming <= 8) via Union-Find BEFORE splits
    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    near_dup_pairs: list[dict[str, Any]] = []
    for i in range(n):
        di = int(records[i]["dhash64"], 16)
        for j in range(i + 1, n):
            dj = int(records[j]["dhash64"], 16)
            dist = _hamming64(di, dj)
            if records[i]["original_sha256"] == records[j]["original_sha256"] or dist <= 8:
                union(i, j)
                near_dup_pairs.append(
                    {
                        "a": records[i]["page_id"],
                        "b": records[j]["page_id"],
                        "exact_sha": records[i]["original_sha256"] == records[j]["original_sha256"],
                        "dhash_hamming": dist,
                    }
                )

    groups_map: dict[int, list[int]] = {}
    for i in range(n):
        groups_map.setdefault(find(i), []).append(i)

    # Deterministic ~80/10/10 group split with seed=20261124
    sorted_gids = sorted(groups_map.keys())
    rng = random.Random(seed)
    shuffled = list(sorted_gids)
    rng.shuffle(shuffled)

    n_groups = len(shuffled)
    group_to_split: dict[int, str] = {}
    if n_groups >= 3:
        n_val = max(1, int(round(0.10 * n_groups)))
        n_test = max(1, int(round(0.10 * n_groups)))
        for idx_g, g in enumerate(shuffled):
            if idx_g < n_test:
                group_to_split[g] = "test"
            elif idx_g < n_test + n_val:
                group_to_split[g] = "val"
            else:
                group_to_split[g] = "train"
    else:
        for g in shuffled:
            group_to_split[g] = "train"

    for i, rec in enumerate(records):
        root_g = find(i)
        rec["group_id"] = f"mg_{root_g:03d}"
        rec["group_size"] = len(groups_map[root_g])
        rec["split"] = group_to_split[root_g]

    sheet_rels = _build_contact_sheets(records, prep_out_dir)

    manifest_path = processed_dir / "magazine_pages_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    split_counts = {"train": 0, "val": 0, "test": 0}
    group_split_counts = {"train": 0, "val": 0, "test": 0}
    for r in records:
        split_counts[r["split"]] += 1
    for g, sp in group_to_split.items():
        group_split_counts[sp] += 1

    audit = {
        "source_dir": str(raw_dir.relative_to(ROOT).as_posix()),
        "total_source_files": len(src_files),
        "decoded_pages": len(records),
        "unreadable_files": unreadable,
        "independent_groups": n_groups,
        "multi_member_groups": sum(1 for v in groups_map.values() if len(v) > 1),
        "near_dup_pairs": near_dup_pairs,
        "split_seed": seed,
        "page_split_counts": split_counts,
        "group_split_counts": group_split_counts,
        "existing_inventory_sha_overlaps": sum(1 for r in records if r["overlap_existing_sha"]),
        "existing_inventory_near_dup_overlaps": sum(1 for r in records if r["overlap_existing_near_dup"]),
        "contact_sheets": sheet_rels,
        "manifest_jsonl": str(manifest_path.relative_to(ROOT).as_posix()),
    }
    (prep_out_dir / "photo_prep_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Decode magazine DNG+JPEG photos to ~12MP lossless PNGs and build group splits")
    p.parse_args()
    res = prepare_magazine_photos()
    print(json.dumps(res, indent=2, ensure_ascii=False))
