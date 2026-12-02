"""Extract verified text-free inter-crop gap patches from Retty TRAIN menu pages (Batch 3 + Batch 4)
using PP-OCRv6_small_det polygon masks, then seamlessly mirror-replicate them into H=64 bucketed
real-menu texture blank strips (`recognition_manifest_v1`).

Strict invariants:
- TRAIN-only (`split == "train"`); NEVER reads `val` or `test` pages.
- Uses ONLY pixels strictly outside ALL dilated PP-OCRv6 text polygons (`margin >= 10px`).
- Applies strict `_is_clean_text_free_patch` (edge_p95 <= 0.032, edge_p99 <= 0.060, edge_max <= 0.15,
  16x16 tile range <= 0.22) before AND after mirror-replication so zero strokes/footnotes/seams leak.
- Mirror-replicates (`reflect` tiling in Y and X) to target bucket widths `{128, 256, 384, 512} x 64`.
- Emits `manifest.jsonl`, `audit.json`, and a 48-tile visual QA contact sheet (`contact_sheet_sample_48.jpg`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from src.recognition.manifest_schema import SUPPORTED_BUCKETS, choose_bucket, make_manifest_record

REPO = Path("D:/profolio/japanese_translation")


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _is_clean_text_free_patch(patch_rgb: np.ndarray) -> tuple[bool, float, float]:
    arr = patch_rgb.astype(np.float32) / 255.0
    rgb_std = float(arr.std(axis=(0, 1)).mean())
    if rgb_std < 0.002 or rgb_std > 0.12:
        return False, rgb_std, 0.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    if gx.size == 0 or gy.size == 0:
        return False, rgb_std, 0.0
    edge_p95 = float(max(np.percentile(gx, 95), np.percentile(gy, 95)))
    edge_p99 = float(max(np.percentile(gx, 99), np.percentile(gy, 99)))
    edge_max = float(max(gx.max(), gy.max()))
    if edge_p95 > 0.032 or edge_p99 > 0.060 or edge_max > 0.15:
        return False, rgb_std, edge_p95
    h, w = gray.shape
    step_y = min(16, h)
    step_x = min(16, w)
    for y in range(0, max(1, h - step_y + 1), max(1, step_y)):
        for x in range(0, max(1, w - step_x + 1), max(1, step_x)):
            tile = gray[y : y + step_y, x : x + step_x]
            if float(tile.max() - tile.min()) > 0.22:
                return False, rgb_std, edge_p95
    return True, rgb_std, edge_p95


def _mirror_tile_to_size(tile_rgb: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Seamlessly reflect-replicate a clean gap patch to `(target_h, target_w)` with zero hard seams."""
    # Reflect vertically then horizontally to build a seamless periodic unit
    th, tw = tile_rgb.shape[:2]
    if th < target_h:
        unit_y = np.concatenate([tile_rgb, tile_rgb[::-1, :, :]], axis=0)
        reps_y = (target_h + unit_y.shape[0] - 1) // unit_y.shape[0]
        tiled_y = np.tile(unit_y, (reps_y, 1, 1))[:target_h, :, :]
    else:
        tiled_y = tile_rgb[:target_h, :, :]
    if tw < target_w:
        unit_x = np.concatenate([tiled_y, tiled_y[:, ::-1, :]], axis=1)
        reps_x = (target_w + unit_x.shape[1] - 1) // unit_x.shape[1]
        tiled = np.tile(unit_x, (1, reps_x, 1))[:, :target_w, :]
    else:
        tiled = tiled_y[:, :target_w, :]
    return np.ascontiguousarray(tiled)


def _polygon_mask(h: int, w: int, polygons: list[list[list[float]]], margin: int = 10) -> np.ndarray:
    mask_im = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask_im)
    for poly in polygons:
        if not poly or len(poly) < 3:
            continue
        pts = [(float(p[0]), float(p[1])) for p in poly]
        draw.polygon(pts, fill=255)
    if margin > 0:
        mask_im = mask_im.filter(ImageFilter.MaxFilter(2 * margin + 1))
    return np.asarray(mask_im, dtype=np.uint8) > 0


def build_gap_texture_blanks(
    *,
    batch_roots: list[tuple[str, Path]],
    out_dir: Path,
    per_page_cap: int = 6,
    target_total: int = 2400,
    seed: int = 20261126,
) -> dict[str, Any]:
    rng = random.Random(seed)
    out_dir = out_dir.resolve()
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Gather TRAIN pages + their PP-OCRv6 polygons
    pages: list[dict[str, Any]] = []
    for tag, root in batch_roots:
        pm_path = root / "pages_manifest.jsonl"
        cm_path = root / "ppv6_crops/crops_manifest.jsonl"
        polys_by_page: dict[str, list[list[list[float]]]] = defaultdict(list)
        for line in cm_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            c = json.loads(line)
            if c.get("split") == "train":
                polys_by_page[c["source_page_id"]].append(c.get("raw_polygon") or c.get("obb_polygon") or [])
        for line in pm_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            p = json.loads(line)
            if p.get("split") != "train":
                continue
            img_abs = REPO / p["upright_png_rel"]
            if not img_abs.is_file():
                continue
            pages.append(
                {
                    "tag": tag,
                    "page_id": p["page_id"],
                    "restaurant_id": str(p.get("restaurant_id") or ""),
                    "original_sha256": str(p.get("original_sha256") or ""),
                    "img_abs": img_abs,
                    "polygons": polys_by_page.get(p["page_id"], []),
                }
            )

    rng.shuffle(pages)
    records: list[dict[str, Any]] = []
    pages_used = 0
    restaurants_used: set[str] = set()
    bucket_choices = (128, 256, 384, 512)

    for pg in pages:
        if len(records) >= target_total:
            break
        with Image.open(pg["img_abs"]) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w = arr.shape[:2]
        occ = _polygon_mask(h, w, pg["polygons"], margin=10)

        found_here = 0
        for _ in range(120):
            if found_here >= per_page_cap or len(records) >= target_total:
                break
            # Sample realistic inter-crop gap patches (either thin horizontal gap or thin vertical gap)
            gap_horizontal = (rng.random() < 0.65)
            if gap_horizontal:
                gh = rng.randint(16, min(48, max(16, h // 12)))
                gw = rng.randint(48, min(220, max(48, w // 3)))
            else:
                gw = rng.randint(16, min(48, max(16, w // 12)))
                gh = rng.randint(48, min(220, max(48, h // 3)))
            if gw >= w - 16 or gh >= h - 16:
                continue
            x0 = rng.randint(8, w - gw - 8)
            y0 = rng.randint(8, h - gh - 8)
            if occ[y0 : y0 + gh, x0 : x0 + gw].any():
                continue
            patch = arr[y0 : y0 + gh, x0 : x0 + gw]
            ok, rgb_std, ep95 = _is_clean_text_free_patch(patch)
            if not ok:
                continue

            ori = (len(records) + found_here) % 2
            if ori == 1:
                # Rotate 90 CCW once to match canonical vertical strip convention
                patch = np.rot90(patch, k=1)

            bkt = bucket_choices[(len(records) + found_here) % len(bucket_choices)]
            valid_w = rng.randint(max(48, bkt - 96), bkt)
            strip_valid = _mirror_tile_to_size(patch, 64, valid_w)
            ok2, rgb_std2, ep95_2 = _is_clean_text_free_patch(strip_valid)
            if not ok2:
                continue
            if valid_w < bkt:
                strip_full = np.concatenate(
                    [strip_valid, np.repeat(strip_valid[:, -1:, :], bkt - valid_w, axis=1)],
                    axis=1,
                )
            else:
                strip_full = strip_valid

            rec_id = f"retty_gap_rblk_{len(records):05d}"
            fname = f"{rec_id}.png"
            out_p = img_dir / fname
            Image.fromarray(strip_full, mode="RGB").save(out_p, format="PNG", compress_level=3)
            sha = _sha256_file(out_p)
            rec = make_manifest_record(
                record_id=rec_id,
                original_text="",
                canonical_text="",
                image_rel=f"retty_gap_texture_blanks_train/{fname}",
                image_sha256=sha,
                native_width=valid_w,
                native_height=64,
                physical_width=bkt,
                physical_height=64,
                valid_width=valid_w,
                bucket=bkt,
                orientation_flag=ori,
                split="train",
                source=f"retty_{pg['tag']}_gap_replicated",
                parent_id=pg["page_id"],
                stream="real_gap_texture_blank_negative",
                kl_mask=False,
                is_negative=True,
                negative_verified=True,
                negative_verification_source="ppv6_dilated10px_gap_replicated_edge_gate_v1",
            )
            rec["source_sha256"] = pg["original_sha256"]
            rec["provider"] = "retty"
            records.append(rec)
            found_here += 1

        if found_here > 0:
            pages_used += 1
            if pg["restaurant_id"]:
                restaurants_used.add(pg["restaurant_id"])

    mf_path = out_dir / "manifest.jsonl"
    mf_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

    # Build 48-tile visual QA contact sheet (4 cols x 12 rows)
    sample = rng.sample(records, min(48, len(records)))
    cols, rows_n = 4, 12
    cw, ch = 260, 74
    sheet = Image.new("RGB", (cols * cw, rows_n * ch), (240, 240, 240))
    draw = ImageDraw.Draw(sheet)
    for idx, r in enumerate(sample):
        rr, cc = divmod(idx, cols)
        im_t = Image.open(img_dir / Path(r["image_rel"]).name).convert("RGB")
        im_t.thumbnail((cw - 8, 60), Image.Resampling.BICUBIC)
        sheet.paste(im_t, (cc * cw + 4, rr * ch + 4))
        draw.text((cc * cw + 6, rr * ch + 62), f"{r['record_id']} w={r['valid_width']}", fill=(40, 40, 40))
    sheet_path = out_dir / "contact_sheet_sample_48.jpg"
    sheet.save(sheet_path, format="JPEG", quality=88)

    audit = {
        "total_train_pages_scanned": len(pages),
        "train_pages_contributed": pages_used,
        "distinct_train_restaurants": len(restaurants_used),
        "total_gap_texture_blanks": len(records),
        "manifest_path": str(mf_path.relative_to(REPO).as_posix()),
        "contact_sheet_path": str(sheet_path.relative_to(REPO).as_posix()),
        "split_strict": "train_only",
    }
    (out_dir / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=REPO / "data/processed/recognition/retty_gap_texture_blanks_train_20261126")
    p.add_argument("--per-page-cap", type=int, default=6)
    p.add_argument("--target-total", type=int, default=2400)
    args = p.parse_args()
    res = build_gap_texture_blanks(
        batch_roots=[
            ("batch4", REPO / "data/processed/recognition/retty_quality_batch4_ppv6_20261126"),
            ("batch3", REPO / "data/processed/recognition/retty_quality_batch3_ppv6_20261125"),
        ],
        out_dir=args.out_dir,
        per_page_cap=args.per_page_cap,
        target_total=args.target_total,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
