#!/usr/bin/env python3
"""Pass 1: High-pixel-confidence PP-OCRv6 box detection filter for Retty Batch 8 menus.

Runs in `.venv-ppocrv6` using `PaddleOCRDetAdapter` (`PP-OCRv6_small_det`) with elevated
pixel & box confidence (`thresh=0.55`, `box_thresh=0.70`, `use_official_defaults=False`).
Drops any menu photo with fewer than `--min-boxes` (default: 10) detected boxes and writes
`pages_manifest_hi10.jsonl` ready for default PP-OCRv6 cropping (`src.data.ppocrv6_magazine_crops`).
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image, ImageOps  # noqa: E402
from src.detection.seg_teacher import PaddleOCRDetAdapter  # noqa: E402

PREF_NAMES = {
    "PRE13": "Tokyo",
    "PRE27": "Osaka",
    "PRE26": "Kyoto",
    "PRE01": "Hokkaido",
    "PRE40": "Fukuoka",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", type=Path, required=True, help="Retty dataset root (contains accepted/)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Processed output root for Batch 8")
    ap.add_argument("--thresh", type=float, default=0.55, help="High pixel confidence threshold (default: 0.55 vs 0.30 default)")
    ap.add_argument("--box-thresh", type=float, default=0.70, help="High box confidence threshold (default: 0.70 vs 0.50 default)")
    ap.add_argument("--min-boxes", type=int, default=10, help="Drop menu photos with fewer than this many high-conf boxes")
    ap.add_argument("--device", default="gpu:0")
    ap.add_argument("--incremental", action="store_true", help="Skip page_ids already kept/dropped in prior waves")
    args = ap.parse_args()

    raw_dir = args.raw_dir.resolve()
    acc_dir = raw_dir / "accepted"
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    oriented_dir = out_dir / "oriented_sources"
    oriented_dir.mkdir(parents=True, exist_ok=True)

    meta_files = sorted(acc_dir.glob("retty_*.json"))
    if not meta_files:
        raise FileNotFoundError(f"No accepted metadata JSONs found in {acc_dir}")

    manifest_path = out_dir / "pages_manifest_hi10.jsonl"
    dropped_path = out_dir / "dropped_hi10.jsonl"
    kept_records: list[dict[str, Any]] = []
    dropped_records: list[dict[str, Any]] = []
    seen_page_ids: set[str] = set()
    if args.incremental:
        if manifest_path.is_file():
            for ln in manifest_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    kept_records.append(r)
                    seen_page_ids.add(str(r["page_id"]))
        if dropped_path.is_file():
            for ln in dropped_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    dropped_records.append(r)
                    seen_page_ids.add(str(r["page_id"]))

    todo_meta = []
    for mf in meta_files:
        try:
            rec = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue
        rid = str(rec.get("restaurant_id") or "")
        pid = str(rec.get("photo_id") or mf.stem)
        page_id = f"retty_{rid}_{pid}"
        if page_id not in seen_page_ids:
            todo_meta.append((mf, rec, page_id))

    print(
        f"[HI-CONF FILTER] Total={len(meta_files)}, already_done={len(seen_page_ids)}, "
        f"new_todo={len(todo_meta)} (thresh={args.thresh}, box_thresh={args.box_thresh}, min_boxes={args.min_boxes})...",
        flush=True,
    )
    det = None
    if todo_meta:
        det = PaddleOCRDetAdapter(
            model_name="PP-OCRv6_small_det",
            thresh=args.thresh,
            box_thresh=args.box_thresh,
            use_official_defaults=False,
            limit_side_len=960,
            limit_type="max",
            box_type="poly",
            device=args.device,
        )

    pref_kept: Counter[str] = Counter(r.get("prefecture", "Other") for r in kept_records)
    pref_dropped: Counter[str] = Counter(r.get("prefecture", "Other") for r in dropped_records)
    box_hist: Counter[str] = Counter()
    t0 = time.perf_counter()

    for idx, (mf, rec, page_id) in enumerate(todo_meta, start=1):
        img_rel = rec.get("image_rel") or ""
        img_path = (raw_dir / img_rel).resolve() if img_rel else mf.with_suffix(".jpg")
        if not img_path.is_file():
            continue

        rid = str(rec.get("restaurant_id") or "")
        area_code = str(rec.get("area_code") or "")
        pref_code = area_code.split("/")[0] if "/" in area_code else area_code
        pref_name = PREF_NAMES.get(pref_code, pref_code or "Other")

        try:
            with Image.open(img_path) as raw_im:
                rgb = ImageOps.exif_transpose(raw_im).convert("RGB")
            pred = det.predict_page(str(img_path))
            n_boxes = len(pred.get("raw_polygons") or [])
        except Exception as exc:
            dropped_records.append({"page_id": page_id, "reason": f"error:{exc}", "n_boxes": 0})
            pref_dropped[pref_name] += 1
            continue

        bucket = "0-4" if n_boxes < 5 else ("5-9" if n_boxes < 10 else ("10-19" if n_boxes < 20 else ("20-39" if n_boxes < 40 else "40+")))
        box_hist[bucket] += 1

        if n_boxes < args.min_boxes:
            dropped_records.append(
                {
                    "page_id": page_id,
                    "restaurant_id": rid,
                    "restaurant_name": rec.get("restaurant_name", ""),
                    "prefecture": pref_name,
                    "n_boxes_highconf": n_boxes,
                    "source_raw_rel": str(img_path.relative_to(ROOT)).replace("\\", "/"),
                }
            )
            pref_dropped[pref_name] += 1
            continue

        # Save EXIF-upright PNG for deterministic default PP-OCRv6 cropping
        up_path = oriented_dir / f"{page_id}.png"
        if not up_path.is_file():
            rgb.save(up_path, format="PNG")
        up_sha = sha256_file(up_path)

        kept_records.append(
            {
                "page_id": page_id,
                "source_id": page_id,
                "restaurant_id": rid,
                "restaurant_name": rec.get("restaurant_name", ""),
                "cuisine_tags": rec.get("cuisine_tags", []),
                "area_code": area_code,
                "prefecture": pref_name,
                "group_id": f"retty_b8_grp_{rid}",
                "split": "train",
                "domain_type": "retty_menu_b8",
                "source_raw_rel": str(img_path.relative_to(ROOT)).replace("\\", "/"),
                "original_repo_rel": str(img_path.relative_to(ROOT)).replace("\\", "/"),
                "original_sha256": rec.get("sha256", ""),
                "upright_png_rel": str(up_path.relative_to(ROOT)).replace("\\", "/"),
                "upright_sha256": up_sha,
                "width": rgb.width,
                "height": rgb.height,
                "highconf_box_count": n_boxes,
                "highconf_thresh": args.thresh,
                "highconf_box_thresh": args.box_thresh,
            }
        )
        pref_kept[pref_name] += 1

        if idx % 100 == 0 or idx == len(todo_meta):
            dt = time.perf_counter() - t0
            print(
                f"[HI-CONF FILTER] {idx}/{len(todo_meta)} ({dt:.1f}s) | "
                f"kept_total={len(kept_records)} dropped_total={len(dropped_records)}",
                flush=True,
            )

    with manifest_path.open("w", encoding="utf-8") as f:
        for r in kept_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dropped_path.open("w", encoding="utf-8") as f:
        for r in dropped_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    audit = {
        "total_scanned": len(kept_records) + len(dropped_records),
        "kept_menus": len(kept_records),
        "dropped_menus": len(dropped_records),
        "keep_rate_pct": round(100.0 * len(kept_records) / max(1, len(kept_records) + len(dropped_records)), 2),
        "thresh": args.thresh,
        "box_thresh": args.box_thresh,
        "min_boxes": args.min_boxes,
        "box_count_histogram_new": dict(box_hist),
        "kept_by_prefecture": dict(pref_kept),
        "dropped_by_prefecture": dict(pref_dropped),
        "pages_manifest": str(manifest_path),
    }
    (out_dir / "highconf_filter_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[HI-CONF FILTER DONE] {json.dumps(audit, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
