"""Build EXIF-transposed pages_manifest.jsonl for all 1,400 Retty Batch 6 raw menu photos
(deterministic restaurant-grouped 80/10/10 train/val/test split, no VLM calls).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

from PIL import Image, ImageOps

ROOT = Path(r"D:\profolio\japanese_translation")
RAW_DIR = ROOT / "data/raw/retty_menu_quality_batch6_200x7_20261130/accepted"
OUT_DIR = ROOT / "data/processed/recognition/retty_quality_batch6_ppv6_20261130"
UPRIGHT_DIR = OUT_DIR / "oriented_sources"
MANIFEST_PATH = OUT_DIR / "pages_manifest.jsonl"


def assign_split(restaurant_id: str) -> str:
    h = int(hashlib.sha256(f"retty_batch6_split_v1:{restaurant_id}".encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 10:
        return "val"
    if h < 20:
        return "test"
    return "train"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    UPRIGHT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in RAW_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    rows = []
    counts = {"train": 0, "val": 0, "test": 0}
    for p in files:
        stem = p.stem
        parts = stem.split("_")
        rid = parts[1] if len(parts) >= 3 and parts[0] == "retty" else stem
        split = assign_split(rid)
        counts[split] += 1
        dst = UPRIGHT_DIR / f"{stem}.png"
        if not dst.is_file():
            with Image.open(p) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                rgb.save(dst, format="PNG", compress_level=1)
        rows.append(
            {
                "page_id": stem,
                "restaurant_id": rid,
                "group_id": f"retty_grp_{rid}",
                "split": split,
                "domain_type": "retty_menu",
                "source_raw_rel": p.relative_to(ROOT).as_posix(),
                "original_sha256": sha256_file(p),
                "upright_png_rel": dst.relative_to(ROOT).as_posix(),
                "upright_sha256": sha256_file(dst),
                "rotation_cw_applied": 0,
            }
        )
    with MANIFEST_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[DONE] Wrote {len(rows)} pages to {MANIFEST_PATH} | splits={counts}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
