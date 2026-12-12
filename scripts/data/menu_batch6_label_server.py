"""Fast keyboard-first manual inspection & labeling server for Retty Batch 6 (200 restaurants x 7 photos).

Features:
  - Serves all scraped raw menu photos from `data/raw/retty_menu_quality_batch6_200x7_20261130/accepted/`
    on localhost only (127.0.0.1).
  - Dynamically re-scans the directory on `/api/init` (so refreshing picks up any newly scraped images).
  - Exact same keyboard shortcuts as the 2,259 labeling tool:
      `1`..`5`: save quality rating & auto-advance
      `R`: toggle rotated flag
      `H`: toggle heavily handwritten flag
      `Left` / `Backspace` / `A`: previous
      `Right` / `D` / `Space`: next
      `J`: jump to first unlabeled
      `Z`: toggle zoom
      `0` / `Delete`: clear current label
  - Persists every edit atomically to `reviews/menu_batch6_manual_labels.json`
    (plus append-only audit log `reviews/menu_batch6_manual_labels_audit.jsonl`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.common.local_review import ReviewServer
from src.data.photo_label_review import load_labels, make_photo_label_handler, save_labels_atomic

DEFAULT_IMG_DIR = ROOT / "data/raw/retty_menu_quality_batch6_200x7_20261130/accepted"
DEFAULT_LABELS_JSON = ROOT / "reviews/menu_batch6_manual_labels.json"
DEFAULT_AUDIT_JSONL = ROOT / "reviews/menu_batch6_manual_labels_audit.jsonl"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def scan_items(img_dir: Path, cohort: str = "batch6") -> tuple[list[dict[str, Any]], dict[str, Path]]:
    items: list[dict[str, Any]] = []
    img_map: dict[str, Path] = {}
    if not img_dir.is_dir():
        return items, img_map
    files = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    for p in files:
        stem = p.stem
        # Filename pattern: retty_<restaurant_id>_<photo_id>.jpg
        parts = stem.split("_")
        rid = parts[1] if len(parts) >= 3 and parts[0] == "retty" else ""
        uid = f"{cohort}__{stem}"
        try:
            rel = p.relative_to(ROOT).as_posix()
        except ValueError:
            rel = str(p)
        items.append(
            {
                "idx": len(items),
                "uid": uid,
                "cohort": cohort,
                "page_id": stem,
                "split": "raw",
                "restaurant_id": rid,
                "image_rel": rel,
            }
        )
        img_map[uid] = p.resolve()
    return items, img_map


def scan_manifest(manifest_path: Path) -> tuple[list[dict[str, Any]], dict[str, Path]]:
    items: list[dict[str, Any]] = []
    img_map: dict[str, Path] = {}
    if not manifest_path.is_file():
        return items, img_map
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        p = Path(rec["image_abs"])
        if not p.is_file():
            continue
        uid = rec["uid"]
        items.append(
            {
                "idx": len(items),
                "uid": uid,
                "cohort": rec.get("cohort", "remaining"),
                "page_id": rec.get("page_id", p.stem),
                "split": rec.get("split", "raw"),
                "restaurant_id": rec.get("restaurant_id", ""),
                "image_rel": rec.get("image_rel", str(p)),
            }
        )
        img_map[uid] = p.resolve()
    return items, img_map


def make_handler(img_dir, labels_json, audit_jsonl, labels, cohort="batch6", manifest=None):
    scan_fn = (lambda: scan_manifest(manifest)) if manifest is not None else (lambda: scan_items(img_dir, cohort))
    return make_photo_label_handler(scan_fn, labels_json, audit_jsonl, labels, raw=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Localhost manual 1-5 labeling server for raw menus")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--img-dir", type=Path, default=DEFAULT_IMG_DIR)
    ap.add_argument("--manifest", type=Path, default=None, help="Optional JSONL manifest of menus to rank")
    ap.add_argument("--labels-json", type=Path, default=DEFAULT_LABELS_JSON)
    ap.add_argument("--audit-jsonl", type=Path, default=DEFAULT_AUDIT_JSONL)
    ap.add_argument("--cohort", default="batch6")
    args = ap.parse_args()

    labels = load_labels(args.labels_json)
    items, _ = scan_manifest(args.manifest) if args.manifest is not None else scan_items(args.img_dir, cohort=args.cohort)
    server = ReviewServer(
        (args.host, args.port),
        make_handler(args.img_dir, args.labels_json, args.audit_jsonl, labels, cohort=args.cohort, manifest=args.manifest),
    )
    src_desc = str(args.manifest) if args.manifest is not None else str(args.img_dir)
    print(
        f"[READY] Serving {len(items)} {args.cohort} menu images from {src_desc} at "
        f"{server.launch_url} (saving to {args.labels_json})",
        flush=True,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
