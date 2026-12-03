"""Fast keyboard-first manual inspection & labeling server for the 2,259 VLM-filtered & oriented menu images.

Features:
  - Serves all 2,259 oriented menus (Phase 1: 544, Phase 2: 640, Batch 5: 1,075) from localhost only (127.0.0.1).
  - Keys `1`..`5` (top row or numpad): atomically save label to disk and auto-advance to next image.
  - Key `r`: toggle `rotated` flag (saves immediately; can be combined with `1`..`5` or used standalone).
  - `Left` / `Backspace` / `A`: go back to revise any previous selection; `Right` / `D`: next; `J`: jump to first unlabeled.
  - Preloads next 3 images in browser memory for zero-lag triage.
  - Persists every edit atomically to `reviews/menu_2259_manual_labels.json` (plus append-only audit log `.jsonl`).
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
from src.data.photo_label_review import load_labels as load_photo_labels, make_photo_label_handler, save_labels_atomic as save_photo_labels

MANIFESTS = [
    ("phase1", ROOT / "outputs/recognition/experiments/selected_menu_recrop_20261127/ppv6_recrop_selected_yolo/pages_manifest.jsonl"),
    ("phase2", ROOT / "outputs/recognition/experiments/selected_menu_recrop_20261127/phase2_retty_b3_b4_recrop/pages_manifest.jsonl"),
    ("batch5", ROOT / "data/processed/recognition/retty_quality_batch5_ppv6_20261128/pages_manifest.jsonl"),
]
LABELS_JSON = ROOT / "reviews/menu_2259_manual_labels.json"
LABELS_AUDIT_JSONL = ROOT / "reviews/menu_2259_manual_labels_audit.jsonl"


def load_all_items() -> tuple[list[dict[str, Any]], dict[str, Path]]:
    items: list[dict[str, Any]] = []
    img_map: dict[str, Path] = {}
    for cohort, mp in MANIFESTS:
        rows = [json.loads(l) for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rows:
            rel = r.get("upright_png_rel") or r.get("image_rel") or r.get("upright_path")
            if not rel:
                continue
            abs_p = (ROOT / rel).resolve()
            if not abs_p.is_file():
                continue
            uid = f"{cohort}__{r.get('page_id', len(items))}"
            items.append(
                {
                    "idx": len(items),
                    "uid": uid,
                    "cohort": cohort,
                    "page_id": str(r.get("page_id", "")),
                    "split": str(r.get("split", "unknown")),
                    "restaurant_id": str(r.get("restaurant_id", "")),
                    "domain_type": str(r.get("domain_type", "")),
                    "upright_png_rel": rel,
                    "rotation_cw_applied": r.get("rotation_cw_applied", r.get("rotation_deg", 0)),
                }
            )
            img_map[uid] = abs_p
    return items, img_map


def load_labels():
    return load_photo_labels(LABELS_JSON)


def save_labels_atomic(labels, audit_entry=None):
    return save_photo_labels(LABELS_JSON, LABELS_AUDIT_JSONL, labels, audit_entry)


def make_handler(items, img_map, labels):
    return make_photo_label_handler(lambda: (items, img_map), LABELS_JSON, LABELS_AUDIT_JSONL, labels, raw=False)


def main() -> int:
    ap = argparse.ArgumentParser(description="Localhost manual labeling server for 2,259 VLM-oriented menus")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    items, img_map = load_all_items()
    labels = load_labels()
    server = ReviewServer((args.host, args.port), make_handler(items, img_map, labels))
    print(
        f"[READY] Serving {len(items)} VLM-oriented menu images at {server.launch_url} "
        f"(saving to {LABELS_JSON})",
        flush=True,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
