#!/usr/bin/env python3
"""Master end-to-end orchestrator for Retty Batch 8 (500 JP restaurants) + 3-Model Local Consensus Inspector.

Stages (100% resumable, zero cloud VLM calls):
  1. Scrape >=7 menu photos/restaurant from 500 non-foreign Japanese restaurants in Retty
     (Tokyo PRE13, Osaka PRE27, Kyoto PRE26, Hokkaido PRE01, Fukuoka PRE40), deduplicated
     against all prior Retty batches.
  2. High-pixel-confidence PP-OCRv6 box detection (`thresh=0.55, box_thresh=0.70`) in `.venv-ppocrv6`:
     drop menus with <10 boxes -> `pages_manifest_hi10.jsonl`.
  3. Default PP-OCRv6 cropping (`src.data.ppocrv6_magazine_crops`) in `.venv-ppocrv6` on surviving menus.
  4. 3-Model local inference (`L4_v15` champion + `Qwen3-VL-4B-Instruct` 4-bit + `PaddleOCR-VL-1.6`)
     in `.venv-recognition` on RTX 3070 + agreement rate computation.
  5. Build interactive Agreement-Rate Crop Inspector (`index.html` + `serve_inspector.py`) and STOP.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
VENV_REC = ROOT / ".venv-recognition/Scripts/python.exe"
VENV_PPV6 = ROOT / ".venv-ppocrv6/Scripts/python.exe"

RAW_DIR = ROOT / "data/raw/retty_menu_batch8_500jp_20261205"
EXP_DIR = ROOT / "outputs/recognition/collection/retty_menu_batch8_500jp_20261205"
PROC_DIR = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205"
CONSENSUS_DIR = PROC_DIR / "local_consensus_3model"
INSPECTOR_DIR = ROOT / "outputs/recognition/inspection/retty_batch8_500jp_consensus_20261205"

PRIOR_RETTY_MANIFESTS = [
    ROOT / "data/raw/retty_menu_pilot_20_20261121/manifest.json",
    ROOT / "data/raw/retty_menu_quality_300_20261121/manifest.json",
    ROOT / "data/raw/retty_menu_quality_next300_20261122/manifest.json",
    ROOT / "data/raw/retty_menu_quality_batch3_300_20261125/manifest.json",
    ROOT / "data/raw/retty_menu_quality_batch4_100x7_20261126/manifest.json",
    ROOT / "data/raw/retty_menu_quality_batch5_200x7_20261128/manifest.json",
    ROOT / "data/raw/retty_menu_quality_batch6_200x7_20261130/manifest.json",
    ROOT / "data/raw/retty_menu_quality_batch7_200photos_20261202/manifest.json",
]


def run_step(label: str, cmd: list[str]) -> None:
    print(f"\n==================== {label} ====================", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(ROOT))
    dt = time.perf_counter() - t0
    print(f"DONE {label} exit={res.returncode} elapsed={dt/60.0:.1f}m", flush=True)
    if res.returncode != 0:
        raise RuntimeError(f"Step '{label}' failed with exit code {res.returncode}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", type=int, default=500)
    ap.add_argument("--min-photos", type=int, default=7)
    ap.add_argument("--delay", type=float, default=5.0)
    ap.add_argument("--skip-scrape", action="store_true")
    ap.add_argument("--skip-filter", action="store_true")
    ap.add_argument("--skip-crop", action="store_true")
    ap.add_argument("--skip-consensus", action="store_true")
    args = ap.parse_args()

    # Stage 1: Scrape 500 Japanese restaurants from Retty (Tokyo/Osaka/Kyoto/Hokkaido/Fukuoka)
    if not args.skip_scrape:
        scrape_cmd = [
            str(VENV_REC),
            str(ROOT / "scripts/data/retty_scraper.py"),
            "--run-id", "retty_batch8_500jp",
            "--target", str(args.target),
            "--dataset-root", str(RAW_DIR),
            "--exp-root", str(EXP_DIR),
            "--delay", str(args.delay),
            "--max-restaurants", str(max(args.target * 6, 3000)),
            "--max-discovery-pages", "600",
            "--min-photos-per-restaurant", str(args.min_photos),
            "--max-photos-per-restaurant", str(args.min_photos),
            "--allowed-prefectures", "PRE13,PRE27,PRE26,PRE01,PRE40",
            "--use-jp-top5-seeds",
            "--exclude-foreign-cuisine",
            "--skip-yolo-quality",
        ]
        for pm in PRIOR_RETTY_MANIFESTS:
            if pm.is_file():
                scrape_cmd.extend(["--exclude-manifest", str(pm)])
        run_step("STAGE 1: Retty 500 JP Restaurant Scrape", scrape_cmd)

    # Stage 2: High-pixel-confidence PP-OCRv6 box filter (>=10 boxes)
    pages_manifest = PROC_DIR / "pages_manifest_hi10.jsonl"
    if not args.skip_filter:
        run_step(
            "STAGE 2: High-Confidence PP-OCRv6 Box Filter (>=10 boxes)",
            [
                str(VENV_PPV6),
                str(ROOT / "scripts/data/filter_menus_highconf_ppv6.py"),
                "--raw-dir", str(RAW_DIR),
                "--out-dir", str(PROC_DIR),
                "--thresh", "0.55",
                "--box-thresh", "0.70",
                "--min-boxes", "10",
                "--incremental",
            ],
        )

    # Stage 3: Default PP-OCRv6 cropping on surviving menus
    crops_root = PROC_DIR / "ppv6_crops"
    if not args.skip_crop:
        run_step(
            "STAGE 3: Default PP-OCRv6 Cropping",
            [
                str(VENV_PPV6),
                "-m", "src.data.ppocrv6_magazine_crops",
                "--pages-manifest", str(pages_manifest),
                "--out-root", str(crops_root),
            ],
        )

    # Stage 4: 3-Model Local Consensus Inference (L4_v15 + Qwen3-VL-4B + PaddleOCR-VL-1.6)
    if not args.skip_consensus:
        run_step(
            "STAGE 4: 3-Model Local Consensus (L4_v15 + Qwen3-VL-4B + PaddleOCR-VL-1.6)",
            [
                str(VENV_REC),
                str(ROOT / "scripts/data/run_batch8_3model_consensus.py"),
                "--crops-manifest", str(crops_root / "crops_manifest.jsonl"),
                "--pages-manifest", str(pages_manifest),
                "--out-dir", str(CONSENSUS_DIR),
            ],
        )

    # Stage 5: Build Interactive Agreement-Rate Inspector & STOP (no VLM API calls)
    run_step(
        "STAGE 5: Build Interactive Agreement Inspector",
        [
            str(VENV_REC),
            str(ROOT / "scripts/recognition/build_consensus_inspector.py"),
            "--consensus-jsonl", str(CONSENSUS_DIR / "consensus_predictions.jsonl"),
            "--summary-json", str(CONSENSUS_DIR / "consensus_summary.json"),
            "--out-dir", str(INSPECTOR_DIR),
        ],
    )
    print("\nALL 5 STAGES COMPLETE. Stopped before any cloud VLM analysis.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
