#!/usr/bin/env python3
"""Parallel incremental downstream runner (Stages 2 -> 3 -> 4 -> 5) for Retty Batch 8.

Runs on the local RTX 3070 GPU IN PARALLEL while Stage 1 (`retty_scraper.py`) keeps scraping!
Processes all currently scraped menus in waves (skipping already-processed pages/crops),
updates `outputs/recognition/inspection/retty_batch8_500jp_consensus_20261205/data.json`
after every wave so the user can inspect & manually select crops right away.
Stops cleanly with zero cloud VLM calls.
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
PROC_DIR = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205"
CONSENSUS_DIR = PROC_DIR / "local_consensus_3model"
INSPECTOR_DIR = ROOT / "outputs/recognition/inspection/retty_batch8_500jp_consensus_20261205"


def run_step(label: str, cmd: list[str]) -> None:
    print(f"\n==================== {label} ====================", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(ROOT))
    dt = time.perf_counter() - t0
    print(f"DONE {label} exit={res.returncode} elapsed={dt/60.0:.1f}m", flush=True)
    if res.returncode != 0:
        raise RuntimeError(f"Step '{label}' failed with exit code {res.returncode}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--qwen-batch-size", type=int, default=8)
    ap.add_argument("--paddle-batch-size", type=int, default=16)
    args = ap.parse_args()

    pages_manifest = PROC_DIR / "pages_manifest_hi10.jsonl"
    crops_root = PROC_DIR / "ppv6_crops"

    # Stage 2 (incremental): High-pixel-confidence PP-OCRv6 box filter (>=10 boxes)
    run_step(
        "WAVE STAGE 2: High-Confidence PP-OCRv6 Box Filter (>=10 boxes, incremental)",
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
    run_step(
        "WAVE STAGE 3: Default PP-OCRv6 Cropping",
        [
            str(VENV_PPV6),
            "-m", "src.data.ppocrv6_magazine_crops",
            "--pages-manifest", str(pages_manifest),
            "--out-root", str(crops_root),
        ],
    )

    # Stage 4 (incremental): 3-Model Local Consensus (L4_v15 + Qwen3-VL-4B + PaddleOCR-VL-1.6)
    run_step(
        "WAVE STAGE 4: 3-Model Local Consensus (L4_v15 + Qwen3-VL-4B + PaddleOCR-VL-1.6)",
        [
            str(VENV_REC),
            str(ROOT / "scripts/data/run_batch8_3model_consensus.py"),
            "--crops-manifest", str(crops_root / "crops_manifest.jsonl"),
            "--pages-manifest", str(pages_manifest),
            "--out-dir", str(CONSENSUS_DIR),
            "--qwen-batch-size", str(args.qwen_batch_size),
            "--paddle-batch-size", str(args.paddle_batch_size),
        ],
    )

    # Stage 5: Build / refresh Interactive Agreement Inspector & STOP
    run_step(
        "WAVE STAGE 5: Build Interactive Agreement Inspector",
        [
            str(VENV_REC),
            str(ROOT / "scripts/recognition/build_consensus_inspector.py"),
            "--consensus-jsonl", str(CONSENSUS_DIR / "consensus_predictions.jsonl"),
            "--summary-json", str(CONSENSUS_DIR / "consensus_summary.json"),
            "--out-dir", str(INSPECTOR_DIR),
        ],
    )
    print("\nWAVE COMPLETE! Inspector ready at:", INSPECTOR_DIR / "index.html", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
