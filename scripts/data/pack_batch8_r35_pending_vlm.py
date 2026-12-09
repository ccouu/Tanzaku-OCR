#!/usr/bin/env python3
"""Pack all 23,227 Batch 8 Rating 3-5 pending_vlm crops (priority 5->4->3) into 25-crop canvases
for gemini-3.8-flash transcription (--no-enrich-terms, MULTILINE v3 policy).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.crop_canvas import pack_canvases

PROC_DIR = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205"
PENDING_JSONL = PROC_DIR / "organized_r35/r35_pending_vlm_priority543.jsonl"
FULL_CROPS_MANIFEST = PROC_DIR / "ppv6_crops/crops_manifest.jsonl"
OUT_ROOT = PROC_DIR / "vlm_r35_pending"


def main() -> int:
    pending = [
        json.loads(ln)
        for ln in PENDING_JSONL.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    pending_ids = [str(r["crop_id"]) for r in pending]
    pending_set = set(pending_ids)
    meta_by_id = {str(r["crop_id"]): r for r in pending}

    full_by_id: dict[str, dict[str, Any]] = {}
    for ln in FULL_CROPS_MANIFEST.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        cid = str(r["crop_id"])
        if cid in pending_set:
            full_by_id[cid] = r

    ordered: list[dict[str, Any]] = []
    missing = 0
    for cid in pending_ids:
        fr = full_by_id.get(cid)
        if fr is None:
            missing += 1
            continue
        row = dict(fr)
        # Point directly to ../ppv6_crops/ without duplicating 23,227 PNGs on disk
        row["display_crop"] = "../ppv6_crops/" + str(fr["display_crop"]).lstrip("/")
        row["ctc_crop"] = "../ppv6_crops/" + str(fr["ctc_crop"]).lstrip("/")
        row["menu_rating"] = int(meta_by_id[cid]["menu_rating"])
        ordered.append(row)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    res = pack_canvases(
        ordered,
        OUT_ROOT,
        items_per_canvas=25,
        separate_vertical=True,
        include_hints=False,
    )
    print(
        json.dumps(
            {
                "pending_input": len(pending),
                "packed_crops": len(ordered),
                "missing": missing,
                "total_canvases": res["total_canvases"],
                "out_root": str(OUT_ROOT),
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
