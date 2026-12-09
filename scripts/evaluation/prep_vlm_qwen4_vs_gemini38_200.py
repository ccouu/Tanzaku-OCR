#!/usr/bin/env python3
"""Prepare a diverse 200-crop sample from Batch 8 R3-5 pending_vlm for Qwen4-35B-A3B vs gemini-3.8-flash."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import shutil
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PENDING_JSONL = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/organized_r35/r35_pending_vlm_priority543.jsonl"
FULL_CROPS_MANIFEST = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/ppv6_crops/crops_manifest.jsonl"
SRC_CROPS_ROOT = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205/ppv6_crops"
OUT_ROOT = ROOT / "outputs/recognition/evaluation/ad_hoc/vlm_qwen4_vs_gemini38_200crops_20261206"
OUT_CROPS = OUT_ROOT / "ppv6_crops"


def main() -> int:
    rng = random.Random(20261206)
    pending = [json.loads(ln) for ln in PENDING_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Prioritize Rating 5 (and some Rating 4), stratified: 100 printed + 100 heavily_handwritten,
    # balanced horizontal/vertical, max 2 crops per restaurant for maximum diversity.
    buckets: dict[tuple[bool, int], list[dict[str, Any]]] = defaultdict(list)
    for r in pending:
        if str(r.get("menu_rating")) not in ("5", "4"):
            continue
        hw = bool(r.get("menu_heavily_handwritten", False))
        orient = int(r.get("orientation_flag", 0))
        buckets[(hw, orient)].append(r)

    for k in buckets:
        rng.shuffle(buckets[k])

    targets = {
        (False, 0): 50,  # printed horizontal
        (False, 1): 50,  # printed vertical
        (True, 0): 50,   # handwritten horizontal
        (True, 1): 50,   # handwritten vertical
    }

    selected: list[dict[str, Any]] = []
    used_cids: set[str] = set()
    rest_counts: Counter[str] = Counter()

    for key, target_n in targets.items():
        picked = 0
        # Pass 1: max 2 per restaurant, prefer Rating 5
        for pass_idx in (1, 2):
            for r in buckets[key]:
                if picked >= target_n:
                    break
                cid = str(r["crop_id"])
                if cid in used_cids:
                    continue
                if pass_idx == 1 and str(r.get("menu_rating")) != "5":
                    continue
                rid = str(r.get("restaurant_id") or r.get("page_id") or cid)
                if rest_counts[rid] >= (2 if pass_idx == 1 else 4):
                    continue
                selected.append(r)
                used_cids.add(cid)
                rest_counts[rid] += 1
                picked += 1

    assert len(selected) == 200, f"Expected 200 crops, got {len(selected)}"
    sel_by_cid = {str(r["crop_id"]): r for r in selected}

    # Index full PP-OCRv6 crop rows
    full_rows: dict[str, dict[str, Any]] = {}
    for ln in FULL_CROPS_MANIFEST.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        cid = str(r["crop_id"])
        if cid in sel_by_cid:
            full_rows[cid] = r

    assert len(full_rows) == 200, f"Found {len(full_rows)}/200 in full crops_manifest"

    if OUT_CROPS.exists():
        shutil.rmtree(OUT_CROPS)
    (OUT_CROPS / "crops_display").mkdir(parents=True, exist_ok=True)

    ordered_full: list[dict[str, Any]] = []
    for r in selected:
        cid = str(r["crop_id"])
        fr = full_rows[cid]
        src_disp = SRC_CROPS_ROOT / fr["display_crop"]
        dst_disp = OUT_CROPS / fr["display_crop"]
        dst_disp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_disp, dst_disp)
        ordered_full.append(fr)

    with (OUT_CROPS / "crops_manifest.jsonl").open("w", encoding="utf-8") as f:
        for fr in ordered_full:
            f.write(json.dumps(fr, ensure_ascii=False) + "\n")

    meta = {
        "total_crops": len(selected),
        "unique_restaurants": len({str(r.get("restaurant_id") or "") for r in selected}),
        "unique_pages": len({str(r.get("page_id") or "") for r in selected}),
        "by_rating": dict(Counter(str(r.get("menu_rating")) for r in selected)),
        "by_handwritten": dict(Counter(str(bool(r.get("menu_heavily_handwritten"))) for r in selected)),
        "by_orientation": dict(Counter(int(r.get("orientation_flag", 0)) for r in selected)),
        "by_prefecture": dict(Counter(str(r.get("prefecture") or "Other") for r in selected)),
        "crops": selected,
    }
    (OUT_ROOT / "sample_200_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in meta.items() if k != "crops"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
