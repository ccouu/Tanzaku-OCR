#!/usr/bin/env python3
"""Prepare L4_v17 TRAIN manifest & recipes with neighbor_contour & ~self_contour
hard-masked crops (Head/Tail Mean Fill + standard per_crop_std).

Preserves 100% label alignment with L4_v16 (l4_v16_clean_2ep.jsonl):
  - Keeps all 233,200 rows, all manual quarantines, and all manual rotation fixes untouched.
  - For real_batch6_*_orig and real_batch7_*_orig crops with overlapping neighbors on the same
    page (and no manual rotation override), replaces the crop PNG with the overlap-masked H=64
    replicate-padded PNG saved under outputs/recognition/training_runs/l4_v17_overlap_mask_20261204/masked_crops/.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.overlap_mask import (
    convex_quad_intersection_area,
    polygon_to_expanded_obb,
    warp_and_apply_neighbor_contour_mask,
)
from src.recognition.preprocessing import V2_RECOGNIZER_BUCKETS

L4_V16_MANIFEST = ROOT / "outputs/recognition/training_runs/l4_v16_clean_train_20261203/manifests/l4_v16_clean_2ep.jsonl"
SRC_CKPT = ROOT / "checkpoints/l4_v13/epoch_02.pt"
VOCAB_2326 = ROOT / "checkpoints/l2_v14/vocab.json"

EXP_DIR = ROOT / "outputs/recognition/training_runs/l4_v17_overlap_mask_20261204"
MANIFESTS_DIR = EXP_DIR / "manifests"
MASKED_DIR = EXP_DIR / "masked_crops"
OUT_DIR = EXP_DIR / "train_2ep"

TARGET_STREAMS = {
    "real_batch6_rating5_orig",
    "real_batch6_rating4_orig",
    "real_batch7_rating5_orig",
    "real_batch7_rating4_orig",
}

CROPS_MANIFESTS = [
    ROOT / "data/processed/recognition/retty_quality_batch6_ppv6_20261130/ppv6_crops_r45/crops_manifest.jsonl",
    ROOT / "data/processed/recognition/retty_quality_batch6_ppv6_20261130/ppv6_crops/crops_manifest.jsonl",
    ROOT / "data/processed/recognition/retty_quality_batch7_ppv6_20261202/ppv6_crops_r45/crops_manifest.jsonl",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def min_ctc_frames_for_text(text: str) -> int:
    if not text:
        return 1
    repeats = sum(1 for i in range(1, len(text)) if text[i] == text[i - 1])
    return len(text) + repeats


def pad_to_bucket(im_rgb: Image.Image, bucket: int) -> Image.Image:
    w, h = im_rgb.size
    if w == bucket:
        return im_rgb
    arr = np.asarray(im_rgb, dtype=np.uint8)
    if w < bucket:
        pad = np.repeat(arr[:, w - 1 : w, :], bucket - w, axis=1)
        arr = np.concatenate([arr, pad], axis=1)
    else:
        arr = arr[:, :bucket, :]
    return Image.fromarray(arr)


def main() -> int:
    t0 = time.perf_counter()
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    MASKED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load L4_v16 clean manifest rows
    rows = [json.loads(l) for l in L4_V16_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    target_cids: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r.get("stream") in TARGET_STREAMS and not r.get("manual_rotation_cw_deg"):
            cid = str(r.get("crop_id") or r.get("record_id") or "")
            if cid:
                target_cids[cid] = r
    print(f"[LOAD] l4_v16_rows={len(rows)} target_orig_cids={len(target_cids)}", flush=True)

    # 2. Index all Batch 6 & Batch 7 crops by source_page_id (including non-target neighbors on the same page)
    by_page: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for mp in CROPS_MANIFESTS:
        if not mp.exists():
            continue
        for line in mp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            c = json.loads(line)
            cid = str(c.get("crop_id") or "")
            pid = str(c.get("source_page_id") or "")
            poly = c.get("raw_polygon") or c.get("obb_polygon")
            if cid and pid and poly and c.get("source_image"):
                by_page[pid][cid] = c

    # Only process pages that contain at least one target TRAIN crop
    active_pages = {pid: list(cmap.values()) for pid, cmap in by_page.items() if any(cid in target_cids for cid in cmap)}
    print(f"[PAGES] active_train_pages={len(active_pages)}", flush=True)

    # 3. Generate hard-masked crops for overlapping target TRAIN crops
    masked_replacements: dict[str, dict[str, Any]] = {}
    stats = Counter()
    for pid, page_crops in sorted(active_pages.items()):
        src_path = ROOT / str(page_crops[0]["source_image"])
        if not src_path.exists():
            stats["missing_source_page"] += 1
            continue
        with Image.open(src_path) as pim:
            img_pil = pim.convert("RGB")
        img_w, img_h = img_pil.size

        obbs = []
        polys = []
        for c in page_crops:
            poly = c.get("raw_polygon") or c.get("obb_polygon")
            obbs.append(polygon_to_expanded_obb(poly, img_w, img_h, margin=1.06))
            polys.append(np.asarray(poly, dtype=np.float64).reshape(-1, 2))

        for i, c in enumerate(page_crops):
            cid = str(c["crop_id"])
            if cid not in target_cids:
                continue
            nb_polys = []
            for j in range(len(page_crops)):
                if i == j:
                    continue
                if convex_quad_intersection_area(obbs[i], obbs[j]) >= 16.0:
                    nb_polys.append(polys[j])
            if not nb_polys:
                stats["no_overlap"] += 1
                continue

            row = target_cids[cid]
            ori = int(row.get("orientation_flag", 0))
            out_im, masked_frac, was_masked = warp_and_apply_neighbor_contour_mask(
                img_pil, obbs[i], polys[i], nb_polys, ori, min_masked_frac=0.005
            )
            if not was_masked:
                stats["below_min_masked_frac"] += 1
                continue

            nw = out_im.width
            if nw > 512:
                stats["skipped_gt512"] += 1
                continue
            gt_txt = str(row.get("canonical_text") or row.get("original_text") or "")
            min_t = min_ctc_frames_for_text(gt_txt)
            if (nw // 4) < min_t:
                stats["skipped_ctc_infeasible"] += 1
                continue

            bucket = next((b for b in V2_RECOGNIZER_BUCKETS if nw <= b), 512)
            padded = pad_to_bucket(out_im, bucket)
            dst = MASKED_DIR / f"{cid}.png"
            padded.save(dst)
            masked_replacements[cid] = {
                "path": str(dst),
                "sha256": sha256_file(dst),
                "native_width": nw,
                "valid_width": nw,
                "physical_width": bucket,
                "bucket": bucket,
                "masked_frac": round(masked_frac, 4),
            }
            stats["masked_generated"] += 1

    print(f"[MASK] stats={dict(stats)}", flush=True)

    # 4. Write L4_v17 manifest (100% label-aligned with L4_v16) + 256-row smoke manifest
    v17_manifest = MANIFESTS_DIR / "l4_v17_overlap_mask_2ep.jsonl"
    smoke_manifest = MANIFESTS_DIR / "l4_v17_smoke.jsonl"

    n_neg = 0
    n_replaced = 0
    smoke_masked: list[dict[str, Any]] = []
    smoke_pos_v: list[dict[str, Any]] = []
    smoke_pos_h: list[dict[str, Any]] = []
    smoke_neg: list[dict[str, Any]] = []

    with v17_manifest.open("w", encoding="utf-8") as fout:
        for r in rows:
            r_out = dict(r)
            cid = str(r_out.get("crop_id") or r_out.get("record_id") or "")
            if r_out.get("stream") in TARGET_STREAMS and cid in masked_replacements:
                rep = masked_replacements[cid]
                r_out["image_rel"] = rep["path"]
                if "image_abs" in r_out:
                    r_out["image_abs"] = rep["path"]
                r_out["image_sha256"] = rep["sha256"]
                r_out["native_width"] = rep["native_width"]
                r_out["valid_width"] = rep["valid_width"]
                r_out["physical_width"] = rep["physical_width"]
                r_out["bucket"] = rep["bucket"]
                r_out["overlap_masked_frac"] = rep["masked_frac"]
                n_replaced += 1
                if len(smoke_masked) < 80:
                    smoke_masked.append(r_out)
            fout.write(json.dumps(r_out, ensure_ascii=False) + "\n")

            is_neg = bool(r_out.get("is_negative")) or (str(r_out.get("canonical_text") or "").strip() == "")
            if is_neg:
                n_neg += 1
                if len(smoke_neg) < 15:
                    smoke_neg.append(r_out)
            else:
                if int(r_out.get("orientation_flag", 0)) == 1:
                    if len(smoke_pos_v) < 60:
                        smoke_pos_v.append(r_out)
                else:
                    if len(smoke_pos_h) < 101:
                        smoke_pos_h.append(r_out)

    neg_frac = n_neg / max(1, len(rows))
    smoke_rows = smoke_masked[:80] + smoke_pos_h[:101] + smoke_pos_v[:60] + smoke_neg[:15]
    random.Random(20261900).shuffle(smoke_rows)
    with smoke_manifest.open("w", encoding="utf-8") as fs:
        for r in smoke_rows:
            fs.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 5. Write exact L4_v17 full & smoke recipes (identical hyperparams to L4_v16 / L4_v15)
    src_sha = sha256_file(SRC_CKPT)
    stage_cfg = {
        "stage_name": "l4_v17_overlap_mask_2ep",
        "arch_name": "l4_h4_conformer2",
        "source_ckpt": str(SRC_CKPT),
        "source_key": "ema",
        "expected_source_sha": src_sha,
        "vocab_path": str(VOCAB_2326),
        "rendered_manifest": str(v17_manifest),
        "out_dir": str(OUT_DIR),
        "row_policy": "all",
        "epochs": 2,
        "batch_size": 64,
        "warmup_steps": 120,
        "module_lrs": {
            "encoder": 2.5e-5,
            "projection": 5.0e-5,
            "condition": 5.0e-5,
            "recurrent": 5.0e-5,
            "classifier": 8.0e-5,
        },
        "default_lr": 5.0e-5,
        "min_lr_ratio": 0.1,
        "weight_decay": 1e-4,
        "ema_decay": 0.999,
        "freeze_bn_buffers": True,
        "freeze_bn_affine": False,
        "blank_nll_weight": 1.0,
        "teacher_kl_weight": 0.0,
        "expected_negative_fraction": round(neg_frac, 4),
        "negative_fraction_tolerance": 0.005,
        "input_norm_mode": "per_crop_std",
        "input_norm_std_floor": 0.05,
        "input_norm_valid_only": True,
        "num_workers": 4,
        "seed": 20261900,
        "preflight_strict": True,
        "audit_scope": "full",
    }
    full_recipe = MANIFESTS_DIR / "l4_v17_2ep_recipe.json"
    full_recipe.write_text(
        json.dumps({"name": "l4_v17_overlap_mask_2ep", "schema_version": "recognition_manifest_v1", "stages": [stage_cfg]}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    smoke_stage = dict(stage_cfg)
    smoke_stage.update(
        {
            "stage_name": "l4_v17_smoke",
            "rendered_manifest": str(smoke_manifest),
            "out_dir": str(EXP_DIR / "smoke_out"),
            "epochs": 1,
            "max_steps": 2,
            "smoke_only": True,
            "audit_scope": "smoke_override",
            "num_workers": 0,
            "expected_negative_fraction": round(15 / len(smoke_rows), 4),
        }
    )
    smoke_recipe = MANIFESTS_DIR / "l4_v17_smoke_recipe.json"
    smoke_recipe.write_text(
        json.dumps({"name": "l4_v17_smoke", "schema_version": "recognition_manifest_v1", "stages": [smoke_stage]}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    audit = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_rows": len(rows),
        "target_orig_candidates": len(target_cids),
        "overlap_masked_replaced_rows": n_replaced,
        "stats": dict(stats),
        "negative_rows": n_neg,
        "negative_fraction": round(neg_frac, 4),
        "full_recipe": str(full_recipe),
        "smoke_recipe": str(smoke_recipe),
    }
    (MANIFESTS_DIR / "l4_v17_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("L4_V17_PREP_DONE:", json.dumps(audit, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
