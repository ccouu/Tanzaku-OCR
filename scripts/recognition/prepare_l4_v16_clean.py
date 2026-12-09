#!/usr/bin/env python3
"""Prepare cleaned L4_v16 training manifest & recipes from L4_v15 manifest by:
1) Quarantining all rows (incl. oversampled/augmented copies) of unselected >80% CER TRAIN crops.
2) Applying manual CW rotations to rotated kept TRAIN crops (recomputing SHA-256).
3) Resolving any moved experiment paths via workspace_paths.json.
4) Writing smoke (256 rows) + full 2-epoch recipes matching the exact L4_v15 recipe.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.recognition.build_train_high_cer_candidates import make_base_key  # noqa: E402
from scripts.recognition.serve_high_cer_crop_selector import resolve_moved_path  # noqa: E402
from src.recognition.checkpointing import sha256_file  # noqa: E402

SRC_MANIFEST = ROOT / "outputs/recognition/training_runs/l4_v15_batch7_20261203/manifests/l4_v15_batch7_2ep.jsonl"
SRC_CKPT = ROOT / "checkpoints/l4_v13/epoch_02.pt"
VOCAB_2326 = ROOT / "checkpoints/l4_v13/vocab.json"
CANDS_PATH = ROOT / "outputs/recognition/curation/high_cer_gt80_l4v15_train_20261203/candidates.json"
KEPT_PATH = ROOT / "reviews/high_cer_gt80_l4v15_train_kept_20261203.json"
ROT_PATH = ROOT / "reviews/high_cer_gt80_l4v15_train_rotations_20261203.json"

EXP_DIR = ROOT / "outputs/recognition/training_runs/l4_v16_clean_train_20261203"
MANIFESTS_DIR = EXP_DIR / "manifests"
ROT_IMG_DIR = EXP_DIR / "images/rotated_train"
OUT_DIR = EXP_DIR / "train_2ep"


def main() -> int:
    t0 = time.perf_counter()
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    ROT_IMG_DIR.mkdir(parents=True, exist_ok=True)

    cands = json.loads(CANDS_PATH.read_text(encoding="utf-8"))["candidates"]
    cand_keys = {c["crop_id"] for c in cands}
    kept_keys = set(json.loads(KEPT_PATH.read_text(encoding="utf-8"))["kept_crop_ids"])
    rot_map: dict[str, int] = {
        k: int(v)
        for k, v in (json.loads(ROT_PATH.read_text(encoding="utf-8")).get("rotations_cw_deg") or {}).items()
        if int(v) in (90, 180, 270)
    }
    quarantine_keys = cand_keys - kept_keys
    print(
        f"Loaded TRAIN curation: cands={len(cand_keys)} kept={len(kept_keys)} "
        f"quarantine={len(quarantine_keys)} rotated={len(rot_map)}",
        flush=True,
    )

    clean_manifest = MANIFESTS_DIR / "l4_v16_clean_2ep.jsonl"
    quarantine_manifest = MANIFESTS_DIR / "quarantined_train_rows.jsonl"
    smoke_manifest = MANIFESTS_DIR / "l4_v16_smoke256.jsonl"

    rotated_cache: dict[tuple[str, int], tuple[str, str, int, int]] = {}
    n_total_in = 0
    n_kept_out = 0
    n_quarantined = 0
    n_rotated_rows = 0
    n_neg = 0
    smoke_pos_h: list[dict[str, Any]] = []
    smoke_pos_v: list[dict[str, Any]] = []
    smoke_neg: list[dict[str, Any]] = []

    with (
        SRC_MANIFEST.open("r", encoding="utf-8") as fin,
        clean_manifest.open("w", encoding="utf-8") as fout,
        quarantine_manifest.open("w", encoding="utf-8") as fq,
    ):
        for line in fin:
            if not line.strip():
                continue
            n_total_in += 1
            r = json.loads(line)
            src = str(r.get("source", r.get("split", "")))
            is_neg = bool(r.get("is_negative", False)) or not str(r.get("canonical_text") or r.get("text") or "").strip()
            is_real = (not is_neg) and not any(
                w in src.lower() for w in ("synth", "renderer", "digits_focus", "l4v11_")
            )
            bkey = make_base_key(r) if is_real else ""

            if is_real and bkey in quarantine_keys:
                r["quarantine_reason"] = "manual_train_gt80_cer_unselected_20261203"
                fq.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_quarantined += 1
                continue

            # Resolve moved paths cleanly so trainer_v2 finds every image on disk
            raw_img = str(r.get("image_rel") or r.get("image_abs") or "")
            resolved = resolve_moved_path(raw_img)
            if not resolved.exists() and r.get("image_abs"):
                resolved = resolve_moved_path(str(r["image_abs"]))
            if not resolved.exists():
                raise FileNotFoundError(f"Missing image for record {r.get('record_id')}: {raw_img}")

            if is_real and bkey in rot_map:
                cw_deg = rot_map[bkey]
                ckey = (str(resolved), cw_deg)
                if ckey not in rotated_cache:
                    h_id = hashlib.sha1(f"{bkey}|{resolved.name}|{cw_deg}".encode("utf-8")).hexdigest()[:12]
                    dst = ROT_IMG_DIR / f"rot{cw_deg}_{h_id}.png"
                    with Image.open(resolved) as im:
                        rgb = im.convert("RGB")
                        rot_im = rgb.rotate(-cw_deg, expand=True)
                        if rot_im.height != 64:
                            nw = max(8, int(round(rot_im.width * 64.0 / max(1, rot_im.height))))
                            rot_im = rot_im.resize((nw, 64), Image.Resampling.BICUBIC)
                        rot_im.save(dst)
                    new_sha = sha256_file(dst)
                    rotated_cache[ckey] = (str(dst), new_sha, rot_im.width, rot_im.height)
                dst_str, new_sha, new_w, new_h = rotated_cache[ckey]
                r["image_rel"] = dst_str
                if "image_abs" in r:
                    r["image_abs"] = dst_str
                r["image_sha256"] = new_sha
                r["native_width"] = new_w
                r["valid_width"] = min(int(r.get("physical_width") or new_w), new_w)
                r["manual_rotation_cw_deg"] = cw_deg
                n_rotated_rows += 1
            else:
                r["image_rel"] = str(resolved)
                if "image_abs" in r:
                    r["image_abs"] = str(resolved)

            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            n_kept_out += 1
            if is_neg:
                n_neg += 1
                if len(smoke_neg) < 16:
                    smoke_neg.append(r)
            else:
                if int(r.get("orientation_flag", 0)) == 1:
                    if len(smoke_pos_v) < 60:
                        smoke_pos_v.append(r)
                else:
                    if len(smoke_pos_h) < 180:
                        smoke_pos_h.append(r)

    neg_frac = n_neg / max(1, n_kept_out)
    # Build 256-row smoke manifest with exact ~6% negatives (15/256 = 5.86%) and both H & V crops
    smoke_rows = smoke_pos_h[:181] + smoke_pos_v[:60] + smoke_neg[:15]
    random.Random(20261800).shuffle(smoke_rows)
    with smoke_manifest.open("w", encoding="utf-8") as fs:
        for r in smoke_rows:
            fs.write(json.dumps(r, ensure_ascii=False) + "\n")

    src_sha = sha256_file(SRC_CKPT)
    stage_cfg = {
        "stage_name": "l4_v16_clean_2ep",
        "arch_name": "l4_h4_conformer2",
        "source_ckpt": str(SRC_CKPT),
        "source_key": "ema",
        "expected_source_sha": src_sha,
        "vocab_path": str(VOCAB_2326),
        "rendered_manifest": str(clean_manifest),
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
        "seed": 20261800,
        "preflight_strict": True,
        "audit_scope": "full",
    }
    full_recipe = MANIFESTS_DIR / "l4_v16_2ep_recipe.json"
    full_recipe.write_text(
        json.dumps({"name": "l4_v16_clean_2ep", "schema_version": "recognition_manifest_v1", "stages": [stage_cfg]}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    smoke_stage = dict(stage_cfg)
    smoke_stage.update(
        {
            "stage_name": "l4_v16_smoke",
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
    smoke_recipe = MANIFESTS_DIR / "l4_v16_smoke_recipe.json"
    smoke_recipe.write_text(
        json.dumps({"name": "l4_v16_smoke", "schema_version": "recognition_manifest_v1", "stages": [smoke_stage]}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    audit = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "source_rows": n_total_in,
        "clean_rows": n_kept_out,
        "quarantined_rows": n_quarantined,
        "quarantined_unique_base_crops": len(quarantine_keys),
        "rotated_rows": n_rotated_rows,
        "rotated_unique_images": len(rotated_cache),
        "negative_rows": n_neg,
        "negative_fraction": round(neg_frac, 4),
        "full_recipe": str(full_recipe),
        "smoke_recipe": str(smoke_recipe),
    }
    (MANIFESTS_DIR / "l4_v16_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("L4_V16_PREP_DONE:", json.dumps(audit, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
