#!/usr/bin/env python3
"""Prepare L5_v04 Blank-Rescue 2-epoch polish run (warm-started from L5_v03 epoch_05.pt EMA):
Exact mix (120,000 rows/epoch):
  -  8% ( 9,600) synthetic blanks (proc_blanks_reuse.jsonl)
  -  7% ( 8,400) real menu background blanks (real_blanks_reuse.jsonl + 600 newly VLM-verified R5 MNv4 train NOISE)
  - 50% (60,000) Rank 4-5 real replay (skip Rank 3!)
  - 35% (42,000) synthetic replay (synth_pos_reuse.jsonl)
Writes both Round 1 recipe (blank_nll_weight=1.0) and Round 2 fallback recipe (blank_nll_weight=2.5).
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.long_line_inference import bucket_image

L5_V03_RUN = ROOT / "outputs/recognition/training_runs/l5_v03_mnv4_r5new_5ep_20261209"
NEW_VLM_ROOT = ROOT / "data/processed/recognition/r5_mnv4_new_and_conflicted_20261209"
OUT_RUN = ROOT / "outputs/recognition/training_runs/l5_v04_blank_polish_2ep_20261209"
L5_V03_CKPT = ROOT / "checkpoints/l5_v03/epoch_05.pt"
L5_V03_CKPT_SHA = "7eceedb922b1f094e737176a3249b831348e1fa70672d930e9cda42466d48fbe"


def main() -> None:
    t0 = time.perf_counter()
    manifests_dir = OUT_RUN / "manifests"
    payload_dir = OUT_RUN / "payload"
    noise_dir = OUT_RUN / "images/r5_mnv4_real_blanks"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    payload_dir.mkdir(parents=True, exist_ok=True)
    noise_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("synth_pos_reuse.jsonl", "proc_blanks_reuse.jsonl", "val_eval.jsonl"):
        shutil.copyfile(L5_V03_RUN / "manifests" / fname, manifests_dir / fname)
    shutil.copyfile(L5_V03_RUN / "payload/vocab.json", payload_dir / "vocab.json")

    # 1. Build Rank 4-5 real replay manifest (explicitly skip Rank 3!)
    r45_rows: list[dict[str, Any]] = []
    skipped_r3 = 0
    for src_name in ("b8_1x_clean.jsonl", "r5_mnv4_new_train_ok.jsonl", "prior_1x_clean.jsonl"):
        for line in (L5_V03_RUN / "manifests" / src_name).read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            r = json.loads(line)
            st = str(r.get("stream") or r.get("source") or "").lower()
            if "r3" in st or "rank3" in st:
                skipped_r3 += 1
                continue
            r45_rows.append(r)

    r45_path = manifests_dir / "real_r45_only.jsonl"
    with r45_path.open("w", encoding="utf-8") as f:
        for r in r45_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 2. Build enriched real menu background blanks (existing 506 + newly VLM-verified R5 MNv4 train NOISE)
    real_blanks: list[dict[str, Any]] = [
        json.loads(ln)
        for ln in (L5_V03_RUN / "manifests/real_blanks_reuse.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    n_existing_blanks = len(real_blanks)

    crop_meta = {
        json.loads(ln)["crop_id"]: json.loads(ln)
        for ln in (NEW_VLM_ROOT / "crops_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    n_added_noise = 0
    for ln in (NEW_VLM_ROOT / "labeled_crops.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        m = crop_meta.get(r["crop_id"], {})
        if (r.get("split") or m.get("split")) != "train" or r.get("status") != "NOISE":
            continue
        ctc_path = NEW_VLM_ROOT / (r.get("ctc_crop") or m.get("ctc_crop", ""))
        if not ctc_path.is_file():
            continue
        with Image.open(ctc_path) as im:
            rgb = im.convert("RGB")
            nw, nh = rgb.size
            if nh != 64:
                nw = max(8, int(round(nw * (64.0 / max(1, nh)))))
                rgb = rgb.resize((nw, 64), Image.Resampling.BICUBIC)
            if nw > 512:
                rgb = rgb.resize((512, 64), Image.Resampling.BICUBIC)
                nw = 512
            fitted, bmeta = bucket_image(rgb, max_width=512)
        bkt = int(bmeta["canvas"])
        out_png = noise_dir / f"{r['crop_id']}_{bkt}.png"
        fitted.save(out_png, compress_level=1)
        real_blanks.append({
            "schema_version": "recognition_manifest_v1",
            "record_id": f"{r['crop_id']}__blank",
            "original_text": "",
            "canonical_text": "",
            "image_rel": str(out_png),
            "image_sha256": "",
            "native_width": nw,
            "native_height": 64,
            "physical_width": bkt,
            "physical_height": 64,
            "valid_width": int(bmeta["valid_width"]),
            "bucket": bkt,
            "orientation_flag": int(r.get("orientation_flag", m.get("orientation_flag", 0))),
            "split": "train",
            "source": "r5_mnv4_vlm_noise_blank",
            "parent_id": str(r.get("source_menu") or m.get("source_menu") or r["crop_id"]),
            "provider": "r5_mnv4_vlm_20261209",
            "stream": "real_blank_negative",
            "aug_mode": "none",
            "kl_mask": False,
            "is_negative": True,
            "negative_verified": True,
            "negative_verification_source": "gemini_3.8_flash_noise_20261209",
        })
        n_added_noise += 1

    real_blanks_path = manifests_dir / "real_blanks_enriched.jsonl"
    with real_blanks_path.open("w", encoding="utf-8") as f:
        for r in real_blanks:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 3. Write Round 1 recipe (120,000/ep: 8% synth blank, 7% real blank, 50% R4-5 real, 35% synth; blank_nll_weight=1.0)
    def make_recipe(name: str, out_sub: str, source_ckpt: Path, expected_sha: str | None, blank_w: float, seed: int) -> dict[str, Any]:
        stage: dict[str, Any] = {
            "stage_name": name,
            "arch_name": "l5_mnv4m_h4_conformer2",
            "source_ckpt": str(source_ckpt),
            "source_key": "ema",
            "vocab_path": "payload/vocab.json",
            "rendered_manifest": "manifests/blank_polish_combined.jsonl",
            "val_manifest": "manifests/val_eval.jsonl",
            "early_stop_patience": 3,
            "out_dir": f"checkpoints/{out_sub}",
            "row_policy": "all",
            "frozen_modules": [],
            "freeze_bn_buffers": True,
            "freeze_bn_affine": False,
            "epochs": 2,
            "batch_size": 32,
            "warmup_steps": 100,
            "module_lrs": {
                "encoder": 1e-05,
                "projection": 3e-05,
                "condition": 3e-05,
                "temporal": 3e-05,
                "recurrent": 3e-05,
                "classifier": 3e-05,
            },
            "default_lr": 3e-05,
            "min_lr_ratio": 0.1,
            "weight_decay": 0.0001,
            "ema_decay": 0.999,
            "blank_nll_weight": blank_w,
            "teacher_kl_weight": 0.0,
            "expected_negative_fraction": 0.15,
            "negative_fraction_tolerance": 0.005,
            "input_norm_mode": "per_crop_std",
            "input_norm_std_floor": 0.05,
            "input_norm_valid_only": True,
            "num_workers": 4,
            "seed": seed,
            "preflight_strict": True,
            "audit_scope": "full",
        }
        if expected_sha:
            stage["expected_source_sha"] = expected_sha
        return {
            "name": name,
            "schema_version": "recognition_manifest_v1",
            "assemble_jobs": [
                {
                    "name": "blank_polish_mix",
                    "out_manifest": "manifests/blank_polish_combined.jsonl",
                    "out_audit": "manifests/blank_polish_assemble_audit.json",
                    "seed": seed,
                    "inputs": [
                        {"manifest": "manifests/real_r45_only.jsonl", "target_count": 60000},
                        {"manifest": "manifests/synth_pos_reuse.jsonl", "target_count": 42000},
                        {
                            "manifest": "manifests/proc_blanks_reuse.jsonl",
                            "target_count": 9600,
                            "stream": "proc_blank_negative",
                            "kl_mask": False,
                        },
                        {
                            "manifest": "manifests/real_blanks_enriched.jsonl",
                            "target_count": 8400,
                            "stream": "real_blank_negative",
                            "kl_mask": False,
                        },
                    ],
                }
            ],
            "stages": [stage],
        }

    r1 = make_recipe("l5_v04a_blank_polish_2ep", "round1_w10", L5_V03_CKPT, L5_V03_CKPT_SHA, 1.0, 202612094)
    r2 = make_recipe(
        "l5_v04b_blank_penalty_2ep",
        "round2_w25",
        OUT_RUN / "checkpoints/round1_w10/epoch_02.pt",
        None,
        2.5,
        202612095,
    )
    (manifests_dir / "l5_v04a_round1_recipe.json").write_text(json.dumps(r1, indent=2) + "\n", encoding="utf-8")
    (manifests_dir / "l5_v04b_round2_recipe.json").write_text(json.dumps(r2, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DONE] r45_pool={len(r45_rows):,} (skipped_r3={skipped_r3}) | "
        f"real_blanks={len(real_blanks)} ({n_existing_blanks} existing + {n_added_noise} new R5 MNv4 NOISE) | "
        f"epoch=120,000 (8% synth blk + 7% real blk + 50% R4-5 + 35% synth) ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
