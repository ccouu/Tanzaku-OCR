#!/usr/bin/env python3
"""Pack portable, zero-Windows-path L5_v01 Colab bundle assets:
  - Hardlinks unique real/val/real_blank PNGs into images/real/ (POSIX relative paths)
  - Emits remote render_jobs specs for Stage 1 clean synth (60k) + proc blanks (11k) + Stage 2 aug synth (30k)
  - Writes payload/l5_v01_colab_recipe.json & configs/recognition/l5_v01_colab_job.json
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.checkpointing import sha256_file

RUN_DIR = ROOT / "outputs/recognition/training_runs/l5_v01_mnv4m_20261208"
MANIFEST_DIR = RUN_DIR / "manifests"
PAYLOAD_DIR = RUN_DIR / "payload"
REAL_IMG_DIR = RUN_DIR / "images/real"
REAL_IMG_DIR.mkdir(parents=True, exist_ok=True)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.open(encoding="utf-8") if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _localize_real_records(rows: list[dict[str, Any]], linked_cache: dict[str, str]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        src_str = str(r["image_rel"])
        rel = linked_cache.get(src_str)
        if rel is None:
            src_p = Path(src_str)
            if not src_p.is_file():
                raise FileNotFoundError(f"Missing real image: {src_p}")
            # Stable unique filename avoiding collisions across source dirs
            h8 = hashlib.sha1(src_str.encode("utf-8")).hexdigest()[:8]
            fname = f"{h8}_{src_p.name}"
            dst_p = REAL_IMG_DIR / fname
            if not dst_p.exists():
                try:
                    os.link(src_p, dst_p)
                except OSError:
                    shutil.copy2(src_p, dst_p)
            rel = f"real/{fname}"
            linked_cache[src_str] = rel
        nr = dict(r)
        nr["image_rel"] = rel
        out.append(nr)
    return out


def _to_render_specs(rows: list[dict[str, Any]], is_neg: bool, stream_override: str | None = None, seed_base: int = 202612080) -> list[dict[str, Any]]:
    specs = []
    for idx, r in enumerate(rows):
        specs.append({
            "record_id": str(r.get("record_id") or f"spec_{idx:06d}"),
            "original_text": "" if is_neg else str(r["original_text"]),
            "canonical_text": "" if is_neg else str(r["canonical_text"]),
            "orientation_flag": int(r.get("orientation_flag", 0)),
            "split": "train",
            "source": str(r.get("source") or ("proc_blank_negative" if is_neg else "synth_clean")),
            "parent_id": str(r.get("parent_id") or r.get("record_id") or f"spec_{idx:06d}"),
            "provider": "l5_unified_renderer",
            "stream": stream_override or str(r.get("stream") or ("proc_blank_negative" if is_neg else "synth_broad_retention")),
            "is_negative": bool(is_neg),
            "negative_verified": bool(is_neg),
            "negative_verification_source": "procedural_renderer_text_free" if is_neg else None,
            "kl_mask": not bool(is_neg),
            "render_seed": int(r.get("render_seed") or (seed_base + idx)),
        })
    return specs


def main() -> None:
    linked_cache: dict[str, str] = {}

    # 1. Localize real training, real blanks, and val_eval into images/real/ (hardlinked, zero extra disk space)
    real_rows = _localize_real_records(_read_jsonl(MANIFEST_DIR / "stage3_real_hw_weighted.jsonl"), linked_cache)
    real_blanks = _localize_real_records(_read_jsonl(MANIFEST_DIR / "real_blanks_l4v19.jsonl"), linked_cache)
    val_rows = _localize_real_records(_read_jsonl(MANIFEST_DIR / "val_eval_l4v19.jsonl"), linked_cache)

    _write_jsonl(MANIFEST_DIR / "colab_stage3_real_hw_weighted.jsonl", real_rows)
    _write_jsonl(MANIFEST_DIR / "colab_real_blanks.jsonl", real_blanks)
    _write_jsonl(MANIFEST_DIR / "colab_val_eval.jsonl", val_rows)
    print(f"[REAL] Hardlinked {len(linked_cache)} unique PNGs into {REAL_IMG_DIR}", flush=True)

    # 2. Convert Stage 1 clean synth (60k) + proc blanks (11k) to remote render specs
    s1_synth = _read_jsonl(MANIFEST_DIR / "synth_clean_l4v19.jsonl")
    proc_blanks = _read_jsonl(MANIFEST_DIR / "proc_blanks_l4v19.jsonl")
    s1_specs = _to_render_specs(s1_synth, is_neg=False, seed_base=202612081)
    pb_specs = _to_render_specs(proc_blanks, is_neg=True, stream_override="proc_blank_negative", seed_base=202612090)
    _write_jsonl(MANIFEST_DIR / "colab_stage1_clean_specs.jsonl", s1_specs)
    _write_jsonl(MANIFEST_DIR / "colab_proc_blanks_specs.jsonl", pb_specs)
    print(f"[SPECS] s1_clean={len(s1_specs)} | proc_blanks={len(pb_specs)} | s2_aug=30000 (existing)", flush=True)

    # 3. Clean up any smoke manifests from manifests/ so they don't bloat or confuse Colab bundle
    for sm in MANIFEST_DIR.glob("smoke_*"):
        sm.unlink()
    for sm in MANIFEST_DIR.glob("*smoke*"):
        sm.unlink()

    init_ckpt = RUN_DIR / "init/l5_mnv4m_in12k_init.pt"
    init_sha = sha256_file(init_ckpt)

    # 4. Write portable Colab 3-stage recipe (all relative POSIX paths!)
    colab_recipe = {
        "name": "l5_v01_mnv4m_colab_3stage",
        "description": "Lineage 5 (MNv4-Conv-Medium + H4 + Conformer2, 2330 L4_v19 vocab): Stage 1 Clean Synth (8ep) -> Stage 2 40% Aug+Fonts / 55% Replay / 5% Blanks (6ep) -> Stage 3 40% HW-Boosted Real / 55% Replay / 5% Blanks (5ep).",
        "schema_version": "recognition_manifest_v1",
        "render_jobs": [
            {
                "name": "stage1_clean_synth",
                "specs_manifest": "manifests/colab_stage1_clean_specs.jsonl",
                "fonts_dir": "payload/fonts/train",
                "out_images_dir": "images/s1_clean_synth",
                "rel_prefix": "s1_clean_synth",
                "vocab_path": "payload/vocab.json",
                "out_manifest": "manifests/colab_stage1_clean_rendered.jsonl",
                "out_audit": "manifests/colab_stage1_clean_render_audit.json",
                "workers": 12,
                "renderer_config": {
                    "recipe_version": "l5_v01_s1_clean_v1",
                    "enforce_ctc_min_width": True,
                    "ctc_safety_frames": 1,
                    "reuse_cached": True,
                    "base_seed": 202612081,
                },
            },
            {
                "name": "proc_blanks_render",
                "specs_manifest": "manifests/colab_proc_blanks_specs.jsonl",
                "fonts_dir": "payload/fonts/train",
                "out_images_dir": "images/proc_blanks",
                "rel_prefix": "proc_blanks",
                "vocab_path": "payload/vocab.json",
                "out_manifest": "manifests/colab_proc_blanks_rendered.jsonl",
                "out_audit": "manifests/colab_proc_blanks_render_audit.json",
                "workers": 12,
                "renderer_config": {
                    "recipe_version": "l5_v01_proc_blanks_v1",
                    "enforce_ctc_min_width": True,
                    "ctc_safety_frames": 1,
                    "reuse_cached": True,
                    "base_seed": 202612090,
                },
            },
            {
                "name": "stage2_aug_synth",
                "specs_manifest": "manifests/stage2_aug_specs.jsonl",
                "fonts_dir": "payload/fonts/train",
                "out_images_dir": "images/s2_aug_synth",
                "rel_prefix": "s2_aug_synth",
                "vocab_path": "payload/vocab.json",
                "out_manifest": "manifests/colab_stage2_aug_rendered.jsonl",
                "out_audit": "manifests/colab_stage2_aug_render_audit.json",
                "workers": 12,
                "renderer_config": {
                    "recipe_version": "l5_v01_s2_aug_v1",
                    "enforce_ctc_min_width": True,
                    "ctc_safety_frames": 1,
                    "reuse_cached": True,
                    "base_seed": 202612082,
                },
            },
        ],
        "assemble_jobs": [
            {
                "name": "stage1_clean_mix",
                "out_manifest": "manifests/colab_stage1_combined.jsonl",
                "out_audit": "manifests/colab_stage1_assemble_audit.json",
                "seed": 202612081,
                "inputs": [
                    {"manifest": "manifests/colab_stage1_clean_rendered.jsonl", "target_count": 60000},
                    {"manifest": "manifests/colab_proc_blanks_rendered.jsonl", "target_count": 3158, "stream": "proc_blank_negative", "kl_mask": False},
                ],
            },
            {
                "name": "stage2_aug_mix",
                "out_manifest": "manifests/colab_stage2_combined.jsonl",
                "out_audit": "manifests/colab_stage2_assemble_audit.json",
                "seed": 202612082,
                "inputs": [
                    {"manifest": "manifests/colab_stage2_aug_rendered.jsonl", "target_count": 30000},
                    {"manifest": "manifests/colab_stage1_clean_rendered.jsonl", "target_count": 41250},
                    {"manifest": "manifests/colab_proc_blanks_rendered.jsonl", "target_count": 3750, "stream": "proc_blank_negative", "kl_mask": False},
                ],
            },
            {
                "name": "stage3_real40_replay60_mix",
                "out_manifest": "manifests/colab_stage3_combined.jsonl",
                "out_audit": "manifests/colab_stage3_assemble_audit.json",
                "seed": 202612083,
                "inputs": [
                    {"manifest": "manifests/colab_stage3_real_hw_weighted.jsonl", "target_count": 64000},
                    {"manifest": "manifests/colab_stage2_aug_rendered.jsonl", "target_count": 30000},
                    {"manifest": "manifests/colab_stage1_clean_rendered.jsonl", "target_count": 58000},
                    {"manifest": "manifests/colab_proc_blanks_rendered.jsonl", "target_count": 6000, "stream": "proc_blank_negative", "kl_mask": False},
                    {"manifest": "manifests/colab_real_blanks.jsonl", "target_count": 2000, "stream": "real_blank_negative", "kl_mask": False},
                ],
            },
        ],
        "stages": [
            {
                "stage_name": "stage1_clean_synth_8ep",
                "arch_name": "l5_mnv4m_h4_conformer2",
                "source_ckpt": "source_ckpt.pt",
                "source_key": "raw",
                "expected_source_sha": init_sha,
                "vocab_path": "payload/vocab.json",
                "rendered_manifest": "manifests/colab_stage1_combined.jsonl",
                "val_manifest": "manifests/colab_val_eval.jsonl",
                "out_dir": "checkpoints/stage1_clean_synth",
                "row_policy": "all",
                "frozen_modules": [],
                "freeze_bn_buffers": False,
                "allow_live_bn_buffers": True,
                "freeze_bn_affine": False,
                "epochs": 8,
                "batch_size": 64,
                "warmup_steps": 400,
                "module_lrs": {"encoder": 3e-4, "projection": 3e-4, "condition": 3e-4, "temporal": 3e-4, "recurrent": 3e-4, "classifier": 3e-4},
                "default_lr": 3e-4,
                "min_lr_ratio": 0.1,
                "weight_decay": 1e-4,
                "ema_decay": 0.999,
                "blank_nll_weight": 1.0,
                "teacher_kl_weight": 0.0,
                "expected_negative_fraction": 0.05,
                "negative_fraction_tolerance": 0.005,
                "input_norm_mode": "per_crop_std",
                "input_norm_std_floor": 0.05,
                "input_norm_valid_only": True,
                "num_workers": 4,
                "seed": 202612081,
                "preflight_strict": True,
                "audit_scope": "full",
            },
            {
                "stage_name": "stage2_aug_fonts_6ep",
                "arch_name": "l5_mnv4m_h4_conformer2",
                "source_ckpt": "@prev_stage_final_raw",
                "source_key": "ema",
                "vocab_path": "payload/vocab.json",
                "rendered_manifest": "manifests/colab_stage2_combined.jsonl",
                "val_manifest": "manifests/colab_val_eval.jsonl",
                "out_dir": "checkpoints/stage2_aug_fonts",
                "row_policy": "all",
                "frozen_modules": [],
                "freeze_bn_buffers": False,
                "allow_live_bn_buffers": True,
                "freeze_bn_affine": False,
                "epochs": 6,
                "batch_size": 64,
                "warmup_steps": 200,
                "module_lrs": {"encoder": 6e-5, "projection": 1.5e-4, "condition": 1.5e-4, "temporal": 1.5e-4, "recurrent": 1.5e-4, "classifier": 1.5e-4},
                "default_lr": 1.5e-4,
                "min_lr_ratio": 0.1,
                "weight_decay": 1e-4,
                "ema_decay": 0.999,
                "blank_nll_weight": 1.0,
                "teacher_kl_weight": 0.0,
                "expected_negative_fraction": 0.05,
                "negative_fraction_tolerance": 0.005,
                "input_norm_mode": "per_crop_std",
                "input_norm_std_floor": 0.05,
                "input_norm_valid_only": True,
                "num_workers": 4,
                "seed": 202612082,
                "preflight_strict": True,
                "audit_scope": "full",
            },
            {
                "stage_name": "stage3_real40_replay60_5ep",
                "arch_name": "l5_mnv4m_h4_conformer2",
                "source_ckpt": "@prev_stage_final_raw",
                "source_key": "ema",
                "vocab_path": "payload/vocab.json",
                "rendered_manifest": "manifests/colab_stage3_combined.jsonl",
                "val_manifest": "manifests/colab_val_eval.jsonl",
                "early_stop_patience": 3,
                "out_dir": "checkpoints/stage3_real40_replay60",
                "row_policy": "all",
                "frozen_modules": [],
                "freeze_bn_buffers": True,
                "freeze_bn_affine": False,
                "epochs": 5,
                "batch_size": 32,
                "warmup_steps": 200,
                "module_lrs": {"encoder": 4.5e-5, "projection": 1.5e-4, "condition": 1.5e-4, "temporal": 1.5e-4, "recurrent": 1.5e-4, "classifier": 1.5e-4},
                "default_lr": 1.5e-4,
                "min_lr_ratio": 0.1,
                "weight_decay": 1e-4,
                "ema_decay": 0.999,
                "blank_nll_weight": 1.0,
                "teacher_kl_weight": 0.0,
                "expected_negative_fraction": 0.05,
                "negative_fraction_tolerance": 0.005,
                "input_norm_mode": "per_crop_std",
                "input_norm_std_floor": 0.05,
                "input_norm_valid_only": True,
                "num_workers": 4,
                "seed": 202612083,
                "preflight_strict": True,
                "audit_scope": "full",
            },
        ],
    }
    recipe_path = PAYLOAD_DIR / "l5_v01_colab_recipe.json"
    recipe_path.write_text(json.dumps(colab_recipe, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 5. Write Colab job config for src.recognition.colab_runner
    job_cfg = {
        "stage": "l5_v01_mnv4m_3stage",
        "session": "l5-v01-a100",
        "stage_dir": "../../outputs/recognition/training_runs/l5_v01_mnv4m_20261208",
        "source_ckpt": "../../outputs/recognition/training_runs/l5_v01_mnv4m_20261208/init/l5_mnv4m_in12k_init.pt",
        "remote_entrypoint": "-m src.recognition.pipeline",
        "remote_args": ["pipeline", "--config", "payload/l5_v01_colab_recipe.json", "--base-dir", "."],
        "ckpt_subdirs": ["stage1_clean_synth", "stage2_aug_fonts", "stage3_real40_replay60"],
        "bundle_dirs": ["payload", "manifests", "images/real"],
        "expected_checkpoints": [
            "stage1_clean_synth/epoch_08.pt",
            "stage2_aug_fonts/epoch_06.pt",
            "stage3_real40_replay60/epoch_01.pt",
            "stage3_real40_replay60/epoch_02.pt",
            "stage3_real40_replay60/epoch_03.pt",
            "stage3_real40_replay60/epoch_04.pt",
            "stage3_real40_replay60/epoch_05.pt",
        ],
        "gpu": "A100",
        "allocation_retry_delays_s": [30, 60],
        "stop_on_done": True,
    }
    job_cfg_path = ROOT / "configs/recognition/l5_v01_colab_job.json"
    job_cfg_path.write_text(json.dumps(job_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SAVED] {recipe_path}\n[SAVED] {job_cfg_path}", flush=True)


if __name__ == "__main__":
    main()
