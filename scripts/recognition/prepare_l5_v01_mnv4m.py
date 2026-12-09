#!/usr/bin/env python3
"""Prepare Lineage 5 (L5_v01: MobileNetV4-Conv-Medium + H4 + Conformer2)
using L4_v19's exact 2,330-char vocab, cleaned neighbor-masked crops, verified blanks,
and 15-font training pack, with a 3-stage progressive curriculum:
  Stage 1: Synthetic training only (60k clean synth + 5% proc blanks, 8 ep)
  Stage 2: 40% Mild->Heavy Aug Synth (15 fonts) + GenAI + 55% Clean Replay + 5% Blanks (6 ep)
  Stage 3: 40% Real Menu (HW-boosted R5 HW x5, R5 Std x3, R4 HW x3, R4 Std x2, R3 x1 + prior)
           + 55% Synth/Aug Replay + 5% Verified Blanks (5 ep, frozen BN buffers, EMA 0.999)
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import shutil
import sys
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.checkpointing import save_atomic_with_sha256, sha256_file
from src.recognition.model import ARCH_SPECS, MenuRecognizer

L4V19_DIR = ROOT / "outputs/recognition/training_runs/l4_v19_polish_20261206"
L4V16_FONTS = ROOT / "outputs/recognition/training_runs/l4_v16_batch8_20261206/payload/fonts/train"
RUN_DIR = ROOT / "outputs/recognition/training_runs/l5_v01_mnv4m_20261208"
MANIFEST_DIR = RUN_DIR / "manifests"
PAYLOAD_DIR = RUN_DIR / "payload"
INIT_DIR = RUN_DIR / "init"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.open(encoding="utf-8") if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_hw_weighted_real_manifest(b8_rows: list[dict[str, Any]], prior_rows: list[dict[str, Any]], out_path: Path) -> dict[str, int]:
    """Apply agreed HW-boosted Stage-3 real weights on L4_v19's cleaned neighbor-masked crops."""
    weights = {
        "b8_r5_hw_orig": 5,
        "b8_r5_std_orig": 3,
        "b8_r4_hw_orig": 3,
        "b8_r4_std_orig": 2,
        "b8_r3_orig": 1,
    }
    out_rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for r in b8_rows:
        src = str(r.get("source", ""))
        w = weights.get(src, 1)
        counts[src] = counts.get(src, 0) + w
        for k in range(w):
            nr = dict(r)
            if k > 0:
                nr["record_id"] = f"{r['record_id']}__rep{k}"
            out_rows.append(nr)
    for r in prior_rows:
        src = str(r.get("source", "prior"))
        counts[src] = counts.get(src, 0) + 1
        out_rows.append(dict(r))
    _write_jsonl(out_path, out_rows)
    counts["total_weighted_real"] = len(out_rows)
    return counts


def build_stage2_aug_specs(synth_rows: list[dict[str, Any]], out_path: Path, count: int = 30000, seed: int = 202612082) -> int:
    """Create mild-to-heavy augmentation render specs from L4_v19's 2,330-char synthetic corpus."""
    rng = random.Random(seed)
    pool = [r for r in synth_rows if r.get("canonical_text")]
    rng.shuffle(pool)
    chosen = (pool * ((count // max(1, len(pool))) + 1))[:count]
    specs = []
    for idx, r in enumerate(chosen):
        tier = "heavy" if idx % 2 == 1 else "mild"
        specs.append({
            "record_id": f"l5_s2_aug_{tier}_{idx:06d}",
            "original_text": r["original_text"],
            "canonical_text": r["canonical_text"],
            "orientation_flag": int(r.get("orientation_flag", 0)),
            "split": "train",
            "source": f"l5_s2_aug_{tier}",
            "parent_id": f"l5_s2_aug_{idx:06d}",
            "provider": "l5_unified_renderer",
            "stream": "l5_s2_aug_synth",
            "is_negative": False,
            "negative_verified": False,
            "kl_mask": True,
            "render_seed": seed + idx,
            "augmentation_tier": tier,
        })
    _write_jsonl(out_path, specs)
    return len(specs)


def main() -> None:
    for d in (MANIFEST_DIR, PAYLOAD_DIR, INIT_DIR, RUN_DIR / "images", RUN_DIR / "checkpoints"):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Copy L4_v19 exact 2,330-char vocab & 15-font training pack
    vocab_dst = PAYLOAD_DIR / "vocab.json"
    shutil.copy2(L4V19_DIR / "payload/vocab.json", vocab_dst)
    vocab_obj = json.loads(vocab_dst.read_text(encoding="utf-8"))
    num_classes = len(vocab_obj["char_to_id"]) + 1
    assert num_classes == 2331, f"Expected L4_v19 num_classes=2331 (2330 chars + blank), got {num_classes}"

    fonts_dst = PAYLOAD_DIR / "fonts/train"
    if not fonts_dst.is_dir():
        shutil.copytree(L4V16_FONTS, fonts_dst)
    n_fonts = len([p for p in fonts_dst.glob("*") if p.suffix.lower() in (".ttf", ".otf", ".ttc")])

    # 2. Build ImageNet-12k r384 pretrained MNv4-Conv-Medium + H4 + Conformer2 seed checkpoint
    init_ckpt = INIT_DIR / "l5_mnv4m_in12k_init.pt"
    if not init_ckpt.is_file():
        torch.manual_seed(20261208)
        spec = ARCH_SPECS["l5_mnv4m_h4_conformer2"]
        model = MenuRecognizer(classes=num_classes, pretrained=True, use_bilstm=True, **spec)
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        init_sha = save_atomic_with_sha256(
            init_ckpt,
            {
                "stage": "l5_v01_init",
                "arch_name": "l5_mnv4m_h4_conformer2",
                "num_classes": num_classes,
                "vocab_sha256": sha256_file(vocab_dst),
                "raw": state,
                "ema": {k: v.clone() for k, v in state.items()},
            },
        )
    else:
        init_sha = sha256_file(init_ckpt)
    print(f"[INIT] {init_ckpt} | classes={num_classes} | sha256={init_sha[:16]}...", flush=True)

    # 3. Link/copy L4_v19 clean manifests & build HW-weighted Stage-3 real manifest + Stage-2 aug specs
    b8_rows = _read_jsonl(L4V19_DIR / "manifests/b8_1x_clean.jsonl")
    prior_rows = _read_jsonl(L4V19_DIR / "manifests/prior_1x_clean.jsonl")
    synth_rows = _read_jsonl(L4V19_DIR / "manifests/synth_pos_reuse.jsonl")
    proc_blanks = _read_jsonl(L4V19_DIR / "manifests/proc_blanks_reuse.jsonl")
    real_blanks = _read_jsonl(L4V19_DIR / "manifests/real_blanks_reuse.jsonl")
    val_rows = _read_jsonl(L4V19_DIR / "manifests/val_eval.jsonl")

    for name, rows in [
        ("synth_clean_l4v19.jsonl", synth_rows),
        ("proc_blanks_l4v19.jsonl", proc_blanks),
        ("real_blanks_l4v19.jsonl", real_blanks),
        ("val_eval_l4v19.jsonl", val_rows),
    ]:
        _write_jsonl(MANIFEST_DIR / name, rows)

    real_w_counts = build_hw_weighted_real_manifest(b8_rows, prior_rows, MANIFEST_DIR / "stage3_real_hw_weighted.jsonl")
    n_s2_specs = build_stage2_aug_specs(synth_rows, MANIFEST_DIR / "stage2_aug_specs.jsonl", count=30000)
    print(f"[MANIFESTS] fonts={n_fonts} | synth={len(synth_rows)} | s2_aug_specs={n_s2_specs} | real_weighted={real_w_counts['total_weighted_real']} | val={len(val_rows)}", flush=True)

    # 4. Write full 3-stage recipe (matching src.recognition.pipeline schema)
    full_recipe = {
        "name": "l5_v01_mnv4m_3stage",
        "description": "Lineage 5 (MNv4-Conv-Medium + H4 + Conformer2, 2330 L4_v19 vocab): Stage 1 Clean Synth (8ep) -> Stage 2 40% Aug+Fonts / 55% Replay / 5% Blanks (6ep) -> Stage 3 40% HW-Boosted Real / 55% Replay / 5% Blanks (5ep).",
        "schema_version": "recognition_manifest_v1",
        "render_jobs": [
            {
                "name": "stage2_aug_synth",
                "specs_manifest": "manifests/stage2_aug_specs.jsonl",
                "fonts_dir": "payload/fonts/train",
                "out_images_dir": "images/s2_aug_synth",
                "rel_prefix": "s2_aug_synth",
                "vocab_path": "payload/vocab.json",
                "out_manifest": "manifests/stage2_aug_rendered.jsonl",
                "out_audit": "manifests/stage2_aug_render_audit.json",
                "workers": 8,
                "renderer_config": {
                    "recipe_version": "l5_v01_s2_aug_v1",
                    "enforce_ctc_min_width": True,
                    "ctc_safety_frames": 1,
                    "reuse_cached": True,
                    "base_seed": 202612082,
                },
            }
        ],
        "assemble_jobs": [
            {
                "name": "stage1_clean_mix",
                "out_manifest": "manifests/stage1_combined.jsonl",
                "out_audit": "manifests/stage1_assemble_audit.json",
                "seed": 202612081,
                "inputs": [
                    {"manifest": "manifests/synth_clean_l4v19.jsonl", "target_count": 60000},
                    {"manifest": "manifests/proc_blanks_l4v19.jsonl", "target_count": 3158, "stream": "proc_blank_negative", "kl_mask": False},
                ],
            },
            {
                "name": "stage2_aug_mix",
                "out_manifest": "manifests/stage2_combined.jsonl",
                "out_audit": "manifests/stage2_assemble_audit.json",
                "seed": 202612082,
                "inputs": [
                    {"manifest": "manifests/stage2_aug_rendered.jsonl", "target_count": 30000},
                    {"manifest": "manifests/synth_clean_l4v19.jsonl", "target_count": 41250},
                    {"manifest": "manifests/proc_blanks_l4v19.jsonl", "target_count": 3750, "stream": "proc_blank_negative", "kl_mask": False},
                ],
            },
            {
                "name": "stage3_real40_replay60_mix",
                "out_manifest": "manifests/stage3_combined.jsonl",
                "out_audit": "manifests/stage3_assemble_audit.json",
                "seed": 202612083,
                "inputs": [
                    {"manifest": "manifests/stage3_real_hw_weighted.jsonl", "target_count": 64000},
                    {"manifest": "manifests/stage2_aug_rendered.jsonl", "target_count": 30000},
                    {"manifest": "manifests/synth_clean_l4v19.jsonl", "target_count": 58000},
                    {"manifest": "manifests/proc_blanks_l4v19.jsonl", "target_count": 6000, "stream": "proc_blank_negative", "kl_mask": False},
                    {"manifest": "manifests/real_blanks_l4v19.jsonl", "target_count": 2000, "stream": "real_blank_negative", "kl_mask": False},
                ],
            },
        ],
        "stages": [
            {
                "stage_name": "stage1_clean_synth_8ep",
                "arch_name": "l5_mnv4m_h4_conformer2",
                "source_ckpt": "init/l5_mnv4m_in12k_init.pt",
                "source_key": "raw",
                "expected_source_sha": init_sha,
                "vocab_path": "payload/vocab.json",
                "rendered_manifest": "manifests/stage1_combined.jsonl",
                "val_manifest": "manifests/val_eval_l4v19.jsonl",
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
                "rendered_manifest": "manifests/stage2_combined.jsonl",
                "val_manifest": "manifests/val_eval_l4v19.jsonl",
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
                "rendered_manifest": "manifests/stage3_combined.jsonl",
                "val_manifest": "manifests/val_eval_l4v19.jsonl",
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
    (MANIFEST_DIR / "l5_v01_3stage_recipe.json").write_text(json.dumps(full_recipe, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 5. Write tiny-budget 3-stage smoke recipe (validates render -> S1 -> S2 -> S3 end-to-end!)
    _write_jsonl(MANIFEST_DIR / "smoke_s2_specs.jsonl", _read_jsonl(MANIFEST_DIR / "stage2_aug_specs.jsonl")[:24])
    smoke_recipe = json.loads(json.dumps(full_recipe))
    smoke_recipe["name"] = "l5_v01_mnv4m_smoke"
    smoke_recipe["render_jobs"][0]["specs_manifest"] = "manifests/smoke_s2_specs.jsonl"
    smoke_recipe["render_jobs"][0]["out_images_dir"] = "images/smoke_s2"
    smoke_recipe["render_jobs"][0]["rel_prefix"] = "smoke_s2"
    smoke_recipe["render_jobs"][0]["out_manifest"] = "manifests/smoke_s2_rendered.jsonl"
    smoke_recipe["render_jobs"][0]["out_audit"] = "manifests/smoke_s2_render_audit.json"
    smoke_recipe["render_jobs"][0]["workers"] = 2
    smoke_recipe["assemble_jobs"] = [
        {
            "name": "smoke_s1_mix",
            "out_manifest": "manifests/smoke_s1_combined.jsonl",
            "out_audit": "manifests/smoke_s1_audit.json",
            "seed": 1,
            "inputs": [
                {"manifest": "manifests/synth_clean_l4v19.jsonl", "target_count": 30},
                {"manifest": "manifests/proc_blanks_l4v19.jsonl", "target_count": 2, "stream": "proc_blank_negative", "kl_mask": False},
            ],
        },
        {
            "name": "smoke_s2_mix",
            "out_manifest": "manifests/smoke_s2_combined.jsonl",
            "out_audit": "manifests/smoke_s2_audit.json",
            "seed": 2,
            "inputs": [
                {"manifest": "manifests/smoke_s2_rendered.jsonl", "target_count": 16},
                {"manifest": "manifests/synth_clean_l4v19.jsonl", "target_count": 14},
                {"manifest": "manifests/proc_blanks_l4v19.jsonl", "target_count": 2, "stream": "proc_blank_negative", "kl_mask": False},
            ],
        },
        {
            "name": "smoke_s3_mix",
            "out_manifest": "manifests/smoke_s3_combined.jsonl",
            "out_audit": "manifests/smoke_s3_audit.json",
            "seed": 3,
            "inputs": [
                {"manifest": "manifests/stage3_real_hw_weighted.jsonl", "target_count": 14},
                {"manifest": "manifests/smoke_s2_rendered.jsonl", "target_count": 16},
                {"manifest": "manifests/real_blanks_l4v19.jsonl", "target_count": 2, "stream": "real_blank_negative", "kl_mask": False},
            ],
        },
    ]
    for i, st in enumerate(smoke_recipe["stages"], 1):
        st["epochs"] = 1
        st["batch_size"] = 8
        st["warmup_steps"] = 1
        st["num_workers"] = 0
        st["audit_scope"] = "smoke_override"
        st["expected_negative_fraction"] = 0.0625
        st["negative_fraction_tolerance"] = 0.05
        st["val_manifest"] = None
        st["rendered_manifest"] = f"manifests/smoke_s{i}_combined.jsonl"
        st["out_dir"] = f"checkpoints/smoke_s{i}"
    (MANIFEST_DIR / "l5_v01_smoke_recipe.json").write_text(json.dumps(smoke_recipe, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = {
        "run_dir": str(RUN_DIR),
        "arch_name": "l5_mnv4m_h4_conformer2",
        "vocab_source": str(L4V19_DIR / "payload/vocab.json"),
        "num_classes": num_classes,
        "fonts_count": n_fonts,
        "init_ckpt": str(init_ckpt),
        "init_sha256": init_sha,
        "stage3_real_hw_weights": real_w_counts,
        "stage2_aug_specs": n_s2_specs,
    }
    (MANIFEST_DIR / "l5_v01_prep_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] Prepared L5_v01 at {RUN_DIR}", flush=True)


if __name__ == "__main__":
    main()
