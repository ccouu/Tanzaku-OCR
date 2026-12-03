"""Prepare assets, TRAIN-only new-char ledger, manifests, and shared pipeline recipes for `l2_magazine_ppv6_real40_2x_full4`.

Reuses existing eligible replay pools, verified blank negatives, and training fonts from
`l2_selected2105_short_recovery_1000` without duplicating any training or rendering code.
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.recognition.long_line_inference import bucket_image
from src.recognition.manifest_schema import (
    SCHEMA_VERSION,
    canonicalize_text,
    ctc_min_frames,
    model_output_frames,
)
from src.recognition.new_char_gate import build_new_character_ledger


ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "outputs/recognition/training_runs/l2_magazine_ppv6_real40_2x_full4"
STEP1000_DIR = ROOT / "outputs/recognition/training_runs/l2_selected2105_short_recovery_1000"
SOURCE_CKPT = STEP1000_DIR / "downloads/short_recovery/step_1000.pt"
SOURCE_CKPT_SHA = "737cd2f82ebba5c85d95a3eb466040b5511de900db6e4ace3a7ee42de8b6c7c8"
SOURCE_VOCAB = STEP1000_DIR / "payload/target_vocab_active.json"
SOURCE_VOCAB_SHA = "9e73532f1e6a9435a169ddab937cf736d66e1e57ce52eced13169172bee1ad9e"
MAG_LABELED = ROOT / "data/processed/recognition/magazine_ppv6_20261124/ppv6_crops/labeled_crops.jsonl"
MAG_CROPS_ROOT = ROOT / "data/processed/recognition/magazine_ppv6_20261124/ppv6_crops"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_dir_files(src: Path, dst: Path) -> int:
    dst.mkdir(parents=True, exist_ok=True)
    cnt = 0
    for p in sorted(src.rglob("*")):
        if p.is_file():
            rel = p.relative_to(src)
            out = dst / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.is_file():
                shutil.copy2(p, out)
            cnt += 1
    return cnt


def prepare_experiment() -> dict[str, Any]:
    assert _sha256_file(SOURCE_CKPT) == SOURCE_CKPT_SHA, "Source Step1000 checkpoint SHA mismatch!"
    assert _sha256_file(SOURCE_VOCAB) == SOURCE_VOCAB_SHA, "Source 2105 vocab SHA mismatch!"

    payload_dir = EXP_DIR / "payload"
    manifests_dir = EXP_DIR / "manifests"
    images_dir = EXP_DIR / "images"
    mag_real_dir = images_dir / "magazine_train_real"
    prep_dir = EXP_DIR / "prep"
    for d in (payload_dir, manifests_dir, images_dir, mag_real_dir, prep_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Copy shared fonts, source vocab, and eligible old replay images/manifests
    _copy_dir_files(STEP1000_DIR / "payload/fonts", payload_dir / "fonts")
    shutil.copy2(SOURCE_VOCAB, payload_dir / "source_vocab_2105.json")
    _copy_dir_files(STEP1000_DIR / "images/selected_train_real", images_dir / "selected_train_real")
    _copy_dir_files(STEP1000_DIR / "images/negatives", images_dir / "negatives")
    for mf in (
        "selected_train_real_clean.jsonl",
        "real_neg_clean.jsonl",
        "specs_proc_blank_2800.jsonl",
        "specs_replay_pos_16000.jsonl",
        "specs_focus_1char_16000.jsonl",
        "specs_focus_2char_9600.jsonl",
    ):
        shutil.copy2(STEP1000_DIR / "manifests" / mf, manifests_dir / mf)

    # 2. Load labeled magazine crops and filter TRAIN OK <=512px (strict no-squeeze policy!)
    labeled = [json.loads(l) for l in MAG_LABELED.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_ok_all = [r for r in labeled if r["split"] == "train" and str(r.get("status", "")).upper() == "OK" and str(r.get("text", "")).strip()]

    train_candidates: list[dict[str, Any]] = []
    excluded_gt512: list[dict[str, Any]] = []
    excluded_ctc_infeas: list[dict[str, Any]] = []

    for r in train_ok_all:
        src_ctc = MAG_CROPS_ROOT / r["ctc_crop"]
        with Image.open(src_ctc) as im:
            im_rgb = im.convert("RGB")
            nw, nh = im_rgb.size
        orig_txt = str(r["text"]).strip()
        canon_txt = canonicalize_text(orig_txt)
        if not canon_txt:
            continue
        if nw > 512:
            excluded_gt512.append({"crop_id": r["crop_id"], "width": nw, "text": orig_txt, "reason": "gt512_no_char_alignment"})
            continue
        if model_output_frames(nw, 4) < ctc_min_frames(canon_txt):
            excluded_ctc_infeas.append({"crop_id": r["crop_id"], "width": nw, "text": orig_txt, "reason": "ctc_infeasible"})
            continue
        train_candidates.append(
            {
                "crop_id": r["crop_id"],
                "source_menu": r["source_menu"],
                "original_text": orig_txt,
                "canonical_text": canon_txt,
                "src_ctc_path": str(src_ctc),
                "native_width": nw,
                "native_height": nh,
                "orientation_flag": int(r.get("orientation_flag", 0)),
                "split": "train",
                "text": canon_txt,
            }
        )

    # 3. Run mandatory TRAIN-only new-CTC-character ledger & font-coverage quarantine!
    src_vocab_obj = json.loads(SOURCE_VOCAB.read_text(encoding="utf-8"))
    ledger, target_vocab = build_new_character_ledger(
        train_candidates,
        source_vocab=src_vocab_obj,
        source_vocab_sha256=SOURCE_VOCAB_SHA,
        source_ckpt_sha256=SOURCE_CKPT_SHA,
        fonts_dir=payload_dir / "fonts/train",
        label_source="complete_vlm_ctc_labels_train_only",
        required_stage_a_epochs=4,
        min_synth_per_char_per_epoch=100,
        out_ledger_path=payload_dir / "new_char_ledger.json",
        out_target_vocab_path=payload_dir / "target_vocab_expanded.json",
    )
    target_c2i: dict[str, int] = target_vocab["char_to_id"]
    added_chars: list[str] = list(ledger.get("added_chars", []))
    raw_q = ledger.get("quarantined_chars", [])
    quarantined_chars = set(raw_q.keys()) if isinstance(raw_q, dict) else set(raw_q)

    # 4. Bucket & save eligible TRAIN magazine crops into `images/magazine_train_real/`
    mag_train_records: list[dict[str, Any]] = []
    quarantined_crops: list[dict[str, Any]] = []
    for c in train_candidates:
        bad = [ch for ch in c["canonical_text"] if ch not in target_c2i]
        if bad:
            quarantined_crops.append({"crop_id": c["crop_id"], "text": c["original_text"], "unsupported_chars": sorted(set(bad))})
            continue
        with Image.open(c["src_ctc_path"]) as im:
            fitted, bmeta = bucket_image(im.convert("RGB"), max_width=512)
        dst_png = mag_real_dir / f"{c['crop_id']}.png"
        fitted.save(dst_png, format="PNG", compress_level=3)
        mag_train_records.append(
            {
                "schema_version": SCHEMA_VERSION,
                "record_id": f"mag_real_{c['crop_id']}",
                "original_text": c["original_text"],
                "canonical_text": c["canonical_text"],
                "image_rel": f"magazine_train_real/{dst_png.name}",
                "image_sha256": _sha256_file(dst_png),
                "native_width": c["native_width"],
                "native_height": c["native_height"],
                "physical_width": int(bmeta["canvas"]),
                "physical_height": 64,
                "valid_width": int(bmeta["valid_width"]),
                "bucket": int(bmeta["canvas"]),
                "orientation_flag": c["orientation_flag"],
                "split": "train",
                "source": "magazine_ppv6_20261124",
                "parent_id": c["source_menu"],
                "provider": "magazine_ppv6",
                "stream": "magazine_train_real",
                "kl_mask": False,
                "is_negative": False,
                "negative_verified": False,
                "negative_verification_source": None,
                "render_seed": None,
                "font_name": None,
                "recipe_version": "mag_ppv6_real_v1",
                "width_adjustment": "none",
            }
        )

    mag_clean_path = manifests_dir / "magazine_train_real_clean.jsonl"
    with mag_clean_path.open("w", encoding="utf-8") as f:
        for r in mag_train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    N = len(mag_train_records)
    # Exact 40% new-real (2N views) / 55% positive replay / 5% verified blanks = 5N total/epoch!
    new_real_2n = 2 * N
    total_5n = 5 * N
    blank_5pct = int(round(0.05 * total_5n))
    pos_replay_55pct = total_5n - new_real_2n - blank_5pct
    # Split 55% positive replay across ALL eligible pools: old real menu + synth replay + focus 1/2char + new-char synth
    n_old_real = int(round(0.45 * pos_replay_55pct))
    n_synth_replay = int(round(0.30 * pos_replay_55pct))
    n_synth_short = int(round(0.15 * pos_replay_55pct))
    n_synth_newchar_main = pos_replay_55pct - n_old_real - n_synth_replay - n_synth_short

    # 5. Build synthetic specs for newly added TRAIN characters (>=110 encounters per added char per epoch!)
    rng = random.Random(20261124)
    train_fonts = sorted(p.name for p in (payload_dir / "fonts/train").glob("*.ttf")) + sorted(p.name for p in (payload_dir / "fonts/train").glob("*.otf"))
    context_pool = [r["canonical_text"] for r in mag_train_records if 2 <= len(r["canonical_text"]) <= 10]
    if not context_pool:
        context_pool = ["メニュー", "特集", "最新", "記事", "1000円"]

    # Group added chars into realistic 2-5 char synthetic phrases so every added char gets >=110 encounters
    # while keeping Stage A / Stage B epoch size fast (~2,500–4,000 items/epoch on A100!)
    new_char_specs: list[dict[str, Any]] = []
    if added_chars:
        per_char_target = 110
        # Pack 3 distinct added chars + 1 common anchor char per synthetic line -> 3x more compact & natural!
        anchors = ["の", "と", "を", "に", "で", "・", "1", "0"]
        spec_idx = 0
        for rep in range(per_char_target):
            shuffled_chars = list(added_chars)
            rng.shuffle(shuffled_chars)
            for i in range(0, len(shuffled_chars), 3):
                chunk = shuffled_chars[i : i + 3]
                txt = "".join(chunk) + rng.choice(anchors)
                if rng.random() < 0.35:
                    txt = rng.choice(anchors) + txt
                new_char_specs.append(
                    {
                        "record_id": f"mag_newchar_synth_{spec_idx:06d}",
                        "original_text": txt,
                        "orientation_flag": 1 if (spec_idx % 4 == 0) else 0,
                        "stream": "synth_new_chars",
                        "kl_mask": False,
                        "is_negative": False,
                        "negative_verified": False,
                        "negative_verification_source": None,
                        "slot": "new_char_gate",
                        "appearance": rng.choice(["clean", "mild"]),
                        "target_gh_bin": rng.choice(["small", "medium", "large"]),
                        "provider": "synthetic",
                    }
                )
                spec_idx += 1

    new_char_specs_path = manifests_dir / "specs_new_chars_synth.jsonl"
    with new_char_specs_path.open("w", encoding="utf-8") as f:
        for s in new_char_specs:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    # Determine Stage A / Stage B prerequisite sizing when new chars exist
    has_new_chars = len(added_chars) > 0
    stage_a_new_cnt = len(new_char_specs)
    # Keep Stage A & Stage B compact & well-balanced: ~50% new-char synth, ~45% replay, 5% verified blanks
    stage_ab_total = max(2000, int(round(stage_a_new_cnt / 0.50))) if has_new_chars else 0
    stage_ab_blank = int(round(0.05 * stage_ab_total)) if has_new_chars else 0
    stage_ab_replay = max(0, stage_ab_total - stage_a_new_cnt - stage_ab_blank)
    stage_ab_old_real = int(round(0.45 * stage_ab_replay))
    stage_ab_synth_rep = stage_ab_replay - stage_ab_old_real

    # 6. Build declarative shared `payload/recipe.json`!
    render_jobs: list[dict[str, Any]] = [
        {
            "name": "render_replay_pos",
            "specs_manifest": "manifests/specs_replay_pos_16000.jsonl",
            "fonts_dir": "payload/fonts/train",
            "out_images_dir": "images/synth_replay_pos",
            "rel_prefix": "synth_replay_pos",
            "vocab_path": "payload/target_vocab_expanded.json",
            "max_specs": max(3000, stage_ab_synth_rep + n_synth_replay),
            "workers": 6,
            "renderer_config": {"base_seed": 2026112401, "recipe_version": "mag_ppv6_replay_v1"},
            "out_manifest": "manifests/rendered_replay_pos.jsonl",
            "out_audit": "manifests/render_replay_pos_audit.json",
        },
        {
            "name": "render_focus_1char",
            "specs_manifest": "manifests/specs_focus_1char_16000.jsonl",
            "fonts_dir": "payload/fonts/train",
            "out_images_dir": "images/synth_focus_1char",
            "rel_prefix": "synth_focus_1char",
            "vocab_path": "payload/target_vocab_expanded.json",
            "max_specs": 1200,
            "workers": 6,
            "renderer_config": {"base_seed": 2026112402, "recipe_version": "mag_ppv6_short1_v1"},
            "out_manifest": "manifests/rendered_focus_1char.jsonl",
            "out_audit": "manifests/render_focus_1char_audit.json",
        },
        {
            "name": "render_proc_blank",
            "specs_manifest": "manifests/specs_proc_blank_2800.jsonl",
            "fonts_dir": "payload/fonts/train",
            "out_images_dir": "images/proc_blank",
            "rel_prefix": "proc_blank",
            "vocab_path": "payload/target_vocab_expanded.json",
            "max_specs": max(500, stage_ab_blank + blank_5pct),
            "workers": 4,
            "renderer_config": {"base_seed": 2026112403, "recipe_version": "mag_ppv6_blank_v1"},
            "out_manifest": "manifests/rendered_proc_blank.jsonl",
            "out_audit": "manifests/render_proc_blank_audit.json",
        },
    ]
    if has_new_chars:
        render_jobs.append(
            {
                "name": "render_new_chars_synth",
                "specs_manifest": "manifests/specs_new_chars_synth.jsonl",
                "fonts_dir": "payload/fonts/train",
                "out_images_dir": "images/synth_new_chars",
                "rel_prefix": "synth_new_chars",
                "vocab_path": "payload/target_vocab_expanded.json",
                "workers": 6,
                "renderer_config": {"base_seed": 2026112404, "recipe_version": "mag_ppv6_newchar_v1"},
                "out_manifest": "manifests/rendered_new_chars_synth.jsonl",
                "out_audit": "manifests/render_new_chars_synth_audit.json",
            }
        )

    augment_real_jobs = [
        {
            "name": "magazine_train_real_2x",
            "input_manifest": "manifests/magazine_train_real_clean.jsonl",
            "images_root": "images",
            "out_images_dir": "images/magazine_train_real_aug",
            "rel_prefix": "magazine_train_real_aug",
            "views_per_record": 2,
            "target_total_count": new_real_2n,
            "workers": 4,
            "aug_config": {"base_seed": 2026112410, "recipe_version": "mag_ppv6_real_2x_v1"},
            "out_manifest": "manifests/magazine_train_real_2x.jsonl",
            "out_audit": "manifests/magazine_train_real_2x_audit.json",
        }
    ]

    assemble_jobs: list[dict[str, Any]] = []
    stages: list[dict[str, Any]] = []
    ckpt_subdirs: list[str] = []
    expected_ckpts: list[str] = []

    if has_new_chars:
        assemble_jobs.append(
            {
                "name": "assemble_stage_ab_prereq",
                "out_manifest": "manifests/stage_ab_manifest.jsonl",
                "out_audit": "manifests/stage_ab_assemble_audit.json",
                "seed": 2026112420,
                "inputs": [
                    {"manifest": "manifests/rendered_new_chars_synth.jsonl", "target_count": stage_a_new_cnt, "stream": "synth_new_chars", "kl_mask": False},
                    {"manifest": "manifests/selected_train_real_clean.jsonl", "target_count": stage_ab_old_real, "stream": "selected_real_replay", "kl_mask": True},
                    {"manifest": "manifests/rendered_replay_pos.jsonl", "target_count": stage_ab_synth_rep, "stream": "synth_replay_pos", "kl_mask": True},
                    {"manifest": "manifests/real_neg_clean.jsonl", "target_count": min(25, stage_ab_blank // 2), "stream": "real_blank_negative", "kl_mask": False},
                    {"manifest": "manifests/rendered_proc_blank.jsonl", "target_count": stage_ab_blank - min(25, stage_ab_blank // 2), "stream": "proc_blank_negative", "kl_mask": False},
                ],
            }
        )
        stages.append(
            {
                "stage_name": "stage_a",
                "preset": "two_stage_a4_new_rows",
                "source_ckpt": "payload/source_ckpt.pt",
                "source_key": "raw",
                "expected_source_sha": SOURCE_CKPT_SHA,
                "source_vocab_path": "payload/source_vocab_2105.json",
                "vocab_path": "payload/target_vocab_expanded.json",
                "new_char_ledger_path": "payload/new_char_ledger.json",
                "rendered_manifest": "manifests/stage_ab_manifest.jsonl",
                "out_dir": "checkpoints/stage_a",
                "teacher_ckpt": "payload/source_ckpt.pt",
                "teacher_key": "raw",
                "teacher_vocab_path": "payload/source_vocab_2105.json",
                "teacher_kl_weight": 1.0,
                "teacher_kl_temperature": 2.0,
                "epochs": 4,
                "batch_size": 64,
                "warmup_steps": 50,
                "ema_decay": 0.999,
                "expected_negative_fraction": 0.05,
                "negative_fraction_tolerance": 0.015,
                "min_new_char_synth_per_epoch": 100,
                "seed": 2026112430,
                "num_workers": 4,
            }
        )
        stages.append(
            {
                "stage_name": "stage_b",
                "preset": "two_stage_b2_full",
                "source_ckpt": "@prev_stage_final_raw",
                "source_key": "raw",
                "source_vocab_path": "payload/source_vocab_2105.json",
                "vocab_path": "payload/target_vocab_expanded.json",
                "new_char_ledger_path": "payload/new_char_ledger.json",
                "stage_a_receipt_path": "@prev_stage_receipt",
                "rendered_manifest": "manifests/stage_ab_manifest.jsonl",
                "out_dir": "checkpoints/stage_b",
                "teacher_ckpt": "payload/source_ckpt.pt",
                "teacher_key": "raw",
                "teacher_vocab_path": "payload/source_vocab_2105.json",
                "teacher_kl_weight": 1.0,
                "teacher_kl_temperature": 2.0,
                "freeze_bn_affine": False,
                "freeze_bn_buffers": True,
                "module_lrs": {
                    "encoder": 5e-7,
                    "projection": 5e-6,
                    "condition": 5e-6,
                    "temporal": 5e-6,
                    "recurrent": 1e-6,
                    "classifier": 1e-5,
                },
                "epochs": 2,
                "batch_size": 64,
                "warmup_steps": 50,
                "ema_decay": 0.999,
                "expected_negative_fraction": 0.05,
                "negative_fraction_tolerance": 0.015,
                "min_new_char_synth_per_epoch": 100,
                "seed": 2026112431,
                "num_workers": 4,
            }
        )
        ckpt_subdirs.extend(["stage_a", "stage_b"])
        expected_ckpts.extend(["stage_a/epoch_04.pt", "stage_b/epoch_02.pt"])

    # Main 4-epoch assembly: EXACT 2N new-real (40%) + 55% positive replay + 5% verified blanks = 5N!
    main_inputs = [
        {"manifest": "manifests/magazine_train_real_2x.jsonl", "target_count": new_real_2n, "stream": "magazine_train_real", "kl_mask": False},
        {"manifest": "manifests/selected_train_real_clean.jsonl", "target_count": n_old_real, "stream": "selected_real_replay", "kl_mask": True},
        {"manifest": "manifests/rendered_replay_pos.jsonl", "target_count": n_synth_replay, "stream": "synth_replay_pos", "kl_mask": True},
        {"manifest": "manifests/rendered_focus_1char.jsonl", "target_count": n_synth_short, "stream": "synth_focus_1char", "kl_mask": True},
        {"manifest": "manifests/real_neg_clean.jsonl", "target_count": min(25, blank_5pct // 2), "stream": "real_blank_negative", "kl_mask": False},
        {"manifest": "manifests/rendered_proc_blank.jsonl", "target_count": blank_5pct - min(25, blank_5pct // 2), "stream": "proc_blank_negative", "kl_mask": False},
    ]
    if has_new_chars and n_synth_newchar_main > 0:
        main_inputs.insert(
            4,
            {"manifest": "manifests/rendered_new_chars_synth.jsonl", "target_count": n_synth_newchar_main, "stream": "synth_new_chars", "kl_mask": False},
        )

    assemble_jobs.append(
        {
            "name": "assemble_main4_real40_2x",
            "out_manifest": "manifests/main4_manifest.jsonl",
            "out_audit": "manifests/main4_assemble_audit.json",
            "seed": 2026112425,
            "inputs": main_inputs,
        }
    )

    stages.append(
        {
            "stage_name": "main_full4",
            "preset": "two_stage_b2_full",
            "source_ckpt": "@prev_stage_final_raw" if has_new_chars else "payload/source_ckpt.pt",
            "source_key": "raw",
            "vocab_path": "payload/target_vocab_expanded.json",
            "rendered_manifest": "manifests/main4_manifest.jsonl",
            "out_dir": "checkpoints/main_full4",
            "teacher_ckpt": "payload/source_ckpt.pt",
            "teacher_key": "raw",
            "teacher_vocab_path": "payload/source_vocab_2105.json",
            "teacher_kl_weight": 1.0,
            "teacher_kl_temperature": 2.0,
            "freeze_bn_affine": False,
            "freeze_bn_buffers": True,
            "unfreeze_bn_after_epoch": 2,
            "module_lrs": {
                "encoder": 5e-7,
                "projection": 5e-6,
                "condition": 5e-6,
                "temporal": 5e-6,
                "recurrent": 1e-6,
                "classifier": 1e-5,
            },
            "epochs": 4,
            "batch_size": 64,
            "warmup_steps": min(100, max(10, (total_5n // 64) // 2)),
            "min_lr_ratio": 0.1,
            "ema_decay": 0.999,
            "expected_negative_fraction": 0.05,
            "negative_fraction_tolerance": 0.015,
            "seed": 2026112440,
            "num_workers": 4,
        }
    )
    ckpt_subdirs.append("main_full4")
    expected_ckpts.extend(["main_full4/epoch_01.pt", "main_full4/epoch_02.pt", "main_full4/epoch_03.pt", "main_full4/epoch_04.pt"])

    recipe = {
        "name": "l2_magazine_ppv6_real40_2x_full4",
        "base_dir": ".",
        "augment_real_jobs": augment_real_jobs,
        "render_jobs": render_jobs,
        "assemble_jobs": assemble_jobs,
        "stages": stages,
    }
    (payload_dir / "recipe.json").write_text(json.dumps(recipe, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    colab_job = {
        "stage": "l2_magazine_ppv6_real40_2x_full4",
        "session": "mag_ppv6_real40_a100",
        "stage_dir": "..",
        "source_ckpt": "../../l2_selected2105_short_recovery_1000/downloads/short_recovery/step_1000.pt",
        "remote_entrypoint": "-m src.recognition.pipeline",
        "remote_args": ["pipeline", "--config", "payload/recipe.json", "--base-dir", "."],
        "ckpt_subdirs": ckpt_subdirs,
        "bundle_dirs": ["payload", "manifests", "images/magazine_train_real", "images/selected_train_real", "images/negatives"],
        "expected_checkpoints": expected_ckpts,
        "notification_session": "default",
        "gpu": "A100",
        "poll_interval_s": 45,
        "stall_timeout_s": 1800,
        "stop_on_done": True,
        "allocation_retry_delays_s": [60, 180, 300, 600],
        "reuse_existing_bundle": False,
    }
    (payload_dir / "colab_job.json").write_text(json.dumps(colab_job, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    prep_audit = {
        "train_ok_all": len(train_ok_all),
        "excluded_gt512_train": len(excluded_gt512),
        "excluded_ctc_infeas_train": len(excluded_ctc_infeas),
        "quarantined_unsupported_crops": len(quarantined_crops),
        "eligible_train_N": N,
        "main4_epoch_contract": {
            "new_real_2N": new_real_2n,
            "new_real_pct": round(new_real_2n / max(1, total_5n), 4),
            "pos_replay_count": pos_replay_55pct,
            "pos_replay_pct": round(pos_replay_55pct / max(1, total_5n), 4),
            "blank_neg_count": blank_5pct,
            "blank_neg_pct": round(blank_5pct / max(1, total_5n), 4),
            "total_5N": total_5n,
        },
        "new_char_gate": {
            "status": ledger["status"],
            "source_vocab_size": len(src_vocab_obj["char_to_id"]),
            "target_vocab_size": len(target_c2i),
            "added_chars_count": len(added_chars),
            "quarantined_chars_count": len(quarantined_chars),
            "stage_a_required": bool(has_new_chars),
            "stage_ab_prereq_separated_due_to_5N_capacity": bool(has_new_chars),
            "new_char_synth_specs_per_epoch": len(new_char_specs),
        },
        "quarantined_crops_sample": quarantined_crops[:15],
    }
    (prep_dir / "magazine_dataset_recipe_audit.json").write_text(json.dumps(prep_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return prep_audit


if __name__ == "__main__":
    print(json.dumps(prepare_experiment(), indent=2, ensure_ascii=False))
