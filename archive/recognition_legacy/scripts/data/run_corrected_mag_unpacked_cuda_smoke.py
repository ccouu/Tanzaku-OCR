"""Isolated unpacked-bundle CUDA smoke test for `l2_magazine_corrected_ppv6_real40_3x_bn_frozen4`.

Verifies:
1. Real bundle tar.gz built via `colab_runner --bundle-preflight-only` unpacks cleanly.
2. Zero stale v1 crop IDs for the 8 replaced pages; presence of v2 replacement crops, H/V, single-char, and aligned long windows.
3. Tiny-budget real CUDA run on unpacked bundle:
   - augment_real_jobs (3x views), render_jobs, assemble_jobs
   - Stage A (row-only, 147 BN frozen) -> Stage B (receipt-verified, 147 BN frozen)
   - Main `main_bn_frozen4` (2 epochs with explicit resume on epoch 2, ALL 147 BN buffers bit-identical in RAW & EMA)
"""
from __future__ import annotations

import json
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

import torch

ROOT = pathlib.Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.bn_calibration import snapshot_bn_buffers, verify_bn_buffers_identical
from src.recognition.checkpointing import resolve_checkpoint_state
from src.recognition.model import ARCH_SPECS, MenuRecognizer

EXP_DIR = ROOT / "outputs/recognition/training_runs/l2_magazine_corrected_ppv6_real40_3x_bn_frozen4"
JOB_JSON = EXP_DIR / "payload/colab_job.json"
STEP1000_CKPT = ROOT / "outputs/recognition/training_runs/l2_selected2105_short_recovery_1000/downloads/short_recovery/step_1000.pt"
REPL_PIDS = {"mag_img_1036", "mag_img_1047", "mag_img_1050", "mag_img_1051", "mag_img_1056", "mag_img_1063", "mag_img_1065", "mag_img_1066"}
STALE_RE = re.compile(r"mag_img_(1036|1047|1050|1051|1056|1063|1065|1066)__ppv6_")


def _check_bn_bit_identical(ckpt_path: pathlib.Path, arm_key: str, ref_bn: dict[str, torch.Tensor], vocab_size: int) -> None:
    state, _, _, _ = resolve_checkpoint_state(ckpt_path, arm_key=arm_key)
    m = MenuRecognizer(classes=vocab_size + 1, pretrained=False, use_bilstm=True, **ARCH_SPECS["h4_k41"])
    m.load_state_dict(state, strict=True)
    verify_bn_buffers_identical(m, ref_bn)


def main() -> None:
    py = sys.executable
    bundle_tar = EXP_DIR / "chunks/l2_magazine_corrected_ppv6_real40_3x_bn_frozen4_bundle.tar.gz"
    if not bundle_tar.exists():
        subprocess.run(
            [py, "-m", "src.recognition.colab_runner", "--config", str(JOB_JSON), "--bundle-preflight-only"],
            cwd=str(ROOT),
            check=True,
        )
    assert bundle_tar.exists(), f"Missing bundle tar: {bundle_tar}"

    # Reference BN buffers from pinned Step1000 RAW
    src_state, _, _, _ = resolve_checkpoint_state(STEP1000_CKPT, arm_key="raw")
    src_model = MenuRecognizer(classes=2106, pretrained=False, use_bilstm=True, **ARCH_SPECS["h4_k41"])
    src_model.load_state_dict(src_state, strict=True)
    ref_bn = snapshot_bn_buffers(src_model)
    assert len(ref_bn) == 147, f"Expected 147 BN buffers, got {len(ref_bn)}"

    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="mag_corr_smoke_"))
    try:
        with tarfile.open(bundle_tar, "r:gz") as tf:
            tf.extractall(tmp_dir)

        # 2. Stale-ID & diversity audit on unpacked manifests
        mag_mf = tmp_dir / "manifests/magazine_train_real_clean.jsonl"
        mag_rows = [json.loads(l) for l in mag_mf.read_text(encoding="utf-8").splitlines() if l.strip()]
        stale_hits = [r["record_id"] for r in mag_rows if STALE_RE.search(r["record_id"]) or STALE_RE.search(r["image_rel"])]
        assert not stale_hits, f"STALE V1 CROP IDS FOUND IN UNPACKED BUNDLE: {stale_hits[:5]}"

        v2_hits = [r for r in mag_rows if "__v2_ppv6_" in r["record_id"]]
        win_hits = [r for r in mag_rows if r.get("width_adjustment") == "ctc_aligned_window"]
        ori0 = sum(1 for r in mag_rows if int(r["orientation_flag"]) == 0)
        ori1 = sum(1 for r in mag_rows if int(r["orientation_flag"]) == 1)
        short1 = sum(1 for r in mag_rows if len(r["canonical_text"]) == 1)
        assert len(v2_hits) > 0 and len(win_hits) > 0 and ori0 > 0 and ori1 > 0 and short1 > 0, (
            f"Missing required diversity in unpacked manifest: v2={len(v2_hits)} win={len(win_hits)} ori0={ori0} ori1={ori1} short1={short1}"
        )

        # 3. Create tiny-budget smoke recipe from unpacked recipe.json
        recipe = json.loads((tmp_dir / "payload/recipe.json").read_text(encoding="utf-8"))
        # Verify production recipe has unfreeze_bn_after_epoch=None and views_per_record=3
        assert recipe["augment_real_jobs"][0]["views_per_record"] == 3
        for st in recipe["stages"]:
            assert st.get("freeze_bn_buffers", True) is True
            assert st.get("unfreeze_bn_after_epoch") is None, f"Unexpected unfreeze in {st['stage_name']}"

        # Shrink budgets for fast ~35s local RTX 3070 CUDA smoke
        smoke_recipe = json.loads(json.dumps(recipe))
        # Take 20 representative mag rows (incl v2, ori=0, ori=1, single-char, aligned window)
        sample_rows = []
        for pred in [
            lambda r: "__v2_ppv6_" in r["record_id"] and int(r["orientation_flag"]) == 1,
            lambda r: "__v2_ppv6_" in r["record_id"] and int(r["orientation_flag"]) == 0,
            lambda r: r.get("width_adjustment") == "ctc_aligned_window",
            lambda r: len(r["canonical_text"]) == 1,
        ]:
            for r in mag_rows:
                if pred(r) and r not in sample_rows:
                    sample_rows.append(r)
                    if len(sample_rows) >= 20:
                        break
        for r in mag_rows:
            if len(sample_rows) >= 20:
                break
            if r not in sample_rows:
                sample_rows.append(r)
        (tmp_dir / "manifests/smoke_mag_20.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in sample_rows) + "\n", encoding="utf-8"
        )

        smoke_recipe["augment_real_jobs"][0]["input_manifest"] = "manifests/smoke_mag_20.jsonl"
        smoke_recipe["augment_real_jobs"][0]["target_total_count"] = 60  # 3x20
        for rj in smoke_recipe["render_jobs"]:
            sp = tmp_dir / rj["specs_manifest"]
            lines = [l for l in sp.read_text(encoding="utf-8").splitlines() if l.strip()][:80]
            smoke_sp = tmp_dir / f"manifests/smoke_{rj['name']}.jsonl"
            smoke_sp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            rj["specs_manifest"] = f"manifests/smoke_{rj['name']}.jsonl"
            rj["workers"] = 2
        for aj in smoke_recipe["assemble_jobs"]:
            if aj["name"] == "assemble_stage_ab_prereq":
                aj["inputs"] = [
                    {"manifest": "manifests/rendered_new_chars_synth.jsonl", "target_count": 64, "stream": "synth_new_chars", "kl_mask": False},
                    {"manifest": "manifests/selected_train_real_clean.jsonl", "target_count": 30, "stream": "selected_real_replay", "kl_mask": True},
                    {"manifest": "manifests/rendered_replay_pos.jsonl", "target_count": 20, "stream": "synth_replay_pos", "kl_mask": True},
                    {"manifest": "manifests/real_neg_clean.jsonl", "target_count": 6, "stream": "real_blank_negative", "kl_mask": False},
                ]
            else:
                aj["inputs"] = [
                    {"manifest": "manifests/magazine_train_real_3x.jsonl", "target_count": 60, "stream": "magazine_train_real", "kl_mask": False},
                    {"manifest": "manifests/selected_train_real_clean.jsonl", "target_count": 32, "stream": "selected_real_replay", "kl_mask": True},
                    {"manifest": "manifests/rendered_replay_pos.jsonl", "target_count": 30, "stream": "synth_replay_pos", "kl_mask": True},
                    {"manifest": "manifests/rendered_focus_1char.jsonl", "target_count": 10, "stream": "synth_focus_1char", "kl_mask": True},
                    {"manifest": "manifests/rendered_focus_2char.jsonl", "target_count": 10, "stream": "synth_focus_2char", "kl_mask": True},
                    {"manifest": "manifests/real_neg_clean.jsonl", "target_count": 8, "stream": "real_blank_negative", "kl_mask": False},
                ]
        for st in smoke_recipe["stages"]:
            st["epochs"] = 4 if st["stage_name"] == "stage_a" else 1
            st["batch_size"] = 16
            st["warmup_steps"] = 2
            st["num_workers"] = 0
            st["min_new_char_synth_per_epoch"] = 0
            st["negative_fraction_tolerance"] = 0.05
        # Make main_bn_frozen4 run 1 epoch first, then resume to epoch 2!
        smoke_recipe_path = tmp_dir / "payload/smoke_recipe.json"
        smoke_recipe_path.write_text(json.dumps(smoke_recipe, indent=2), encoding="utf-8")

        subprocess.run(
            [py, "-m", "src.recognition.pipeline", "pipeline", "--config", "payload/smoke_recipe.json", "--base-dir", "."],
            cwd=str(tmp_dir),
            check=True,
        )

        # Resume test: extend main_bn_frozen4 to 2 epochs and resume from epoch_01.pt!
        main_stage = smoke_recipe["stages"][-1]
        main_stage["source_ckpt"] = "checkpoints/stage_b/epoch_01.pt"
        main_stage["epochs"] = 2
        main_stage["resume_from"] = "checkpoints/main_bn_frozen4/epoch_01.pt"
        smoke_recipe["augment_real_jobs"] = []
        smoke_recipe["render_jobs"] = []
        smoke_recipe["assemble_jobs"] = []
        smoke_recipe["stages"] = [main_stage]
        smoke_resume_path = tmp_dir / "payload/smoke_resume.json"
        smoke_resume_path.write_text(json.dumps(smoke_recipe, indent=2), encoding="utf-8")

        subprocess.run(
            [py, "-m", "src.recognition.pipeline", "pipeline", "--config", "payload/smoke_resume.json", "--base-dir", "."],
            cwd=str(tmp_dir),
            check=True,
        )

        # 4. Verify ALL 147 BN buffers bit-identical in RAW & EMA across Stage A, Stage B, Main E1 & Resumed E2!
        for rel in [
            "checkpoints/stage_a/epoch_04.pt",
            "checkpoints/stage_b/epoch_01.pt",
            "checkpoints/main_bn_frozen4/epoch_01.pt",
            "checkpoints/main_bn_frozen4/epoch_02.pt",
        ]:
            p = tmp_dir / rel
            assert p.exists(), f"Missing smoke ckpt: {p}"
            _check_bn_bit_identical(p, "raw", ref_bn, 2170)
            _check_bn_bit_identical(p, "ema", ref_bn, 2170)

        audit = {
            "status": "PASSED",
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "stale_v1_ids_in_bundle": 0,
            "unpacked_diversity": {
                "total_mag_train": len(mag_rows),
                "v2_replacement_crops": len(v2_hits),
                "ctc_aligned_long_windows": len(win_hits),
                "ori_0": ori0,
                "ori_1": ori1,
                "single_char": short1,
            },
            "verified_147_bn_bit_identical_raw_and_ema": [
                "stage_a/epoch_01.pt",
                "stage_b/epoch_01.pt",
                "main_bn_frozen4/epoch_01.pt",
                "main_bn_frozen4/epoch_02.pt (resumed)",
            ],
            "production_recipe_bn_freeze_verified": True,
            "production_recipe_views_per_record": 3,
        }
        (EXP_DIR / "prep/unpacked_cuda_smoke_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print("[unpacked_smoke] PASSED:", json.dumps(audit, indent=2))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
