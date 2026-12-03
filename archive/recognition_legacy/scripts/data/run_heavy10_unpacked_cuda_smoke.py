"""Isolated unpacked-bundle CUDA smoke test for `l2_magazine_heavy_synth40_replay50_real10_full10`.

Verifies actual bundle tar.gz -> unpack -> heavy rendering (all 4 heavy modes) -> real 10% augment
-> Stage A4 receipt gate -> Stage B -> Main E1 -> Resumed Main E2 -> 147 BN RAW & EMA bit-identity
+ all 6 module groups & BN affine weight updates on local RTX 3070 CUDA.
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

EXP_NAME = "l2_magazine_heavy_synth40_replay50_real10_full10"
EXP_DIR = ROOT / "outputs/recognition/training_runs" / EXP_NAME
JOB_JSON = EXP_DIR / "payload/colab_job.json"
STEP1000_CKPT = ROOT / "outputs/recognition/training_runs/l2_selected2105_short_recovery_1000/downloads/short_recovery/step_1000.pt"
STALE_RE = re.compile(r"mag_img_(1036|1047|1050|1051|1056|1063|1065|1066)__ppv6_")


def _check_bn(ckpt_path: pathlib.Path, arm_key: str, ref_bn: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    st, _, _, _ = resolve_checkpoint_state(ckpt_path, arm_key=arm_key)
    m = MenuRecognizer(classes=2171, pretrained=False, use_bilstm=True, **ARCH_SPECS["h4_k41"])
    m.load_state_dict(st, strict=True)
    verify_bn_buffers_identical(m, ref_bn)
    return st


def main() -> None:
    py = sys.executable
    subprocess.run(
        [py, "-m", "src.recognition.colab_runner", "--config", str(JOB_JSON), "--bundle-preflight-only"],
        cwd=str(ROOT),
        check=True,
    )
    bundle_tar = EXP_DIR / f"chunks/{EXP_NAME}_bundle.tar.gz"
    assert bundle_tar.exists(), f"Missing bundle: {bundle_tar}"

    src_st, _, _, _ = resolve_checkpoint_state(STEP1000_CKPT, arm_key="raw")
    src_m = MenuRecognizer(classes=2106, pretrained=False, use_bilstm=True, **ARCH_SPECS["h4_k41"])
    src_m.load_state_dict(src_st, strict=True)
    ref_bn = snapshot_bn_buffers(src_m)
    assert len(ref_bn) == 147

    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="heavy10_smoke_"))
    try:
        with tarfile.open(bundle_tar, "r:gz") as tf:
            tf.extractall(tmp_dir)

        # Verify zero stale v1 IDs and production quotas
        mag_rows = [json.loads(l) for l in (tmp_dir / "manifests/magazine_train_real_clean.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(mag_rows) == 584
        assert not [r for r in mag_rows if STALE_RE.search(r["record_id"]) or STALE_RE.search(r["image_rel"])]

        recipe = json.loads((tmp_dir / "payload/recipe.json").read_text(encoding="utf-8"))
        main_asm = next(a for a in recipe["assemble_jobs"] if a["name"] == "assemble_main_120k")
        assert sum(i["target_count"] for i in main_asm["inputs"]) == 120000
        for st in recipe["stages"]:
            assert st.get("freeze_bn_buffers", True) is True
            assert st.get("unfreeze_bn_after_epoch") is None

        # Tiny-budget smoke recipe covering ALL 4 heavy modes + real augment + Stage A4 + Stage B + Main E1/E2 resume
        smoke = json.loads(json.dumps(recipe))
        (tmp_dir / "manifests/smoke_mag_16.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in mag_rows[:16]) + "\n", encoding="utf-8"
        )
        smoke["augment_real_jobs"][0]["input_manifest"] = "manifests/smoke_mag_16.jsonl"
        smoke["augment_real_jobs"][0]["target_total_count"] = 32
        smoke["augment_real_jobs"][0]["workers"] = 2

        for rj in smoke["render_jobs"]:
            sp = tmp_dir / rj["specs_manifest"]
            all_lines = [l for l in sp.read_text(encoding="utf-8").splitlines() if l.strip()]
            if rj["name"] == "render_heavy_synth_48k":
                # Pick 16 of each of the 4 heavy modes = 64 specs
                picked = []
                for mode in ("heavy_low_contrast", "heavy_uneven_bg", "heavy_blur", "heavy_combined"):
                    picked.extend([l for l in all_lines if f'"{mode}"' in l][:16])
                lines = picked
            else:
                lines = all_lines[:64]
            sm_p = tmp_dir / f"manifests/smoke_{rj['name']}.jsonl"
            sm_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            rj["specs_manifest"] = f"manifests/smoke_{rj['name']}.jsonl"
            rj["workers"] = 2

        for aj in smoke["assemble_jobs"]:
            if aj["name"] == "assemble_stage_ab_prereq":
                aj["inputs"] = [
                    {"manifest": "manifests/rendered_new_chars_synth.jsonl", "target_count": 48, "stream": "synth_new_chars", "kl_mask": False},
                    {"manifest": "manifests/selected_train_real_clean.jsonl", "target_count": 24, "stream": "selected_real_replay", "kl_mask": True},
                    {"manifest": "manifests/rendered_replay_pos.jsonl", "target_count": 22, "stream": "synth_replay_pos", "kl_mask": True},
                    {"manifest": "manifests/real_neg_clean.jsonl", "target_count": 6, "stream": "real_blank_negative", "kl_mask": False},
                ]
            else:
                aj["inputs"] = [
                    {"manifest": "manifests/selected_train_real_clean.jsonl", "target_count": 24, "stream": "selected_real_replay", "kl_mask": True},
                    {"manifest": "manifests/rendered_replay_pos.jsonl", "target_count": 24, "stream": "synth_replay_pos", "kl_mask": True},
                    {"manifest": "manifests/rendered_focus_1char.jsonl", "target_count": 12, "stream": "synth_focus_1char", "kl_mask": True},
                    {"manifest": "manifests/rendered_focus_2char.jsonl", "target_count": 12, "stream": "synth_focus_2char", "kl_mask": True},
                    {"manifest": "manifests/real_neg_clean.jsonl", "target_count": 8, "stream": "real_blank_negative", "kl_mask": False},
                    {"manifest": "manifests/rendered_heavy_synth_48k.jsonl", "target_count": 64, "stream": "synth_heavy_aug", "kl_mask": False},
                    {"manifest": "manifests/magazine_train_real_12k.jsonl", "target_count": 16, "stream": "magazine_train_real", "kl_mask": False},
                ]

        for st in smoke["stages"]:
            st["epochs"] = 4 if st["stage_name"] == "stage_a" else 1
            st["batch_size"] = 16
            st["warmup_steps"] = 2
            st["num_workers"] = 0
            st["min_new_char_synth_per_epoch"] = 0
            st["negative_fraction_tolerance"] = 0.05

        (tmp_dir / "payload/smoke_recipe.json").write_text(json.dumps(smoke, indent=2), encoding="utf-8")
        subprocess.run(
            [py, "-m", "src.recognition.pipeline", "pipeline", "--config", "payload/smoke_recipe.json", "--base-dir", "."],
            cwd=str(tmp_dir),
            check=True,
        )

        # Resume test on main_heavy_full10 epoch 1 -> epoch 2
        main_st = smoke["stages"][-1]
        main_st["source_ckpt"] = "checkpoints/stage_b/epoch_01.pt"
        main_st["epochs"] = 2
        main_st["resume_from"] = "checkpoints/main_heavy_full10/epoch_01.pt"
        smoke["augment_real_jobs"] = []
        smoke["render_jobs"] = []
        smoke["assemble_jobs"] = []
        smoke["stages"] = [main_st]
        (tmp_dir / "payload/smoke_resume.json").write_text(json.dumps(smoke, indent=2), encoding="utf-8")
        subprocess.run(
            [py, "-m", "src.recognition.pipeline", "pipeline", "--config", "payload/smoke_resume.json", "--base-dir", "."],
            cwd=str(tmp_dir),
            check=True,
        )

        # Verify 147 BN bit-identical in RAW & EMA across Stage A4, Stage B1, Main E1, Resumed Main E2
        st_b1 = _check_bn(tmp_dir / "checkpoints/stage_b/epoch_01.pt", "raw", ref_bn)
        _check_bn(tmp_dir / "checkpoints/stage_b/epoch_01.pt", "ema", ref_bn)
        _check_bn(tmp_dir / "checkpoints/stage_a/epoch_04.pt", "raw", ref_bn)
        _check_bn(tmp_dir / "checkpoints/stage_a/epoch_04.pt", "ema", ref_bn)
        _check_bn(tmp_dir / "checkpoints/main_heavy_full10/epoch_01.pt", "raw", ref_bn)
        _check_bn(tmp_dir / "checkpoints/main_heavy_full10/epoch_01.pt", "ema", ref_bn)
        st_m2 = _check_bn(tmp_dir / "checkpoints/main_heavy_full10/epoch_02.pt", "raw", ref_bn)
        _check_bn(tmp_dir / "checkpoints/main_heavy_full10/epoch_02.pt", "ema", ref_bn)

        # Verify all 6 module groups + BN affine updated between Stage B1 and Resumed Main E2
        changed_groups = {}
        for grp in ("encoder", "projection", "condition", "temporal", "recurrent", "classifier"):
            changed_groups[grp] = any(
                not torch.equal(st_b1[k], st_m2[k])
                for k in st_m2
                if k.startswith(grp) and "running_" not in k and "num_batches_tracked" not in k
            )
        bn_affine_changed = any(
            not torch.equal(st_b1[k], st_m2[k])
            for k in st_m2
            if ("bn" in k.lower() or "norm" in k.lower()) and (k.endswith(".weight") or k.endswith(".bias"))
        )
        assert all(changed_groups.values()), f"Some module groups did not update: {changed_groups}"
        assert bn_affine_changed, "BN affine did not update!"

        audit = {
            "status": "PASSED",
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "stale_v1_ids": 0,
            "all_6_module_groups_updated": changed_groups,
            "bn_affine_updated": bn_affine_changed,
            "bn147_bit_identical_raw_and_ema": ["stage_a/epoch_04.pt", "stage_b/epoch_01.pt", "main_heavy_full10/epoch_01.pt", "main_heavy_full10/epoch_02.pt (resumed)"],
            "production_120k_quotas_verified": True,
        }
        (EXP_DIR / "prep/unpacked_cuda_smoke_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print("[heavy10_smoke] PASSED:", json.dumps(audit, indent=2))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
