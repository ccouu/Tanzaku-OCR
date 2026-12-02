"""Regression tests for shared BN-frozen -> BN-live phase transition (`unfreeze_bn_after_epoch`) in trainer_v2."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from src.recognition.bn_calibration import snapshot_bn_buffers
from src.recognition.checkpointing import save_atomic_with_sha256, sha256_file
from src.recognition.manifest_schema import SCHEMA_VERSION
from src.recognition.model import ARCH_SPECS, MenuRecognizer
from src.recognition.strategies import BucketEpochBatchStrategy, TrainConfig
from src.recognition.trainer_v2 import run_training


def _make_tiny_training_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    base = tmp_path / "exp"
    img_dir = base / "images" / "tiny"
    payload_dir = base / "payload"
    img_dir.mkdir(parents=True, exist_ok=True)
    payload_dir.mkdir(parents=True, exist_ok=True)

    chars = ["あ", "い", "う", "1", "0", "円"]
    char_to_id = {c: i + 1 for i, c in enumerate(chars)}
    vocab = {"blank_id": 0, "char_to_id": char_to_id, "id_to_char": {str(i + 1): c for i, c in enumerate(chars)}}
    vocab_path = payload_dir / "vocab.json"
    vocab_path.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build a small MenuRecognizer matching h4_k41 architecture
    arch = ARCH_SPECS["h4_k41"]
    model = MenuRecognizer(classes=len(chars) + 1, pretrained=False, use_bilstm=True, **arch)
    src_ckpt = payload_dir / "source_ckpt.pt"
    save_atomic_with_sha256(src_ckpt, {"raw": model.state_dict(), "ema": model.state_dict()})

    rng = np.random.default_rng(20261124)
    recs = []
    texts = ["あい", "う10円", "あいう", "10円", "", "いう"]
    for i, txt in enumerate(texts * 2):
        arr = rng.integers(30, 225, size=(64, 128, 3), dtype=np.uint8)
        p = img_dir / f"s_{i:02d}.png"
        Image.fromarray(arr).save(p)
        is_neg = txt == ""
        recs.append(
            {
                "schema_version": SCHEMA_VERSION,
                "record_id": f"rec_{i:02d}",
                "original_text": txt,
                "canonical_text": txt,
                "image_rel": f"tiny/s_{i:02d}.png",
                "image_sha256": sha256_file(p),
                "native_width": 128,
                "native_height": 64,
                "physical_width": 128,
                "physical_height": 64,
                "valid_width": 128,
                "bucket": 128,
                "orientation_flag": i % 2,
                "split": "train",
                "source": "smoke_fixture",
                "parent_id": f"p_{i:02d}",
                "provider": "magazine_smoke",
                "stream": "blank_neg" if is_neg else ("replay_real" if i % 2 == 0 else "magazine_real"),
                "kl_mask": (not is_neg and i % 2 == 0),
                "is_negative": is_neg,
                "negative_verified": is_neg,
                "negative_verification_source": "unit_fixture" if is_neg else "",
                "render_seed": 20261124 + i,
                "font_name": "",
                "recipe_version": "smoke_v1",
                "width_adjustment": "none",
            }
        )
    man_path = base / "manifests" / "train.jsonl"
    man_path.parent.mkdir(parents=True, exist_ok=True)
    with man_path.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return base, src_ckpt, vocab_path, man_path


def test_frozen_bn_to_live_bn_phase_transition_and_fail_closed_resume(tmp_path: Path) -> None:
    base, src_ckpt, vocab_path, man_path = _make_tiny_training_fixture(tmp_path)
    out_dir = base / "checkpoints" / "main4"

    src_payload = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    init_raw = src_payload["raw"]

    cfg = TrainConfig(
        stage_name="mag_bn_phase_smoke",
        base_dir=base,
        source_ckpt=src_ckpt,
        source_key="raw",
        out_dir=out_dir,
        rendered_manifest=man_path,
        vocab_path=vocab_path,
        arch_name="h4_k41",
        teacher_ckpt=src_ckpt,
        teacher_key="raw",
        teacher_kl_weight=1.0,
        teacher_kl_temperature=2.0,
        freeze_bn_affine=False,
        freeze_bn_buffers=True,
        unfreeze_bn_after_epoch=2,
        module_lrs={
            "encoder": 5e-5,
            "projection": 1e-4,
            "condition": 1e-4,
            "temporal": 1e-4,
            "recurrent": 1e-4,
            "classifier": 2e-4,
        },
        epochs=4,
        batch_size=4,
        warmup_steps=2,
        ema_decay=0.99,
        num_workers=0,
        seed=20261124,
        audit_scope="smoke_override",
        verify_nonzero_cond_grad=False,
    )
    audit = run_training(cfg, batch_strategy=BucketEpochBatchStrategy())
    assert len(audit["epoch_history"]) == 4

    # Epoch 1 & 2: BN running buffers MUST remain bit-identical to initial checkpoint in RAW and EMA
    ep2 = torch.load(out_dir / "epoch_02.pt", map_location="cpu", weights_only=False)
    assert ep2["invariants"]["bn_frozen_phase"] is True
    bn_keys = [k for k in init_raw if k.endswith(("running_mean", "running_var", "num_batches_tracked"))]
    assert len(bn_keys) == 147
    for bk in bn_keys:
        assert torch.equal(ep2["raw"][bk], init_raw[bk]), f"BN buffer {bk} mutated in frozen epoch 2!"
        assert torch.equal(ep2["ema"][bk], init_raw[bk]), f"EMA BN buffer {bk} mutated in frozen epoch 2!"

    # Epoch 3 & 4: BN running buffers MUST intentionally update, stay finite/positive, and EMA copies RAW verbatim!
    ep4 = torch.load(out_dir / "epoch_04.pt", map_location="cpu", weights_only=False)
    assert ep4["invariants"]["bn_frozen_phase"] is False
    live = ep4["invariants"]["bn_live_audit"]
    assert live["bn_buffers_total"] == 147
    assert live["bn_buffers_changed"] > 0
    assert live["bn_nonfinite_count"] == 0
    assert live["bn_degenerate_var_count"] == 0
    assert live["ema_bn_exact_match_raw"] is True
    for bk in bn_keys:
        assert torch.equal(ep4["raw"][bk], ep4["ema"][bk]), f"EMA did not copy live BN buffer {bk} verbatim!"

    # Fail-closed resume: altering unfreeze_bn_after_epoch MUST fail config_signature check!
    bad_cfg = TrainConfig(**{**cfg.__dict__, "resume_ckpt": out_dir / "epoch_02.pt", "unfreeze_bn_after_epoch": 3})
    with pytest.raises((ValueError, RuntimeError)):
        run_training(bad_cfg, batch_strategy=BucketEpochBatchStrategy())

    # Valid resume from epoch_02.pt -> completes epochs 3 & 4 cleanly!
    resumed_out = base / "checkpoints" / "main4_resumed"
    good_resume_cfg = TrainConfig(**{**cfg.__dict__, "out_dir": resumed_out, "resume_ckpt": out_dir / "epoch_02.pt"})
    resumed_audit = run_training(good_resume_cfg, batch_strategy=BucketEpochBatchStrategy())
    assert len(resumed_audit["epoch_history"]) == 4
    ep4_res = torch.load(resumed_out / "epoch_04.pt", map_location="cpu", weights_only=False)
    assert ep4_res["invariants"]["bn_frozen_phase"] is False
    assert ep4_res["invariants"]["bn_live_audit"]["bn_buffers_changed"] > 0


def test_swap_bn_running_buffers_in_memory_preserves_all_parameters_and_affine() -> None:
    from src.recognition.bn_calibration import swap_bn_running_buffers_in_memory

    arch = ARCH_SPECS["h4_k41"]
    m_target = MenuRecognizer(classes=16, pretrained=False, use_bilstm=True, **arch).eval()
    m_donor = MenuRecognizer(classes=16, pretrained=False, use_bilstm=True, **arch).eval()
    with torch.no_grad():
        for p in m_donor.parameters():
            p.add_(0.25)
        for name, mod in m_donor.named_modules():
            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                mod.running_mean.fill_(1.23)
                mod.running_var.fill_(2.34)
                mod.num_batches_tracked.fill_(777)

    pre_params = {k: v.detach().clone() for k, v in m_target.named_parameters()}
    audit = swap_bn_running_buffers_in_memory(m_target, m_donor, expected_bn_modules=49, expected_bn_buffers=147)
    assert audit["bn_modules_swapped"] == 49
    assert audit["bn_buffers_swapped"] == 147
    assert audit["non_bn_tensors_verified_identical"] > 0

    # Every parameter including BN affine weight & bias MUST remain bit-identical to target
    for k, v in m_target.named_parameters():
        assert torch.equal(v.detach(), pre_params[k]), f"Parameter {k} mutated by BN buffer swap!"
    # Every BN running buffer MUST match donor bit-identically
    for name, mod in m_target.named_modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            assert torch.all(mod.running_mean == 1.23)
            assert torch.all(mod.running_var == 2.34)
            assert int(mod.num_batches_tracked.item()) == 777
