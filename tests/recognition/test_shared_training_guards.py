"""Independent acceptance cases for historically dangerous training inputs."""
import hashlib

from PIL import Image
import pytest
import torch

from src.recognition.losses import compute_masked_canonical_teacher_kl, compute_mixed_ctc_and_blank_nll
from src.recognition.manifest_schema import make_manifest_record, validate_manifest_preflight
from src.recognition.strategies import TrainConfig
from src.recognition.trainer_v2 import _config_signature


def test_preflight_detects_same_size_replaced_image(tmp_path):
    image = tmp_path / "line.png"
    Image.new("RGB", (128, 64), "white").save(image)
    original_hash = hashlib.sha256(image.read_bytes()).hexdigest()
    row = make_manifest_record(
        record_id="replaced", original_text="あ", image_rel="line.png",
        image_sha256=original_hash, physical_width=128, physical_height=64,
        valid_width=80, bucket=128,
    )
    assert validate_manifest_preflight([row], {"あ": 1}, images_root=tmp_path).valid
    Image.new("RGB", (128, 64), "black").save(image)
    report = validate_manifest_preflight([row], {"あ": 1}, images_root=tmp_path)
    assert not report.valid, "Same dimensions do not prove the image content matches the manifest"


@pytest.mark.parametrize("orientation", [0.5, "0", 2, -1])
def test_legacy_orientation_cannot_be_silently_coerced(orientation):
    row = {"id": "legacy", "text": "あ", "orientation_flag": orientation, "valid_width": 64}
    try:
        report = validate_manifest_preflight([row], {"あ": 1}, check_images=False)
    except (ValueError, TypeError):
        return
    assert not report.valid


def test_duplicate_vocab_ids_cannot_pass_preflight():
    row = make_manifest_record(record_id="duplicate-map", original_text="あい", valid_width=64)
    report = validate_manifest_preflight([row], {"あ": 1, "い": 1}, check_images=False)
    assert not report.valid


def test_unverified_legacy_blank_stream_does_not_acquire_verification():
    row = {"id": "background", "text": "", "orientation_flag": 0, "valid_width": 64,
           "is_negative": True, "stream": "real_blank_negative"}
    report = validate_manifest_preflight([row], {"あ": 1}, check_images=False)
    assert not report.valid, "A stream label is not evidence of visual verification"


def test_loss_rejects_lengths_past_physical_logits_including_negatives():
    logits = torch.randn(3, 1, 2, requires_grad=True)
    with pytest.raises((ValueError, RuntimeError)):
        compute_mixed_ctc_and_blank_nll(logits, torch.tensor([4]), [[]], {"あ": 1})


def test_teacher_kl_rejects_reordered_character_ids():
    student = torch.randn(4, 1, 3, requires_grad=True)
    teacher = student.detach().clone()
    with pytest.raises(ValueError):
        compute_masked_canonical_teacher_kl(
            student, teacher, torch.tensor([4]), torch.tensor([True]),
            {"あ": 1, "い": 2}, {"あ": 2, "い": 1},
        )


def test_explicit_zero_infinity_cannot_leave_nan_gradients():
    logits = torch.randn(1, 1, 2, requires_grad=True)
    try:
        loss, stats = compute_mixed_ctc_and_blank_nll(
            logits, torch.tensor([1]), [[1, 1]], {"あ": 1}, zero_infinity=True,
        )
    except ValueError:
        # A strict fail-before-backward policy is also acceptable.
        return
    assert stats["infeasible_pos_count"] == 1
    loss.backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize("field,value", [("source_key", "ema"), ("teacher_key", "ema"), ("use_bf16", False)])
def test_resume_signature_changes_with_state_arm_and_precision(tmp_path, field, value):
    cfg = TrainConfig(
        stage_name="guard", base_dir=tmp_path, source_ckpt=tmp_path / "source.pt",
        out_dir=tmp_path / "out", rendered_manifest=tmp_path / "records.jsonl",
        source_key="raw", teacher_key="raw", use_bf16=True,
    )
    def signature():
        return _config_signature(
            cfg, source_sha256="source", manifest_content_hash="records", vocab_sha256="mapping",
            teacher_sha256="teacher", plan_content_hash=None, num_records=1,
            resolved_source_key=cfg.source_key, resolved_teacher_key=cfg.teacher_key,
            teacher_vocab_sha256="teacher-mapping", batch_strategy_name="bucket",
            sampler_plan_hash="actual-batch-sequence",
        )
    original = signature()
    setattr(cfg, field, value)
    assert signature() != original
