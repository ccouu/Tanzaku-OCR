"""Comprehensive regression, integration, and unpacked-bundle tests for the unified render/train pipeline."""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tarfile

from PIL import Image
import pytest
import torch

from src.recognition.bn_calibration import freeze_all_bn_eval, snapshot_bn_buffers
from src.recognition.checkpointing import resolve_checkpoint_state, save_atomic_with_sha256
from src.recognition.ema import FrozenAwareEMA, export_canonical_model_state
from src.recognition.losses import (
    compute_masked_canonical_teacher_kl,
    compute_mixed_ctc_and_blank_nll,
)
from src.recognition.manifest_schema import (
    SCHEMA_VERSION,
    ctc_min_frames,
    make_manifest_record,
    model_output_frames,
    validate_manifest_preflight,
    write_manifest_records,
)
from src.recognition.model import ARCH_SPECS, MenuRecognizer
from src.recognition.optimization import snapshot_frozen_params
from src.recognition.partial_classifier import SelectedCTCRows
from src.recognition.render.unified_renderer import RendererConfig, render_specs
from src.recognition.strategies import TrainConfig, audit_epoch_coverage, preset_module_policy
from src.recognition.trainer_v2 import run_training
from src.recognition.vocabulary import ExtendedCTCHead

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_FONT_CANDIDATES = (
    REPO_ROOT / "outputs/recognition/training_runs/l2_1901_digits4_real40_1000/payload/fonts/train/SawarabiGothic-Regular.ttf",
    Path("C:/Windows/Fonts/meiryo.ttc"),
    Path("C:/Windows/Fonts/msgothic.ttc"),
)


def _get_test_font() -> Path:
    for p in TEST_FONT_CANDIDATES:
        if p.is_file():
            return p
    pytest.skip("No Japanese TrueType font available locally for rendering test")


def _make_h4_model(classes: int) -> MenuRecognizer:
    spec = ARCH_SPECS["h4_k41"]
    return MenuRecognizer(
        classes=classes,
        pretrained=False,
        temporal=True,
        orientation=True,
        temporal_norm="batch",
        use_bilstm=True,
        height_pool=spec["height_pool"],
        stage_strides=spec["stage_strides"],
        expected_h=spec["expected_h"],
        bilstm_layers=spec["bilstm_layers"],
    )


def test_long_run_frozen_aware_ema_bn_backbone_and_selected_rows_exact():
    """Reproduce the Stage A EMA bug and prove FrozenAwareEMA keeps 147 BN + frozen params + old rows bit-identical over 500 steps."""
    m = _make_h4_model(classes=12)
    m.classifier = ExtendedCTCHead(m.classifier, extra=4, initialization="below_blank", blank_margin=8.0)
    freeze_all_bn_eval(m)
    bn_snap = snapshot_bn_buffers(m)
    assert len(bn_snap) == 147

    for p in m.parameters():
        p.requires_grad_(False)
    for p in m.classifier.new.parameters():
        p.requires_grad_(True)

    frozen_snap = snapshot_frozen_params(m)
    old_w_snap = m.classifier.old.weight.detach().cpu().clone()
    old_b_snap = m.classifier.old.bias.detach().cpu().clone()
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}

    ema = FrozenAwareEMA(m, decay=0.999, trainable_param_names=trainable)
    for _ in range(500):
        with torch.no_grad():
            m.classifier.new.weight.add_(0.002)
            m.classifier.new.bias.add_(0.001)
        ema.update(m)

    inv = ema.verify_invariants(
        m,
        bn_baseline=bn_snap,
        frozen_param_baseline=frozen_snap,
        frozen_canonical_rows={
            "classifier.weight": (slice(0, 12), old_w_snap),
            "classifier.bias": (slice(0, 12), old_b_snap),
        },
    )
    assert inv["bn_buffers_exact"] == 147
    assert inv["frozen_params_exact"] == len(frozen_snap)
    assert inv["frozen_row_slices_exact"] == 2

    # Inject a deliberate 1-ULP BN drift into EMA and verify verify_invariants aborts!
    first_bn_key = next(k for k, v in bn_snap.items() if v.is_floating_point())
    ema.shadow[first_bn_key].add_(1e-5)
    with pytest.raises(RuntimeError, match="EMA BN buffer drifted"):
        ema.verify_invariants(m, bn_baseline=bn_snap)

    # Also test SelectedCTCRows canonical export + frozen prefix identity
    m2 = _make_h4_model(classes=16)
    m2.classifier = SelectedCTCRows(m2.classifier, [12, 13, 14, 15])
    freeze_all_bn_eval(m2)
    bn_snap2 = snapshot_bn_buffers(m2)
    for p in m2.parameters():
        p.requires_grad_(False)
    for p in m2.classifier.rows.parameters():
        p.requires_grad_(True)
    ema2 = FrozenAwareEMA(m2, decay=0.999)
    with torch.no_grad():
        m2.classifier.rows.weight.add_(0.05)
    ema2.update(m2)
    canon_ema = ema2.export_canonical(m2)
    assert canon_ema["classifier.weight"].shape[0] == 16
    assert torch.equal(canon_ema["classifier.weight"][:12], m2.classifier.base.weight[:12].cpu())
    ema2.verify_invariants(m2, bn_baseline=bn_snap2)


def test_unified_renderer_narrow_repeats_arbitrary_ids_parallel_and_cache(tmp_path: Path):
    """Verify narrow/repeated punctuation & numerals H/V, arbitrary string IDs, serial==parallel, and cache validation."""
    font_src = _get_test_font()
    fonts_dir = tmp_path / "fonts"
    fonts_dir.mkdir()
    shutil.copy2(font_src, fonts_dir / font_src.name)

    specs = [
        {"record_id": "retty:100001/line#01_quote", "original_text": '""', "orientation_flag": 0, "stream": "synth_newchar"},
        {"record_id": "retty:100001/line#02_star_v", "original_text": "**", "orientation_flag": 1, "stream": "synth_newchar"},
        {"record_id": "retty:100001/line#03_gt", "original_text": ">>>", "orientation_flag": 0, "stream": "synth_newchar"},
        {"record_id": "retty:100001/line#04_digits", "original_text": "1111", "orientation_flag": 1, "stream": "synth_old_replay"},
        {"record_id": "retty:100001/line#05_neg_h", "original_text": "", "orientation_flag": 0, "is_negative": True, "stream": "proc_blank_negative"},
        {"record_id": "retty:100001/line#06_neg_v", "original_text": "", "orientation_flag": 1, "is_negative": True, "stream": "proc_blank_negative"},
    ]
    cfg = RendererConfig(base_seed=12345, enforce_ctc_min_width=True, ctc_safety_frames=1, reuse_cached=True)

    out_serial = tmp_path / "img_serial"
    recs_s, audit_s = render_specs(
        specs, fonts_dir=fonts_dir, out_images_dir=out_serial, rel_prefix="img_serial", config=cfg, workers=1
    )
    out_parallel = tmp_path / "img_parallel"
    recs_p, _ = render_specs(
        specs, fonts_dir=fonts_dir, out_images_dir=out_parallel, rel_prefix="img_parallel", config=cfg, workers=2
    )

    assert len(recs_s) == len(specs)
    assert audit_s["negative_count"] == 2
    assert audit_s["positive_count"] == 4
    for rs, rp in zip(recs_s, recs_p):
        assert rs["record_id"] == rp["record_id"]
        assert rs["image_sha256"] == rp["image_sha256"]
        assert rs["valid_width"] == rp["valid_width"]
        assert rs["physical_height"] == 64
        if not rs["is_negative"]:
            assert model_output_frames(rs["valid_width"], 4) >= ctc_min_frames(rs["canonical_text"])

    # Content-keyed cache validation:
    # (a) same-size corrupted PNG must fail SHA-256 receipt check!
    first_img = out_serial / Path(recs_s[0]["image_rel"]).name
    with Image.open(first_img) as orig_im:
        orig_sz = orig_im.size
    Image.new("RGB", orig_sz, (123, 45, 67)).save(first_img)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        render_specs(specs[:1], fonts_dir=fonts_dir, out_images_dir=out_serial, rel_prefix="img_serial", config=cfg, workers=1)

    # (b) unsupported RendererConfig geometry fails fast
    with pytest.raises(ValueError, match="target_height=64"):
        RendererConfig(target_height=48)

    # (c) whitespace-only positive spec fails fast centrally before rendering
    with pytest.raises(ValueError, match="whitespace-only"):
        render_specs(
            [{"record_id": "ws_pos", "original_text": " ", "orientation_flag": 0}],
            fonts_dir=fonts_dir,
            out_images_dir=out_serial,
            rel_prefix="img_serial",
            config=cfg,
            workers=1,
        )


def test_preflight_catches_oov_orientation_width_mismatch_and_invalid_negatives(tmp_path: Path):
    """Central preflight must catch OOV, orientation, image/valid_width mismatch, unverified neg, and infeasible CTC."""
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    Image.new("RGB", (128, 64), (255, 255, 255)).save(images_dir / "ok.png")
    Image.new("RGB", (16, 64), (255, 255, 255)).save(images_dir / "narrow.png")
    c2i = {"あ": 1, "い": 2, "(": 3, ")": 4, "（": 5, "）": 6}

    bad_records = [
        # OOV char
        make_manifest_record(record_id="bad_oov", original_text="あ漢", image_rel="ok.png", physical_width=128, physical_height=64, valid_width=64, bucket=128, orientation_flag=0),
        # Invalid orientation (float 0.5 must NOT be silently cast to 0!)
        make_manifest_record(record_id="bad_ori_float", original_text="あ", image_rel="ok.png", physical_width=128, physical_height=64, valid_width=64, bucket=128, orientation_flag=0.5),
        # Duplicate record_id
        make_manifest_record(record_id="bad_oov", original_text="あ", image_rel="ok.png", physical_width=128, physical_height=64, valid_width=64, bucket=128, orientation_flag=0),
        # valid_width > actual physical_width (128)
        make_manifest_record(record_id="bad_vw", original_text="あ", image_rel="ok.png", physical_width=128, physical_height=64, valid_width=200, bucket=128, orientation_flag=0),
        # Insufficient valid_T for repeated chars ("あああ" -> min_ctc=5, narrow valid_width=16 -> valid_T=4 < 5)
        make_manifest_record(record_id="bad_ctc", original_text="あああ", image_rel="narrow.png", physical_width=16, physical_height=64, valid_width=16, bucket=16, orientation_flag=0),
        # Unverified negative + kl_mask=True
        make_manifest_record(record_id="bad_neg", original_text="", image_rel="ok.png", physical_width=128, physical_height=64, valid_width=64, bucket=128, orientation_flag=0, is_negative=True, negative_verified=False),
        # Corrupt image_sha256
        make_manifest_record(record_id="bad_sha", original_text="あ", image_rel="ok.png", image_sha256="0" * 64, physical_width=128, physical_height=64, valid_width=64, bucket=128, orientation_flag=0),
    ]
    bad_records[-2]["kl_mask"] = True  # force illegal negative KL

    rep = validate_manifest_preflight(bad_records, c2i, images_root=images_dir, check_images=True, raise_on_error=False)
    assert rep.valid is False
    assert rep.evidence_type == "measured_image_dimensions"
    assert rep.error_counts["oov_character"] == 1
    assert rep.error_counts["invalid_orientation_flag"] == 1
    assert rep.error_counts["duplicate_record_id"] == 1
    assert rep.error_counts["valid_width_exceeds_physical"] == 1
    assert rep.error_counts["ctc_insufficient_valid_T"] == 1
    assert rep.error_counts["unverified_negative_record"] == 1
    assert rep.error_counts["negative_kl_mask_true"] == 1
    assert rep.error_counts["image_sha256_mismatch"] == 1

    # Legacy stream-name-only negative without explicit verification MUST fail preflight
    legacy_unverified_neg = [{"record_id": "leg_neg", "text": "", "is_negative": True, "stream": "real_blank_negative", "image_rel": "ok.png", "valid_width": 64, "bucket": 128}]
    rep_leg = validate_manifest_preflight(legacy_unverified_neg, c2i, images_root=images_dir, check_images=True, raise_on_error=False)
    assert rep_leg.error_counts["unverified_negative_record"] == 1

    # Non-contiguous vocab IDs must fail preflight
    rep_gap = validate_manifest_preflight([], {"あ": 1, "い": 3}, check_images=False, raise_on_error=False)
    assert rep_gap.error_counts["non_contiguous_vocab_ids"] == 1

    with pytest.raises(ValueError, match="Manifest preflight failed"):
        validate_manifest_preflight(bad_records, c2i, images_root=images_dir, check_images=True, raise_on_error=True)


def test_mixed_all_empty_ctc_infeasible_and_expanded_alias_teacher_kl():
    """Test positive+negative mixed, all-empty, infeasible CTC strict vs zero_infinity, and expanded alias-safe teacher KL."""
    c2i_old = {"あ": 1, "い": 2, "(": 3, ")": 4, "（": 5, "）": 6}
    c2i_new = {**c2i_old, "x": 7, "é": 8}

    # 1. All-empty negative batch: finite forward + backward
    logits = torch.randn(16, 2, 9, requires_grad=True)
    in_lens = torch.tensor([12, 8], dtype=torch.long)
    loss_empty, stats_empty = compute_mixed_ctc_and_blank_nll(logits, in_lens, [[], []], c2i_new, blank_nll_weight=1.0)
    assert torch.isfinite(loss_empty)
    assert stats_empty["pos_count"] == 0 and stats_empty["neg_count"] == 2
    loss_empty.backward()
    assert torch.isfinite(logits.grad).all()

    # 2. Mixed batch with canonical parenthesis target + empty negative
    logits2 = torch.randn(16, 2, 9, requires_grad=True)
    loss_mix, stats_mix = compute_mixed_ctc_and_blank_nll(logits2, in_lens, [[1, 3, 2, 4], []], c2i_new)
    assert torch.isfinite(loss_mix)
    assert stats_mix["pos_count"] == 1 and stats_mix["neg_count"] == 1
    loss_mix.backward()
    assert torch.isfinite(logits2.grad).all()

    # 3. Infeasible CTC (valid_T=3 < min_ctc("ああ")=3? Wait: "あああ" -> min_ctc=5 > 3): strict raises!
    logits3 = torch.randn(8, 1, 9, requires_grad=True)
    with pytest.raises(ValueError, match="Structurally infeasible CTC"):
        compute_mixed_ctc_and_blank_nll(logits3, torch.tensor([3]), [[1, 1, 1]], c2i_new, zero_infinity=False, strict_finite=True)

    # With zero_infinity=True, reports infeasible_pos_count=1 and zeroed_pos_count=1 honestly AND backward gradients stay FINITE!
    loss_zi, stats_zi = compute_mixed_ctc_and_blank_nll(logits3, torch.tensor([3]), [[1, 1, 1]], c2i_new, zero_infinity=True, strict_finite=True)
    assert torch.isfinite(loss_zi)
    assert stats_zi["infeasible_pos_count"] == 1 and stats_zi["zeroed_pos_count"] == 1
    loss_zi.backward()
    assert torch.isfinite(logits3.grad).all()

    # input_lengths > T must raise in BOTH supervised loss and KL!
    with pytest.raises(ValueError, match="1 <= len <= T"):
        compute_mixed_ctc_and_blank_nll(torch.randn(8, 1, 9), torch.tensor([12]), [[]], c2i_new)
    with pytest.raises(ValueError, match="1 <= len <= T"):
        compute_masked_canonical_teacher_kl(torch.randn(8, 1, 9), torch.randn(8, 1, 7), torch.tensor([12]), torch.tensor([True]), c2i_new, c2i_old)

    # Partial parenthesis pair (only open paren pair) works consistently
    c2i_partial = {"あ": 1, "(": 2, "（": 3}
    l_part = torch.randn(8, 1, 4, requires_grad=True)
    loss_p, _ = compute_mixed_ctc_and_blank_nll(l_part, torch.tensor([8]), [[1, 2]], c2i_partial)
    loss_p.backward()
    assert torch.isfinite(l_part.grad).all()

    # Non-prefix remapped teacher vocab must raise in KL!
    c2i_bad_teacher = {"あ": 2, "い": 1, "(": 3, ")": 4, "（": 5, "）": 6}
    with pytest.raises(ValueError, match="append-only prefix"):
        compute_masked_canonical_teacher_kl(torch.randn(8, 1, 9), torch.randn(8, 1, 7), torch.tensor([8]), torch.tensor([True]), c2i_new, c2i_bad_teacher)

    # Appending a missing ASCII/wide paren counterpart changes folded column alignment -> must fail-closed!
    c2i_t_wide_only = {"（": 1, "x": 2}
    c2i_s_adds_ascii = {"（": 1, "x": 2, "(": 3}
    with pytest.raises(ValueError, match="column prefix alignment"):
        compute_masked_canonical_teacher_kl(
            torch.randn(8, 1, 4), torch.randn(8, 1, 3), torch.tensor([8]), torch.tensor([True]), c2i_s_adds_ascii, c2i_t_wide_only
        )

    # 4. Expanded teacher KL: teacher has 7 classes, student has 9 classes with nonzero mass on new classes 7..8
    s_logits = torch.zeros(10, 2, 9, requires_grad=True)
    with torch.no_grad():
        s_logits[:, :, 7:] = 2.0  # strong false mass on new tokens!
    t_logits = torch.randn(10, 2, 7)
    kl_mask = torch.tensor([True, False], dtype=torch.bool)
    kl_loss, kl_stats = compute_masked_canonical_teacher_kl(
        s_logits, t_logits, torch.tensor([8, 6]), kl_mask, c2i_new, c2i_old, temperature=2.0
    )
    assert torch.isfinite(kl_loss) and kl_loss.item() > 0.0
    assert kl_stats["kl_sample_count"] == 1 and kl_stats["kl_valid_frames"] == 8
    kl_loss.backward()
    assert torch.isfinite(s_logits.grad).all()
    # Student MUST receive nonzero gradient pushing down false mass on new tokens 7..8!
    assert s_logits.grad[:8, 0, 7:].abs().sum().item() > 0.0
    # Unmasked sample 1 and padded frames 8..9 must have exact 0 gradient
    assert s_logits.grad[:, 1, :].abs().sum().item() == 0.0
    assert s_logits.grad[8:, 0, :].abs().sum().item() == 0.0

    # 5. All-False kl_mask must produce finite 0 loss and finite 0 grad (no 0*-inf NaN)
    s_logits2 = torch.randn(10, 2, 9, requires_grad=True)
    kl0, kl0_stats = compute_masked_canonical_teacher_kl(
        s_logits2, t_logits, torch.tensor([8, 6]), torch.tensor([False, False]), c2i_new, c2i_old
    )
    assert torch.isfinite(kl0) and kl0.item() == 0.0 and kl0_stats["kl_valid_frames"] == 0
    kl0.backward()
    assert torch.isfinite(s_logits2.grad).all()


def test_coverage_and_negative_quota_enforcement():
    """audit_epoch_coverage enforces 5% negative quota and char floors under full scope."""
    recs = [
        make_manifest_record(record_id=f"p{i}", original_text="あx", stream="synth_newchar")
        for i in range(19)
    ] + [
        make_manifest_record(record_id="n0", original_text="", is_negative=True, negative_verified=True, stream="proc_blank_negative")
    ]
    rep = audit_epoch_coverage(
        recs,
        coverage_floors={"new": {"chars": ["x"], "min_per_epoch": 10, "stream_filter": "synth_newchar"}},
        expected_negative_fraction=0.05,
        negative_fraction_tolerance=0.01,
        audit_scope="full",
        raise_on_violation=True,
    )
    assert rep["passed"] is True and rep["negative_fraction"] == 0.05

    # Dropping negatives violates full quota
    with pytest.raises(ValueError, match="negative_fraction"):
        audit_epoch_coverage(recs[:-1], expected_negative_fraction=0.05, audit_scope="full", raise_on_violation=True)

    # Smoke override explicitly labels scope without false full-coverage claim
    rep_smk = audit_epoch_coverage(recs[:-1], expected_negative_fraction=0.05, audit_scope="smoke_override", raise_on_violation=True)
    assert rep_smk["audit_scope"] == "smoke_override"


def _build_small_two_stage_fixture(tmp_path: Path):
    font_src = _get_test_font()
    fonts_dir = tmp_path / "payload/fonts/train"
    fonts_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(font_src, fonts_dir / font_src.name)

    parent_vocab = {"char_to_id": {"あ": 1, "い": 2, "う": 3, "(": 4, ")": 5, "（": 6, "）": 7}}
    target_vocab = {"char_to_id": {**parent_vocab["char_to_id"], "x": 8, "*": 9, '"': 10}}
    pv_path = tmp_path / "payload/parent_vocab.json"
    tv_path = tmp_path / "payload/target_vocab.json"
    pv_path.write_text(json.dumps(parent_vocab, ensure_ascii=False), encoding="utf-8")
    tv_path.write_text(json.dumps(target_vocab, ensure_ascii=False), encoding="utf-8")

    # Save real h4_k41 parent checkpoint (8 outputs)
    torch.manual_seed(7)
    parent_m = _make_h4_model(classes=8)
    parent_ckpt = tmp_path / "payload/parent.pt"
    parent_sha = save_atomic_with_sha256(parent_ckpt, {"raw": parent_m.state_dict(), "ema": parent_m.state_dict()})

    # Render small positive (both H/V, repeated chars) + verified negative specs
    specs = [
        {"record_id": "s_pos_h_1", "original_text": "あx*", "orientation_flag": 0, "stream": "synth_newchar", "kl_mask": False},
        {"record_id": "s_pos_v_1", "original_text": "い**", "orientation_flag": 1, "stream": "synth_newchar", "kl_mask": False},
        {"record_id": "s_old_h_1", "original_text": "あ(い)", "orientation_flag": 0, "stream": "old_yolo", "kl_mask": True},
        {"record_id": "s_old_v_1", "original_text": "うう", "orientation_flag": 1, "stream": "old_yolo", "kl_mask": True},
        {"record_id": "s_neg_h_1", "original_text": "", "orientation_flag": 0, "is_negative": True, "stream": "proc_blank_negative"},
        {"record_id": "s_neg_v_1", "original_text": "", "orientation_flag": 1, "is_negative": True, "stream": "proc_blank_negative"},
    ]
    manifest_p = tmp_path / "manifests/train_rendered.jsonl"
    recs, _ = render_specs(
        specs,
        fonts_dir=fonts_dir,
        out_images_dir=tmp_path / "images/rendered",
        rel_prefix="rendered",
        vocab_chars=list(target_vocab["char_to_id"].keys()),
        config=RendererConfig(base_seed=20261122),
        workers=1,
        manifest_out_path=manifest_p,
    )
    return pv_path, tv_path, parent_ckpt, parent_sha, manifest_p, recs


def test_real_h4_k41_stage_a_to_b_and_exact_resume_with_same_count_manifest_rejection(tmp_path: Path):
    """Short real h4_k41 A->B integration + exact uninterrupted vs resumed bit-identity + same-length manifest rejection."""
    pv_path, tv_path, parent_ckpt, parent_sha, manifest_p, recs = _build_small_two_stage_fixture(tmp_path)

    # 1. Stage A (new_rows_only, 2 epochs uninterrupted vs interrupted after ep1 + resumed)
    out_a_full = tmp_path / "out_a_full"
    cfg_a = TrainConfig(
        stage_name="stage_a_test",
        base_dir=tmp_path,
        source_ckpt=parent_ckpt,
        source_key="raw",
        expected_source_sha=parent_sha,
        source_vocab_path=pv_path,
        vocab_path=tv_path,
        teacher_ckpt=parent_ckpt,
        teacher_key="raw",
        teacher_vocab_path=pv_path,
        out_dir=out_a_full,
        rendered_manifest=manifest_p,
        arch_name="h4_k41",
        row_policy="new_rows_only",
        module_lrs={"classifier": 1e-3},
        weight_decay=0.01,
        weight_decay_policy="exclude_norm_bias",
        grad_clip_norm=1.0,
        ema_decay=0.999,
        epochs=2,
        batch_size=3,
        warmup_steps=1,
        num_workers=0,
        use_bf16=False,
        audit_scope="smoke_override",
        seed=42,
    )
    audit_a_full = run_training(cfg_a)
    assert audit_a_full["bn_buffer_count"] == 147
    assert audit_a_full["invariants"]["raw_and_ema_verified"] is True

    # Resume Stage A from epoch_01.pt -> epoch_02.pt must be bit-identical (RAW, EMA, optimizer, loss, RNG)
    out_a_res = tmp_path / "out_a_res"
    out_a_res.mkdir()
    ep1_copy = out_a_res / "epoch_01.pt"
    ep1_copy.write_bytes((out_a_full / "epoch_01.pt").read_bytes())
    cfg_a_res = TrainConfig(**{**cfg_a.__dict__, "out_dir": out_a_res, "resume_ckpt": ep1_copy})
    run_training(cfg_a_res)

    ck_full = torch.load(out_a_full / "epoch_02.pt", map_location="cpu", weights_only=False)
    ck_res = torch.load(out_a_res / "epoch_02.pt", map_location="cpu", weights_only=False)
    assert ck_full["step"] == ck_res["step"]
    assert ck_full["epoch_avg_loss"] == ck_res["epoch_avg_loss"]
    assert ck_full["epoch_metrics"] == ck_res["epoch_metrics"]
    assert ck_full["raw"]["classifier.weight"].shape[0] == 11  # canonical fused export!
    for k in ck_full["raw"]:
        assert torch.equal(ck_full["raw"][k], ck_res["raw"][k]), f"Stage A RAW mismatch on {k}"
        assert torch.equal(ck_full["ema"][k], ck_res["ema"][k]), f"Stage A EMA mismatch on {k}"
    # Verify next RNG sample matches after restoring both checkpoints' RNG state
    random.setstate(ck_full["rng_state"]["python"])
    r_full = random.random()
    random.setstate(ck_res["rng_state"]["python"])
    r_res = random.random()
    assert r_full == r_res

    # 2. SAME-COUNT DIFFERENT-MANIFEST rejection on resume!
    mutated_recs = [dict(r) for r in recs]
    mutated_recs[0]["canonical_text"] = "いx*"  # same count (6), different label!
    mutated_manifest = tmp_path / "manifests/mutated_same_count.jsonl"
    write_manifest_records(mutated_manifest, mutated_recs)
    cfg_a_bad_resume = TrainConfig(
        **{**cfg_a.__dict__, "out_dir": tmp_path / "out_a_bad", "rendered_manifest": mutated_manifest, "resume_ckpt": ep1_copy}
    )
    with pytest.raises(ValueError, match="config_signature mismatch"):
        run_training(cfg_a_bad_resume)

    # 3. Verify canonical Stage A checkpoint loads cleanly into plain MenuRecognizer(10) AND chains into Stage B!
    sa_ckpt_p = out_a_full / "epoch_02.pt"
    sa_state, _, sa_sha, _ = resolve_checkpoint_state(sa_ckpt_p, arm_key="raw")
    plain_m = _make_h4_model(classes=11)
    plain_m.load_state_dict(sa_state, strict=True)

    out_b = tmp_path / "out_b"
    pol_b = preset_module_policy("two_stage_b2_full")
    cfg_b = TrainConfig(
        stage_name="stage_b_test",
        base_dir=tmp_path,
        source_ckpt=sa_ckpt_p,
        source_key="raw",
        expected_source_sha=sa_sha,
        vocab_path=tv_path,
        teacher_ckpt=sa_ckpt_p,
        teacher_key="raw",
        teacher_vocab_path=tv_path,
        out_dir=out_b,
        rendered_manifest=manifest_p,
        arch_name="h4_k41",
        row_policy="all",
        module_lrs=pol_b["module_lrs"],
        weight_decay=0.01,
        weight_decay_policy="exclude_norm_bias",
        grad_clip_norm=1.0,
        ema_decay=0.999,
        epochs=1,
        batch_size=3,
        warmup_steps=1,
        num_workers=0,
        use_bf16=False,
        audit_scope="smoke_override",
        seed=99,
    )
    audit_b = run_training(cfg_b)
    assert audit_b["bn_buffer_count"] == 147
    assert audit_b["invariants"]["raw_and_ema_verified"] is True
    assert audit_b["epoch_history"][0]["orientations"] == {"0": 3, "1": 3}
    assert audit_b["epoch_history"][0]["neg_samples"] == 2


def test_exact_packaged_bundle_unpacked_subprocess_smoke(tmp_path: Path):
    """Package tar.gz via shared colab_runner.make_bundle_tar, validate --help via validate_bundle_imports, then run unpacked render->assemble->A->B pipeline + fail-fast."""
    from src.recognition.colab_runner import make_bundle_tar, validate_bundle_imports

    stage_src = tmp_path / "stage_src"
    pv_path, tv_path, parent_ckpt, parent_sha, _, _ = _build_small_two_stage_fixture(stage_src)

    # Prepare declarative specs + recipe inside stage_src
    specs_a = [
        {"record_id": "ba_01", "original_text": '""', "orientation_flag": 0, "stream": "synth_newchar", "kl_mask": False},
        {"record_id": "ba_02", "original_text": "あい", "orientation_flag": 1, "stream": "old_yolo", "kl_mask": True},
        {"record_id": "ba_03", "original_text": "", "orientation_flag": 0, "is_negative": True, "stream": "proc_blank_negative"},
    ]
    specs_p = stage_src / "payload/specs_a.jsonl"
    specs_p.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in specs_a) + "\n", encoding="utf-8")

    recipe = {
        "name": "bundle_smoke_a_to_b",
        "render_jobs": [
            {
                "name": "render_a",
                "specs_manifest": "payload/specs_a.jsonl",
                "fonts_dir": "payload/fonts/train",
                "out_images_dir": "images/synth_a",
                "rel_prefix": "synth_a",
                "vocab_path": "payload/target_vocab.json",
                "out_manifest": "manifests/rendered_a.jsonl",
                "out_audit": "manifests/render_a_audit.json",
                "workers": 1,
                "renderer_config": {"base_seed": 20261122},
            }
        ],
        "assemble_jobs": [
            {
                "name": "assemble_a",
                "out_manifest": "manifests/assembled_a.jsonl",
                "out_audit": "manifests/assemble_a_audit.json",
                "seed": 20261122,
                "inputs": [{"manifest": "manifests/rendered_a.jsonl"}],
            }
        ],
        "stages": [
            {
                "stage_name": "stage_a",
                "preset": "two_stage_a4_new_rows",
                "source_ckpt": "payload/source_ckpt.pt",
                "source_key": "raw",
                "expected_source_sha": parent_sha,
                "source_vocab_path": "payload/parent_vocab.json",
                "vocab_path": "payload/target_vocab.json",
                "teacher_ckpt": "payload/source_ckpt.pt",
                "teacher_key": "raw",
                "teacher_vocab_path": "payload/parent_vocab.json",
                "rendered_manifest": "manifests/assembled_a.jsonl",
                "out_dir": "checkpoints/stage_a",
                "epochs": 1,
                "batch_size": 3,
                "warmup_steps": 1,
                "num_workers": 0,
                "use_bf16": False,
                "audit_scope": "smoke_override",
            },
            {
                "stage_name": "stage_b",
                "preset": "two_stage_b2_full",
                "source_ckpt": "@prev_stage_final_raw",
                "vocab_path": "payload/target_vocab.json",
                "teacher_ckpt": "@prev_stage_final_raw",
                "teacher_vocab_path": "payload/target_vocab.json",
                "rendered_manifest": "manifests/assembled_a.jsonl",
                "out_dir": "checkpoints/stage_b",
                "epochs": 1,
                "batch_size": 3,
                "warmup_steps": 1,
                "num_workers": 0,
                "use_bf16": False,
                "audit_scope": "smoke_override",
            },
        ],
    }
    (stage_src / "payload/recipe.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")

    # 1. Package via shared colab_runner.make_bundle_tar & validate --help via validate_bundle_imports!
    bundle_tar = tmp_path / "bundle.tar.gz"
    make_bundle_tar(stage_src, parent_ckpt, bundle_tar, include_src_recognition=True, bundle_dirs=("payload",))
    val_res = validate_bundle_imports(bundle_tar, entrypoint="-m src.recognition.pipeline")
    assert val_res["cli_import_passed"] is True

    # 2. Unpack into clean disposable dir (NO PYTHONPATH / NO repo cwd!) and run full render->assemble->A->B!
    unpack_dir = tmp_path / "clean_unpacked"
    unpack_dir.mkdir()
    with tarfile.open(bundle_tar, "r:gz") as tf:
        tf.extractall(unpack_dir, filter="data")

    clean_env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}
    r_pipe = subprocess.run(
        [
            sys.executable, "-m", "src.recognition.pipeline", "pipeline",
            "--config", "payload/recipe.json",
            "--base-dir", ".",
            "--job-id", "bundle_smoke_job_01",
        ],
        cwd=str(unpack_dir),
        env=clean_env,
        capture_output=True,
        text=True,
    )
    assert r_pipe.returncode == 0, f"Unpacked pipeline failed:\nSTDOUT:\n{r_pipe.stdout}\nSTDERR:\n{r_pipe.stderr}"

    # Verify runner-aligned outputs: checkpoints/stage_{a,b}/{checksums.json,train_audit.json}, artifact_checksums.json, outer DONE.json
    assert (unpack_dir / "checkpoints/stage_a/checksums.json").is_file()
    assert (unpack_dir / "checkpoints/stage_a/train_audit.json").is_file()
    assert (unpack_dir / "checkpoints/stage_b/checksums.json").is_file()
    assert (unpack_dir / "checkpoints/stage_b/train_audit.json").is_file()
    art_inv = json.loads((unpack_dir / "artifact_checksums.json").read_text(encoding="utf-8"))
    assert "checkpoints/stage_a/train_audit.json" in art_inv
    assert "checkpoints/stage_b/train_audit.json" in art_inv
    assert "payload/source_ckpt.pt" not in art_inv  # no duplicate source checkpoint
    done_obj = json.loads((unpack_dir / "DONE.json").read_text(encoding="utf-8"))
    assert done_obj["job_id"] == "bundle_smoke_job_01"
    assert done_obj["artifact_manifest"] == "artifact_checksums.json"
    assert done_obj["stages"] == ["stage_a", "stage_b"]

    # 3. Inject missing asset failure -> must fail cleanly BEFORE training!
    (unpack_dir / "payload/source_ckpt.pt").unlink()
    r_fail = subprocess.run(
        [
            sys.executable, "-m", "src.recognition.pipeline", "pipeline",
            "--config", "payload/recipe.json",
            "--base-dir", ".",
            "--job-id", "bundle_smoke_job_02",
        ],
        cwd=str(unpack_dir),
        env=clean_env,
        capture_output=True,
        text=True,
    )
    assert r_fail.returncode != 0


def _assert_checkpoints_bit_identical(ck_a: dict, ck_b: dict, label: str) -> None:
    import numpy as np

    assert ck_a["step"] == ck_b["step"], f"{label}: step mismatch"
    assert ck_a["epoch"] == ck_b["epoch"], f"{label}: epoch mismatch"
    assert ck_a["epoch_avg_loss"] == ck_b["epoch_avg_loss"], f"{label}: epoch_avg_loss mismatch"
    assert ck_a["epoch_history"] == ck_b["epoch_history"], f"{label}: epoch_history mismatch"
    assert ck_a["epoch_metrics"] == ck_b["epoch_metrics"], f"{label}: epoch_metrics mismatch"
    for k in ck_a["raw"]:
        assert torch.equal(ck_a["raw"][k], ck_b["raw"][k]), f"{label}: RAW mismatch on {k}"
        assert torch.equal(ck_a["ema"][k], ck_b["ema"][k]), f"{label}: EMA mismatch on {k}"
    # Nested optimizer state tensors + LRs
    assert [g["lr"] for g in ck_a["optimizer"]["param_groups"]] == [g["lr"] for g in ck_b["optimizer"]["param_groups"]]
    assert set(ck_a["optimizer"]["state"].keys()) == set(ck_b["optimizer"]["state"].keys())
    for pid, st_a in ck_a["optimizer"]["state"].items():
        st_b = ck_b["optimizer"]["state"][pid]
        for sk, va in st_a.items():
            vb = st_b[sk]
            if isinstance(va, torch.Tensor):
                assert torch.equal(va, vb), f"{label}: optimizer state[{pid}][{sk}] mismatch"
            else:
                assert va == vb, f"{label}: optimizer scalar[{pid}][{sk}] mismatch"
    # Python, NumPy, and Torch next RNG samples
    random.setstate(ck_a["rng_state"]["python"])
    py_a = random.random()
    random.setstate(ck_b["rng_state"]["python"])
    py_b = random.random()
    assert py_a == py_b, f"{label}: Python RNG mismatch"

    np.random.set_state(ck_a["rng_state"]["numpy"])
    np_a = float(np.random.rand())
    np.random.set_state(ck_b["rng_state"]["numpy"])
    np_b = float(np.random.rand())
    assert np_a == np_b, f"{label}: NumPy RNG mismatch"

    torch.set_rng_state(ck_a["rng_state"]["torch"])
    th_a = float(torch.rand(1).item())
    torch.set_rng_state(ck_b["rng_state"]["torch"])
    th_b = float(torch.rand(1).item())
    assert th_a == th_b, f"{label}: Torch RNG mismatch"


def test_mid_epoch_and_exact_boundary_step_resume_stage_a_and_stage_b(tmp_path: Path):
    """Test mid-epoch (step_0001) AND exact epoch-boundary (step_{bpe:04d}) resume on BOTH Stage A (row-only) and Stage B (all-weights)."""
    from src.recognition.strategies import BucketEpochBatchStrategy

    prev_det = torch.backends.cudnn.deterministic
    prev_bench = torch.backends.cudnn.benchmark
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        pv_path, tv_path, parent_ckpt, parent_sha, manifest_p, recs = _build_small_two_stage_fixture(tmp_path)

        base_a = TrainConfig(
            stage_name="resume_a",
            base_dir=tmp_path,
            source_ckpt=parent_ckpt,
            source_key="raw",
            expected_source_sha=parent_sha,
            source_vocab_path=pv_path,
            vocab_path=tv_path,
            teacher_ckpt=parent_ckpt,
            teacher_key="raw",
            teacher_vocab_path=pv_path,
            out_dir=tmp_path / "a_full",
            rendered_manifest=manifest_p,
            arch_name="h4_k41",
            row_policy="new_rows_only",
            module_lrs={"classifier": 1e-3},
            weight_decay=0.01,
            weight_decay_policy="exclude_norm_bias",
            grad_clip_norm=1.0,
            ema_decay=0.999,
            epochs=2,
            batch_size=3,
            warmup_steps=1,
            save_every_steps=(),
            save_each_epoch=True,
            num_workers=0,
            use_bf16=False,
            audit_scope="smoke_override",
            seed=123,
        )
        bpe = len(BucketEpochBatchStrategy().make_sampler(recs, base_a))
        assert bpe >= 2, f"Expected >=2 batches/epoch to test mid-epoch and exact boundary, got {bpe}"
        base_a = TrainConfig(**{**base_a.__dict__, "save_every_steps": (1, bpe)})

        audit_a_full = run_training(base_a)
        ck_a_full = torch.load(tmp_path / "a_full/epoch_02.pt", map_location="cpu", weights_only=False)
        assert len(ck_a_full["epoch_history"]) == 2

        # Resume Stage A from MID-EPOCH step_0001.pt and from EXACT-BOUNDARY step_{bpe:04d}.pt
        for tag, step_file in (("stage_a_mid_epoch", "step_0001.pt"), ("stage_a_exact_boundary", f"step_{bpe:04d}.pt")):
            res_dir = tmp_path / f"res_{tag}"
            res_dir.mkdir()
            src_step = res_dir / step_file
            src_step.write_bytes((tmp_path / "a_full" / step_file).read_bytes())
            cfg_r = TrainConfig(**{**base_a.__dict__, "out_dir": res_dir, "resume_ckpt": src_step})
            audit_r = run_training(cfg_r)
            ck_r = torch.load(res_dir / "epoch_02.pt", map_location="cpu", weights_only=False)
            _assert_checkpoints_bit_identical(ck_a_full, ck_r, tag)
            assert audit_r["epoch_history"] == audit_a_full["epoch_history"]

        # Now test Stage B (all-weights, 147 BN frozen) mid-epoch & exact-boundary resume!
        sa_ep2 = tmp_path / "a_full/epoch_02.pt"
        _, _, sa_sha, _ = resolve_checkpoint_state(sa_ep2, arm_key="raw")
        pol_b = preset_module_policy("two_stage_b2_full")
        base_b = TrainConfig(
            stage_name="resume_b",
            base_dir=tmp_path,
            source_ckpt=sa_ep2,
            source_key="raw",
            expected_source_sha=sa_sha,
            vocab_path=tv_path,
            teacher_ckpt=sa_ep2,
            teacher_key="raw",
            teacher_vocab_path=tv_path,
            out_dir=tmp_path / "b_full",
            rendered_manifest=manifest_p,
            arch_name="h4_k41",
            row_policy="all",
            module_lrs=pol_b["module_lrs"],
            weight_decay=0.01,
            weight_decay_policy="exclude_norm_bias",
            grad_clip_norm=1.0,
            ema_decay=0.999,
            epochs=2,
            batch_size=3,
            warmup_steps=1,
            save_every_steps=(1, bpe),
            save_each_epoch=True,
            num_workers=0,
            use_bf16=False,
            audit_scope="smoke_override",
            seed=456,
        )
        audit_b_full = run_training(base_b)
        ck_b_full = torch.load(tmp_path / "b_full/epoch_02.pt", map_location="cpu", weights_only=False)
        assert len(ck_b_full["epoch_history"]) == 2

        for tag, step_file in (("stage_b_mid_epoch", "step_0001.pt"), ("stage_b_exact_boundary", f"step_{bpe:04d}.pt")):
            res_dir = tmp_path / f"res_{tag}"
            res_dir.mkdir()
            src_step = res_dir / step_file
            src_step.write_bytes((tmp_path / "b_full" / step_file).read_bytes())
            cfg_r = TrainConfig(**{**base_b.__dict__, "out_dir": res_dir, "resume_ckpt": src_step})
            audit_r = run_training(cfg_r)
            ck_r = torch.load(res_dir / "epoch_02.pt", map_location="cpu", weights_only=False)
            _assert_checkpoints_bit_identical(ck_b_full, ck_r, tag)
            assert audit_r["epoch_history"] == audit_b_full["epoch_history"]
    finally:
        torch.backends.cudnn.deterministic = prev_det
        torch.backends.cudnn.benchmark = prev_bench


def test_completed_stage_resume_into_fresh_outdir_and_declarative_vocab_diff_coverage(tmp_path: Path):
    """Verify completed-stage resume into fresh out_dir reconciles on-disk inventory, and stream_filter + chars_from_vocab_diff work."""
    from src.recognition.pipeline import _resolve_coverage_floors, assemble_manifest_job

    pv_path, tv_path, parent_ckpt, parent_sha, manifest_p, _ = _build_small_two_stage_fixture(tmp_path)

    # 1. Declarative chars_from_vocab_diff resolves exact appended chars
    floors = _resolve_coverage_floors(
        {
            "new_chars": {
                "chars_from_vocab_diff": {
                    "source_vocab": "payload/parent_vocab.json",
                    "target_vocab": "payload/target_vocab.json",
                },
                "min_per_epoch": 10,
                "stream_filter": "synth_newchar",
            }
        },
        tmp_path,
    )
    assert floors["new_chars"]["chars"] == ['"', "*", "x"]

    # 2. Stream-filtered assembly preserves exact 5% blank negative quota (19 pos + 1 neg = 20)
    assembled, a_audit = assemble_manifest_job(
        {
            "name": "exact_5pct_mix",
            "out_manifest": "manifests/assembled_5pct.jsonl",
            "seed": 77,
            "inputs": [
                {"manifest": "manifests/train_rendered.jsonl", "stream_filter": "synth_newchar", "target_count": 10},
                {"manifest": "manifests/train_rendered.jsonl", "stream_filter": "old_yolo", "target_count": 9},
                {"manifest": "manifests/train_rendered.jsonl", "stream_filter": "proc_blank_negative", "target_count": 1},
            ],
        },
        tmp_path,
    )
    assert a_audit["total_records"] == 20 and a_audit["negative_count"] == 1
    assert len(assembled) == 20

    # 3. Completed-stage resume into fresh out_dir: never advertises absent epoch_01.pt, materializes epoch_02.pt!
    out_orig = tmp_path / "stage_a_orig"
    cfg_a = TrainConfig(
        stage_name="done_resume_a",
        base_dir=tmp_path,
        source_ckpt=parent_ckpt,
        source_key="raw",
        expected_source_sha=parent_sha,
        source_vocab_path=pv_path,
        vocab_path=tv_path,
        teacher_ckpt=parent_ckpt,
        teacher_key="raw",
        teacher_vocab_path=pv_path,
        out_dir=out_orig,
        rendered_manifest=manifest_p,
        arch_name="h4_k41",
        row_policy="new_rows_only",
        module_lrs={"classifier": 1e-3},
        epochs=2,
        batch_size=3,
        warmup_steps=1,
        num_workers=0,
        use_bf16=False,
        audit_scope="smoke_override",
        seed=77,
    )
    run_training(cfg_a)

    out_fresh = tmp_path / "stage_a_fresh"
    cfg_a_res = TrainConfig(**{**cfg_a.__dict__, "out_dir": out_fresh, "resume_ckpt": out_orig / "epoch_02.pt"})
    audit_res = run_training(cfg_a_res)
    assert "epoch_01.pt" not in audit_res["checksums"]
    assert "epoch_01.pt" in audit_res["resumed_prior_artifacts_not_in_outdir"]
    assert "epoch_02.pt" in audit_res["checksums"]
    assert (out_fresh / "epoch_02.pt").is_file()
    # Every file advertised in checksums.json MUST exist on disk!
    for fname in audit_res["checksums"]:
        assert (out_fresh / fname).is_file()


def test_fixed_plan_omitting_negatives_or_newchars_rejected_before_updates(tmp_path: Path):
    """A FixedPlan omitting negatives or newchars MUST fail preflight before any updates even when corpus has valid quotas."""
    from src.recognition.pipeline import assemble_manifest_job

    pv_path, tv_path, parent_ckpt, parent_sha, _, _ = _build_small_two_stage_fixture(tmp_path)

    # Build a 20-record corpus with exact 5% verified negatives (1/20) and >=10 synth_newchar 'x'/'*'
    assembled, a_audit = assemble_manifest_job(
        {
            "name": "valid_corpus_20",
            "out_manifest": "manifests/valid_corpus_20.jsonl",
            "seed": 55,
            "inputs": [
                {"manifest": "manifests/train_rendered.jsonl", "stream_filter": "synth_newchar", "target_count": 10},
                {"manifest": "manifests/train_rendered.jsonl", "stream_filter": "old_yolo", "target_count": 9},
                {"manifest": "manifests/train_rendered.jsonl", "stream_filter": "proc_blank_negative", "target_count": 1},
            ],
        },
        tmp_path,
    )
    assert a_audit["total_records"] == 20 and a_audit["negative_count"] == 1
    corpus_manifest = tmp_path / "manifests/valid_corpus_20.jsonl"

    # Find indices by stream
    neg_idxs = [i for i, r in enumerate(assembled) if r["is_negative"]]
    newchar_idxs = [i for i, r in enumerate(assembled) if r["stream"] == "synth_newchar"]
    old_idxs = [i for i, r in enumerate(assembled) if r["stream"] == "old_yolo"]
    assert len(neg_idxs) == 1 and len(newchar_idxs) == 10 and len(old_idxs) == 9

    # Plan A: omits the negative record (only uses newchar + old_yolo -> 0% negatives despite 5% in corpus!)
    plan_no_neg = tmp_path / "plan_no_neg.json"
    plan_no_neg.write_text(json.dumps({"batches": [newchar_idxs[:5], newchar_idxs[5:], old_idxs[:5], old_idxs[5:]]}), encoding="utf-8")

    out_no_neg = tmp_path / "out_no_neg"
    cfg_no_neg = TrainConfig(
        stage_name="plan_no_neg",
        base_dir=tmp_path,
        source_ckpt=parent_ckpt,
        source_key="raw",
        expected_source_sha=parent_sha,
        source_vocab_path=pv_path,
        vocab_path=tv_path,
        out_dir=out_no_neg,
        rendered_manifest=corpus_manifest,
        plan_path=plan_no_neg,
        arch_name="h4_k41",
        row_policy="new_rows_only",
        module_lrs={"classifier": 1e-3},
        epochs=1,
        batch_size=5,
        warmup_steps=1,
        expected_negative_fraction=0.05,
        negative_fraction_tolerance=0.01,
        coverage_floors={"new_chars": {"chars": ["x", "*"], "min_per_epoch": 5, "stream_filter": "synth_newchar"}},
        audit_scope="full",
        num_workers=0,
        use_bf16=False,
    )
    with pytest.raises(ValueError, match="negative_fraction"):
        run_training(cfg_no_neg)
    assert not out_no_neg.exists()  # failed BEFORE any checkpoint/update!

    # Plan B: includes negative (1/10 = 10% -> adjust tolerance) or exact 1/20 by repeating old_yolo, omitting ALL synth_newchar!
    plan_no_new = tmp_path / "plan_no_new.json"
    plan_no_new.write_text(
        json.dumps({"batches": [old_idxs[:5], old_idxs[5:] + [old_idxs[0]], old_idxs[:5], old_idxs[5:] + neg_idxs]}),
        encoding="utf-8",
    )
    out_no_new = tmp_path / "out_no_new"
    cfg_no_new = TrainConfig(**{**cfg_no_neg.__dict__, "stage_name": "plan_no_new", "out_dir": out_no_new, "plan_path": plan_no_new})
    with pytest.raises(ValueError, match="below floor"):
        run_training(cfg_no_new)
    assert not out_no_new.exists()  # failed BEFORE any checkpoint/update!


def test_real_view_augment_3x_deterministic_h64_no_letterbox(tmp_path: Path):
    """Verify materialize_real_views produces deterministic 1-clean + 2-aug H64 views with preserved valid_width/bucket."""
    from src.recognition.render.real_view_augment import RealAugConfig, materialize_real_views

    img_dir = tmp_path / "images/real"
    img_dir.mkdir(parents=True)
    im = Image.new("RGB", (128, 64), (210, 195, 180))
    im_p = img_dir / "crop0.png"
    im.save(im_p)

    rec = make_manifest_record(
        record_id="real_001",
        original_text="あい",
        image_rel="real/crop0.png",
        physical_width=128,
        physical_height=64,
        valid_width=72,
        bucket=128,
        orientation_flag=1,
        stream="real_train",
    )
    out_s, aud_s = materialize_real_views(
        [rec],
        base_dir=tmp_path,
        images_root=tmp_path / "images",
        out_images_dir=tmp_path / "images/aug_s",
        rel_prefix="aug_s",
        views_per_record=3,
        config=RealAugConfig(base_seed=42),
        workers=1,
    )
    out_p, _ = materialize_real_views(
        [rec],
        base_dir=tmp_path,
        images_root=tmp_path / "images",
        out_images_dir=tmp_path / "images/aug_p",
        rel_prefix="aug_p",
        views_per_record=3,
        config=RealAugConfig(base_seed=42),
        workers=2,
    )
    assert len(out_s) == 3 and aud_s["clean_views"] == 1 and aud_s["augmented_views"] == 2
    assert len({r["image_sha256"] for r in out_s}) == 3  # clean + 2 distinct aug views
    for rs, rp in zip(out_s, out_p):
        assert rs["image_sha256"] == rp["image_sha256"]
        assert rs["valid_width"] == 72 and rs["bucket"] == 128 and rs["physical_height"] == 64 and rs["orientation_flag"] == 1


def test_assemble_manifest_job_builds_exact_fixed_plan_with_kl_mask_split(tmp_path: Path):
    """assemble_manifest_job with out_fixed_plan creates exact fixed-size batches covering every record once and honors kl_mask overrides."""
    from src.recognition.pipeline import assemble_manifest_job

    _, _, _, _, _, _ = _build_small_two_stage_fixture(tmp_path)
    assembled, audit = assemble_manifest_job(
        {
            "name": "short_recovery_plan",
            "out_manifest": "manifests/pilot.jsonl",
            "out_fixed_plan": "manifests/pilot_plan.json",
            "fixed_plan_batch_size": 4,
            "seed": 123,
            "inputs": [
                {"manifest": "manifests/train_rendered.jsonl", "stream_filter": "synth_newchar", "target_count": 8, "stream": "focused_short", "kl_mask": False},
                {"manifest": "manifests/train_rendered.jsonl", "stream_filter": "old_yolo", "target_count": 10, "stream": "replay_pos", "kl_mask": True},
                {"manifest": "manifests/train_rendered.jsonl", "stream_filter": "proc_blank_negative", "target_count": 2, "stream": "verified_blank_negative", "kl_mask": False},
            ],
        },
        tmp_path,
    )
    assert len(assembled) == 20
    assert audit["kl_positive_count"] == 10
    assert audit["kl_unmasked_positive_count"] == 8
    assert audit["negative_count"] == 2
    plan = json.loads((tmp_path / "manifests/pilot_plan.json").read_text(encoding="utf-8"))
    assert plan["total_batches"] == 5 and plan["batch_size"] == 4
    flat = [idx for b in plan["batches"] for idx in b]
    assert sorted(flat) == list(range(20))

