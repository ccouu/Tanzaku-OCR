#!/usr/bin/env python3
"""Export Lineage 4 (l4_h4_conformer2) recognizer to Core ML FP32 .mlpackage and verify Mac .predict() parity.

Usage (local Windows/Linux dynamic-T trace verification):
    python scripts/deployment/export_and_verify_l4_coreml.py \
        --checkpoint checkpoints/l4_v8/epoch_02.pt \
        --vocab checkpoints/l4_v8/vocab.json \
        --out-dir outputs/deployment/l4_v8_coreml_check \
        --trace-only

Usage (macOS-15 Core ML conversion + mandatory native .predict() parity gate):
    python scripts/deployment/export_and_verify_l4_coreml.py \
        --checkpoint checkpoints/l4_v8/epoch_02.pt \
        --vocab checkpoints/l4_v8/vocab.json \
        --expected-sha256 a1993006a4ce0c2a23b44fa431ce1dea9f8607348212fa8276a3036c6f48316d \
        --out-dir outputs/deployment/l4_v8_coreml_export
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.bn_calibration import snapshot_bn_buffers, verify_bn_buffers_identical
from src.recognition.canonical_ctc import fold_parenthesis_logits
from src.recognition.checkpointing import resolve_checkpoint_state
from src.recognition.model import ARCH_SPECS, MenuRecognizer, load_recognizer_state
from src.deployment.coreml_export import (
    RecognizerFeatureExtractorWrapper,
    RecognizerRecurrentHeadWrapper,
    RecognizerUnifiedWrapper,
    compute_model_state_sha256,
)

BUCKETS: tuple[int, ...] = (64, 128, 256, 384, 512)
BUCKET_VALID_WIDTHS: dict[int, tuple[int, ...]] = {
    64: (4, 15, 32, 64),
    128: (68, 100, 128),
    256: (132, 200, 256),
    384: (260, 320, 384),
    512: (388, 450, 512),
}


def _greedy_decode(logits: np.ndarray, i2c: dict[int, str]) -> str:
    ids = logits[:, 0, :].argmax(axis=-1).tolist()
    out: list[str] = []
    prev = -1
    for idx in ids:
        if idx != 0 and idx != prev:
            out.append(i2c.get(idx, ""))
        prev = idx
    return "".join(out)


def load_l4_recognizer(
    checkpoint: Path,
    vocab_path: Path,
    *,
    arch: str = "l4_h4_conformer2",
    arm: str = "ema",
    expected_sha256: str | None = None,
) -> tuple[MenuRecognizer, dict[int, str], int, str]:
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    chars = vocab["characters"]
    i2c = {i + 1: c for i, c in enumerate(chars)}
    sd, _, _, _ = resolve_checkpoint_state(
        checkpoint,
        arm_key=arm,
        expected_sha256=expected_sha256 or None,
    )
    spec = {"temporal": True, **ARCH_SPECS[arch]}
    model = MenuRecognizer(len(chars) + 1, use_bilstm=True, **spec)
    sd = {k: v for k, v in sd.items() if not k.startswith("aux_spatial.") and k != "spatial_gate_alpha"}
    load_recognizer_state(model, sd)
    model.eval()
    bn_count = len(snapshot_bn_buffers(model))
    state_sha = compute_model_state_sha256(model)
    return model, i2c, bn_count, state_sha


def _paren_alias_pairs(i2c: dict[int, str]) -> tuple[tuple[int, int], ...]:
    c2i = {c: i for i, c in i2c.items()}
    pairs: list[tuple[int, int]] = []
    for canon_ch, alias_ch in (("(", "（"), (")", "）")):
        if canon_ch in c2i and alias_ch in c2i:
            pairs.append((c2i[canon_ch], c2i[alias_ch]))
    return tuple(pairs)


def _ref_output(model: MenuRecognizer, img: torch.Tensor, ori_l: torch.Tensor, vt: int, i2c: dict[int, str], fuse_log_softmax: bool) -> np.ndarray:
    raw = model(img, ori_l, torch.tensor([vt], dtype=torch.int64))[:vt]
    if not fuse_log_softmax:
        return raw.numpy()
    c2i = {c: i for i, c in i2c.items()}
    folded = fold_parenthesis_logits(raw, c2i, drop_aliases=False)
    # Match finite -1e4 alias mask -> log_softmax
    lp = torch.log_softmax(folded, dim=-1).numpy()
    return lp


def trace_wrappers(
    model: MenuRecognizer,
    i2c: dict[int, str],
    *,
    fuse_log_softmax: bool = True,
) -> tuple[torch.jit.ScriptModule, torch.jit.ScriptModule]:
    feat_w = RecognizerFeatureExtractorWrapper(model).eval()
    pairs = _paren_alias_pairs(i2c) if fuse_log_softmax else ()
    head_w = RecognizerRecurrentHeadWrapper(
        model,
        fuse_log_softmax=fuse_log_softmax,
        paren_alias_pairs=pairs,
        num_classes=len(i2c) + 1,
    ).eval()
    with torch.inference_mode():
        traced_feat = torch.jit.trace(
            feat_w,
            (
                torch.randn(1, 3, 64, 128, dtype=torch.float32),
                torch.tensor([0.0], dtype=torch.float32),
            ),
        )
        traced_head = torch.jit.trace(
            head_w,
            (torch.randn(1, 256, 32, dtype=torch.float32),),
        )
    return traced_feat, traced_head


def verify_traced_parity(
    model: MenuRecognizer,
    traced_feat: torch.jit.ScriptModule,
    traced_head: torch.jit.ScriptModule,
    i2c: dict[int, str],
    *,
    atol: float = 1e-4,
    fuse_log_softmax: bool = True,
) -> dict[str, Any]:
    gen = torch.Generator(device="cpu").manual_seed(20261201)
    worst_abs = 0.0
    mismatches = 0
    cases = 0
    num_classes = len(i2c) + 1
    alias_ids = {aid for _, aid in _paren_alias_pairs(i2c)} if fuse_log_softmax else set()
    valid_mask = np.ones(num_classes, dtype=bool)
    for aid in alias_ids:
        valid_mask[aid] = False
    with torch.inference_mode():
        for bw, vws in BUCKET_VALID_WIDTHS.items():
            img = torch.randn((1, 3, 64, bw), generator=gen, dtype=torch.float32)
            for ori in (0, 1):
                ori_f = torch.tensor([float(ori)], dtype=torch.float32)
                ori_l = torch.tensor([ori], dtype=torch.int64)
                feats = traced_feat(img, ori_f)
                assert tuple(feats.shape) == (1, 256, bw // 4), f"Unexpected feat shape {feats.shape}"
                for vw in vws:
                    vt = (vw + 3) // 4
                    ref = _ref_output(model, img, ori_l, vt, i2c, fuse_log_softmax)
                    got = traced_head(feats[:, :, :vt].contiguous()).numpy()
                    assert ref.shape == got.shape == (vt, 1, num_classes)
                    diff = float(np.max(np.abs(ref[:, :, valid_mask] - got[:, :, valid_mask])))
                    worst_abs = max(worst_abs, diff)
                    if _greedy_decode(ref, i2c) != _greedy_decode(got, i2c):
                        mismatches += 1
                    cases += 1
        # Also verify N=8 same-bucket + same-orientation batch parity on traced_feat
        img8 = torch.randn((8, 3, 64, 128), generator=gen, dtype=torch.float32)
        ori1 = torch.tensor([1.0], dtype=torch.float32)
        f8 = traced_feat(img8, ori1).numpy()
        assert f8.shape == (8, 256, 32), f"Unexpected batch-8 feat shape {f8.shape}"
        for k in range(8):
            f1 = traced_feat(img8[k : k + 1], ori1).numpy()
            worst_abs = max(worst_abs, float(np.max(np.abs(f8[k : k + 1] - f1))))
    passed = worst_abs <= atol and mismatches == 0
    return {
        "passed": passed,
        "cases": cases,
        "worst_abs_diff": worst_abs,
        "greedy_mismatches": mismatches,
        "atol": atol,
        "fuse_log_softmax": fuse_log_softmax,
        "batch8_verified": True,
    }


def export_coreml(
    traced_feat: torch.jit.ScriptModule,
    traced_head: torch.jit.ScriptModule,
    out_fp32_dir: Path,
    *,
    precision: str = "fp32",
) -> tuple[Path, Path]:
    import coremltools as ct  # type: ignore

    ct_prec = ct.precision.FLOAT16 if precision == "fp16" else ct.precision.FLOAT32
    out_fp32_dir.mkdir(parents=True, exist_ok=True)
    feat_path = out_fp32_dir / "RecognizerFeatureExtractor_fp32.mlpackage"
    head_path = out_fp32_dir / "RecognizerRecurrentHead_fp32.mlpackage"

    # Support BOTH N=1 and true N=8 same-bucket, same-orientation mini-batching across all 5 buckets.
    # Static orientation=(1,) broadcasts cleanly across N=1 and N=8 without violating Core ML shape rules.
    feat_shapes = ct.EnumeratedShapes(
        shapes=[(n, 3, 64, bw) for n in (1, 8) for bw in BUCKETS],
        default=(1, 3, 64, 128),
    )
    ml_feat = ct.convert(
        traced_feat,
        inputs=[
            ct.TensorType(name="image", shape=feat_shapes, dtype=np.float32),
            ct.TensorType(name="orientation", shape=(1,), dtype=np.float32),
        ],
        outputs=[ct.TensorType(name="temporal_features", dtype=np.float32)],
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct_prec,
        convert_to="mlprogram",
    )
    ml_feat.save(str(feat_path))

    ml_head = ct.convert(
        traced_head,
        inputs=[
            ct.TensorType(
                name="valid_features",
                shape=(1, 256, ct.RangeDim(lower_bound=1, upper_bound=128, default=32)),
                dtype=np.float32,
            ),
        ],
        outputs=[ct.TensorType(name="logits", dtype=np.float32)],
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct_prec,
        convert_to="mlprogram",
    )
    ml_head.save(str(head_path))
    return feat_path, head_path


export_coreml_fp32 = export_coreml


def verify_coreml_predict_parity(
    model: MenuRecognizer,
    feat_path: Path,
    head_path: Path,
    i2c: dict[int, str],
    *,
    atol: float = 1e-2,
    fuse_log_softmax: bool = True,
) -> dict[str, Any]:
    import coremltools as ct  # type: ignore

    gen = torch.Generator(device="cpu").manual_seed(20261201)
    worst_abs = 0.0
    mismatches = 0
    cases = 0
    num_classes = len(i2c) + 1
    alias_ids = {aid for _, aid in _paren_alias_pairs(i2c)} if fuse_log_softmax else set()
    valid_mask = np.ones(num_classes, dtype=bool)
    for aid in alias_ids:
        valid_mask[aid] = False
    details: list[dict[str, Any]] = []

    # Precompute all PyTorch inputs + reference outputs before loading Core ML
    # so macOS CoreML/Accelerate threads never interleave with PyTorch OpenMP.
    precomputed: list[tuple[int, np.ndarray, list[tuple[int, list[tuple[int, int, np.ndarray]]]]]] = []
    with torch.inference_mode():
        for bw, vws in BUCKET_VALID_WIDTHS.items():
            img_t = torch.randn((1, 3, 64, bw), generator=gen, dtype=torch.float32)
            img_np = np.ascontiguousarray(img_t.numpy())
            ori_refs: list[tuple[int, list[tuple[int, int, np.ndarray]]]] = []
            for ori in (0, 1):
                vw_refs: list[tuple[int, int, np.ndarray]] = []
                for vw in vws:
                    vt = (vw + 3) // 4
                    ref = _ref_output(model, img_t, torch.tensor([ori], dtype=torch.int64), vt, i2c, fuse_log_softmax)
                    vw_refs.append((vw, vt, ref))
                ori_refs.append((ori, vw_refs))
            precomputed.append((bw, img_np, ori_refs))
        img8 = np.ascontiguousarray(torch.randn((8, 3, 64, 128), generator=gen, dtype=torch.float32).numpy())

    feat_ml = ct.models.MLModel(str(feat_path), compute_units=ct.ComputeUnit.CPU_ONLY)
    head_ml = ct.models.MLModel(str(head_path), compute_units=ct.ComputeUnit.CPU_ONLY)

    for bw, img_np, ori_refs in precomputed:
        for ori, vw_refs in ori_refs:
            feat_np = np.asarray(
                feat_ml.predict(
                    {"image": img_np, "orientation": np.array([float(ori)], dtype=np.float32)}
                )["temporal_features"],
                dtype=np.float32,
            )
            assert feat_np.shape == (1, 256, bw // 4), f"Unexpected CoreML feat shape {feat_np.shape}"
            for vw, vt, ref in vw_refs:
                got = np.asarray(
                    head_ml.predict(
                        {"valid_features": np.ascontiguousarray(feat_np[:, :, :vt])}
                    )["logits"],
                    dtype=np.float32,
                )
                assert ref.shape == got.shape == (vt, 1, num_classes), (
                    f"Shape mismatch ref={ref.shape} got={got.shape}"
                )
                diff = float(np.max(np.abs(ref[:, :, valid_mask] - got[:, :, valid_mask])))
                worst_abs = max(worst_abs, diff)
                ref_s = _greedy_decode(ref, i2c)
                got_s = _greedy_decode(got, i2c)
                if ref_s != got_s:
                    mismatches += 1
                cases += 1
                details.append(
                    {
                        "bucket_w": bw,
                        "ori": ori,
                        "valid_w": vw,
                        "valid_T": vt,
                        "max_abs_diff": round(diff, 7),
                        "greedy_match": ref_s == got_s,
                    }
                )
    # Verify N=8 Core ML mini-batch parity (same orientation broadcast)
    ori1 = np.array([1.0], dtype=np.float32)
    f8 = np.asarray(feat_ml.predict({"image": img8, "orientation": ori1})["temporal_features"], dtype=np.float32)
    assert f8.shape == (8, 256, 32), f"Unexpected CoreML batch-8 shape {f8.shape}"
    f1 = np.asarray(feat_ml.predict({"image": img8[:1], "orientation": ori1})["temporal_features"], dtype=np.float32)
    batch8_diff = float(np.max(np.abs(f8[:1] - f1)))

    passed = worst_abs <= atol and mismatches == 0 and batch8_diff <= atol
    return {
        "passed": passed,
        "cases": cases,
        "buckets": list(BUCKETS),
        "worst_abs_diff": worst_abs,
        "batch8_max_abs_diff": batch8_diff,
        "greedy_mismatches": mismatches,
        "atol": atol,
        "fuse_log_softmax": fuse_log_softmax,
        "details": details,
    }


def _greedy_decode_topk(
    blank_lp: np.ndarray,
    topk_vals: np.ndarray,
    topk_ids: np.ndarray,
    i2c: dict[int, str],
) -> str:
    """Greedy CTC collapse from (blank_logp [T], topk_vals [T, K], topk_ids [T, K])."""
    out: list[str] = []
    prev = 0
    for t in range(blank_lp.shape[0]):
        b_lp = float(blank_lp[t])
        nb_lp = float(topk_vals[t, 0])
        tok = 0 if b_lp >= nb_lp else int(topk_ids[t, 0])
        if tok != 0 and tok != prev:
            ch = i2c.get(tok, "")
            if ch:
                out.append(ch)
        prev = tok
    return "".join(out)


def trace_unified_wrapper(
    model: MenuRecognizer,
    i2c: dict[int, str],
    *,
    topk: int = 12,
    fuse_log_softmax: bool = True,
) -> torch.jit.ScriptModule:
    paren_pairs = _paren_alias_pairs(i2c) if fuse_log_softmax else ()
    unified = RecognizerUnifiedWrapper(
        model,
        topk=topk,
        fuse_log_softmax=fuse_log_softmax,
        paren_alias_pairs=paren_pairs,
        num_classes=len(i2c) + 1,
    ).eval()
    with torch.inference_mode():
        traced = torch.jit.trace(
            unified,
            (
                torch.randn(1, 3, 64, 128, dtype=torch.float32),
                torch.tensor([0.0], dtype=torch.float32),
                torch.tensor([32.0] * 8, dtype=torch.float32),
            ),
            strict=False,
        )
    return traced


def verify_unified_traced_parity(
    model: MenuRecognizer,
    traced_unified: torch.jit.ScriptModule,
    i2c: dict[int, str],
    *,
    topk: int = 12,
    atol: float = 1e-4,
    fuse_log_softmax: bool = True,
) -> dict[str, Any]:
    gen = torch.Generator(device="cpu").manual_seed(20261201)
    worst_abs = 0.0
    mismatches = 0
    cases = 0
    with torch.inference_mode():
        for bw, vws in BUCKET_VALID_WIDTHS.items():
            img = torch.randn((1, 3, 64, bw), generator=gen, dtype=torch.float32)
            for ori in (0, 1):
                ori_f = torch.tensor([float(ori)], dtype=torch.float32)
                ori_l = torch.tensor([ori], dtype=torch.int64)
                for vw in vws:
                    vt = (vw + 3) // 4
                    ref = _ref_output(model, img, ori_l, vt, i2c, fuse_log_softmax)[:, 0, :]  # [vt, C]
                    lens8 = torch.full((8,), float(vt), dtype=torch.float32)
                    b_lp, tk_v, tk_i = traced_unified(img, ori_f, lens8)
                    b_np = b_lp[0, :vt].numpy()
                    tv_np = tk_v[0, :vt].numpy()
                    ti_np = tk_i[0, :vt].numpy()
                    diff_b = float(np.max(np.abs(ref[:, 0] - b_np)))
                    ref_nb = ref[:, 1:]
                    ref_tk_v = np.sort(ref_nb, axis=-1)[:, ::-1][:, :topk]
                    diff_v = float(np.max(np.abs(ref_tk_v - tv_np)))
                    worst_abs = max(worst_abs, diff_b, diff_v)
                    if _greedy_decode(ref[:, None, :], i2c) != _greedy_decode_topk(b_np, tv_np, ti_np, i2c):
                        mismatches += 1
                    cases += 1
        # Verify N=8 mixed valid_lengths parity
        img8 = torch.randn((8, 3, 64, 256), generator=gen, dtype=torch.float32)
        ori1 = torch.tensor([1.0], dtype=torch.float32)
        l8 = torch.tensor([10.0, 20.0, 32.0, 45.0, 64.0, 15.0, 50.0, 64.0], dtype=torch.float32)
        b8, tv8, _ = traced_unified(img8, ori1, l8)
        for k in range(8):
            vt = int(l8[k].item())
            lk = torch.full((8,), float(vt), dtype=torch.float32)
            b1, tv1, _ = traced_unified(img8[k : k + 1], ori1, lk)
            worst_abs = max(
                worst_abs,
                float(np.max(np.abs(b8[k, :vt].numpy() - b1[0, :vt].numpy()))),
                float(np.max(np.abs(tv8[k, :vt].numpy() - tv1[0, :vt].numpy()))),
            )
    passed = worst_abs <= atol and mismatches == 0
    return {
        "passed": passed,
        "cases": cases,
        "topk": topk,
        "worst_abs_diff": worst_abs,
        "greedy_mismatches": mismatches,
        "atol": atol,
        "fuse_log_softmax": fuse_log_softmax,
        "unified": True,
        "batch8_verified": True,
    }


def export_unified_coreml(
    traced_unified: torch.jit.ScriptModule,
    out_fp32_dir: Path,
    *,
    precision: str = "fp16",
    output_name: str = "RecognizerUnified_fp32.mlpackage",
) -> Path:
    import coremltools as ct  # type: ignore

    ct_prec = ct.precision.FLOAT16 if precision == "fp16" else ct.precision.FLOAT32
    out_fp32_dir.mkdir(parents=True, exist_ok=True)
    unified_path = out_fp32_dir / output_name

    img_shapes = ct.EnumeratedShapes(
        shapes=[(n, 3, 64, bw) for n in (1, 8) for bw in BUCKETS],
        default=(1, 3, 64, 128),
    )
    ml_unified = ct.convert(
        traced_unified,
        inputs=[
            ct.TensorType(name="image", shape=img_shapes, dtype=np.float32),
            ct.TensorType(name="orientation", shape=(1,), dtype=np.float32),
            ct.TensorType(name="valid_lengths", shape=(8,), dtype=np.float32),
        ],
        outputs=[
            ct.TensorType(name="blank_logp", dtype=np.float32),
            ct.TensorType(name="topk_vals", dtype=np.float32),
            ct.TensorType(name="topk_ids", dtype=np.int32),
        ],
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct_prec,
        convert_to="mlprogram",
    )
    ml_unified.save(str(unified_path))
    return unified_path


def verify_unified_coreml_predict_parity(
    model: MenuRecognizer,
    unified_path: Path,
    i2c: dict[int, str],
    *,
    topk: int = 12,
    atol: float = 0.25,
    fuse_log_softmax: bool = True,
) -> dict[str, Any]:
    import coremltools as ct  # type: ignore

    gen = torch.Generator(device="cpu").manual_seed(20261201)
    worst_abs = 0.0
    mismatches = 0
    cases = 0
    details: list[dict[str, Any]] = []

    # Precompute all PyTorch inputs + references before loading Core ML
    precomputed: list[tuple[int, np.ndarray, list[tuple[int, list[tuple[int, int, np.ndarray]]]]]] = []
    with torch.inference_mode():
        for bw, vws in BUCKET_VALID_WIDTHS.items():
            img_t = torch.randn((1, 3, 64, bw), generator=gen, dtype=torch.float32)
            img_np = np.ascontiguousarray(img_t.numpy())
            ori_refs: list[tuple[int, list[tuple[int, int, np.ndarray]]]] = []
            for ori in (0, 1):
                vw_refs: list[tuple[int, int, np.ndarray]] = []
                for vw in vws:
                    vt = (vw + 3) // 4
                    ref = _ref_output(model, img_t, torch.tensor([ori], dtype=torch.int64), vt, i2c, fuse_log_softmax)
                    vw_refs.append((vw, vt, ref))
                ori_refs.append((ori, vw_refs))
            precomputed.append((bw, img_np, ori_refs))
        img8 = np.ascontiguousarray(torch.randn((8, 3, 64, 256), generator=gen, dtype=torch.float32).numpy())

    ml_model = ct.models.MLModel(str(unified_path), compute_units=ct.ComputeUnit.CPU_ONLY)

    for bw, img_np, ori_refs in precomputed:
        for ori, vw_refs in ori_refs:
            ori_np = np.array([float(ori)], dtype=np.float32)
            for vw, vt, ref in vw_refs:
                lens_np = np.full((8,), float(vt), dtype=np.float32)
                out = ml_model.predict({"image": img_np, "orientation": ori_np, "valid_lengths": lens_np})
                b_np = np.asarray(out["blank_logp"], dtype=np.float32)[0, :vt]
                tv_np = np.asarray(out["topk_vals"], dtype=np.float32)[0, :vt]
                ti_np = np.asarray(out["topk_ids"], dtype=np.int32)[0, :vt]
                assert b_np.shape == (vt,) and tv_np.shape == (vt, topk) and ti_np.shape == (vt, topk)
                ref_2d = ref[:, 0, :]
                diff_b = float(np.max(np.abs(ref_2d[:, 0] - b_np)))
                ref_tk_v = np.sort(ref_2d[:, 1:], axis=-1)[:, ::-1][:, :topk]
                diff_v = float(np.max(np.abs(ref_tk_v - tv_np)))
                diff = max(diff_b, diff_v)
                worst_abs = max(worst_abs, diff)
                ref_s = _greedy_decode(ref, i2c)
                got_s = _greedy_decode_topk(b_np, tv_np, ti_np, i2c)
                if ref_s != got_s:
                    mismatches += 1
                cases += 1
                details.append(
                    {
                        "bucket_w": bw,
                        "ori": ori,
                        "valid_w": vw,
                        "valid_T": vt,
                        "max_abs_diff": round(diff, 7),
                        "greedy_match": ref_s == got_s,
                    }
                )

    # Verify N=8 mixed valid_lengths Core ML parity
    ori1 = np.array([1.0], dtype=np.float32)
    l8 = np.array([10.0, 20.0, 32.0, 45.0, 64.0, 15.0, 50.0, 64.0], dtype=np.float32)
    out8 = ml_model.predict({"image": img8, "orientation": ori1, "valid_lengths": l8})
    b8 = np.asarray(out8["blank_logp"], dtype=np.float32)
    tv8 = np.asarray(out8["topk_vals"], dtype=np.float32)
    assert b8.shape == (8, 64) and tv8.shape == (8, 64, topk)
    l0 = np.full((8,), float(l8[3]), dtype=np.float32)
    out1 = ml_model.predict({"image": np.ascontiguousarray(img8[3:4]), "orientation": ori1, "valid_lengths": l0})
    b1 = np.asarray(out1["blank_logp"], dtype=np.float32)
    tv1 = np.asarray(out1["topk_vals"], dtype=np.float32)
    vt3 = int(l8[3])
    batch8_diff = max(
        float(np.max(np.abs(b8[3, :vt3] - b1[0, :vt3]))),
        float(np.max(np.abs(tv8[3, :vt3] - tv1[0, :vt3]))),
    )

    passed = worst_abs <= atol and mismatches == 0 and batch8_diff <= atol
    return {
        "passed": passed,
        "unified": True,
        "topk": topk,
        "cases": cases,
        "buckets": list(BUCKETS),
        "worst_abs_diff": worst_abs,
        "batch8_max_abs_diff": batch8_diff,
        "greedy_mismatches": mismatches,
        "atol": atol,
        "fuse_log_softmax": fuse_log_softmax,
        "details": details,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--arch", default="l4_h4_conformer2")
    ap.add_argument("--arm", default="ema")
    ap.add_argument("--expected-sha256", default="")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    ap.add_argument("--split", action="store_true", help="Export legacy 2-model split instead of unified Top-K model")
    ap.add_argument("--topk", type=int, default=12)
    ap.add_argument("--output-name", type=str, default="RecognizerUnified_fp32.mlpackage")
    ap.add_argument("--trace-only", action="store_true")
    args = ap.parse_args()

    model, i2c, bn_count, state_sha = load_l4_recognizer(
        args.checkpoint,
        args.vocab,
        arch=args.arch,
        arm=args.arm,
        expected_sha256=args.expected_sha256 or None,
    )
    bn_ref = snapshot_bn_buffers(model)
    print(f"[INFO] Loaded {args.arch} ({args.arm}), classes={len(i2c)+1}, bn_buffers={bn_count}, state_sha={state_sha[:16]}")

    use_unified = (not args.split) and (getattr(model, "sequence_head", "bilstm") in ("conformer", "conformer2d"))
    if use_unified:
        traced_unified = trace_unified_wrapper(model, i2c, topk=args.topk, fuse_log_softmax=True)
        trace_rep = verify_unified_traced_parity(model, traced_unified, i2c, topk=args.topk, fuse_log_softmax=True)
    else:
        traced_feat, traced_head = trace_wrappers(model, i2c, fuse_log_softmax=True)
        trace_rep = verify_traced_parity(model, traced_feat, traced_head, i2c, fuse_log_softmax=True)
    print(f"[TRACE] unified={use_unified} passed={trace_rep['passed']} cases={trace_rep['cases']} worst_abs={trace_rep['worst_abs_diff']:.3e} mismatches={trace_rep['greedy_mismatches']}")
    if not trace_rep["passed"]:
        raise RuntimeError(f"Traced TorchScript parity failed: {trace_rep}")

    bn_after = verify_bn_buffers_identical(model, bn_ref)
    assert bn_after == bn_count, f"BN buffers mutated: {bn_after} vs {bn_count}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "arch": args.arch,
        "arm": args.arm,
        "vocab_size": len(i2c),
        "num_classes": len(i2c) + 1,
        "bn_buffers_frozen": bn_count,
        "state_sha256": state_sha,
        "unified": use_unified,
        "topk": args.topk if use_unified else None,
        "trace_parity": trace_rep,
    }

    if args.trace_only:
        out_json = args.out_dir / "l4_v8_trace_parity.json"
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[PASS] Trace-only verification complete -> {out_json}")
        return 0

    parity_atol = 0.25 if args.precision == "fp16" else 1e-2
    if use_unified:
        unified_path = export_unified_coreml(
            traced_unified, args.out_dir / "fp32", precision=args.precision, output_name=args.output_name
        )
        print(f"[EXPORT] Saved {unified_path.name} (compute_precision={args.precision}, topk={args.topk})")
        coreml_rep = verify_unified_coreml_predict_parity(
            model, unified_path, i2c, topk=args.topk, atol=parity_atol, fuse_log_softmax=True
        )
    else:
        feat_path, head_path = export_coreml(
            traced_feat, traced_head, args.out_dir / "fp32", precision=args.precision
        )
        print(f"[EXPORT] Saved {feat_path.name} and {head_path.name} (compute_precision={args.precision})")
        coreml_rep = verify_coreml_predict_parity(
            model, feat_path, head_path, i2c, atol=parity_atol, fuse_log_softmax=True
        )

    report["compute_precision"] = args.precision
    report["coreml_fp32_parity"] = coreml_rep
    out_json = args.out_dir / "l4_v8_coreml_parity_fp32.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[COREML {args.precision.upper()}] unified={use_unified} passed={coreml_rep['passed']} cases={coreml_rep['cases']} "
        f"worst_abs={coreml_rep['worst_abs_diff']:.3e} batch8_diff={coreml_rep['batch8_max_abs_diff']:.3e} "
        f"mismatches={coreml_rep['greedy_mismatches']} -> {out_json}"
    )
    if not coreml_rep["passed"]:
        raise RuntimeError(f"Mac Core ML .predict() parity failed ({args.precision}): {coreml_rep}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
