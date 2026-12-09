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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--arch", default="l4_h4_conformer2")
    ap.add_argument("--arm", default="ema")
    ap.add_argument("--expected-sha256", default="")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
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

    traced_feat, traced_head = trace_wrappers(model, i2c, fuse_log_softmax=True)
    trace_rep = verify_traced_parity(model, traced_feat, traced_head, i2c, fuse_log_softmax=True)
    print(f"[TRACE] passed={trace_rep['passed']} cases={trace_rep['cases']} worst_abs={trace_rep['worst_abs_diff']:.3e} mismatches={trace_rep['greedy_mismatches']}")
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
        "trace_parity": trace_rep,
    }

    if args.trace_only:
        out_json = args.out_dir / "l4_v8_trace_parity.json"
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[PASS] Trace-only verification complete -> {out_json}")
        return 0

    feat_path, head_path = export_coreml(
        traced_feat, traced_head, args.out_dir / "fp32", precision=args.precision
    )
    print(f"[EXPORT] Saved {feat_path.name} and {head_path.name} (compute_precision={args.precision})")

    parity_atol = 0.25 if args.precision == "fp16" else 1e-2
    coreml_rep = verify_coreml_predict_parity(model, feat_path, head_path, i2c, atol=parity_atol, fuse_log_softmax=True)
    report["compute_precision"] = args.precision
    report["coreml_fp32_parity"] = coreml_rep
    out_json = args.out_dir / "l4_v8_coreml_parity_fp32.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[COREML {args.precision.upper()}] passed={coreml_rep['passed']} cases={coreml_rep['cases']} "
        f"worst_abs={coreml_rep['worst_abs_diff']:.3e} mismatches={coreml_rep['greedy_mismatches']} -> {out_json}"
    )
    if not coreml_rep["passed"]:
        raise RuntimeError(f"Mac Core ML .predict() parity failed ({args.precision}): {coreml_rep}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
