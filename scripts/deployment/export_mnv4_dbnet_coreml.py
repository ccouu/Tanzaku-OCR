#!/usr/bin/env python3
"""Export 2-Channel DBMobileNetV4ConvMedium @960 to Core ML FP16/FP32 .mlpackage
(with built-in BGR->RGB channel swap so iOS Stage4CoreMLInference.swift preprocessing is unchanged)
and verify TorchScript / macOS Core ML .predict() parity.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.db_mobilenetv3 import DBMobileNetV4ConvMedium
from src.recognition.checkpointing import sha256_file


class DBNetMNv4CoreMLWrapper(nn.Module):
    """Accepts BGR ImageNet-normalized [1, 3, 960, 960] tensor from iOS Swift,
    flips BGR -> RGB internally, and returns [1, 2, 960, 960] prob_map (Ch0=H, Ch1=V).
    """

    def __init__(self, model: DBMobileNetV4ConvMedium) -> None:
        super().__init__()
        self.model = model

    def forward(self, image_norm: torch.Tensor) -> torch.Tensor:
        # Swift writes BGR in ImageNet-normalized order: [B_norm, G_norm, R_norm] -> flip to [R, G, B]
        rgb = torch.cat([image_norm[:, 2:3, :, :], image_norm[:, 1:2, :, :], image_norm[:, 0:1, :, :]], dim=1)
        out = self.model(rgb)
        return out["prob"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--expected-sha256", default="")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--output-name", default="PPOCRv6SmallDet960_fp32.mlpackage")
    ap.add_argument("--trace-only", action="store_true")
    args = ap.parse_args()

    actual_sha = sha256_file(args.checkpoint)
    if args.expected_sha256 and actual_sha.lower() != args.expected_sha256.lower():
        raise RuntimeError(f"Detector checkpoint SHA mismatch: got {actual_sha}, expected {args.expected_sha256}")

    model = DBMobileNetV4ConvMedium(pretrained=False, inner_ch=128, out_ch=2).eval()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    wrapper = DBNetMNv4CoreMLWrapper(model).eval()

    torch.manual_seed(20261208)
    sample = torch.randn(1, 3, 960, 960, dtype=torch.float32)
    with torch.inference_mode():
        ref = wrapper(sample).numpy()
        traced = torch.jit.trace(wrapper, sample, strict=False)
        traced.eval()
        tr_out = traced(sample).numpy()

    trace_diff = float(np.max(np.abs(ref - tr_out)))
    print(f"[TRACE] shape={tuple(tr_out.shape)} max_abs_diff={trace_diff:.3e} min={tr_out.min():.4f} max={tr_out.max():.4f}", flush=True)
    assert tr_out.shape == (1, 2, 960, 960), f"Unexpected shape: {tr_out.shape}"
    assert trace_diff < 1e-4, f"Trace parity failed: {trace_diff}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "checkpoint_sha256": actual_sha,
        "precision": args.precision,
        "output_shape": list(tr_out.shape),
        "trace_max_abs_diff": trace_diff,
    }
    if args.trace_only:
        out_json = args.out_dir / "mnv4_dbnet_trace_parity.json"
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[PASS] Trace-only verification complete -> {out_json}", flush=True)
        return 0

    import coremltools as ct

    cprec = ct.precision.FLOAT16 if args.precision == "fp16" else ct.precision.FLOAT32
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS16,
        compute_precision=cprec,
        inputs=[ct.TensorType(name="image_norm", shape=(1, 3, 960, 960), dtype=np.float32)],
        outputs=[ct.TensorType(name="prob_map", dtype=np.float32)],
    )
    out_pkg = args.out_dir / args.output_name
    mlmodel.save(str(out_pkg))
    print(f"[EXPORT] Saved {out_pkg} ({args.precision})", flush=True)

    # Mandatory macOS Core ML .predict() parity check (CPU_ONLY avoids virtualized macos-15 Metal/MPSGraph crashes)
    ml_eval = ct.models.MLModel(str(out_pkg), compute_units=ct.ComputeUnit.CPU_ONLY)
    pred = ml_eval.predict({"image_norm": sample.numpy()})["prob_map"]
    cm_diff = float(np.max(np.abs(ref - pred)))
    cm_mean = float(np.mean(np.abs(ref - pred)))
    atol = 0.03 if args.precision == "fp16" else 1e-3
    passed = bool(pred.shape == (1, 2, 960, 960) and np.isfinite(pred).all() and cm_diff <= atol)
    report["coreml_max_abs_diff"] = cm_diff
    report["coreml_mean_abs_diff"] = cm_mean
    report["coreml_passed"] = passed
    out_json = args.out_dir / "mnv4_dbnet_coreml_parity.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[COREML {args.precision.upper()}] passed={passed} max_abs={cm_diff:.4f} mean_abs={cm_mean:.5f} -> {out_json}", flush=True)
    if not passed:
        raise RuntimeError(f"Core ML parity failed: max_abs={cm_diff} > {atol}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
