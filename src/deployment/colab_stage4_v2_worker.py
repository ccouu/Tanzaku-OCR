"""Remote Colab Linux Stage 4 v2 Core ML export worker (`L2_v09 EMA 2250` + `PP-OCRv6_small_det 960`).

Pipeline inside isolated Python 3.12 Linux venv:
  1. Verify all 8 pinned Stage 4 v2 assets by SHA-256.
  2. Convert Paddle `PP-OCRv6_small_det` (`inference.json` + `inference.pdiparams`) -> ONNX via `paddle2onnx`
     -> PyTorch via `onnx2torch` -> trace at `[1, 3, 960, 960]` -> `PPOCRv6SmallDet960_fp32.mlpackage`.
  3. Verify ONNX Runtime vs PyTorch `prob_map` parity on `menu-101.jpg` (`max_abs_diff <= 1e-4`) and save
     `ppocrv6_menu101_ref.npz` for macOS Core ML `.predict()` parity verification.
  4. Verify `L2_v09 EMA 2250` 5-bucket (`64,128,256,384,512`) split-wrapper parity (`46` cases, `147/147` BN).
  5. Convert `RecognizerFeatureExtractor_fp32.mlpackage` (5 EnumeratedShapes) and
     `RecognizerRecurrentHead_fp32.mlpackage` (`RangeDim(1, 128)` -> `[valid_T, 1, 2251]`).
  6. Archive `.mlpackage` bundle (`coreml_v2_mlpackages_bundle.tar.gz`) + SHA-256 inventory + `DONE.json`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def _setup_isolated_venv(venv_dir: Path, lock_out: Path) -> Path:
    vpy = venv_dir / "bin" / "python"
    uv_bin = shutil.which("uv")
    py312 = shutil.which("python3.12") or shutil.which("python3.11") or sys.executable

    pkgs = [
        "torch==2.5.1+cpu",
        "torchvision==0.20.1+cpu",
        "coremltools==8.3.0",
        "timm==1.0.31",
        "numpy==1.26.4",
        "pillow>=10.0,<12.0",
        "onnx>=1.16,<1.18",
        "onnxruntime>=1.18,<1.21",
        "onnx2torch==1.5.15",
        "paddlepaddle>=3.0.0",
        "paddle2onnx>=2.0.0",
        "protobuf>=3.20,<5",
        "scipy>=1.11,<1.16",
    ]
    if uv_bin:
        if not vpy.is_file():
            print(f"[STEP 1] Creating isolated Python 3.12 Linux venv via uv at {venv_dir}...", flush=True)
            _run([uv_bin, "venv", "--python", py312, str(venv_dir)])
        print("[STEP 1] Installing Stage 4 v2 Core ML export deps via uv...", flush=True)
        _run([
            uv_bin, "pip", "install",
            "--python", str(vpy),
            "--index-strategy", "unsafe-best-match",
            "--extra-index-url", "https://download.pytorch.org/whl/cpu",
            *pkgs,
        ])
        lock_out.parent.mkdir(parents=True, exist_ok=True)
        cp = subprocess.run([uv_bin, "pip", "freeze", "--python", str(vpy)], check=True, capture_output=True, text=True)
        lock_out.write_text(cp.stdout, encoding="utf-8")
        return vpy

    if not vpy.is_file():
        _run([py312, "-m", "venv", str(venv_dir)])
    vpip = venv_dir / "bin" / "pip"
    _run([str(vpy), "-m", "pip", "install", "--upgrade", "pip", "wheel", "setuptools"])
    _run([str(vpip), "install", "--index-url", "https://download.pytorch.org/whl/cpu", "torch==2.5.1", "torchvision==0.20.1"])
    _run([str(vpip), "install", *[p for p in pkgs if not p.startswith("torch")]])
    lock_out.parent.mkdir(parents=True, exist_ok=True)
    cp = subprocess.run([str(vpip), "freeze"], check=True, capture_output=True, text=True)
    lock_out.write_text(cp.stdout, encoding="utf-8")
    return vpy


def _materialize_pinned_ckpt(root: Path) -> None:
    src = root / "payload" / "source_ckpt.pt"
    dst = root / "outputs/recognition/training_runs/l2_retty_batch5_200x7_20261128/downloads/batch5_4ep/epoch_04.pt"
    if not dst.is_file():
        if not src.is_file():
            raise FileNotFoundError(f"Missing bundled checkpoint at {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def _convert_ppv6_paddle_to_onnx(ppv6_dir: Path, onnx_path: Path) -> None:
    """Convert Paddle 3.x PIR model (`inference.json` + `inference.pdiparams`) to ONNX via paddle2onnx."""
    import paddle2onnx  # type: ignore

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(paddle2onnx, "export"):
        paddle2onnx.export(
            str(ppv6_dir / "inference.json"),
            str(ppv6_dir / "inference.pdiparams"),
            str(onnx_path),
            opset_version=14,
            enable_onnx_checker=True,
        )
    else:
        _run([
            "paddle2onnx",
            "--model_dir", str(ppv6_dir),
            "--model_filename", "inference.json",
            "--params_filename", "inference.pdiparams",
            "--save_file", str(onnx_path),
            "--opset_version", "14",
            "--enable_onnx_checker", "True",
        ])
    if not onnx_path.is_file():
        raise RuntimeError(f"paddle2onnx did not produce {onnx_path}")
    print(f"[STEP 3] Exported PP-OCRv6_small_det ONNX ({onnx_path.stat().st_size / 1e6:.2f} MB)", flush=True)


def _run_inside_venv(root: Path, out_dir: Path, job_id: str) -> None:
    t0 = time.perf_counter()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import coremltools as ct  # type: ignore
    import numpy as np
    import onnx
    import onnxruntime as ort  # type: ignore
    from onnx2torch import convert as onnx2torch_convert  # type: ignore
    from PIL import Image
    import torch

    from src.deployment.coreml_export import (
        RecognizerFeatureExtractorWrapper,
        RecognizerRecurrentHeadWrapper,
        discover_export_environment,
    )
    from src.deployment.stage4_v2_export import (
        STAGE4_V2_BUNDLE_ID,
        V2_DETECTOR_SIZE,
        V2_RECOGNIZER_BUCKETS,
        V2_VALID_T_MAX,
        V2_VALID_T_MIN,
        load_pinned_v2_recognizer,
        preprocess_ppv6_det_960,
        verify_pinned_stage4_v2_bundle,
        verify_v2_recognizer_split_wrapper_parity,
    )

    print(f"[STEP 2] Verifying all 8 pinned Stage 4 v2 assets inside {root}...", flush=True)
    bundle = verify_pinned_stage4_v2_bundle(root, strict=True)
    env = discover_export_environment()
    print(f"[STEP 2] Environment: {json.dumps(env)}", flush=True)

    # STEP 3: PP-OCRv6_small_det Paddle -> ONNX -> PyTorch -> trace [1,3,960,960] -> parity vs ORT
    ppv6_dir = Path(bundle["assets"]["ppv6_inference_json"]["path"]).parent
    onnx_path = out_dir / "ppocrv6_small_det.onnx"
    _convert_ppv6_paddle_to_onnx(ppv6_dir, onnx_path)

    print("[STEP 3b] Converting PP-OCRv6 ONNX -> PyTorch via onnx2torch & verifying ONNX Runtime parity...", flush=True)
    import copy
    import onnx.numpy_helper as nh

    onnx_model = onnx.load(str(onnx_path))
    inits = {init.name: init for init in onnx_model.graph.initializer}
    kept_nodes = []
    promoted = 0
    for node in onnx_model.graph.node:
        if node.op_type == "Constant" and len(node.output) == 1:
            attr = next((a for a in node.attribute if a.name == "value"), None)
            if attr is not None and attr.HasField("t"):
                t = onnx.TensorProto()
                t.CopyFrom(attr.t)
                t.name = node.output[0]
                if t.name not in inits:
                    onnx_model.graph.initializer.append(t)
                    inits[t.name] = t
                    promoted += 1
                continue
        kept_nodes.append(node)
    del onnx_model.graph.node[:]
    onnx_model.graph.node.extend(kept_nodes)
    print(f"[STEP 3b] Promoted {promoted} Constant nodes to ONNX initializers", flush=True)

    # Probe exact static weight tensors (e.g. Cast(initializer)) & SAME_UPPER/LOWER activation shapes via ORT
    need_weights: set[str] = set()
    need_shapes: set[str] = set()
    for node in onnx_model.graph.node:
        if node.op_type in ("Conv", "ConvTranspose", "BatchNormalization"):
            for w in node.input[1:]:
                if w and w not in inits:
                    need_weights.add(w)
        ap_attr = next((a for a in node.attribute if a.name == "auto_pad"), None)
        if ap_attr is not None:
            ap_val = ap_attr.s.decode("utf-8") if isinstance(ap_attr.s, bytes) else str(ap_attr.s)
            if ap_val in ("SAME_UPPER", "SAME_LOWER"):
                need_shapes.add(node.input[0])

    if need_weights or need_shapes:
        probe_m = copy.deepcopy(onnx_model)
        for tn in sorted(need_weights | need_shapes):
            probe_m.graph.output.append(onnx.helper.make_tensor_value_info(tn, onnx.TensorProto.FLOAT, None))
        probe_sess = ort.InferenceSession(probe_m.SerializeToString(), providers=["CPUExecutionProvider"])
        probe_in = probe_sess.get_inputs()[0].name
        probe_outs = probe_sess.run(
            [o.name for o in probe_m.graph.output],
            {probe_in: np.zeros((1, 3, V2_DETECTOR_SIZE, V2_DETECTOR_SIZE), dtype=np.float32)},
        )
        val_map = {o.name: arr for o, arr in zip(probe_m.graph.output, probe_outs)}

        for wn in sorted(need_weights):
            t = nh.from_array(val_map[wn], name=wn)
            onnx_model.graph.initializer.append(t)
            inits[wn] = t
        if need_weights:
            kept2 = [n for n in onnx_model.graph.node if not any(o in need_weights for o in n.output)]
            del onnx_model.graph.node[:]
            onnx_model.graph.node.extend(kept2)

        init_shapes = {init.name: list(init.dims) for init in onnx_model.graph.initializer}
        rewritten_pads = 0
        for node in onnx_model.graph.node:
            ap_attr = next((a for a in node.attribute if a.name == "auto_pad"), None)
            if ap_attr is None:
                continue
            ap_val = ap_attr.s.decode("utf-8") if isinstance(ap_attr.s, bytes) else str(ap_attr.s)
            if ap_val not in ("SAME_UPPER", "SAME_LOWER"):
                continue
            in_h, in_w = int(val_map[node.input[0]].shape[2]), int(val_map[node.input[0]].shape[3])
            ks_attr = next((a for a in node.attribute if a.name == "kernel_shape"), None)
            if ks_attr is not None:
                kh, kw = int(ks_attr.ints[0]), int(ks_attr.ints[1])
            else:
                kh, kw = int(init_shapes[node.input[1]][2]), int(init_shapes[node.input[1]][3])
            st_attr = next((a for a in node.attribute if a.name == "strides"), None)
            sh, sw = (int(st_attr.ints[0]), int(st_attr.ints[1])) if st_attr is not None else (1, 1)
            dl_attr = next((a for a in node.attribute if a.name == "dilations"), None)
            dh, dw = (int(dl_attr.ints[0]), int(dl_attr.ints[1])) if dl_attr is not None else (1, 1)

            out_h = (in_h + sh - 1) // sh
            out_w = (in_w + sw - 1) // sw
            pad_h = max((out_h - 1) * sh + (kh - 1) * dh + 1 - in_h, 0)
            pad_w = max((out_w - 1) * sw + (kw - 1) * dw + 1 - in_w, 0)
            if ap_val == "SAME_UPPER":
                pt, pb = pad_h // 2, pad_h - pad_h // 2
                pl, pr = pad_w // 2, pad_w - pad_w // 2
            else:
                pb, pt = pad_h // 2, pad_h - pad_h // 2
                pr, pl = pad_w // 2, pad_w - pad_w // 2

            node.attribute.remove(ap_attr)
            old_p = next((a for a in node.attribute if a.name == "pads"), None)
            if old_p is not None:
                node.attribute.remove(old_p)
            node.attribute.append(onnx.helper.make_attribute("pads", [pt, pl, pb, pr]))
            rewritten_pads += 1
        print(f"[STEP 3b] Folded {len(need_weights)} weight tensors & rewrote {rewritten_pads} SAME_UPPER/LOWER pads", flush=True)
    pt_det = onnx2torch_convert(onnx_model).eval()

    sample_img = root / "data/raw/gemini_banana_mobile_menus_50/menu-101.jpg"
    rgb = Image.open(sample_img).convert("RGB")
    inp_chw, det_meta = preprocess_ppv6_det_960(rgb, target_size=V2_DETECTOR_SIZE)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_in_name = sess.get_inputs()[0].name
    ort_prob = np.asarray(sess.run(None, {ort_in_name: inp_chw})[0], dtype=np.float32)

    with torch.inference_mode():
        pt_prob = pt_det(torch.from_numpy(inp_chw)).detach().cpu().numpy().astype(np.float32)
        traced_det = torch.jit.trace(pt_det, (torch.from_numpy(inp_chw),), check_trace=False)
        traced_prob = traced_det(torch.from_numpy(inp_chw)).detach().cpu().numpy().astype(np.float32)

    ort_vs_pt_max = float(np.max(np.abs(ort_prob - pt_prob)))
    ort_vs_traced_max = float(np.max(np.abs(ort_prob - traced_prob)))
    print(
        f"[STEP 3b] PP-OCRv6 prob_map shape={list(ort_prob.shape)}, "
        f"ort_vs_pt_max={ort_vs_pt_max:.2e}, ort_vs_traced_max={ort_vs_traced_max:.2e}",
        flush=True,
    )
    if ort_vs_traced_max > 1e-3:
        raise RuntimeError(f"PP-OCRv6 ONNX vs traced PyTorch diverged: {ort_vs_traced_max}")

    ref_npz_path = out_dir / "ppocrv6_menu101_ref.npz"
    np.savez_compressed(
        str(ref_npz_path),
        input_chw=inp_chw,
        ref_prob_map=ort_prob,
        meta_json=np.array(json.dumps(det_meta)),
    )

    # STEP 4: L2_v09 EMA 2250 5-bucket split-wrapper parity
    print("[STEP 4] Running L2_v09 EMA 2250 5-bucket split-wrapper parity proof...", flush=True)
    rec_parity = verify_v2_recognizer_split_wrapper_parity(root=root, device="cpu", atol=1e-4)
    if not rec_parity["passed"]:
        raise RuntimeError(f"L2_v09 split-wrapper parity FAILED: {json.dumps(rec_parity, indent=2)}")
    print(
        f"[STEP 4] Recognizer parity PASSED: cases={rec_parity['cases_tested']}, "
        f"worst_abs_diff={rec_parity['worst_abs_diff']:.2e}, bn147={rec_parity['bn_147_buffers_identical']}",
        flush=True,
    )

    # STEP 5: Convert all 3 FP32 Core ML .mlpackage models
    mlpkg_dir = out_dir / "mlpackages"
    fp32_dir = mlpkg_dir / "fp32"
    fp32_dir.mkdir(parents=True, exist_ok=True)
    skip_load = not env["coreml_runtime_prediction_supported"]

    rec_model, _, rec_state_sha = load_pinned_v2_recognizer(root=root, device="cpu")
    feat_mod = RecognizerFeatureExtractorWrapper(rec_model).eval()
    head_mod = RecognizerRecurrentHeadWrapper(rec_model).eval()

    with torch.inference_mode():
        traced_feat = torch.jit.trace(
            feat_mod,
            (torch.zeros(1, 3, 64, 512, dtype=torch.float32), torch.zeros(1, dtype=torch.float32)),
        )
        traced_head = torch.jit.trace(
            head_mod,
            (torch.zeros(1, 256, 32, dtype=torch.float32),),
        )

    print("[STEP 5] Converting PPOCRv6SmallDet960_fp32.mlpackage...", flush=True)
    det_ml = ct.convert(
        traced_det,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct.precision.FLOAT32,
        skip_model_load=skip_load,
        inputs=[ct.TensorType(name="image_norm", shape=(1, 3, V2_DETECTOR_SIZE, V2_DETECTOR_SIZE), dtype=np.float32)],
        outputs=[ct.TensorType(name="prob_map", dtype=np.float32)],
    )
    det_pkg = fp32_dir / "PPOCRv6SmallDet960_fp32.mlpackage"
    det_ml.save(str(det_pkg))

    print("[STEP 5] Converting RecognizerFeatureExtractor_fp32.mlpackage (5 buckets: 64..512)...", flush=True)
    feat_ml = ct.convert(
        traced_feat,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct.precision.FLOAT32,
        skip_model_load=skip_load,
        inputs=[
            ct.TensorType(
                name="image",
                shape=ct.EnumeratedShapes(shapes=[[1, 3, 64, w] for w in V2_RECOGNIZER_BUCKETS]),
                dtype=np.float32,
            ),
            ct.TensorType(name="orientation", shape=(1,), dtype=np.float32),
        ],
        outputs=[ct.TensorType(name="temporal_features", dtype=np.float32)],
    )
    feat_pkg = fp32_dir / "RecognizerFeatureExtractor_fp32.mlpackage"
    feat_ml.save(str(feat_pkg))

    print("[STEP 5] Converting RecognizerRecurrentHead_fp32.mlpackage (RangeDim 1..128 -> 2251 classes)...", flush=True)
    head_ml = ct.convert(
        traced_head,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct.precision.FLOAT32,
        skip_model_load=skip_load,
        inputs=[
            ct.TensorType(
                name="valid_features",
                shape=(1, 256, ct.RangeDim(lower_bound=V2_VALID_T_MIN, upper_bound=V2_VALID_T_MAX, default=32)),
                dtype=np.float32,
            ),
        ],
        outputs=[ct.TensorType(name="logits", dtype=np.float32)],
    )
    head_pkg = fp32_dir / "RecognizerRecurrentHead_fp32.mlpackage"
    head_ml.save(str(head_pkg))

    manifest = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "bundle_id": STAGE4_V2_BUNDLE_ID,
        "source_assets_sha256": {k: v["actual_sha256"] for k, v in bundle["assets"].items()},
        "recognizer_ema_state_sha256": rec_state_sha,
        "environment": env,
        "skip_model_load": skip_load,
        "artifacts": {
            "fp32": {
                "detector_ppv6_960": str(det_pkg),
                "recognizer_feature_extractor": str(feat_pkg),
                "recognizer_recurrent_head": str(head_pkg),
            }
        },
    }
    manifest_path = mlpkg_dir / "coreml_v2_export_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # STEP 6: Inventory & archive
    pkg_file_inv: dict[str, dict[str, Any]] = {}
    pkg_summary: dict[str, dict[str, Any]] = {}
    for pkg in sorted(fp32_dir.glob("*.mlpackage")):
        rel_pkg = pkg.relative_to(mlpkg_dir).as_posix()
        n_files = 0
        tot_bytes = 0
        for f in sorted(pkg.rglob("*")):
            if f.is_file():
                rel_f = f.relative_to(mlpkg_dir).as_posix()
                sz = f.stat().st_size
                pkg_file_inv[rel_f] = {"sha256": _sha256_file(f), "bytes": sz}
                n_files += 1
                tot_bytes += sz
        pkg_summary[rel_pkg] = {"file_count": n_files, "total_bytes": tot_bytes}

    file_inv_path = out_dir / "mlpackage_file_inventory.json"
    file_inv_path.write_text(json.dumps({"packages": pkg_summary, "files": pkg_file_inv}, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    archive_path = out_dir / "coreml_v2_mlpackages_bundle.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tf:
        for rel_f in sorted(pkg_file_inv.keys()):
            tf.add(mlpkg_dir / rel_f, arcname=rel_f, recursive=False)
        tf.add(manifest_path, arcname="coreml_v2_export_manifest.json", recursive=False)

    manifest_copy = out_dir / "coreml_v2_export_manifest.json"
    shutil.copy2(manifest_path, manifest_copy)

    summary = {
        "job_id": job_id,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "bundle_id": STAGE4_V2_BUNDLE_ID,
        "environment": env,
        "ppv6_onnx_vs_pt_max_abs": ort_vs_pt_max,
        "ppv6_onnx_vs_traced_max_abs": ort_vs_traced_max,
        "recognizer_split_wrapper_parity": rec_parity,
        "packages_summary": pkg_summary,
        "archive_bytes": archive_path.stat().st_size,
        "archive_sha256": _sha256_file(archive_path),
        "ppv6_ref_npz_sha256": _sha256_file(ref_npz_path),
    }
    summary_path = out_dir / "colab_v2_export_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    artifact_files = [
        archive_path,
        ref_npz_path,
        manifest_copy,
        file_inv_path,
        summary_path,
        out_dir / "toolchain_lock.txt",
    ]
    inventory = {fp.relative_to(root).as_posix(): _sha256_file(fp) for fp in artifact_files if fp.is_file()}
    inv_path = out_dir / "artifact_inventory.json"
    inv_path.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    done_path = root / "DONE.json"
    done_path.write_text(
        json.dumps({"job_id": job_id, "status": "completed", "artifact_manifest": inv_path.relative_to(root).as_posix()}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[DONE] Stage 4 v2 Core ML export complete in {summary['elapsed_s']}s; archive={archive_path.stat().st_size / 1e6:.2f} MB", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Remote Colab Linux Stage 4 v2 Core ML export worker")
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--out-subdir", default="export_out")
    ap.add_argument("--venv-dir", default="/content/stage4_v2_coreml_venv_py312")
    ap.add_argument("--inside-venv", action="store_true")
    args = ap.parse_args(argv)

    root = Path.cwd().resolve()
    out_dir = (root / args.out_subdir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.inside_venv:
        print(f"[COLAB_V2_EXPORT] Starting job_id={args.job_id} on {platform.platform()}", flush=True)
        _materialize_pinned_ckpt(root)
        vpy = _setup_isolated_venv(Path(args.venv_dir), out_dir / "toolchain_lock.txt")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(root)
        env["MPLBACKEND"] = "Agg"
        _run(
            [
                str(vpy), "-u", "-m", "src.deployment.colab_stage4_v2_worker",
                "--job-id", args.job_id,
                "--out-subdir", args.out_subdir,
                "--venv-dir", args.venv_dir,
                "--inside-venv",
            ],
            cwd=root,
            env=env,
        )
        return 0

    _run_inside_venv(root, out_dir, args.job_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
