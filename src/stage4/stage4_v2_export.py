"""Stage 4 v2 Core ML export & runtime parity (`L2_v09 EMA 2250` + `PP-OCRv6_small_det 960`).

Design invariants:
  - Recognizer: `L2_v09` (`h4_k41`, `ema`, `2,250` chars + blank `0` = `2,251` classes, `147/147` frozen BN).
  - Normalization: `per_crop_std(std_floor=0.05, valid_only=True)` over `[0, valid_W)` before replicate-padding.
  - Width buckets: `(64, 128, 256, 384, 512)` (all 5 buckets in `RecognizerFeatureExtractor_fp32.mlpackage`).
  - Exact valid-prefix BiLSTM slicing: host slices `temporal_features[:, :, :valid_T]` (`valid_T = ceil(valid_W / 4)`)
    BEFORE `RecognizerRecurrentHead_fp32.mlpackage` (`RangeDim(1, 128)` -> `[valid_T, 1, 2251]`).
  - Detector: `PP-OCRv6_small_det` (`PPOCRv6SmallDet960_fp32.mlpackage`), fixed `[1, 3, 960, 960]` BGR ImageNet-normalized
    top-left resized input (0.0 pad on right/bottom) -> `[1, 1, 960, 960]` DBNet probability map.
  - Shipped precision: FP32 only (matches validated Mac/iPhone parity policy).
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import sys
from typing import Any, Optional

import numpy as np
from PIL import Image
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.bn_calibration import snapshot_bn_buffers, verify_bn_buffers_identical
from src.recognition.checkpointing import resolve_checkpoint_state
from src.recognition.model import ARCH_SPECS, MenuRecognizer, load_recognizer_state
from src.stage4.bundle_manifest import sha256_file
from src.stage4.coreml_export import (
    RecognizerFeatureExtractorWrapper,
    RecognizerRecurrentHeadWrapper,
    _canonical_greedy_from_logits,
    _levenshtein,
    compute_model_state_sha256,
    discover_export_environment,
)

STAGE4_V2_BUNDLE_ID = "stage4_l2v09_ema_2250_ppv6_lmv2_lexv3_20261128"
V2_RECOGNIZER_BUCKETS: tuple[int, ...] = (64, 128, 256, 384, 512)
V2_VALID_T_MIN = 1
V2_VALID_T_MAX = 128
V2_STD_FLOOR = 0.05
V2_DETECTOR_SIZE = 960
V2_DET_IMAGENET_MEAN = (0.485, 0.456, 0.406)
V2_DET_IMAGENET_STD = (0.229, 0.224, 0.225)
TARGET_IOS_VERSION = "iOS17"

PINNED_STAGE4_V2_ASSETS: dict[str, dict[str, str]] = {
    "ocr_checkpoint_ema": {
        "rel_path": "outputs/recognition/experiments/l2_retty_batch5_200x7_20261128/downloads/batch5_4ep/epoch_04.pt",
        "expected_sha256": "7448c590c1919b18a23e856d94c2d27bd97edca74f1c49c6c51e32789293665b",
        "state_key": "ema",
    },
    "vocab_2250": {
        "rel_path": "checkpoints/l2_v08/vocab.json",
        "expected_sha256": "0eddfcbf64e19954a37a43eb0b445a8eaff807e00aa8f37b27af0bfc088e58bb",
    },
    "ppv6_inference_json": {
        "rel_path": "outputs/stage4/coreml_export_l2v09_ppv6_20261128/ppv6_model/inference.json",
        "expected_sha256": "89240f689a4a77aad75ef55a8df0a15c8e1d4980a327d17e58f24bbadde5aeab",
    },
    "ppv6_inference_pdiparams": {
        "rel_path": "outputs/stage4/coreml_export_l2v09_ppv6_20261128/ppv6_model/inference.pdiparams",
        "expected_sha256": "5043d4ccc8d63402ccea8feefcee4db57077431a873e78d2191836a178a492da",
    },
    "ppv6_inference_yml": {
        "rel_path": "outputs/stage4/coreml_export_l2v09_ppv6_20261128/ppv6_model/inference.yml",
        "expected_sha256": "193f435274bf9f0b5f71a929bbfbcf148282df7e633b34e7c373e8f44741b516",
    },
    "char_lm_v2": {
        "rel_path": "outputs/recognition/validation/char_lm_followup_20261119/candidates/char_lm_4g_hp1010_v2.json.gz",
        "expected_sha256": "58721de9d92d9daf165dfc64d3f979b1ff9da83d253a6d2e11a2a7c8f99fbefb",
    },
    "lexicon_index_v3": {
        "rel_path": "data/processed/lexicon/lexicon_index_v3_22112026.json.gz",
        "expected_sha256": "192059a006582c3034a638dea4d0b27bb925e37750c73bf0f58d8614802d0fc5",
    },
    "culinary_menu_db": {
        "rel_path": "data/processed/lexicon/culinary_menu.db",
        "expected_sha256": "ce8553abe75bce77bdb860da7d3773aabed975b8d74a5c1620ccca268bd39e59",
    },
}


def verify_pinned_stage4_v2_bundle(root: Path = ROOT, *, strict: bool = True) -> dict[str, Any]:
    """Verify all 8 pinned Stage 4 v2 assets exist and match their exact SHA-256 digests."""
    verified: dict[str, Any] = {}
    mismatches: list[str] = []
    for key, spec in PINNED_STAGE4_V2_ASSETS.items():
        p = (root / spec["rel_path"]).resolve()
        if not p.is_file():
            mismatches.append(f"{key}: missing file {p}")
            verified[key] = {"path": str(p), "rel_path": spec["rel_path"], "exists": False, "sha256_ok": False}
            continue
        actual = sha256_file(p)
        ok = actual == spec["expected_sha256"]
        if not ok:
            mismatches.append(f"{key}: SHA mismatch ({actual} != {spec['expected_sha256']})")
        verified[key] = {
            "path": str(p),
            "rel_path": spec["rel_path"],
            "exists": True,
            "bytes": p.stat().st_size,
            "expected_sha256": spec["expected_sha256"],
            "actual_sha256": actual,
            "sha256_ok": ok,
        }
    if strict and mismatches:
        raise RuntimeError("Pinned Stage 4 v2 asset bundle verification failed:\n" + "\n".join(mismatches))
    return {
        "bundle_id": STAGE4_V2_BUNDLE_ID,
        "all_verified": len(mismatches) == 0,
        "mismatches": mismatches,
        "assets": verified,
        "interfaces": {
            "detector": {
                "model": "PP-OCRv6_small_det",
                "input_size": V2_DETECTOR_SIZE,
                "input_color": "BGR",
                "thresh": 0.20,
                "box_thresh": 0.45,
                "unclip_ratio": 1.4,
                "anisotropic_split": True,
            },
            "recognizer": {
                "version": "L2_v09",
                "arm": "ema",
                "arch": "h4_k41",
                "vocab_size": 2250,
                "output_classes": 2251,
                "precision": "fp32",
                "height": 64,
                "buckets": list(V2_RECOGNIZER_BUCKETS),
                "normalization": {"mode": "per_crop_std", "std_floor": V2_STD_FLOOR, "valid_only": True},
                "overlap512_px": 100,
                "vertical_rotation": "once_only_ccw_90",
                "bn_buffers_frozen": 147,
            },
        },
    }


def load_pinned_v2_recognizer(root: Path = ROOT, device: str = "cpu") -> tuple[MenuRecognizer, dict[str, Any], str]:
    """Load pinned L2_v09 EMA 2250 recognizer with strict SHA-256 and 147-BN verification."""
    bundle = verify_pinned_stage4_v2_bundle(root, strict=True)
    assets = bundle["assets"]
    vocab = json.loads(Path(assets["vocab_2250"]["path"]).read_text(encoding="utf-8"))
    chars = vocab["characters"]
    assert len(chars) == 2250, f"Expected 2250 vocab chars, got {len(chars)}"
    sd, _, _, _ = resolve_checkpoint_state(
        Path(assets["ocr_checkpoint_ema"]["path"]),
        arm_key="ema",
        expected_sha256=assets["ocr_checkpoint_ema"]["expected_sha256"],
    )
    model = MenuRecognizer(len(chars) + 1, use_bilstm=True, **ARCH_SPECS["h4_k41"])
    load_recognizer_state(model, sd)
    bn_ref = snapshot_bn_buffers(model)
    assert len(bn_ref) == 147, f"Expected 147 BN buffers, got {len(bn_ref)}"
    model.to(torch.device(device)).eval()
    state_sha = compute_model_state_sha256(model)
    return model, bundle, state_sha


def preprocess_crop_per_crop_std(
    rgb_img: Image.Image,
    *,
    bucket_width: int,
    valid_width: int | None = None,
    std_floor: float = V2_STD_FLOOR,
) -> tuple[torch.Tensor, int]:
    """Prepare [1, 3, 64, bucket_width] float32 tensor with per_crop_std(std_floor=0.05, valid_only=True)
    and physical replicate-padding on the right edge (matching L2_v08/L2_v09 training & eval).
    """
    rgb = rgb_img.convert("RGB")
    if rgb.height != 64:
        rw = max(1, min(bucket_width, int(round(rgb.width * 64.0 / rgb.height))))
        rgb = rgb.resize((rw, 64), Image.Resampling.BICUBIC)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0  # [64, W, 3]
    w = arr.shape[1]
    vw = int(valid_width) if valid_width is not None else w
    vw = max(1, min(vw, w, bucket_width))
    if w < bucket_width:
        pad = np.repeat(arr[:, w - 1 : w, :], bucket_width - w, axis=1)
        arr = np.concatenate([arr, pad], axis=1)
    elif w > bucket_width:
        arr = arr[:, :bucket_width, :]
    chw = torch.from_numpy(arr.transpose(2, 0, 1).copy())  # [3, 64, bucket_width]
    ref = chw[..., :vw] if 0 < vw < chw.shape[-1] else chw
    m = ref.mean(dim=(-2, -1), keepdim=True)
    s = ref.std(dim=(-2, -1), keepdim=True, unbiased=False).clamp(min=float(std_floor))
    norm = (chw - m) / s
    return norm[None, ...], vw


def preprocess_ppv6_det_960(rgb: Image.Image, target_size: int = V2_DETECTOR_SIZE) -> tuple[np.ndarray, dict[str, float]]:
    """Resize RGB image preserving aspect ratio (max side == target_size), place at top-left of
    target_size x target_size canvas, convert to BGR ImageNet-normalized float32 with 0.0 right/bottom pad.
    """
    src_w, src_h = rgb.size
    gain = float(target_size) / float(max(src_w, src_h))
    new_w = max(32, min(target_size, int(round(src_w * gain))))
    new_h = max(32, min(target_size, int(round(src_h * gain))))
    resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
    arr_rgb = np.asarray(resized, dtype=np.float32) / 255.0  # [new_h, new_w, 3] RGB
    arr_bgr = arr_rgb[:, :, ::-1]  # BGR matching PP-OCRv6 inference.yml
    mean = np.array(V2_DET_IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(V2_DET_IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    norm_bgr = (arr_bgr - mean) / std
    canvas = np.zeros((target_size, target_size, 3), dtype=np.float32)
    canvas[:new_h, :new_w, :] = norm_bgr
    chw = np.transpose(canvas, (2, 0, 1))[None, ...].copy()  # [1, 3, 960, 960]
    meta = {
        "src_w": float(src_w),
        "src_h": float(src_h),
        "new_w": float(new_w),
        "new_h": float(new_h),
        "gain_x": float(new_w) / float(src_w),
        "gain_y": float(new_h) / float(src_h),
    }
    return chw, meta


def verify_v2_recognizer_split_wrapper_parity(
    *,
    root: Path = ROOT,
    device: str = "cpu",
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Prove exact PyTorch parity of split wrappers vs L2_v09 EMA across ALL 5 buckets (64..512)."""
    model, bundle, state_sha_before = load_pinned_v2_recognizer(root=root, device=device)
    bn_ref = snapshot_bn_buffers(model)
    feat_wrapper = RecognizerFeatureExtractorWrapper(model).eval()
    rec_wrapper = RecognizerRecurrentHeadWrapper(model).eval()

    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(20261128)

    bucket_valid_widths: dict[int, tuple[int, ...]] = {
        64: (4, 15, 32, 48, 61, 64),
        128: (65, 81, 100, 125, 128),
        256: (129, 177, 253, 256),
        384: (257, 319, 381, 384),
        512: (385, 447, 509, 512),
    }

    cases_report: list[dict[str, Any]] = []
    worst_abs_diff = 0.0
    greedy_mismatches = 0

    with torch.inference_mode():
        for bucket_w, valid_widths in bucket_valid_widths.items():
            img = torch.randn((1, 3, 64, bucket_w), generator=gen, dtype=torch.float32).to(dev)
            for ori in (0, 1):
                ori_t = torch.tensor([float(ori)], dtype=torch.float32, device=dev)
                ori_long = torch.tensor([ori], dtype=torch.int64, device=dev)
                temporal_feats = feat_wrapper(img, ori_t)
                expected_t_phys = bucket_w // 4
                assert tuple(temporal_feats.shape) == (1, 256, expected_t_phys)

                for vw in valid_widths:
                    vt = (vw + 3) // 4
                    assert 1 <= vt <= expected_t_phys
                    ref_logits = model(img, ori_long, torch.tensor([vt], dtype=torch.int64, device=dev))[:vt]
                    split_logits = rec_wrapper(temporal_feats[:, :, :vt])
                    assert ref_logits.shape == split_logits.shape == (vt, 1, 2251)
                    max_abs = float((ref_logits - split_logits).abs().max().item())
                    argmax_eq = ref_logits[:, 0, :].argmax(dim=-1).tolist() == split_logits[:, 0, :].argmax(dim=-1).tolist()
                    if not argmax_eq:
                        greedy_mismatches += 1
                    worst_abs_diff = max(worst_abs_diff, max_abs)
                    cases_report.append(
                        {
                            "bucket_w": bucket_w,
                            "orientation_flag": ori,
                            "valid_width": vw,
                            "valid_T": vt,
                            "max_abs_diff": round(max_abs, 9),
                            "argmax_identical": argmax_eq,
                        }
                    )

    bn_count = verify_bn_buffers_identical(model, bn_ref)
    bn_identical = bool(bn_count == 147)
    state_sha_after = compute_model_state_sha256(model)
    passed = (
        bn_identical
        and state_sha_before == state_sha_after
        and greedy_mismatches == 0
        and worst_abs_diff <= atol
    )
    return {
        "passed": passed,
        "bundle_id": bundle["bundle_id"],
        "cases_tested": len(cases_report),
        "buckets_tested": list(V2_RECOGNIZER_BUCKETS),
        "worst_abs_diff": worst_abs_diff,
        "greedy_mismatches": greedy_mismatches,
        "bn_147_buffers_checked": int(bn_count),
        "bn_147_buffers_identical": bn_identical,
        "state_sha256_unchanged": state_sha_before == state_sha_after,
    }


def verify_coreml_v2_runtime_parity(
    *,
    mlpackage_dir: Path,
    golden_fixtures_path: Path,
    ppv6_ref_npz: Path,
    root: Path = ROOT,
    model_loader: Any = None,
    _allow_mock_off_mac: bool = False,
) -> dict[str, Any]:
    """Mac-only Core ML FP32 `.predict()` parity validator for Stage 4 v2 (L2_v09 + PP-OCRv6_small_det)."""
    from src.recognition.canonical_ctc import fold_parenthesis_logits
    from src.recognition.label_normalization import normalize_digits, normalize_parentheses
    from src.recognition.long_line_inference import bucket_image, owned_tokens, window_ranges

    env = discover_export_environment()
    if not env["coreml_runtime_prediction_supported"] and not _allow_mock_off_mac:
        return {
            "status": "blocked_off_mac",
            "passed": False,
            "runtime_verified": False,
            "reason": f"Core ML runtime .predict() requires macOS; current host is {env['os']}.",
            "environment": env,
        }

    prec_dir = Path(mlpackage_dir).resolve() / "fp32"
    feat_path = prec_dir / "RecognizerFeatureExtractor_fp32.mlpackage"
    head_path = prec_dir / "RecognizerRecurrentHead_fp32.mlpackage"
    det_path = prec_dir / "PPOCRv6SmallDet960_fp32.mlpackage"

    if model_loader is None:
        missing = [str(p) for p in (feat_path, head_path, det_path) if not p.exists()]
        if missing:
            return {"status": "failed_missing_mlpackage", "passed": False, "runtime_verified": False, "reason": str(missing)}
        import coremltools as ct  # type: ignore

        model_loader = lambda p: ct.models.MLModel(str(p))

    feat_ml = model_loader(feat_path)
    head_ml = model_loader(head_path)
    det_ml = model_loader(det_path)

    golden_path = Path(golden_fixtures_path).resolve()
    golden_doc = json.loads(golden_path.read_text(encoding="utf-8"))
    golden_root = golden_path.parent

    rec_model, bundle, _ = load_pinned_v2_recognizer(root=root, device="cpu")
    vocab = json.loads(Path(bundle["assets"]["vocab_2250"]["path"]).read_text(encoding="utf-8"))
    chars = vocab["characters"]
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    i2c = {v: k for k, v in c2i.items()}

    # 1. Synthetic 5-bucket matrix
    gen = torch.Generator(device="cpu").manual_seed(20261128)
    bucket_widths: dict[int, tuple[int, ...]] = {
        64: (8, 32, 64),
        128: (68, 128),
        256: (132, 256),
        384: (260, 384),
        512: (388, 512),
    }
    synth_worst_abs = 0.0
    synth_mismatches = 0
    synth_cases = 0

    with torch.inference_mode():
        for bw, vws in bucket_widths.items():
            img_t = torch.randn((1, 3, 64, bw), generator=gen, dtype=torch.float32)
            img_np = img_t.numpy()
            for ori in (0, 1):
                feat_np = np.asarray(
                    feat_ml.predict({"image": img_np, "orientation": np.array([float(ori)], dtype=np.float32)})["temporal_features"],
                    dtype=np.float32,
                )
                for vw in vws:
                    vt = (vw + 3) // 4
                    ref_logits = rec_model(img_t, torch.tensor([ori], dtype=torch.int64), torch.tensor([vt], dtype=torch.int64))[:vt].numpy()
                    cm_logits = np.asarray(
                        head_ml.predict({"valid_features": np.ascontiguousarray(feat_np[:, :, :vt])})["logits"],
                        dtype=np.float32,
                    )
                    synth_worst_abs = max(synth_worst_abs, float(np.max(np.abs(ref_logits - cm_logits))))
                    if _canonical_greedy_from_logits(ref_logits, c2i, i2c) != _canonical_greedy_from_logits(cm_logits, c2i, i2c):
                        synth_mismatches += 1
                    synth_cases += 1

    # 2. Frozen OCR golden fixtures (per_crop_std + 5 buckets)
    golden_worst_abs = 0.0
    golden_mismatches: list[dict[str, Any]] = []
    ref_edits = cm_edits = total_truth_chars = 0

    with torch.inference_mode():
        for row in golden_doc["ocr_golden_fixtures"]:
            img_p = golden_root / row["image_rel"]
            ori = int(row["orientation_flag"])
            bucket = int(row["bucket"])
            vw = int(row["valid_width"])
            vt = int(row["valid_T"])
            with Image.open(img_p) as im:
                t_in, _ = preprocess_crop_per_crop_std(im, bucket_width=bucket, valid_width=vw)
            ref_logits = rec_model(t_in, torch.tensor([ori], dtype=torch.int64), torch.tensor([vt], dtype=torch.int64))[:vt].numpy()
            feat_np = np.asarray(
                feat_ml.predict({"image": t_in.numpy(), "orientation": np.array([float(ori)], dtype=np.float32)})["temporal_features"],
                dtype=np.float32,
            )
            cm_logits = np.asarray(
                head_ml.predict({"valid_features": np.ascontiguousarray(feat_np[:, :, :vt])})["logits"],
                dtype=np.float32,
            )
            golden_worst_abs = max(golden_worst_abs, float(np.max(np.abs(ref_logits - cm_logits))))
            cm_greedy = _canonical_greedy_from_logits(cm_logits, c2i, i2c)
            expected_greedy = str(row["greedy_ocr"])
            truth = str(row["truth"])
            if truth:
                total_truth_chars += len(truth)
                ref_edits += _levenshtein(expected_greedy, truth)
                cm_edits += _levenshtein(cm_greedy, truth)
            if cm_greedy != expected_greedy:
                golden_mismatches.append({"record_id": row["record_id"], "expected": expected_greedy, "coreml": cm_greedy})

        # 3. Long >512px overlap-100 multi-window fixture
        lf = golden_doc["long_line_multi_window_fixture"]
        long_p = golden_root / lf["image_rel"]
        with Image.open(long_p) as lim:
            ranges = window_ranges(lim.width, max_width=512, overlap=100)
            canon_paths = []
            for left, right in ranges:
                fitted, meta = bucket_image(lim.crop((left, 0, right, 64)), max_width=512)
                t_in, _ = preprocess_crop_per_crop_std(fitted, bucket_width=int(meta["canvas"]), valid_width=int(meta["valid_width"]))
                vl = int(meta["input_length"])
                feat_np = np.asarray(
                    feat_ml.predict({"image": t_in.numpy(), "orientation": np.array([0.0], dtype=np.float32)})["temporal_features"],
                    dtype=np.float32,
                )
                cm_logits = np.asarray(
                    head_ml.predict({"valid_features": np.ascontiguousarray(feat_np[:, :, :vl])})["logits"],
                    dtype=np.float32,
                )
                folded = fold_parenthesis_logits(torch.from_numpy(cm_logits), c2i, drop_aliases=False)
                canon_paths.append(folded[:vl, 0].argmax(-1).tolist())
            cm_long_text = normalize_digits(
                normalize_parentheses("".join(i2c.get(t, "") for t in owned_tokens(canon_paths, ranges)))
            ).strip()
        long_line_match = cm_long_text == lf["merged_canonical_greedy_ocr"]

    # 4. PP-OCRv6_small_det 960 probability-map parity against frozen ONNX/Paddle reference on menu-101.jpg
    ref_npz = np.load(str(ppv6_ref_npz))
    ref_input = np.asarray(ref_npz["input_chw"], dtype=np.float32)
    ref_prob = np.asarray(ref_npz["ref_prob_map"], dtype=np.float32)
    cm_prob = np.asarray(det_ml.predict({"image_norm": ref_input})["prob_map"], dtype=np.float32)
    det_max_abs = float(np.max(np.abs(ref_prob - cm_prob)))
    det_mean_abs = float(np.mean(np.abs(ref_prob - cm_prob)))
    ref_mask = ref_prob >= 0.20
    cm_mask = cm_prob >= 0.20
    inter = float(np.logical_and(ref_mask, cm_mask).sum())
    union = float(np.logical_or(ref_mask, cm_mask).sum())
    det_mask_iou = inter / max(union, 1.0)

    cer_delta_pp = round(
        ((100.0 * cm_edits / total_truth_chars) - (100.0 * ref_edits / total_truth_chars)) if total_truth_chars > 0 else 0.0,
        4,
    )

    passed = (
        synth_worst_abs <= 1e-3
        and golden_worst_abs <= 1e-3
        and synth_mismatches == 0
        and len(golden_mismatches) == 0
        and long_line_match
        and cer_delta_pp <= 0.20
        and det_max_abs <= 5e-3
        and det_mask_iou >= 0.99
    )
    return {
        "status": "passed" if passed else "failed_parity_gate",
        "passed": passed,
        "runtime_verified": bool(env["coreml_runtime_prediction_supported"] and not _allow_mock_off_mac and passed),
        "bundle_id": STAGE4_V2_BUNDLE_ID,
        "precision": "fp32",
        "recognizer_synthetic_matrix": {
            "cases_tested": synth_cases,
            "buckets": list(V2_RECOGNIZER_BUCKETS),
            "worst_abs_diff": synth_worst_abs,
            "greedy_mismatches": synth_mismatches,
        },
        "recognizer_golden_fixtures": {
            "cases_tested": len(golden_doc["ocr_golden_fixtures"]),
            "worst_abs_diff": golden_worst_abs,
            "mismatches": golden_mismatches,
            "cer_delta_pp": cer_delta_pp,
        },
        "long_line_gt512_match": long_line_match,
        "detector_ppv6_960_runtime": {
            "prob_map_shape": list(cm_prob.shape),
            "prob_max_abs_diff": det_max_abs,
            "prob_mean_abs_diff": det_mean_abs,
            "mask_iou_at_020": round(det_mask_iou, 6),
        },
    }
