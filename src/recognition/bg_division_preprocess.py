"""Reusable opt-in local-background division illumination normalization helper (inference-only diagnostic).

Implements per-channel float32 RGB division:
  I_float = I_uint8 / 255.0
  B = per-channel background estimate (GaussianBlur sigmaX=0 or elliptical MORPH_CLOSE, BORDER_REPLICATE)
  R = I_float / (B + 1/255.0)
  out_uint8 = round(255.0 * clip(R, 0.0, 1.0)).astype(uint8)

No per-image min-max stretching, binarization, CLAHE composition, or global default changes.
"""
from __future__ import annotations

import pathlib
import sys
from typing import Any

import numpy as np
from PIL import Image

try:
    import cv2  # type: ignore
except ImportError:
    _pp_site = pathlib.Path(__file__).resolve().parents[2] / ".venv-ppocrv6/Lib/site-packages"
    if _pp_site.is_dir() and str(_pp_site) not in sys.path:
        sys.path.append(str(_pp_site))
    import cv2  # type: ignore

EPSILON = 1.0 / 255.0

BG_DIV_ARMS: dict[str, dict[str, Any]] = {
    "rgb_noop": {"method": "noop", "kernel_size": None, "sigma_x": None, "border": None},
    "gauss_15": {
        "method": "gaussian_blur",
        "kernel_size": 15,
        "sigma_x": 0.0,
        "opencv_sigma_rule": "0.3*((ksize-1)*0.5 - 1) + 0.8 = 2.6",
        "border": "BORDER_REPLICATE",
    },
    "gauss_21": {
        "method": "gaussian_blur",
        "kernel_size": 21,
        "sigma_x": 0.0,
        "opencv_sigma_rule": "0.3*((ksize-1)*0.5 - 1) + 0.8 = 3.5",
        "border": "BORDER_REPLICATE",
    },
    "close_15": {
        "method": "morph_close_ellipse",
        "kernel_size": 15,
        "kernel_shape": "MORPH_ELLIPSE",
        "border": "BORDER_REPLICATE",
    },
    "close_21": {
        "method": "morph_close_ellipse",
        "kernel_size": 21,
        "kernel_shape": "MORPH_ELLIPSE",
        "border": "BORDER_REPLICATE",
    },
}


def get_bg_division_provenance() -> dict[str, Any]:
    return {
        "opencv_version": str(cv2.__version__),
        "numpy_version": str(np.__version__),
        "epsilon": EPSILON,
        "formula": "round(255 * clip(I_float / (B_float + 1/255), 0, 1))",
        "channel_order": "RGB (independent per-channel)",
        "arms": BG_DIV_ARMS,
    }


def _validate_odd_kernel(k: int) -> int:
    if not isinstance(k, int) or k < 3 or (k % 2 == 0):
        raise ValueError(f"Kernel size must be an odd integer >= 3, got {k!r}")
    return k


def apply_bg_division_rgb_array(
    rgb_uint8: np.ndarray,
    arm: str,
    *,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply per-channel float32 RGB illumination division without mutating input."""
    if arm not in BG_DIV_ARMS:
        raise ValueError(f"Unknown bg-division arm: {arm!r}. Expected one of {list(BG_DIV_ARMS)}")
    if rgb_uint8.dtype != np.uint8 or rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3:
        raise ValueError(f"Expected RGB uint8 [H, W, 3], got dtype={rgb_uint8.dtype}, shape={rgb_uint8.shape}")

    if arm == "rgb_noop":
        out = rgb_uint8.copy()
        if not return_diagnostics:
            return out
        return out, rgb_uint8.copy(), {
            "clip_hi_frac": 0.0,
            "clip_lo_frac": 0.0,
            "denom_low_frac": 0.0,
            "bg_min": round(float(rgb_uint8.min()) / 255.0, 4),
            "bg_max": round(float(rgb_uint8.max()) / 255.0, 4),
            "bg_mean": round(float(rgb_uint8.mean()) / 255.0, 4),
            "bright_on_dark_suspect": False,
        }

    spec = BG_DIV_ARMS[arm]
    k = _validate_odd_kernel(int(spec["kernel_size"]))
    i_float = rgb_uint8.astype(np.float32) / 255.0
    b_float = np.empty_like(i_float)

    if spec["method"] == "gaussian_blur":
        for c in range(3):
            b_float[:, :, c] = cv2.GaussianBlur(
                i_float[:, :, c],
                (k, k),
                sigmaX=0.0,
                sigmaY=0.0,
                borderType=cv2.BORDER_REPLICATE,
            )
    elif spec["method"] == "morph_close_ellipse":
        elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        for c in range(3):
            b_float[:, :, c] = cv2.morphologyEx(
                i_float[:, :, c],
                cv2.MORPH_CLOSE,
                elem,
                borderType=cv2.BORDER_REPLICATE,
            )
    else:
        raise ValueError(f"Unsupported method: {spec['method']}")

    ratio = i_float / (b_float + EPSILON)
    if not np.isfinite(ratio).all():
        raise RuntimeError(f"Non-finite values produced in bg-division arm={arm}")

    clip_hi_frac = float((ratio > 1.0).mean())
    clip_lo_frac = float((ratio < 0.0).mean())
    denom_low_frac = float((b_float < 0.15).mean())
    bg_mean = float(b_float.mean())
    # Bright-on-dark heuristic: dark background with substantial bright pixels exceeding B
    bright_on_dark_suspect = bool(bg_mean < 0.42 and clip_hi_frac > 0.10)

    out_uint8 = np.rint(255.0 * np.clip(ratio, 0.0, 1.0)).astype(np.uint8)
    if not return_diagnostics:
        return out_uint8

    bg_uint8 = np.rint(255.0 * np.clip(b_float, 0.0, 1.0)).astype(np.uint8)
    stats = {
        "clip_hi_frac": round(clip_hi_frac, 4),
        "clip_lo_frac": round(clip_lo_frac, 4),
        "denom_low_frac": round(denom_low_frac, 4),
        "bg_min": round(float(b_float.min()), 4),
        "bg_max": round(float(b_float.max()), 4),
        "bg_mean": round(bg_mean, 4),
        "bright_on_dark_suspect": bright_on_dark_suspect,
    }
    return out_uint8, bg_uint8, stats


def apply_bg_division_pil(
    im: Image.Image,
    arm: str,
    *,
    return_diagnostics: bool = False,
) -> Image.Image | tuple[Image.Image, Image.Image, dict[str, Any]]:
    rgb_im = im.convert("RGB")
    arr = np.asarray(rgb_im, dtype=np.uint8)
    res = apply_bg_division_rgb_array(arr, arm, return_diagnostics=return_diagnostics)
    if not return_diagnostics:
        assert isinstance(res, np.ndarray)
        return Image.fromarray(res, mode="RGB")
    out_np, bg_np, stats = res  # type: ignore[misc]
    return Image.fromarray(out_np, mode="RGB"), Image.fromarray(bg_np, mode="RGB"), stats
