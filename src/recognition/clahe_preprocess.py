"""Reusable opt-in mild CLAHE luminance preprocessing helper (inference-only diagnostic).

Supports five deterministic RGB arms:
  - rgb_noop: bypasses all conversion (exact identity for parity)
  - lab_l_1p5 / lab_l_2p0: RGB -> OpenCV uint8 LAB -> CLAHE on L (ch 0) only -> RGB
  - ycrcb_y_1p5 / ycrcb_y_2p0: RGB -> OpenCV uint8 YCrCb -> CLAHE on Y (ch 0) only -> RGB

Does NOT modify any global recognition preprocessing defaults.
"""
from __future__ import annotations

import pathlib
import sys
from typing import Any

import numpy as np
from PIL import Image

# Read-only OpenCV import fallback to isolated `.venv-ppocrv6` site-packages without mutating `.venv-recognition`
try:
    import cv2  # type: ignore
except ImportError:
    _pp_site = pathlib.Path(__file__).resolve().parents[2] / ".venv-ppocrv6/Lib/site-packages"
    if _pp_site.is_dir() and str(_pp_site) not in sys.path:
        sys.path.append(str(_pp_site))
    import cv2  # type: ignore


CLAHE_ARMS: dict[str, dict[str, Any]] = {
    "rgb_noop": {
        "colorspace": "RGB",
        "channel": None,
        "clip_limit": None,
        "tile_grid_size": None,
        "cv2_to_flag": None,
        "cv2_from_flag": None,
    },
    "lab_l_1p5": {
        "colorspace": "LAB",
        "channel": "L (ch 0); a,b (ch 1,2) unchanged",
        "clip_limit": 1.5,
        "tile_grid_size": (8, 8),
        "cv2_to_flag": "COLOR_RGB2LAB",
        "cv2_from_flag": "COLOR_LAB2RGB",
    },
    "lab_l_2p0": {
        "colorspace": "LAB",
        "channel": "L (ch 0); a,b (ch 1,2) unchanged",
        "clip_limit": 2.0,
        "tile_grid_size": (8, 8),
        "cv2_to_flag": "COLOR_RGB2LAB",
        "cv2_from_flag": "COLOR_LAB2RGB",
    },
    "ycrcb_y_1p5": {
        "colorspace": "YCrCb",
        "channel": "Y (ch 0); Cr,Cb (ch 1,2) unchanged",
        "clip_limit": 1.5,
        "tile_grid_size": (8, 8),
        "cv2_to_flag": "COLOR_RGB2YCrCb",
        "cv2_from_flag": "COLOR_YCrCb2RGB",
    },
    "ycrcb_y_2p0": {
        "colorspace": "YCrCb",
        "channel": "Y (ch 0); Cr,Cb (ch 1,2) unchanged",
        "clip_limit": 2.0,
        "tile_grid_size": (8, 8),
        "cv2_to_flag": "COLOR_RGB2YCrCb",
        "cv2_from_flag": "COLOR_YCrCb2RGB",
    },
}


def get_opencv_provenance() -> dict[str, Any]:
    return {
        "opencv_version": str(cv2.__version__),
        "opencv_file": str(getattr(cv2, "__file__", "")),
        "numpy_version": str(np.__version__),
        "arms": CLAHE_ARMS,
    }


def apply_clahe_rgb_array(
    rgb_uint8: np.ndarray,
    arm: str,
    *,
    return_working_chroma_check: bool = False,
) -> np.ndarray | tuple[np.ndarray, bool]:
    """Apply deterministic luminance-only CLAHE to an RGB uint8 [H, W, 3] array without mutating input."""
    if arm not in CLAHE_ARMS:
        raise ValueError(f"Unknown CLAHE arm: {arm!r}. Expected one of {list(CLAHE_ARMS)}")
    if rgb_uint8.dtype != np.uint8 or rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3:
        raise ValueError(f"Expected RGB uint8 [H, W, 3], got dtype={rgb_uint8.dtype}, shape={rgb_uint8.shape}")

    if arm == "rgb_noop":
        out = rgb_uint8.copy()
        return (out, True) if return_working_chroma_check else out

    spec = CLAHE_ARMS[arm]
    to_flag = getattr(cv2, spec["cv2_to_flag"])
    from_flag = getattr(cv2, spec["cv2_from_flag"])
    work = cv2.cvtColor(rgb_uint8, to_flag)
    chroma_before = work[:, :, 1:].copy() if return_working_chroma_check else None

    clahe = cv2.createCLAHE(
        clipLimit=float(spec["clip_limit"]),
        tileGridSize=tuple(spec["tile_grid_size"]),
    )
    work_out = work.copy()
    work_out[:, :, 0] = clahe.apply(work[:, :, 0])

    chroma_unchanged = bool(np.array_equal(work_out[:, :, 1:], chroma_before)) if return_working_chroma_check else True
    out_rgb = cv2.cvtColor(work_out, from_flag)
    return (out_rgb, chroma_unchanged) if return_working_chroma_check else out_rgb


def apply_clahe_pil(
    im: Image.Image,
    arm: str,
    *,
    valid_width: int | None = None,
) -> Image.Image:
    """Apply CLAHE arm to a PIL RGB image once per full line, isolating valid content ROI when right-padded."""
    if arm == "rgb_noop":
        return im.convert("RGB") if im.mode != "RGB" else im

    rgb_im = im.convert("RGB")
    w, h = rgb_im.size
    if valid_width is not None and 0 < int(valid_width) < w:
        vw = int(valid_width)
        roi_np = np.asarray(rgb_im.crop((0, 0, vw, h)), dtype=np.uint8)
        proc_roi_np = apply_clahe_rgb_array(roi_np, arm)
        assert isinstance(proc_roi_np, np.ndarray)
        out_im = rgb_im.copy()
        out_im.paste(Image.fromarray(proc_roi_np, mode="RGB"), (0, 0))
        return out_im

    arr = np.asarray(rgb_im, dtype=np.uint8)
    proc_np = apply_clahe_rgb_array(arr, arm)
    assert isinstance(proc_np, np.ndarray)
    return Image.fromarray(proc_np, mode="RGB")


def roundtrip_colorspace_quantization_probe(rgb_uint8: np.ndarray) -> dict[str, dict[str, float]]:
    """Optional small diagnostic isolating pure RGB->LAB->RGB and RGB->YCrCb->RGB quantization without CLAHE."""
    res: dict[str, dict[str, float]] = {}
    for name, f_to, f_from in (
        ("LAB_roundtrip_only", cv2.COLOR_RGB2LAB, cv2.COLOR_LAB2RGB),
        ("YCrCb_roundtrip_only", cv2.COLOR_RGB2YCrCb, cv2.COLOR_YCrCb2RGB),
    ):
        rt = cv2.cvtColor(cv2.cvtColor(rgb_uint8, f_to), f_from)
        diff = np.abs(rt.astype(np.int16) - rgb_uint8.astype(np.int16))
        res[name] = {
            "mean_abs_diff": round(float(diff.mean()), 4),
            "max_abs_diff": float(diff.max()),
            "pct_pixels_changed": round(100.0 * float((diff.sum(axis=-1) > 0).mean()), 3),
        }
    return res
