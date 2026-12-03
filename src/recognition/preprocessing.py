"""Input normalization shared by inference and training."""
import numpy as np
from PIL import Image
import torch
from .data import IMAGENET_MEAN, IMAGENET_STD


def normalize_crop_tensor(
    img_chw: torch.Tensor,
    mode: str = "imagenet",
    *,
    mean: torch.Tensor | None = None,
    std: torch.Tensor | None = None,
    std_floor: float = 1e-3,
    valid_width: int | None = None,
) -> torch.Tensor:
    """Shared input normalization for both training and inference (CHW float32 in [0, 1]).

    - "imagenet": standard channel-wise ImageNet mean/std.
    - "per_crop_std": per-crop independent standardization across (H, W) with `clamp(min=std_floor)`.
      When `valid_width` is provided (and `0 < valid_width < W`), mean/std are computed strictly over
      the unpadded content `img_chw[..., :valid_width]` so stored right-padding does not bias stats.
    """
    if mode == "per_crop_std":
        if valid_width is not None and 0 < int(valid_width) < int(img_chw.shape[-1]):
            ref = img_chw[..., : int(valid_width)]
        else:
            ref = img_chw
        m = ref.mean(dim=(-2, -1), keepdim=True)
        s = ref.std(dim=(-2, -1), keepdim=True, unbiased=False).clamp(min=float(std_floor))
        return (img_chw - m) / s
    if mode == "imagenet":
        if mean is None:
            mean = torch.tensor(IMAGENET_MEAN, dtype=img_chw.dtype, device=img_chw.device).view(-1, 1, 1)
        if std is None:
            std = torch.tensor(IMAGENET_STD, dtype=img_chw.dtype, device=img_chw.device).view(-1, 1, 1)
        return (img_chw - mean) / std
    raise ValueError(f"Unknown input_norm_mode={mode!r}; expected 'imagenet' or 'per_crop_std'")


V2_RECOGNIZER_BUCKETS: tuple[int, ...] = (64, 128, 256, 384, 512)
V2_STD_FLOOR = 0.05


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
    norm = normalize_crop_tensor(chw, "per_crop_std", std_floor=std_floor, valid_width=vw)
    return norm[None, ...], vw
