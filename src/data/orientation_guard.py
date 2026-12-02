"""Lightweight label-free 0° vs 180° page orientation verification guard.

Uses a local recognition checkpoint's greedy CTC non-blank peak probabilities on up to K
rectified line crops from a page to detect pages that were rotated 180° upside down
(e.g. when VLM source-page screening confuses 90° CW vs 270° CW on sideways menus).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
from PIL import Image
import torch

from src.recognition.long_line_inference import bucket_image


@dataclass(frozen=True)
class OrientationGuardConfig:
    min_crops: int = 3
    max_crops: int = 16
    min_flipped_conf: float = 0.65
    min_conf_margin: float = 0.08
    min_vote_fraction: float = 0.70
    max_width: int = 512
    input_norm_std_floor: float = 0.05


@dataclass(frozen=True)
class OrientationGuardDecision:
    should_flip_180: bool
    n_crops: int
    mean_conf_0: float
    mean_conf_180: float
    conf_margin: float
    vote_180_fraction: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def decide_180_flip(
    confs_0: Sequence[float],
    confs_180: Sequence[float],
    cfg: OrientationGuardConfig | None = None,
) -> OrientationGuardDecision:
    """Pure page-level decision rule from paired (0°, 180°) per-crop CTC confidences."""
    c = cfg or OrientationGuardConfig()
    if len(confs_0) != len(confs_180):
        raise ValueError(f"Mismatched confidence lengths: {len(confs_0)} != {len(confs_180)}")
    n = len(confs_0)
    if n == 0:
        return OrientationGuardDecision(False, 0, 0.0, 0.0, 0.0, 0.0, "no_crops")
    m0 = float(sum(confs_0) / n)
    m180 = float(sum(confs_180) / n)
    margin = m180 - m0
    vote = float(sum(1 for a, b in zip(confs_0, confs_180) if b > a) / n)

    if n < c.min_crops:
        return OrientationGuardDecision(False, n, round(m0, 4), round(m180, 4), round(margin, 4), round(vote, 4), "too_few_crops")
    if m180 < c.min_flipped_conf:
        return OrientationGuardDecision(False, n, round(m0, 4), round(m180, 4), round(margin, 4), round(vote, 4), "low_180_confidence")
    if margin < c.min_conf_margin:
        return OrientationGuardDecision(False, n, round(m0, 4), round(m180, 4), round(margin, 4), round(vote, 4), "insufficient_margin")
    if vote < c.min_vote_fraction:
        return OrientationGuardDecision(False, n, round(m0, 4), round(m180, 4), round(margin, 4), round(vote, 4), "insufficient_crop_vote")
    return OrientationGuardDecision(True, n, round(m0, 4), round(m180, 4), round(margin, 4), round(vote, 4), "confirmed_upside_down")


@torch.no_grad()
def score_crop_ctc_confidence(
    model: torch.nn.Module,
    rgb: Image.Image,
    device: torch.device,
    orientation_flag: int = 0,
    cfg: OrientationGuardConfig | None = None,
) -> float:
    """Compute mean greedy CTC non-blank peak probability for an H=64 RGB crop."""
    c = cfg or OrientationGuardConfig()
    packed, meta = bucket_image(rgb.convert("RGB"), max_width=c.max_width)
    arr = torch.from_numpy(np.asarray(packed, dtype=np.float32) / 255.0).permute(2, 0, 1)
    vw = int(meta["valid_width"])
    vt = max(1, vw // 4)
    valid = arr[:, :, :vw]
    mean = valid.mean(dim=(1, 2), keepdim=True)
    std = valid.std(dim=(1, 2), unbiased=False, keepdim=True).clamp(min=c.input_norm_std_floor)
    x = ((arr - mean) / std).unsqueeze(0).to(device)
    logits = model(
        x,
        orientation=torch.tensor([int(orientation_flag)], dtype=torch.long, device=device),
        lengths=torch.tensor([vt], dtype=torch.long, device=device),
    ).float()
    pvals, ids = logits[:vt, 0].softmax(dim=-1).max(dim=-1)
    confs: list[float] = []
    prev = -1
    for p, idx in zip(pvals.tolist(), ids.tolist()):
        if idx != prev:
            if idx != 0:
                confs.append(float(p))
            prev = idx
    return float(sum(confs) / len(confs)) if confs else 0.0


def verify_page_orientation_0_vs_180(
    crops_rgb_and_ori: Sequence[tuple[Image.Image, int]],
    model: torch.nn.Module,
    device: torch.device,
    cfg: OrientationGuardConfig | None = None,
) -> OrientationGuardDecision:
    """Score up to `cfg.max_crops` page crops at 0° vs 180° and decide whether the page is upside down."""
    c = cfg or OrientationGuardConfig()
    sample = list(crops_rgb_and_ori)[: c.max_crops]
    c0: list[float] = []
    c180: list[float] = []
    for rgb, ori in sample:
        im = rgb.convert("RGB")
        c0.append(score_crop_ctc_confidence(model, im, device, orientation_flag=ori, cfg=c))
        c180.append(
            score_crop_ctc_confidence(
                model,
                im.transpose(Image.Transpose.ROTATE_180),
                device,
                orientation_flag=ori,
                cfg=c,
            )
        )
    return decide_180_flip(c0, c180, cfg=c)
