"""2-Channel Anisotropic Differentiable Binarization Network (DBNet) with MobileNetV3-Large backbone.

Channel 0: Horizontal text lines (shrunk aggressively vertically, lightly horizontally).
Channel 1: Vertical text lines (shrunk aggressively horizontally, lightly vertically).

100% pure PyTorch + Core ML FP16-friendly ops (Conv2d, BatchNorm2d, ReLU/Hardswish, Upsample, Sigmoid).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None  # type: ignore

try:
    import pyclipper  # type: ignore
except ImportError:
    pyclipper = None  # type: ignore

try:
    from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large
except ImportError:
    MobileNet_V3_Large_Weights = None  # type: ignore
    mobilenet_v3_large = None  # type: ignore


class MobileNetV3LargeBackbone(nn.Module):
    """Extracts 4-scale isotropic feature maps at strides 4, 8, 16, 32."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        feats = mobilenet_v3_large(weights=weights).features
        # MobileNetV3-Large feature indices for strides 4, 8, 16, 32:
        #   0..3  -> stride 4  (24 ch)
        #   4..6  -> stride 8  (40 ch)
        #   7..12 -> stride 16 (112 ch)
        #   13..16-> stride 32 (960 ch)
        self.stage2 = nn.Sequential(*[feats[i] for i in range(0, 4)])
        self.stage3 = nn.Sequential(*[feats[i] for i in range(4, 7)])
        self.stage4 = nn.Sequential(*[feats[i] for i in range(7, 13)])
        self.stage5 = nn.Sequential(*[feats[i] for i in range(13, len(feats))])
        self.out_channels = (24, 40, 112, 960)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c2 = self.stage2(x)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)
        c5 = self.stage5(c4)
        return c2, c3, c4, c5


class LightweightFPN(nn.Module):
    """DBNet-style FPN fusing C2..C5 into a single stride-4 feature map."""

    def __init__(self, in_channels: tuple[int, int, int, int], inner_ch: int = 128) -> None:
        super().__init__()
        c2, c3, c4, c5 = in_channels
        self.in5 = nn.Conv2d(c5, inner_ch, 1, bias=False)
        self.in4 = nn.Conv2d(c4, inner_ch, 1, bias=False)
        self.in3 = nn.Conv2d(c3, inner_ch, 1, bias=False)
        self.in2 = nn.Conv2d(c2, inner_ch, 1, bias=False)

        sub = inner_ch // 4
        self.out5 = nn.Sequential(nn.Conv2d(inner_ch, sub, 3, padding=1, bias=False), nn.BatchNorm2d(sub), nn.ReLU(inplace=True))
        self.out4 = nn.Sequential(nn.Conv2d(inner_ch, sub, 3, padding=1, bias=False), nn.BatchNorm2d(sub), nn.ReLU(inplace=True))
        self.out3 = nn.Sequential(nn.Conv2d(inner_ch, sub, 3, padding=1, bias=False), nn.BatchNorm2d(sub), nn.ReLU(inplace=True))
        self.out2 = nn.Sequential(nn.Conv2d(inner_ch, sub, 3, padding=1, bias=False), nn.BatchNorm2d(sub), nn.ReLU(inplace=True))

    def forward(self, feats: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        c2, c3, c4, c5 = feats
        in5 = self.in5(c5)
        in4 = self.in4(c4) + F.interpolate(in5, size=c4.shape[-2:], mode="nearest")
        in3 = self.in3(c3) + F.interpolate(in4, size=c3.shape[-2:], mode="nearest")
        in2 = self.in2(c2) + F.interpolate(in3, size=c2.shape[-2:], mode="nearest")

        h, w = c2.shape[-2:]
        p5 = F.interpolate(self.out5(in5), size=(h, w), mode="nearest")
        p4 = F.interpolate(self.out4(in4), size=(h, w), mode="nearest")
        p3 = F.interpolate(self.out3(in3), size=(h, w), mode="nearest")
        p2 = self.out2(in2)
        return torch.cat([p5, p4, p3, p2], dim=1)


class TwoChannelDBHead(nn.Module):
    """2-channel DBNet head outputting [B, 2, H, W] prob_map (Ch0=H, Ch1=V) and training thresh_map."""

    def __init__(self, in_ch: int = 128, out_ch: int = 2, k: float = 50.0) -> None:
        super().__init__()
        self.k = float(k)
        mid = in_ch // 4
        self.binarize = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(mid, mid, 2, stride=2, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(mid, out_ch, 2, stride=2),
        )
        self.thresh = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(mid, mid, 2, stride=2, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(mid, out_ch, 2, stride=2),
        )

    def forward(self, fuse: torch.Tensor) -> dict[str, torch.Tensor]:
        prob_logits = self.binarize(fuse)
        prob = torch.sigmoid(prob_logits)
        if not self.training:
            return {"prob": prob, "prob_logits": prob_logits}
        thresh = torch.sigmoid(self.thresh(fuse))
        approx_bin = torch.reciprocal(1.0 + torch.exp(-self.k * (prob - thresh)))
        return {"prob": prob, "prob_logits": prob_logits, "thresh": thresh, "binary": approx_bin}


class DBMobileNetV3Large(nn.Module):
    def __init__(self, pretrained: bool = True, inner_ch: int = 128, out_ch: int = 2) -> None:
        super().__init__()
        self.backbone = MobileNetV3LargeBackbone(pretrained=pretrained)
        self.neck = LightweightFPN(self.backbone.out_channels, inner_ch=inner_ch)
        self.head = TwoChannelDBHead(in_ch=inner_ch, out_ch=out_ch)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feats = self.backbone(x)
        fuse = self.neck(feats)
        return self.head(fuse)


class MobileNetV4ConvSmallBackbone(nn.Module):
    """Extracts 4-scale isotropic feature maps at strides 4, 8, 16, 32 from timm MobileNetV4-Conv-Small."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        import timm

        self.encoder = timm.create_model(
            "mobilenetv4_conv_small.e2400_r224_in1k",
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3, 4),
        )
        self.out_channels = (32, 64, 96, 960)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c2, c3, c4, c5 = self.encoder(x)
        return c2, c3, c4, c5


class DBMobileNetV4ConvSmall(nn.Module):
    def __init__(self, pretrained: bool = True, inner_ch: int = 128, out_ch: int = 2) -> None:
        super().__init__()
        self.backbone = MobileNetV4ConvSmallBackbone(pretrained=pretrained)
        self.neck = LightweightFPN(self.backbone.out_channels, inner_ch=inner_ch)
        self.head = TwoChannelDBHead(in_ch=inner_ch, out_ch=out_ch)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feats = self.backbone(x)
        fuse = self.neck(feats)
        return self.head(fuse)


class MobileNetV4ConvMediumBackbone(nn.Module):
    """Extracts 4-scale isotropic feature maps at strides 4, 8, 16, 32 from timm MobileNetV4-Conv-Medium."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        import timm

        self.encoder = timm.create_model(
            "mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k",
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3, 4),
        )
        self.out_channels = (48, 80, 160, 960)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c2, c3, c4, c5 = self.encoder(x)
        return c2, c3, c4, c5


class DBMobileNetV4ConvMedium(nn.Module):
    def __init__(self, pretrained: bool = True, inner_ch: int = 128, out_ch: int = 2) -> None:
        super().__init__()
        self.backbone = MobileNetV4ConvMediumBackbone(pretrained=pretrained)
        self.neck = LightweightFPN(self.backbone.out_channels, inner_ch=inner_ch)
        self.head = TwoChannelDBHead(in_ch=inner_ch, out_ch=out_ch)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feats = self.backbone(x)
        fuse = self.neck(feats)
        return self.head(fuse)


def _oriented_box_axes(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return (center, u_horiz, u_vert, w_horiz, h_vert) for a polygon's minAreaRect."""
    rect = cv2.minAreaRect(pts.astype(np.float32))
    box = cv2.boxPoints(rect)
    cx, cy = box.mean(axis=0)
    e1 = box[1] - box[0]
    e2 = box[2] - box[1]
    l1 = max(1e-3, float(np.linalg.norm(e1)))
    l2 = max(1e-3, float(np.linalg.norm(e2)))
    if abs(float(e1[0])) / l1 >= abs(float(e2[0])) / l2:
        u_h, w_h = e1 / l1, l1
        u_v, h_v = e2 / l2, l2
    else:
        u_h, w_h = e2 / l2, l2
        u_v, h_v = e1 / l1, l1
    if u_h[0] < 0:
        u_h = -u_h
    if u_v[1] < 0:
        u_v = -u_v
    return np.array([cx, cy], dtype=np.float32), u_h.astype(np.float32), u_v.astype(np.float32), w_h, h_v


def make_anisotropic_quad(
    pts: np.ndarray,
    ori_flag: int,
    *,
    cross_scale: float = 0.42,
    along_scale: float = 0.90,
    min_cross_px: float = 3.0,
) -> np.ndarray:
    """Create an anisotropically scaled 4-corner quad around a polygon's OBB."""
    center, u_h, u_v, w_h, h_v = _oriented_box_axes(pts)
    if int(ori_flag) == 0:
        hw = 0.5 * max(2.0, w_h * along_scale)
        hh = 0.5 * max(min_cross_px, h_v * cross_scale)
    else:
        hw = 0.5 * max(min_cross_px, w_h * cross_scale)
        hh = 0.5 * max(2.0, h_v * along_scale)
    return np.array(
        [
            center - u_h * hw - u_v * hh,
            center + u_h * hw - u_v * hh,
            center + u_h * hw + u_v * hh,
            center - u_h * hw + u_v * hh,
        ],
        dtype=np.float32,
    )


def anisotropic_offset_polygon(
    pts: np.ndarray,
    ori_flag: int,
    *,
    cross_scale: float,
    along_scale: float,
    min_cross_px: float = 3.0,
) -> np.ndarray:
    """Anisotropically shrink (<1) or expand (>1) a multi-point polygon while preserving curves.

    Projects vertices into the local (u_along, u_cross) frame, computes separate offset distances
    along cross vs along axes, applies `pyclipper.PyclipperOffset` in stretched space, and maps back.
    """
    arr = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if len(arr) < 3:
        return make_anisotropic_quad(arr, ori_flag, cross_scale=cross_scale, along_scale=along_scale, min_cross_px=min_cross_px)

    center, u_h, u_v, w_h, h_v = _oriented_box_axes(arr)
    if int(ori_flag) == 0:
        u_along, u_cross = u_h, u_v
        l_along, l_cross = max(2.0, w_h), max(2.0, h_v)
    else:
        u_along, u_cross = u_v, u_h
        l_along, l_cross = max(2.0, h_v), max(2.0, w_h)

    # Signed radial offset per axis (positive = expand, negative = shrink)
    d_cross = 0.5 * l_cross * (float(cross_scale) - 1.0)
    d_along = 0.5 * l_along * (float(along_scale) - 1.0)
    if cross_scale < 1.0:
        max_shrink = max(0.0, 0.5 * (l_cross - min_cross_px))
        d_cross = -min(abs(d_cross), max_shrink)
    if abs(d_cross) < 1e-3 and abs(d_along) < 1e-3:
        return arr

    # Choose uniform offset distance d in stretched coordinates:
    #   a' = a * s_a, c' = c -> offset by d gives da = d / s_a, dc = d.
    # Match both signed offsets when they share the same sign.
    same_sign = (d_cross == 0.0) or (d_along == 0.0) or ((d_cross > 0) == (d_along > 0))
    if not same_sign or abs(d_cross) < 1e-3:
        return make_anisotropic_quad(arr, ori_flag, cross_scale=cross_scale, along_scale=along_scale, min_cross_px=min_cross_px)

    s_a = min(12.0, max(0.2, abs(d_cross) / max(0.25, abs(d_along)))) if abs(d_along) > 1e-3 else 12.0
    rel = arr - center
    a_coord = rel @ u_along
    c_coord = rel @ u_cross

    scale_int = 100.0
    poly_int = [(int(round(a * s_a * scale_int)), int(round(c * scale_int))) for a, c in zip(a_coord, c_coord)]
    pco = pyclipper.PyclipperOffset()
    pco.AddPath(poly_int, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    res = pco.Execute(d_cross * scale_int)
    if not res:
        return make_anisotropic_quad(arr, ori_flag, cross_scale=cross_scale, along_scale=along_scale, min_cross_px=min_cross_px)

    # Keep largest resulting contour
    best = max(res, key=lambda path: abs(pyclipper.Area(path)))
    if len(best) < 3:
        return make_anisotropic_quad(arr, ori_flag, cross_scale=cross_scale, along_scale=along_scale, min_cross_px=min_cross_px)
    best_arr = np.asarray(best, dtype=np.float32) / scale_int
    a_out = best_arr[:, 0] / s_a
    c_out = best_arr[:, 1]
    out = center + np.outer(a_out, u_along) + np.outer(c_out, u_cross)
    # Cleanly simplify to compact multi-point polygon (same 0.002*peri as PP-OCRv6)
    peri = float(cv2.arcLength(out.astype(np.float32), True))
    approx = cv2.approxPolyDP(out.astype(np.float32), max(0.5, 0.002 * peri), True).reshape(-1, 2)
    return approx if len(approx) >= 3 else out.astype(np.float32)


def build_anisotropic_db_targets(
    h: int,
    w: int,
    polygons: list[dict[str, Any]],
    *,
    cross_shrink: float = 0.42,
    along_shrink: float = 0.90,
    thresh_min: float = 0.3,
    thresh_max: float = 0.7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 2-channel anisotropic DBNet training targets.

    Returns:
      gt_prob:     [2, H, W] float32 (Ch0=H core, Ch1=V core)
      loss_mask:   [2, H, W] float32 (0 inside ignored/flagged multiline polygons)
      gt_thresh:   [2, H, W] float32
      thresh_mask: [2, H, W] float32
    """
    gt_prob = np.zeros((2, h, w), dtype=np.float32)
    loss_mask = np.ones((2, h, w), dtype=np.float32)
    gt_thresh = np.full((2, h, w), thresh_min, dtype=np.float32)
    thresh_mask = np.zeros((2, h, w), dtype=np.float32)

    for poly_rec in polygons:
        pts = np.asarray(poly_rec["points"], dtype=np.float32).reshape(-1, 2)
        if len(pts) < 3:
            continue
        if poly_rec.get("ignore", False):
            # Mask out flagged multiline / ambiguous regions on BOTH channels!
            ip = np.rint(pts).astype(np.int32)
            cv2.fillPoly(loss_mask[0], [ip], 0.0)
            cv2.fillPoly(loss_mask[1], [ip], 0.0)
            continue

        ch = 1 if int(poly_rec.get("orientation_flag", 0)) == 1 else 0
        shrunk = anisotropic_offset_polygon(pts, ch, cross_scale=cross_shrink, along_scale=along_shrink, min_cross_px=3.0)
        cv2.fillPoly(gt_prob[ch], [np.rint(shrunk).astype(np.int32)], 1.0)

        # Soft border / threshold target around the polygon
        expanded = anisotropic_offset_polygon(pts, ch, cross_scale=1.18, along_scale=1.06, min_cross_px=5.0)
        x0 = max(0, int(math.floor(expanded[:, 0].min())))
        y0 = max(0, int(math.floor(expanded[:, 1].min())))
        x1 = min(w, int(math.ceil(expanded[:, 0].max())) + 1)
        y1 = min(h, int(math.ceil(expanded[:, 1].max())) + 1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        roi_h, roi_w = y1 - y0, x1 - x0
        shift = np.array([x0, y0], dtype=np.float32)
        poly_bin = np.zeros((roi_h, roi_w), dtype=np.uint8)
        cv2.fillPoly(poly_bin, [np.rint(pts - shift).astype(np.int32)], 1)
        exp_bin = np.zeros((roi_h, roi_w), dtype=np.uint8)
        cv2.fillPoly(exp_bin, [np.rint(expanded - shift).astype(np.int32)], 1)

        # Distance to polygon boundary -> peaks at 1.0 on boundary, decays outward & inward
        dist_in = cv2.distanceTransform(poly_bin, cv2.DIST_L2, 3)
        dist_out = cv2.distanceTransform(1 - poly_bin, cv2.DIST_L2, 3)
        dist = np.where(poly_bin > 0, dist_in, dist_out)
        max_d = max(2.0, float(dist_in.max()) * 1.1)
        norm_d = np.clip(1.0 - dist / max_d, 0.0, 1.0)
        t_val = thresh_min + norm_d * (thresh_max - thresh_min)
        valid = exp_bin > 0
        gt_thresh[ch, y0:y1, x0:x1] = np.where(valid, np.maximum(gt_thresh[ch, y0:y1, x0:x1], t_val), gt_thresh[ch, y0:y1, x0:x1])
        thresh_mask[ch, y0:y1, x0:x1] = np.where(valid, 1.0, thresh_mask[ch, y0:y1, x0:x1])

    return gt_prob, loss_mask, gt_thresh, thresh_mask


class TwoChannelDBLoss(nn.Module):
    """Balanced OHEM BCE + Dice Loss + Threshold L1 Loss across both H and V channels."""

    def __init__(self, neg_ratio: float = 3.0, alpha: float = 5.0, beta: float = 10.0) -> None:
        super().__init__()
        self.neg_ratio = neg_ratio
        self.alpha = alpha
        self.beta = beta

    def _ohem_bce(self, logits: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        loss = F.binary_cross_entropy_with_logits(logits, gt, reduction="none")
        pos = (gt > 0.5) & (mask > 0.5)
        neg = (gt <= 0.5) & (mask > 0.5)
        pos_count = int(pos.sum().item())
        neg_count = min(int(neg.sum().item()), max(100, int(pos_count * self.neg_ratio)))
        pos_loss = loss[pos].sum() if pos_count > 0 else logits.new_tensor(0.0)
        if neg_count > 0:
            neg_vals, _ = torch.topk(loss[neg], neg_count)
            neg_loss = neg_vals.sum()
        else:
            neg_loss = logits.new_tensor(0.0)
        return (pos_loss + neg_loss) / max(1, pos_count + neg_count)

    def _dice_loss(self, pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        inter = (pred * gt * mask).sum()
        union = (pred * mask).sum() + (gt * mask).sum() + 1e-6
        return 1.0 - (2.0 * inter / union)

    def forward(
        self,
        out: dict[str, torch.Tensor],
        gt_prob: torch.Tensor,
        loss_mask: torch.Tensor,
        gt_thresh: torch.Tensor,
        thresh_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        l_bce = self._ohem_bce(out["prob_logits"], gt_prob, loss_mask)
        l_dice = self._dice_loss(out["binary"], gt_prob, loss_mask)
        t_valid = thresh_mask * loss_mask
        l_thresh = (torch.abs(out["thresh"] - gt_thresh) * t_valid).sum() / (t_valid.sum() + 1e-6)
        total = self.alpha * l_bce + l_dice + self.beta * l_thresh
        return {"loss": total, "bce": l_bce.detach(), "dice": l_dice.detach(), "thresh": l_thresh.detach()}


def decode_2ch_dbnet(
    prob_2hw: np.ndarray,
    src_w: int,
    src_h: int,
    new_w: int,
    new_h: int,
    *,
    thresh: float = 0.30,
    box_thresh: float = 0.45,
    unclip_cross: float = 2.10,
    unclip_along: float = 1.10,
    min_area_px: float = 48.0,
) -> list[dict[str, Any]]:
    """Decode [2, canvas_H, canvas_W] probability maps into H (ch0) and V (ch1) polygons in source coords."""
    gain_x = float(src_w) / max(1.0, float(new_w))
    gain_y = float(src_h) / max(1.0, float(new_h))
    results: list[dict[str, Any]] = []

    for ch in (0, 1):
        pm = prob_2hw[ch, :new_h, :new_w]
        mask = (pm > thresh).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if len(cnt) < 3:
                continue
            pts = cnt.reshape(-1, 2).astype(np.float32)
            # Fast mean score inside contour AABB
            x0, y0 = max(0, int(pts[:, 0].min())), max(0, int(pts[:, 1].min()))
            x1, y1 = min(new_w, int(pts[:, 0].max()) + 1), min(new_h, int(pts[:, 1].max()) + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            roi_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            cv2.fillPoly(roi_mask, [np.rint(pts - np.array([x0, y0], dtype=np.float32)).astype(np.int32)], 1)
            score = float(pm[y0:y1, x0:x1][roi_mask > 0].mean()) if roi_mask.any() else 0.0
            if score < box_thresh:
                continue

            # Simplify contour (PP-OCRv6 poly parity) & anisotropically unclip preserving curves!
            peri = float(cv2.arcLength(pts, True))
            approx = cv2.approxPolyDP(pts, max(0.5, 0.002 * peri), True).reshape(-1, 2)
            if len(approx) < 3:
                approx = pts
            poly = anisotropic_offset_polygon(approx, ch, cross_scale=unclip_cross, along_scale=unclip_along, min_cross_px=4.0)
            poly[:, 0] = np.clip(poly[:, 0] * gain_x, 0.0, float(src_w - 1))
            poly[:, 1] = np.clip(poly[:, 1] * gain_y, 0.0, float(src_h - 1))
            area = float(cv2.contourArea(poly.astype(np.float32)))
            if area < min_area_px:
                continue
            results.append({
                "polygon": [[round(float(x), 1), round(float(y), 1)] for x, y in poly],
                "score": round(score, 4),
                "is_vertical": bool(ch == 1),
                "orientation_flag": int(ch),
            })

    results.sort(key=lambda r: r["score"], reverse=True)
    return results
