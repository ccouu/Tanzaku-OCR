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


class StrokeSimilarityEmbedHead(nn.Module):
    """Lightweight PAN-style pixel similarity embedding head at stride=2 with CoordConv/Fourier + directional strip convs.

    Fuses FPN (128) + PHead (2) + THead (2) + Coord/Fourier at stride=4, aggregates along
    horizontal (1x11) and vertical (11x1) text-line spans, then refines at stride=2 with
    raw RGB (3) + Coord/Fourier -> [B, embed_dim, H/2, W/2] (and optional 1-ch distractor_logits).
    """

    def __init__(
        self,
        fpn_ch: int = 128,
        out_ch: int = 2,
        embed_dim: int = 8,
        mid_ch: int = 48,
        use_fourier_coord: bool = False,
        predict_distractor: bool = False,
        deep_refine: bool = False,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.use_fourier_coord = bool(use_fourier_coord)
        self.predict_distractor = bool(predict_distractor)
        self.deep_refine = bool(deep_refine)
        coord_ch = 10 if self.use_fourier_coord else 2

        # Stride-4 fusion: FPN (128) + PHead (2) + THead (2) + Coord/Fourier -> mid_ch
        self.proj_s4 = nn.Sequential(
            nn.Conv2d(fpn_ch + 2 * out_ch + coord_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )
        # Directional strip-conv context (long H & V line receptive field, depthwise = tiny params!)
        self.strip_h = nn.Conv2d(mid_ch, mid_ch, kernel_size=(1, 11), padding=(0, 5), groups=mid_ch, bias=False)
        self.strip_v = nn.Conv2d(mid_ch, mid_ch, kernel_size=(11, 1), padding=(5, 0), groups=mid_ch, bias=False)
        self.dilated = nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=2, dilation=2, groups=mid_ch, bias=False)
        self.ctx_fuse = nn.Sequential(
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )
        # Stride-2 refinement: upsampled context (mid_ch) + RGB (3) + Coord/Fourier
        s2_in = mid_ch + 3 + coord_ch
        if self.predict_distractor or self.deep_refine:
            self.refine_s2_feat = nn.Sequential(
                nn.Conv2d(s2_in, 48, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(48),
                nn.ReLU(inplace=True),
                nn.Conv2d(48, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
            )
            self.embed_out = nn.Conv2d(32, self.embed_dim, kernel_size=1, bias=True)
            self.distractor_out: nn.Module | None = (
                nn.Conv2d(32, 1, kernel_size=1, bias=True) if self.predict_distractor else None
            )
            self.refine_s2 = None
        else:
            self.refine_s2 = nn.Sequential(
                nn.Conv2d(s2_in, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, self.embed_dim, kernel_size=1, bias=True),
            )
            self.refine_s2_feat = None
            self.embed_out = None
            self.distractor_out = None

    def _coord_grid(self, b: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)[None, None, :, None].expand(b, 1, h, w)
        xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)[None, None, None, :].expand(b, 1, h, w)
        if not self.use_fourier_coord:
            return torch.cat([xs, ys], dim=1)
        # Hybrid Linear (global uniqueness) + 2-band Fourier (sharp local phase contrast for parallel lines!)
        f1x, f1y = 4.0 * 3.14159265 * xs, 4.0 * 3.14159265 * ys
        f2x, f2y = 12.0 * 3.14159265 * xs, 12.0 * 3.14159265 * ys
        return torch.cat(
            [
                xs, ys,
                torch.sin(f1x), torch.cos(f1x), torch.sin(f1y), torch.cos(f1y),
                torch.sin(f2x), torch.cos(f2x), torch.sin(f2y), torch.cos(f2y),
            ],
            dim=1,
        )

    def forward(
        self,
        fuse_s4: torch.Tensor,
        prob_s1: torch.Tensor,
        thresh_s1: torch.Tensor,
        img_s1: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        b = fuse_s4.shape[0]
        h4, w4 = fuse_s4.shape[-2:]
        p4 = F.interpolate(prob_s1.detach(), size=(h4, w4), mode="bilinear", align_corners=False)
        t4 = F.interpolate(thresh_s1.detach(), size=(h4, w4), mode="bilinear", align_corners=False)
        c4 = self._coord_grid(b, h4, w4, fuse_s4.device, fuse_s4.dtype)
        x4 = self.proj_s4(torch.cat([fuse_s4, p4, t4, c4], dim=1))
        # Residual directional strip aggregation (spans ~88px along H & V lines!)
        x4 = x4 + self.ctx_fuse(self.strip_h(x4) + self.strip_v(x4) + self.dilated(x4))

        h2, w2 = img_s1.shape[-2] // 2, img_s1.shape[-1] // 2
        x2 = F.interpolate(x4, size=(h2, w2), mode="bilinear", align_corners=False)
        rgb2 = F.interpolate(img_s1, size=(h2, w2), mode="bilinear", align_corners=False)
        c2 = self._coord_grid(b, h2, w2, x2.device, x2.dtype)
        s2_in = torch.cat([x2, rgb2, c2], dim=1)
        if self.refine_s2 is not None:
            return self.refine_s2(s2_in)
        feat2 = self.refine_s2_feat(s2_in)
        emb = self.embed_out(feat2)
        if self.distractor_out is not None:
            return emb, self.distractor_out(feat2)
        return emb


class DistractorBCEDiceLoss(nn.Module):
    """Dedicated binary loss for non-text decorations (highlighters, underlines, dividers, filled illustrations).

    Applies extra weight on actual foreground text strokes so distractor_prob never fires on real text!
    """

    def __init__(self, distractor_id: int = 65535, pos_weight: float = 4.0, fg_fp_weight: float = 3.0) -> None:
        super().__init__()
        self.distractor_id = int(distractor_id)
        self.pos_weight = float(pos_weight)
        self.fg_fp_weight = float(fg_fp_weight)

    def forward(self, logits: torch.Tensor, inst_map: torch.Tensor, has_distractor_gt: torch.Tensor | None = None) -> torch.Tensor:
        """logits: [B, 1, H, W], inst_map: [B, H, W], has_distractor_gt: [B] bool (True for synth pages)."""
        if has_distractor_gt is not None:
            if not has_distractor_gt.any():
                return logits.sum() * 0.0
            logits = logits[has_distractor_gt]
            inst_map = inst_map[has_distractor_gt]
        target = (inst_map == self.distractor_id).float()  # [B', H, W]
        fg_text = ((inst_map > 0) & (inst_map != self.distractor_id)).float()
        # Pixel weights: pos_weight on distractors, fg_fp_weight on real text strokes, 0.5 on plain paper
        w = torch.where(target > 0.5, self.pos_weight, torch.where(fg_text > 0.5, self.fg_fp_weight, 0.5))
        bce = F.binary_cross_entropy_with_logits(logits.squeeze(1), target, weight=w, reduction="mean")
        prob = torch.sigmoid(logits.squeeze(1))
        inter = (prob * target).sum(dim=(1, 2))
        denom = prob.sum(dim=(1, 2)) + target.sum(dim=(1, 2)) + 1.0
        dice = (1.0 - (2.0 * inter + 1.0) / denom).mean()
        return bce + 0.5 * dice


DISTRACTOR_INST_ID = 65535


class DiscriminativeEmbedLoss(nn.Module):
    """Vectorized De Brabandere / PAN pull-push loss with 3x extra weight on spatially adjacent lines
    and optional dedicated background/distractor prototype separation (for highlighters, circles, stamps)."""

    def __init__(
        self,
        delta_v: float = 0.5,
        delta_d: float = 1.5,
        reg_weight: float = 0.001,
        near_px_s2: float = 80.0,
        near_weight: float = 3.0,
        distractor_id: int = DISTRACTOR_INST_ID,
        bg_weight: float = 2.0,
    ) -> None:
        super().__init__()
        self.delta_v = float(delta_v)
        self.delta_d = float(delta_d)
        self.reg_weight = float(reg_weight)
        self.near_px_s2 = float(near_px_s2)
        self.near_weight = float(near_weight)
        self.distractor_id = int(distractor_id)
        self.bg_weight = float(bg_weight)

    def forward(self, embed: torch.Tensor, inst_map: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute pull-push discriminative loss over batch.

        Args:
            embed: [B, D, H2, W2] float32 stroke embeddings.
            inst_map: [B, H2, W2] int64 instance IDs (0 = plain paper, 1..K = text lines, distractor_id = highlights/circles/borders).
        """
        B, D, H, W = embed.shape
        device = embed.device
        zero = embed.sum() * 0.0
        l_var_list: list[torch.Tensor] = []
        l_dist_list: list[torch.Tensor] = []
        l_reg_list: list[torch.Tensor] = []
        l_bg_list: list[torch.Tensor] = []

        # Precompute y, x grids for spatial proximity weighting between instance centroids
        ys = torch.arange(H, device=device, dtype=torch.float32)[:, None].expand(H, W)
        xs = torch.arange(W, device=device, dtype=torch.float32)[None, :].expand(H, W)

        for b in range(B):
            imap = inst_map[b]  # [H, W]
            emb = embed[b]      # [D, H, W]
            ids = torch.unique(imap)
            ids = ids[(ids > 0) & (ids != self.distractor_id)]
            k = int(ids.numel())
            if k == 0:
                continue

            means = []
            centroids = []
            var_terms = []
            for iid in ids:
                m = imap == iid
                pts = emb[:, m]  # [D, N]
                if pts.shape[1] == 0:
                    continue
                mu = pts.mean(dim=1)  # [D]
                means.append(mu)
                cy = ys[m].mean()
                cx = xs[m].mean()
                centroids.append(torch.stack([cx, cy]))
                dist_to_mu = torch.norm(pts - mu[:, None], dim=0)
                var_terms.append(F.relu(dist_to_mu - self.delta_v).pow(2).mean())

            if not means:
                continue
            mu_mat = torch.stack(means, dim=0)         # [K, D]
            c_mat = torch.stack(centroids, dim=0)      # [K, 2]
            l_var_list.append(torch.stack(var_terms).mean())
            l_reg_list.append(torch.norm(mu_mat, dim=1).mean())

            if mu_mat.shape[0] >= 2:
                # Pairwise L2 distances in embedding space & spatial space
                diff_e = mu_mat[:, None, :] - mu_mat[None, :, :]  # [K, K, D]
                dist_e = torch.sqrt((diff_e * diff_e).sum(dim=-1) + 1e-6)
                diff_c = c_mat[:, None, :] - c_mat[None, :, :]
                dist_c = torch.sqrt((diff_c * diff_c).sum(dim=-1) + 1e-6)

                eye_mask = ~torch.eye(mu_mat.shape[0], dtype=torch.bool, device=device)
                push = F.relu(2.0 * self.delta_d - dist_e).pow(2)
                weights = torch.where(dist_c <= self.near_px_s2, self.near_weight, 1.0)
                l_dist_list.append((push[eye_mask] * weights[eye_mask]).sum() / weights[eye_mask].sum().clamp_min(1.0))

            # Dedicated distractor / highlighter / circle / border background prototype separation
            if self.bg_weight > 0.0:
                bg_m = imap == self.distractor_id
                if bg_m.any():
                    bg_pts = emb[:, bg_m]  # [D, N_bg]
                    mu_bg = bg_pts.mean(dim=1)  # [D]
                    # 1) Pull distractor pixels tightly to mu_bg
                    dist_bg = torch.norm(bg_pts - mu_bg[:, None], dim=0)
                    l_bg_var = F.relu(dist_bg - self.delta_v).pow(2).mean()
                    # 2) Push mu_bg away from every text line prototype mu_k
                    diff_bg_fg = mu_mat - mu_bg[None, :]
                    dist_bg_fg = torch.sqrt((diff_bg_fg * diff_bg_fg).sum(dim=-1) + 1e-6)
                    l_bg_proto = F.relu(2.0 * self.delta_d - dist_bg_fg).pow(2).mean()
                    # 3) Direct pixel-level push so co-located orange highlighters peel off black text on top
                    n_bg = bg_pts.shape[1]
                    if n_bg > 2048:
                        perm = torch.randperm(n_bg, device=device)[:2048]
                        bg_sub = bg_pts[:, perm].T  # [2048, D]
                    else:
                        bg_sub = bg_pts.T
                    min_d_fg = torch.cdist(bg_sub, mu_mat).min(dim=1).values
                    l_bg_px = F.relu(1.5 * self.delta_d - min_d_fg).pow(2).mean()
                    l_bg_list.append(l_bg_var + l_bg_proto + l_bg_px)

        l_var = torch.stack(l_var_list).mean() if l_var_list else zero
        l_dist = torch.stack(l_dist_list).mean() if l_dist_list else zero
        l_reg = torch.stack(l_reg_list).mean() if l_reg_list else zero
        l_bg = torch.stack(l_bg_list).mean() if l_bg_list else zero
        total = l_var + l_dist + self.bg_weight * l_bg + self.reg_weight * l_reg
        return {"loss": total, "l_var": l_var, "l_dist": l_dist, "l_bg": l_bg, "l_reg": l_reg}


class DBMobileNetV4ConvMedium(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        inner_ch: int = 128,
        out_ch: int = 2,
        enable_embed: bool = False,
        embed_dim: int = 4,
        use_fourier_coord: bool = False,
        predict_distractor: bool = False,
        deep_refine: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = MobileNetV4ConvMediumBackbone(pretrained=pretrained)
        self.neck = LightweightFPN(self.backbone.out_channels, inner_ch=inner_ch)
        self.head = TwoChannelDBHead(in_ch=inner_ch, out_ch=out_ch)
        self.embed_head: StrokeSimilarityEmbedHead | None = (
            StrokeSimilarityEmbedHead(
                fpn_ch=inner_ch,
                out_ch=out_ch,
                embed_dim=embed_dim,
                use_fourier_coord=use_fourier_coord,
                predict_distractor=predict_distractor,
                deep_refine=deep_refine,
            )
            if enable_embed
            else None
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feats = self.backbone(x)
        fuse = self.neck(feats)
        out = self.head(fuse)
        if self.embed_head is not None:
            thresh_s1 = out.get("thresh")
            if thresh_s1 is None:
                thresh_s1 = torch.sigmoid(self.head.thresh(fuse))
            emb_res = self.embed_head(fuse, out["prob"], thresh_s1, x)
            if isinstance(emb_res, tuple):
                out["embed"], out["distractor_logits"] = emb_res
                out["distractor_prob"] = torch.sigmoid(out["distractor_logits"])
            else:
                out["embed"] = emb_res
        return out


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


def _shrink_concave_ribbon(
    a_coord: np.ndarray,
    c_coord: np.ndarray,
    center: np.ndarray,
    u_along: np.ndarray,
    u_cross: np.ndarray,
    *,
    cross_scale: float,
    along_scale: float,
    min_cross_px: float,
) -> np.ndarray | None:
    """Proportional per-slice inward shrink for multi-vertex concave tight polygons.

    Prevents pyclipper from severing pinched Japanese text lines at narrow kana characters
    while keeping the shrunk core ribbon tightly inside the concave envelope.
    """
    n = len(a_coord)
    if n < 3:
        return None
    a_min, a_max = float(a_coord.min()), float(a_coord.max())
    span = a_max - a_min
    if span < 2.0:
        return None
    a_mid = 0.5 * (a_min + a_max)
    half_span = 0.5 * span * float(along_scale)
    a0, a1 = a_mid - half_span, a_mid + half_span
    n_slices = min(16, max(5, n // 2 + 2))
    a_samples = np.linspace(a0, a1, n_slices)

    # Precompute polygon edges in (a, c)
    a_next = np.roll(a_coord, -1)
    c_next = np.roll(c_coord, -1)

    top_pts: list[tuple[float, float]] = []
    bot_pts: list[tuple[float, float]] = []
    for a_s in a_samples:
        # Find all edge intersections with line a = a_s
        cs: list[float] = []
        for i in range(n):
            ai, aj = float(a_coord[i]), float(a_next[i])
            if (ai <= a_s <= aj) or (aj <= a_s <= ai):
                denom = aj - ai
                if abs(denom) < 1e-6:
                    cs.append(float(c_coord[i]))
                    cs.append(float(c_next[i]))
                else:
                    t = (a_s - ai) / denom
                    cs.append(float(c_coord[i] + t * (c_next[i] - c_coord[i])))
        if len(cs) < 2:
            continue
        c_lo, c_hi = min(cs), max(cs)
        c_mid = 0.5 * (c_lo + c_hi)
        local_w = max(min_cross_px, (c_hi - c_lo) * float(cross_scale))
        # Clamp strictly inside local [c_lo, c_hi] if polygon is narrower than min_cross_px
        half_w = min(0.5 * local_w, max(0.5, 0.5 * (c_hi - c_lo) - 0.25))
        top_pts.append((float(a_s), c_mid - half_w))
        bot_pts.append((float(a_s), c_mid + half_w))

    if len(top_pts) < 2:
        return None
    ribbon = top_pts + list(reversed(bot_pts))
    a_out = np.array([p[0] for p in ribbon], dtype=np.float32)
    c_out = np.array([p[1] for p in ribbon], dtype=np.float32)
    return (center + np.outer(a_out, u_along) + np.outer(c_out, u_cross)).astype(np.float32)


def anisotropic_offset_polygon(
    pts: np.ndarray,
    ori_flag: int,
    *,
    cross_scale: float,
    along_scale: float,
    min_cross_px: float = 3.0,
    max_cross_offset_px: float | None = None,
    max_along_offset_px: float | None = None,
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
    if d_cross > 0.0 and max_cross_offset_px is not None:
        d_cross = min(d_cross, float(max_cross_offset_px))
    if d_along > 0.0 and max_along_offset_px is not None:
        d_along = min(d_along, float(max_along_offset_px))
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

    # Guard against pyclipper severing concave multi-vertex tight polygons at narrow kana pinches
    if cross_scale < 1.0 and len(arr) > 4:
        orig_span = float(a_coord.max() - a_coord.min())
        severed = (len(res) != 1)
        if not severed and len(res) == 1:
            b0 = np.asarray(res[0], dtype=np.float32) / scale_int
            sh_span = float(b0[:, 0].max() - b0[:, 0].min()) / s_a
            if orig_span > 16.0 and sh_span < 0.78 * orig_span * float(along_scale):
                severed = True
        if severed:
            rib = _shrink_concave_ribbon(
                a_coord, c_coord, center, u_along, u_cross,
                cross_scale=cross_scale, along_scale=along_scale, min_cross_px=min_cross_px,
            )
            if rib is not None and len(rib) >= 4:
                return rib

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
    outer_scale_factor: float = 0.7,
    max_outer_cross_px: float = 4.0,
    max_outer_along_px: float = 4.0,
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

    # Precompute union of all non-ignore polygons per channel so a large box's outward
    # D_outer halo never overwrites an adjacent small box's interior gt_thresh.
    all_poly_mask = np.zeros((2, h, w), dtype=np.uint8)
    valid_polys: list[tuple[np.ndarray, int]] = []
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
        cv2.fillPoly(all_poly_mask[ch], [np.rint(pts).astype(np.int32)], 1)
        valid_polys.append((pts, ch))

    exp_cross_scale = 1.0 + 0.18 * float(outer_scale_factor)
    exp_along_scale = 1.0 + 0.06 * float(outer_scale_factor)
    max_outer_decay = max(2.0, float(max(max_outer_cross_px, max_outer_along_px)))

    for pts, ch in valid_polys:
        shrunk = anisotropic_offset_polygon(pts, ch, cross_scale=cross_shrink, along_scale=along_shrink, min_cross_px=3.0)
        cv2.fillPoly(gt_prob[ch], [np.rint(shrunk).astype(np.int32)], 1.0)

        # Capped outward border / threshold target around the polygon (prevents big/long boxes from swallowing small neighbors)
        expanded = anisotropic_offset_polygon(
            pts,
            ch,
            cross_scale=exp_cross_scale,
            along_scale=exp_along_scale,
            min_cross_px=5.0,
            max_cross_offset_px=max_outer_cross_px,
            max_along_offset_px=max_outer_along_px,
        )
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

        # Distance to polygon boundary -> peaks at 1.0 on boundary; separate inner/outer decay scales.
        # Pad by 1px zero border so polygons touching image edges never produce infinite distances.
        poly_pad = np.pad(poly_bin, ((1, 1), (1, 1)), mode="constant", constant_values=0)
        dist_in = cv2.distanceTransform(poly_pad, cv2.DIST_L2, 3)[1:-1, 1:-1]
        dist_out = cv2.distanceTransform(1 - poly_bin, cv2.DIST_L2, 3)
        max_d_in = max(2.0, float(np.nan_to_num(dist_in, nan=0.0, posinf=0.0).max()) * 1.1)
        norm_in = np.clip(1.0 - dist_in / max_d_in, 0.0, 1.0)
        norm_out = np.clip(1.0 - dist_out / max_outer_decay, 0.0, 1.0)
        norm_d = np.where(poly_bin > 0, norm_in, norm_out)
        t_val = thresh_min + norm_d * (thresh_max - thresh_min)

        # Neighbor-interior guard: outward halo never writes inside another same-channel polygon
        other_poly = (all_poly_mask[ch, y0:y1, x0:x1] > 0) & (poly_bin == 0)
        valid = (exp_bin > 0) & (~other_poly)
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


def split_vertical_tail_horizontal_prices(
    results: list[dict[str, Any]],
    prob_2hw: np.ndarray,
    src_w: int,
    src_h: int,
    new_w: int,
    new_h: int,
    *,
    tail_peak_thresh: float = 0.25,
    tail_blob_thresh: float = 0.15,
    body_max_p95: float = 0.10,
    dedup_overlap_thresh: float = 0.15,
) -> list[dict[str, Any]]:
    """Split horizontal price tags trapped at the bottom tail of vertical polygons using `prob_h`.

    For each decoded vertical polygon `V` (aspect >= 2.0):
      1. Guard: upper body (~68%) must be silent in `prob_h` (`p95 <= body_max_p95`).
      2. Trigger: bottom tail band (`min(32% H, 2.2 * W)`) has `max(prob_h) >= tail_peak_thresh`
         and a contiguous `prob_h >= tail_blob_thresh` blob anchored near the bottom edge.
      3. Action: trim `V` right above the tail blob; spawn a new horizontal box around the
         tail blob unless an existing horizontal box already covers it.
    """
    prob_h = prob_2hw[0, :new_h, :new_w]
    sx = float(new_w) / max(1.0, float(src_w))
    sy = float(new_h) / max(1.0, float(src_h))

    h_boxes = [p for p in results if int(p["orientation_flag"]) == 0]
    v_boxes = [p for p in results if int(p["orientation_flag"]) == 1]
    if not v_boxes:
        return results

    def _aabb(poly: list[list[float]]) -> tuple[float, float, float, float]:
        arr = np.asarray(poly, dtype=np.float32)
        return float(arr[:, 0].min()), float(arr[:, 1].min()), float(arr[:, 0].max()), float(arr[:, 1].max())

    def _min_area_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
        ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        inter = (ix1 - ix0) * (iy1 - iy0)
        area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / min(area_a, area_b)

    h_aabbs = [_aabb(p["polygon"]) for p in h_boxes]
    new_v_boxes: list[dict[str, Any]] = []
    spawned_h_boxes: list[dict[str, Any]] = []

    for vp in v_boxes:
        pts = np.asarray(vp["polygon"], dtype=np.float32)
        x0, y0, x1, y1 = _aabb(vp["polygon"])
        bw, bh = x1 - x0, y1 - y0
        if bh < 2.0 * max(1.0, bw):
            new_v_boxes.append(vp)
            continue

        px0 = max(0, int(np.floor(x0 * sx)))
        px1 = min(new_w, int(np.ceil(x1 * sx)))
        py0 = max(0, int(np.floor(y0 * sy)))
        py1 = min(new_h, int(np.ceil(y1 * sy)))
        if py1 - py0 < 10 or px1 - px0 < 3:
            new_v_boxes.append(vp)
            continue

        tail_h_px = min(int(round((py1 - py0) * 0.32)), max(4, int(round(2.2 * bw * sy))))
        body_end = py1 - tail_h_px
        body_ph = prob_h[py0:body_end, px0:px1]
        if body_ph.size == 0 or float(np.percentile(body_ph, 95)) > body_max_p95:
            new_v_boxes.append(vp)
            continue

        tail_ph = prob_h[body_end:py1, px0:px1]
        peak_h = float(tail_ph.max()) if tail_ph.size else 0.0
        if peak_h < tail_peak_thresh:
            new_v_boxes.append(vp)
            continue

        row_max_h = tail_ph.max(axis=1)
        hot_rows = np.where(row_max_h >= tail_blob_thresh)[0]
        if len(hot_rows) == 0:
            new_v_boxes.append(vp)
            continue

        # Bottom-most contiguous hot run in tail
        run_end = int(hot_rows[-1])
        run_start = run_end
        while run_start > 0 and row_max_h[run_start - 1] >= tail_blob_thresh:
            run_start -= 1

        if (tail_h_px - 1 - run_end) > max(3, int(round(0.25 * tail_h_px))):
            new_v_boxes.append(vp)
            continue

        cut_py = body_end + max(0, run_start - 1)
        cut_y_orig = float(cut_py) / sy
        if (y1 - cut_y_orig) > 0.28 * bh or (cut_y_orig - y0) < 1.5 * bw:
            new_v_boxes.append(vp)
            continue

        # Trim vertical polygon at cut_y_orig
        trimmed_pts = pts.copy()
        trimmed_pts[:, 1] = np.minimum(trimmed_pts[:, 1], cut_y_orig)
        trimmed_vp = dict(vp)
        trimmed_vp["polygon"] = [[round(float(x), 1), round(float(y), 1)] for x, y in trimmed_pts]
        trimmed_vp["tail_split"] = True
        new_v_boxes.append(trimmed_vp)

        # Build candidate horizontal box around tail blob
        blob_slice = tail_ph[run_start:run_end + 1, :]
        hot_cols = np.where(blob_slice.max(axis=0) >= tail_blob_thresh)[0]
        if len(hot_cols) == 0:
            continue
        bx0 = float(px0 + int(hot_cols[0])) / sx
        bx1 = float(px0 + int(hot_cols[-1]) + 1) / sx
        by0 = float(body_end + run_start) / sy
        by1 = float(body_end + run_end + 1) / sy
        pad_x = max(8.0, 0.32 * (bx1 - bx0))
        pad_y = max(5.0, 0.32 * (by1 - by0))
        cand_aabb = (
            max(0.0, bx0 - pad_x),
            max(0.0, by0 - pad_y),
            min(float(src_w - 1), bx1 + pad_x),
            min(float(src_h - 1), by1 + pad_y),
        )
        ccx = 0.5 * (cand_aabb[0] + cand_aabb[2])
        ccy = 0.5 * (cand_aabb[1] + cand_aabb[3])

        already_has_h = any(
            _min_area_overlap(cand_aabb, ha) >= dedup_overlap_thresh
            or (
                abs(0.5 * (ha[0] + ha[2]) - ccx) <= max(0.65 * bw, 14.0)
                and abs(0.5 * (ha[1] + ha[3]) - ccy) <= max(0.55 * bw, 12.0)
            )
            for ha in h_aabbs
        )
        if not already_has_h:
            cx0, cy0, cx1, cy1 = (round(v, 1) for v in cand_aabb)
            spawned_h_boxes.append({
                "polygon": [[cx0, cy0], [cx1, cy0], [cx1, cy1], [cx0, cy1]],
                "score": round(peak_h, 4),
                "is_vertical": False,
                "orientation_flag": 0,
                "spawned_from_v_tail": True,
            })
            h_aabbs.append(cand_aabb)

    merged = h_boxes + spawned_h_boxes + new_v_boxes
    merged.sort(key=lambda r: r["score"], reverse=True)
    return merged


def split_merged_vertical_slabs(
    results: list[dict[str, Any]],
    prob_2hw: np.ndarray,
    src_w: int,
    src_h: int,
    new_w: int,
    new_h: int,
    *,
    peak_thresh: float = 0.50,
    valley_ratio: float = 0.85,
) -> list[dict[str, Any]]:
    """Split abnormally wide merged vertical-channel slabs (e.g. packed vertical prices) along prob_v valleys."""
    prob_v = prob_2hw[1, :new_h, :new_w]
    sx = float(new_w) / max(1.0, float(src_w))
    sy = float(new_h) / max(1.0, float(src_h))

    v_boxes = [p for p in results if int(p["orientation_flag"]) == 1]
    if len(v_boxes) < 3:
        return results

    v_widths = []
    for vp in v_boxes:
        arr = np.asarray(vp["polygon"], dtype=np.float32)
        v_widths.append(float(arr[:, 0].max() - arr[:, 0].min()))
    med_v_w = float(np.median(v_widths))

    out: list[dict[str, Any]] = []
    for p in results:
        if int(p["orientation_flag"]) != 1:
            out.append(p)
            continue
        arr = np.asarray(p["polygon"], dtype=np.float32)
        x0, y0 = float(arr[:, 0].min()), float(arr[:, 1].min())
        x1, y1 = float(arr[:, 0].max()), float(arr[:, 1].max())
        bw, bh = x1 - x0, y1 - y0
        # Trigger only on abnormally wide vertical slabs (multiple fused vertical columns)
        if bw < max(1.85 * med_v_w, 28.0) or bw < 0.55 * bh:
            out.append(p)
            continue

        px0 = max(0, int(np.floor(x0 * sx)))
        px1 = min(new_w, int(np.ceil(x1 * sx)))
        py0 = max(0, int(np.floor(y0 * sy)))
        py1 = min(new_h, int(np.ceil(y1 * sy)))
        if px1 - px0 < 10 or py1 - py0 < 8:
            out.append(p)
            continue

        roi = prob_v[py0:py1, px0:px1]
        prof = np.percentile(roi, 75, axis=0).astype(np.float32)
        if len(prof) >= 3:
            prof = np.convolve(prof, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")

        # Find local maxima above peak_thresh
        min_sep = max(4, int(round(0.45 * med_v_w * sx)))
        raw_peaks = [
            i for i in range(1, len(prof) - 1)
            if prof[i] >= peak_thresh and prof[i] >= prof[i - 1] and prof[i] >= prof[i + 1]
        ]
        # Greedy NMS on peaks (highest first)
        peaks: list[int] = []
        for idx in sorted(raw_peaks, key=lambda i: float(prof[i]), reverse=True):
            if all(abs(idx - kept) >= min_sep for kept in peaks):
                peaks.append(idx)
        peaks.sort()

        if len(peaks) < 2:
            out.append(p)
            continue

        # Find valid valleys between consecutive peaks
        cuts_px: list[int] = []
        for a, b in zip(peaks[:-1], peaks[1:]):
            seg = prof[a:b + 1]
            v_rel = int(np.argmin(seg))
            v_val = float(seg[v_rel])
            if v_val <= valley_ratio * min(float(prof[a]), float(prof[b])):
                cuts_px.append(a + v_rel)

        if not cuts_px:
            out.append(p)
            continue

        bounds = [0] + cuts_px + [px1 - px0]
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            if b1 - b0 < 3:
                continue
            sx0 = round(float(px0 + b0) / sx, 1)
            sx1 = round(float(px0 + b1) / sx, 1)
            sy0 = round(y0, 1)
            sy1 = round(y1, 1)
            sub_score = float(roi[:, b0:b1].mean())
            out.append({
                "polygon": [[sx0, sy0], [sx1, sy0], [sx1, sy1], [sx0, sy1]],
                "score": round(max(sub_score, 0.45), 4),
                "is_vertical": True,
                "orientation_flag": 1,
                "slab_split": True,
            })

    out.sort(key=lambda r: r["score"], reverse=True)
    return out


def cut_touching_bridges_mask(
    mask: np.ndarray,
    *,
    is_vertical: bool,
    min_run_px: int = 4,
    min_gap_rows: int = 10,
    min_leg_px: int = 20,
    min_leg_frac: float = 0.28,
    max_connect_ratio: float = 0.62,
    max_connect_px: int = 72,
    min_along_overlap: float = 0.25,
    max_slope: float = 0.45,
    max_depth: int = 2,
) -> np.ndarray:
    """Cut touching bridges ('H', 'n', 'h', slanted arch shapes) between parallel lines on a binary mask.

    Operates in the component's local frame where axis 0 = reading axis (length L) and
    axis 1 = cross-axis (width C). Finds all rows with >=2 separate runs (width >= min_run_px),
    fits a clamped diagonal seam x(y) = slope*y + intercept through the gap midpoints, and cuts
    a 3-px seam when both flanking legs are long enough, overlap along the reading axis
    (guarding single slanted lines), and the connecting pixel count along the diagonal passes
    the ratio and absolute-pixel gates.
    """
    out = mask.copy()
    for _ in range(max_depth):
        changed = False
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
        for lbl in range(1, num_labels):
            x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
            y0 = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            L, C = (bh, bw) if is_vertical else (bw, bh)
            if L < 28 or C < 14:
                continue

            comp = (labels[y0 : y0 + bh, x0 : x0 + bw] == lbl)
            work = comp if is_vertical else comp.T  # shape [L, C]

            gap_ys: list[int] = []
            gap_xs: list[float] = []
            for r in range(L):
                row = work[r].astype(np.int8)
                diff = np.diff(np.concatenate(([0], row, [0])))
                starts = np.flatnonzero(diff == 1)
                ends = np.flatnonzero(diff == -1) - 1
                runs = [(int(s0), int(e0)) for s0, e0 in zip(starts, ends) if (e0 - s0 + 1) >= min_run_px]
                if len(runs) >= 2:
                    best_k = max(range(len(runs) - 1), key=lambda k: runs[k + 1][0] - runs[k][1])
                    gap_ys.append(r)
                    gap_xs.append(0.5 * (runs[best_k][1] + runs[best_k + 1][0]))

            if len(gap_ys) < min_gap_rows:
                continue

            ys = np.asarray(gap_ys, dtype=np.float32)
            xs = np.asarray(gap_xs, dtype=np.float32)
            if float(ys.max() - ys.min()) < 4.0:
                slope = 0.0
            else:
                slope = float(np.polyfit(ys, xs, 1)[0])
            slope = float(np.clip(slope, -max_slope, max_slope))
            intercept = float(xs.mean() - slope * ys.mean())

            on_diag = 0
            left_ys: list[int] = []
            right_ys: list[int] = []
            seam_xs = np.empty(L, dtype=np.int32)
            for r in range(L):
                cx = int(round(slope * r + intercept))
                seam_xs[r] = cx
                if 0 <= cx < C:
                    if work[r, cx]:
                        on_diag += 1
                    if cx > 0 and work[r, :cx].any():
                        left_ys.append(r)
                    if cx + 1 < C and work[r, cx + 1 :].any():
                        right_ys.append(r)

            if on_diag <= 0 or not left_ys or not right_ys:
                continue
            min_leg = min(len(left_ys), len(right_ys))
            if min_leg < max(min_leg_px, int(round(min_leg_frac * L))):
                continue
            ov = min(left_ys[-1], right_ys[-1]) - max(left_ys[0], right_ys[0]) + 1
            min_span = max(1, min(left_ys[-1] - left_ys[0] + 1, right_ys[-1] - right_ys[0] + 1))
            if float(ov) / float(min_span) < min_along_overlap:
                continue
            if on_diag > max_connect_ratio * float(min_leg) or on_diag > max_connect_px:
                continue

            cut_work = work.copy()
            for r in range(L):
                cx = int(seam_xs[r])
                if 0 <= cx < C:
                    cut_work[r, max(0, cx - 1) : min(C, cx + 2)] = False
            cut_comp = cut_work if is_vertical else cut_work.T
            roi_out = out[y0 : y0 + bh, x0 : x0 + bw]
            roi_out[comp & (~cut_comp)] = 0
            changed = True
        if not changed:
            break
    return out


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
    split_v_tail_h_price: bool = False,
    split_merged_v_slabs: bool = False,
    cut_touching_bridges: bool = True,
    v_tail_peak_thresh: float = 0.25,
    v_tail_blob_thresh: float = 0.15,
    v_tail_body_max_p95: float = 0.10,
) -> list[dict[str, Any]]:
    """Decode [2, canvas_H, canvas_W] probability maps into H (ch0) and V (ch1) polygons in source coords."""
    gain_x = float(src_w) / max(1.0, float(new_w))
    gain_y = float(src_h) / max(1.0, float(new_h))
    results: list[dict[str, Any]] = []

    for ch in (0, 1):
        pm = prob_2hw[ch, :new_h, :new_w]
        mask = (pm > thresh).astype(np.uint8)
        if cut_touching_bridges:
            mask = cut_touching_bridges_mask(mask, is_vertical=(ch == 1))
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

    if split_merged_v_slabs:
        results = split_merged_vertical_slabs(results, prob_2hw, src_w, src_h, new_w, new_h)

    if split_v_tail_h_price:
        results = split_vertical_tail_horizontal_prices(
            results,
            prob_2hw,
            src_w,
            src_h,
            new_w,
            new_h,
            tail_peak_thresh=v_tail_peak_thresh,
            tail_blob_thresh=v_tail_blob_thresh,
            body_max_p95=v_tail_body_max_p95,
        )

    results.sort(key=lambda r: r["score"], reverse=True)
    return results
