"""Reusable neighbor-contour overlap masking for PP-OCRv6 rectified crops.

Implements the validated winning recipe:
    neighbor_contour & ~self_contour + Hard Mask + Head/Tail Mean Fill
followed by standard per_crop_std normalization in the recognizer.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw


def _convex_hull(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    pts_s = sorted(set(pts))
    if len(pts_s) <= 2:
        return pts_s

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts_s:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts_s):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def min_area_rect_corners(pts_xy: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Compute the 4 corners of the minimum-area oriented bounding box."""
    hull = _convex_hull([(float(p[0]), float(p[1])) for p in pts_xy])
    if len(hull) < 3:
        arr = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
        x0, y0 = float(arr[:, 0].min()), float(arr[:, 1].min())
        x1, y1 = float(arr[:, 0].max()), float(arr[:, 1].max())
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)

    best_area = float("inf")
    best_params = (0.0, 0.0, 0.0, 0.0, 0.0)
    n = len(hull)
    for i in range(n):
        p0, p1 = hull[i], hull[(i + 1) % n]
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        length = math.hypot(dx, dy)
        if length < 1e-6:
            continue
        ca, sa = dx / length, dy / length
        us = [p[0] * ca + p[1] * sa for p in hull]
        vs = [-p[0] * sa + p[1] * ca for p in hull]
        min_u, max_u = min(us), max(us)
        min_v, max_v = min(vs), max(vs)
        area = (max_u - min_u) * (max_v - min_v)
        if area < best_area:
            best_area = area
            best_params = (math.atan2(sa, ca), min_u, max_u, min_v, max_v)

    ang, min_u, max_u, min_v, max_v = best_params
    ca, sa = math.cos(ang), math.sin(ang)

    def to_world(u: float, v: float) -> list[float]:
        return [u * ca - v * sa, u * sa + v * ca]

    return np.array(
        [to_world(min_u, min_v), to_world(max_u, min_v), to_world(max_u, max_v), to_world(min_u, max_v)],
        dtype=np.float64,
    )


def order_obb_corners(pts: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Order 4 OBB corners into [topLeft, topRight, botRight, botLeft]."""
    p = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    e01 = p[1] - p[0]
    e12 = p[2] - p[1]
    l01 = max(1e-6, float(np.linalg.norm(e01)))
    l12 = max(1e-6, float(np.linalg.norm(e12)))
    if abs(e01[0]) / l01 >= abs(e12[0]) / l12:
        pairs = [[p[0], p[1]], [p[2], p[3]]]
    else:
        pairs = [[p[1], p[2]], [p[0], p[3]]]
    pairs.sort(key=lambda pr: pr[0][1] + pr[1][1])
    top = sorted(pairs[0], key=lambda q: q[0])
    bot = sorted(pairs[1], key=lambda q: q[0])
    ordered = np.array([top[0], top[1], bot[1], bot[0]], dtype=np.float64)
    w_est = max(1.0, 0.5 * (float(np.linalg.norm(top[1] - top[0])) + float(np.linalg.norm(bot[1] - bot[0]))))
    h_est = max(1.0, 0.5 * (float(np.linalg.norm(bot[0] - top[0])) + float(np.linalg.norm(bot[1] - top[1]))))
    return ordered, w_est, h_est


def polygon_to_expanded_obb(
    poly: Sequence[Sequence[float]] | np.ndarray,
    img_w: int,
    img_h: int,
    margin: float = 1.06,
) -> np.ndarray:
    """Wrap a contour polygon in its ordered 4-corner OBB expanded by `margin`."""
    box = min_area_rect_corners(poly)
    ordered, _, _ = order_obb_corners(box)
    cx, cy = ordered.mean(axis=0)
    exp = np.empty_like(ordered)
    exp[:, 0] = np.clip(cx + (ordered[:, 0] - cx) * margin, 0.0, max(0.0, img_w - 1.0))
    exp[:, 1] = np.clip(cy + (ordered[:, 1] - cy) * margin, 0.0, max(0.0, img_h - 1.0))
    return exp


def convex_quad_intersection_area(poly1: np.ndarray, poly2: np.ndarray) -> float:
    """Intersection area of two CW convex quads via Sutherland-Hodgman clipping."""
    if poly1[:, 0].max() <= poly2[:, 0].min() or poly2[:, 0].max() <= poly1[:, 0].min():
        return 0.0
    if poly1[:, 1].max() <= poly2[:, 1].min() or poly2[:, 1].max() <= poly1[:, 1].min():
        return 0.0

    def inside(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> bool:
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0.0

    def intersect(
        p1: tuple[float, float],
        p2: tuple[float, float],
        a: tuple[float, float],
        b: tuple[float, float],
    ) -> tuple[float, float]:
        dc = (a[0] - b[0], a[1] - b[1])
        dp = (p1[0] - p2[0], p1[1] - p2[1])
        n1 = a[0] * b[1] - a[1] * b[0]
        n2 = p1[0] * p2[1] - p1[1] * p2[0]
        denom = dc[0] * dp[1] - dc[1] * dp[0]
        if abs(denom) < 1e-12:
            return p2
        return ((n1 * dp[0] - n2 * dc[0]) / denom, (n1 * dp[1] - n2 * dc[1]) / denom)

    output = [(float(p[0]), float(p[1])) for p in poly1]
    clip = [(float(p[0]), float(p[1])) for p in poly2]
    for i in range(len(clip)):
        a = clip[i]
        b = clip[(i + 1) % len(clip)]
        inp = output
        output = []
        if not inp:
            return 0.0
        s = inp[-1]
        for e in inp:
            if inside(e, a, b):
                if not inside(s, a, b):
                    output.append(intersect(s, e, a, b))
                output.append(e)
            elif inside(s, a, b):
                output.append(intersect(s, e, a, b))
            s = e
    if len(output) < 3:
        return 0.0
    area = 0.0
    for i in range(len(output)):
        x1, y1 = output[i]
        x2, y2 = output[(i + 1) % len(output)]
        area += x1 * y2 - x2 * y1
    return 0.5 * abs(area)


def _find_homography_3x3(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    A = []
    B = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        B.append(u)
        A.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        B.append(v)
    h = np.linalg.solve(np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64))
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]], dtype=np.float64)


def _apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    ones = np.ones((len(pts), 1), dtype=np.float64)
    p_h = np.hstack([pts.astype(np.float64), ones])
    q_h = (H @ p_h.T).T
    return q_h[:, :2] / np.maximum(1e-9, q_h[:, 2:3])


def warp_and_apply_neighbor_contour_mask(
    img_pil: Image.Image,
    self_obb: np.ndarray,
    self_poly: np.ndarray,
    neighbor_polys: Sequence[np.ndarray],
    ori_flag: int,
    *,
    min_masked_frac: float = 0.005,
    target_height: int = 64,
) -> tuple[Image.Image, float, bool]:
    """Warp `self_obb` to an H=64 strip and hard-mask `neighbor_contour & ~self_contour`
    using the mean RGB of the clean head/tail edges.

    Returns `(crop_rgb_h64, masked_frac, was_masked)`.
    """
    w_est = max(
        2.0,
        0.5 * (float(np.linalg.norm(self_obb[1] - self_obb[0])) + float(np.linalg.norm(self_obb[2] - self_obb[3]))),
    )
    h_est = max(
        2.0,
        0.5 * (float(np.linalg.norm(self_obb[3] - self_obb[0])) + float(np.linalg.norm(self_obb[2] - self_obb[1]))),
    )

    if ori_flag == 1 and h_est > w_est:
        scale = float(target_height) / max(1.0, w_est)
        dst_w = int(target_height)
        dst_h = max(4, int(round(h_est * scale)))
    else:
        scale = float(target_height) / max(1.0, h_est)
        dst_w = max(4, int(round(w_est * scale)))
        dst_h = int(target_height)

    dst_quad = np.array([[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]], dtype=np.float64)
    H_dst_to_src = _find_homography_3x3(dst_quad, self_obb)
    coeffs = tuple(H_dst_to_src.reshape(-1)[:8])
    warped_pil = img_pil.transform(
        (dst_w, dst_h),
        Image.Transform.PERSPECTIVE,
        coeffs,
        resample=Image.Resampling.BICUBIC,
    )

    if not neighbor_polys:
        if ori_flag == 1 and dst_h > dst_w:
            warped_pil = warped_pil.transpose(Image.Transpose.ROTATE_90)
        return warped_pil, 0.0, False

    H_src_to_dst = _find_homography_3x3(self_obb, dst_quad)
    self_pts_w = _apply_homography(H_src_to_dst, self_poly)
    self_mask_im = Image.new("L", (dst_w, dst_h), 0)
    ImageDraw.Draw(self_mask_im).polygon([(float(x), float(y)) for x, y in self_pts_w], fill=255)

    nb_mask_im = Image.new("L", (dst_w, dst_h), 0)
    nb_draw = ImageDraw.Draw(nb_mask_im)
    for nb in neighbor_polys:
        nb_w = _apply_homography(H_src_to_dst, nb)
        nb_draw.polygon([(float(x), float(y)) for x, y in nb_w], fill=255)

    if ori_flag == 1 and dst_h > dst_w:
        warped_pil = warped_pil.transpose(Image.Transpose.ROTATE_90)
        self_mask_im = self_mask_im.transpose(Image.Transpose.ROTATE_90)
        nb_mask_im = nb_mask_im.transpose(Image.Transpose.ROTATE_90)

    warped = np.array(warped_pil, dtype=np.uint8)
    self_mask = np.array(self_mask_im, dtype=np.uint8)
    nb_mask = np.array(nb_mask_im, dtype=np.uint8)

    H, W = warped.shape[:2]
    erase_hard = (nb_mask > 0) & (self_mask == 0)
    masked_frac = float(erase_hard.mean())
    if masked_frac < min_masked_frac:
        return warped_pil, masked_frac, False

    edge_w = max(2, min(5, W // 8))
    head_mask = np.zeros((H, W), dtype=bool)
    head_mask[:, :edge_w] = True
    head_mask[:, W - edge_w :] = True
    clean_edge = head_mask & (~erase_hard)
    if int(clean_edge.sum()) < 8:
        clean_edge = head_mask
    fill_mean = np.mean(warped[clean_edge], axis=0)

    out = warped.copy()
    out[erase_hard] = np.clip(np.round(fill_mean), 0, 255).astype(np.uint8)
    return Image.fromarray(out), masked_frac, True


def warp_pipeline_crop_pair(
    img_pil: Image.Image,
    self_poly: Sequence[Sequence[float]] | np.ndarray,
    neighbor_polys: Sequence[Sequence[Sequence[float]] | np.ndarray],
    ori_flag: int,
    *,
    margin: float = 1.06,
    min_masked_frac: float = 0.005,
    target_height: int | None = 64,
    rotate_vertical: bool = True,
) -> tuple[Image.Image, Image.Image, dict[str, object]]:
    """Extract an unmasked + neighbor-masked crop pair matching the production iOS pipeline.

    - Wraps `self_poly` in its ordered 4-corner OBB expanded by `margin` (default 1.06).
    - Perspective-warps to `target_height` (or native resolution when `target_height is None`).
    - Rotates vertical crops (`ori_flag == 1 and h_est > w_est`) 90° CCW once when `rotate_vertical=True`.
    - Computes `neighbor_contour & ~self_contour` hard mask + Head/Tail Mean Fill (never skipping
      overlapping neighbors), matching `Stage4CoreMLInference.swift`.
    """
    img_w, img_h = img_pil.size
    self_arr = np.asarray(self_poly, dtype=np.float64).reshape(-1, 2)
    self_obb = polygon_to_expanded_obb(self_arr, img_w, img_h, margin=margin)

    w_est = max(
        2.0,
        0.5 * (float(np.linalg.norm(self_obb[1] - self_obb[0])) + float(np.linalg.norm(self_obb[2] - self_obb[3]))),
    )
    h_est = max(
        2.0,
        0.5 * (float(np.linalg.norm(self_obb[3] - self_obb[0])) + float(np.linalg.norm(self_obb[2] - self_obb[1]))),
    )
    is_vert = (int(ori_flag) == 1) and (h_est > w_est)

    if target_height is not None:
        if is_vert:
            scale = float(target_height) / max(1.0, w_est)
            dst_w = int(target_height)
            dst_h = max(4, int(round(h_est * scale)))
        else:
            scale = float(target_height) / max(1.0, h_est)
            dst_w = max(4, int(round(w_est * scale)))
            dst_h = int(target_height)
    else:
        dst_w = max(8, int(round(w_est)))
        dst_h = max(8, int(round(h_est)))

    dst_quad = np.array([[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]], dtype=np.float64)
    H_dst_to_src = _find_homography_3x3(dst_quad, self_obb)
    coeffs = tuple(H_dst_to_src.reshape(-1)[:8])
    warped_pre = img_pil.transform(
        (dst_w, dst_h),
        Image.Transform.PERSPECTIVE,
        coeffs,
        resample=Image.Resampling.BICUBIC,
    )

    should_rotate = bool(rotate_vertical and is_vert and dst_h > dst_w)
    unmasked_pil = warped_pre.transpose(Image.Transpose.ROTATE_90) if should_rotate else warped_pre

    # Pre-filter neighbors with 8%-expanded AABB overlap (matching Stage4CoreMLInference.swift)
    sx0, sy0 = float(self_arr[:, 0].min()), float(self_arr[:, 1].min())
    sx1, sy1 = float(self_arr[:, 0].max()), float(self_arr[:, 1].max())
    spad_x = max(2.0, (sx1 - sx0) * 0.08)
    spad_y = max(2.0, (sy1 - sy0) * 0.08)
    ax0, ay0, ax1, ay1 = sx0 - spad_x, sy0 - spad_y, sx1 + spad_x, sy1 + spad_y

    near_neighbors: list[np.ndarray] = []
    for nb in neighbor_polys:
        nb_arr = np.asarray(nb, dtype=np.float64).reshape(-1, 2)
        if len(nb_arr) < 3:
            continue
        nx0, ny0 = float(nb_arr[:, 0].min()), float(nb_arr[:, 1].min())
        nx1, ny1 = float(nb_arr[:, 0].max()), float(nb_arr[:, 1].max())
        npad_x = max(2.0, (nx1 - nx0) * 0.08)
        npad_y = max(2.0, (ny1 - ny0) * 0.08)
        if ax0 <= (nx1 + npad_x) and ax1 >= (nx0 - npad_x) and ay0 <= (ny1 + npad_y) and ay1 >= (ny0 - npad_y):
            near_neighbors.append(nb_arr)

    info: dict[str, object] = {
        "masked_pixels": 0,
        "masked_frac": 0.0,
        "was_masked": False,
        "neighbor_count": len(near_neighbors),
        "method": "pipeline_obb106_head_tail_fill",
    }
    if not near_neighbors:
        return unmasked_pil, unmasked_pil, info

    H_src_to_dst = _find_homography_3x3(self_obb, dst_quad)
    self_pts_w = _apply_homography(H_src_to_dst, self_arr)
    self_mask_im = Image.new("L", (dst_w, dst_h), 0)
    ImageDraw.Draw(self_mask_im).polygon([(float(x), float(y)) for x, y in self_pts_w], fill=255)

    nb_mask_im = Image.new("L", (dst_w, dst_h), 0)
    nb_draw = ImageDraw.Draw(nb_mask_im)
    for nb_arr in near_neighbors:
        nb_w = _apply_homography(H_src_to_dst, nb_arr)
        nb_draw.polygon([(float(x), float(y)) for x, y in nb_w], fill=255)

    warped_np = np.array(warped_pre, dtype=np.uint8)
    self_mask = np.array(self_mask_im, dtype=np.uint8)
    nb_mask = np.array(nb_mask_im, dtype=np.uint8)

    erase_hard = (nb_mask > 0) & (self_mask == 0)
    masked_pixels = int(erase_hard.sum())
    masked_frac = float(erase_hard.mean())
    info["masked_pixels"] = masked_pixels
    info["masked_frac"] = round(masked_frac, 5)
    if masked_frac < min_masked_frac or masked_pixels == 0:
        info["masked_pixels"] = 0
        return unmasked_pil, unmasked_pil, info

    # Head/Tail Mean Fill from unmasked first 15% and last 15% along text axis (matching Swift)
    H, W = warped_np.shape[:2]
    head_tail = np.zeros((H, W), dtype=bool)
    if is_vert:
        head_end = max(1, int(H * 0.15))
        tail_start = min(H - 1, int(H * 0.85))
        head_tail[:head_end, :] = True
        head_tail[tail_start:, :] = True
    else:
        head_end = max(1, int(W * 0.15))
        tail_start = min(W - 1, int(W * 0.85))
        head_tail[:, :head_end] = True
        head_tail[:, tail_start:] = True

    clean_ht = head_tail & (~erase_hard)
    clean_all = ~erase_hard
    if int(clean_ht.sum()) > 0:
        fill_rgb = np.mean(warped_np[clean_ht], axis=0)
    elif int(clean_all.sum()) > 0:
        fill_rgb = np.mean(warped_np[clean_all], axis=0)
    else:
        fill_rgb = np.array([235.0, 235.0, 235.0], dtype=np.float64)

    out = warped_np.copy()
    out[erase_hard] = np.clip(np.round(fill_rgb), 0, 255).astype(np.uint8)
    masked_pre = Image.fromarray(out)
    masked_pil = masked_pre.transpose(Image.Transpose.ROTATE_90) if should_rotate else masked_pre
    info["was_masked"] = True
    return unmasked_pil, masked_pil, info
