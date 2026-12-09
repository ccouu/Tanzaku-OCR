"""Stage 2 Segmentation Polygon Validation, Scale-Aware Smoothing, and Curved-Strip Rectification.

Contract (`docs/stage2_detection/seg_l1_v01_curved_text_plan.md`):
  - Validate finite simple polygons (>=3 distinct points, nonzero area, image bounds, zero
    self-intersection, normalized YOLO coordinates).
  - Smooth at source resolution with scale-aware contour simplification (0.3%–1.0% of minor-axis
    line height), capping displacement to 1–2 source pixels on small text, conservative outward
    clearance, NO global convex hull for curves, NO artificial rounding of straight 4-point
    envelopes, and AUTOMATIC REVERT + review flag if smoothing violates stroke containment or
    increases neighbor overlap.
  - Curved-strip rectification via paired upper/lower boundaries + uniform arc-length sampling
    into an H=64 natural-background RGB strip (never whitening background!), preserving reversible
    mapping/provenance, applying once-only 90° CCW conversion for native vertical text, and
    rejecting branching/ambiguous envelopes to a flagged OBB fallback.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from PIL import Image


def polygon_signed_area(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _segments_intersect(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray, eps: float = 1e-9) -> bool:
    def _orient(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    o1 = _orient(p1, p2, p3)
    o2 = _orient(p1, p2, p4)
    o3 = _orient(p3, p4, p1)
    o4 = _orient(p3, p4, p2)
    return (o1 * o2 < -eps) and (o3 * o4 < -eps)


def is_simple_polygon(pts: np.ndarray) -> bool:
    n = len(pts)
    if n < 3:
        return False
    for i in range(n):
        a1, a2 = pts[i], pts[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            b1, b2 = pts[j], pts[(j + 1) % n]
            if _segments_intersect(a1, a2, b1, b2):
                return False
    return True


def validate_polygon(
    raw_pts: Any,
    img_w: int,
    img_h: int,
    *,
    min_area_px: float = 16.0,
) -> tuple[bool, np.ndarray | None, str]:
    """Validate finite simple polygon strictly inside [0, img_w] x [0, img_h]."""
    try:
        arr = np.asarray(raw_pts, dtype=np.float64)
    except Exception:
        return False, None, "non_numeric_polygon"
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
        return False, None, "fewer_than_3_points"
    if not np.all(np.isfinite(arr)):
        return False, None, "non_finite_coordinates"

    arr = arr.copy()
    arr[:, 0] = np.clip(arr[:, 0], 0.0, float(img_w))
    arr[:, 1] = np.clip(arr[:, 1], 0.0, float(img_h))

    # Deduplicate consecutive identical points
    dedup = [arr[0]]
    for pt in arr[1:]:
        if np.linalg.norm(pt - dedup[-1]) > 1e-4:
            dedup.append(pt)
    if len(dedup) > 1 and np.linalg.norm(dedup[0] - dedup[-1]) <= 1e-4:
        dedup.pop()
    if len(dedup) < 3:
        return False, None, "fewer_than_3_distinct_points"

    pts = np.asarray(dedup, dtype=np.float64)
    area = abs(polygon_signed_area(pts))
    if area < min_area_px:
        return False, None, f"area_too_small:{area:.2f}"
    if not is_simple_polygon(pts):
        return False, None, "self_intersecting_polygon"

    # Normalize to clockwise (positive area in screen coords)
    if polygon_signed_area(pts) < 0:
        pts = pts[::-1].copy()
    return True, pts, "ok"


def _polygon_minor_height(pts: np.ndarray) -> float:
    rect = cv2.minAreaRect(pts.astype(np.float32))
    w, h = rect[1]
    return max(1.0, float(min(w, h)))


def _rasterize_poly_mask(pts: np.ndarray, shape_hw: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape_hw, dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    return mask


def _max_hausdorff_displacement(a: np.ndarray, b: np.ndarray) -> float:
    """Directed max distance from vertices of a to vertices of b (sampled dense)."""
    def _sample(p: np.ndarray, n_per_edge: int = 4) -> np.ndarray:
        out = []
        m = len(p)
        for i in range(m):
            p0, p1 = p[i], p[(i + 1) % m]
            for k in range(n_per_edge):
                t = k / float(n_per_edge)
                out.append(p0 * (1.0 - t) + p1 * t)
        return np.asarray(out, dtype=np.float64)

    sa = _sample(a)
    sb = _sample(b)
    dmat = np.linalg.norm(sa[:, None, :] - sb[None, :, :], axis=-1)
    return float(max(dmat.min(axis=1).max(), dmat.min(axis=0).max()))


def _outward_offset_polygon(pts: np.ndarray, pad_px: float, img_w: int, img_h: int) -> np.ndarray:
    """Conservative outward normal expansion without rounding straight corners."""
    if pad_px <= 0.0:
        return pts.copy()
    n = len(pts)
    centroid = pts.mean(axis=0)
    out = np.zeros_like(pts)
    for i in range(n):
        prev_p = pts[(i - 1) % n]
        cur_p = pts[i]
        next_p = pts[(i + 1) % n]
        e1 = cur_p - prev_p
        e2 = next_p - cur_p
        n1 = np.array([-e1[1], e1[0]], dtype=np.float64)
        n2 = np.array([-e2[1], e2[0]], dtype=np.float64)
        if np.linalg.norm(n1) > 1e-6:
            n1 /= np.linalg.norm(n1)
        if np.linalg.norm(n2) > 1e-6:
            n2 /= np.linalg.norm(n2)
        bis = n1 + n2
        bn = np.linalg.norm(bis)
        if bn > 1e-6:
            bis /= bn
            # Ensure outward away from centroid
            if np.dot(bis, cur_p - centroid) < 0:
                bis = -bis
            out[i] = cur_p + bis * pad_px
        else:
            out[i] = cur_p
    out[:, 0] = np.clip(out[:, 0], 0.0, float(img_w))
    out[:, 1] = np.clip(out[:, 1], 0.0, float(img_h))
    return out


def _chaikin_closed(pts: np.ndarray, iterations: int = 1) -> np.ndarray:
    cur = pts.copy()
    for _ in range(iterations):
        n = len(cur)
        nxt = np.zeros((n * 2, 2), dtype=np.float64)
        for i in range(n):
            p0 = cur[i]
            p1 = cur[(i + 1) % n]
            nxt[2 * i] = 0.75 * p0 + 0.25 * p1
            nxt[2 * i + 1] = 0.25 * p0 + 0.75 * p1
        cur = nxt
    return cur


def smooth_line_polygon(
    raw_pts: Any,
    img_w: int,
    img_h: int,
    *,
    simplify_ratio: float = 0.006,
    max_disp_px: float = 2.0,
    outward_pad_px: float = 1.0,
    neighbor_polys: list[np.ndarray] | None = None,
    min_containment: float = 0.96,
) -> dict[str, Any]:
    """Scale-aware polygon smoothing with strict containment, displacement, and neighbor-merge safeguards.

    - Naturally straight 4-point envelopes are NOT artificially rounded.
    - Curved multi-point polygons (>4 pts) are simplified by `clamp(simplify_ratio * line_h, 0.5, max_disp_px)`,
      gently smoothed, and given conservative outward clearance (`outward_pad_px`).
    - Automatically REVERTS to validated raw polygon and flags `review_required=True` if smoothing
      loses stroke containment (< `min_containment`), exceeds displacement cap, becomes non-simple,
      or increases overlap with any neighbor polygon.
    """
    ok, raw, reason = validate_polygon(raw_pts, img_w, img_h)
    if not ok or raw is None:
        return {"valid": False, "reason": reason, "review_required": True, "reverted": False}

    line_h = _polygon_minor_height(raw)
    raw_area = abs(polygon_signed_area(raw))

    # Do not artificially round naturally straight 4-point envelopes
    if len(raw) <= 4:
        return {
            "valid": True,
            "raw_polygon": raw.tolist(),
            "fitted_polygon": raw.tolist(),
            "is_curved": False,
            "reverted": False,
            "review_required": False,
            "revert_reason": None,
            "line_height_px": round(line_h, 2),
            "max_displacement_px": 0.0,
            "area_ratio": 1.0,
            "containment_ratio": 1.0,
            "neighbor_overlap_delta": 0.0,
            "point_count_raw": len(raw),
            "point_count_fitted": len(raw),
        }

    # Scale-aware Douglas-Peucker simplification (0.3%–1.0% of minor height, capped on small text)
    disp_cap = min(max_disp_px, max(1.0, 0.08 * line_h))
    eps = max(0.5, min(disp_cap, simplify_ratio * line_h))
    approx = cv2.approxPolyDP(raw.astype(np.float32), epsilon=float(eps), closed=True).reshape(-1, 2).astype(np.float64)
    if len(approx) > 4:
        fitted = _chaikin_closed(approx, iterations=1)
        # Re-simplify gently to keep compact clean vertices (8..32 pts)
        fitted = cv2.approxPolyDP(fitted.astype(np.float32), epsilon=float(eps * 0.7), closed=True).reshape(-1, 2).astype(np.float64)
    else:
        fitted = approx

    if outward_pad_px > 0:
        fitted = _outward_offset_polygon(fitted, min(outward_pad_px, 0.06 * line_h), img_w, img_h)

    ok_fit, fitted_clean, fit_err = validate_polygon(fitted, img_w, img_h)
    if not ok_fit or fitted_clean is None:
        return _reverted_result(raw, line_h, f"invalid_fitted:{fit_err}")

    disp = _max_hausdorff_displacement(raw, fitted_clean)
    fit_area = abs(polygon_signed_area(fitted_clean))
    area_ratio = fit_area / max(raw_area, 1e-6)

    # Local ROI mask check for stroke containment and neighbor-merge guard
    all_pts = [raw, fitted_clean]
    if neighbor_polys:
        all_pts.extend(neighbor_polys)
    bx0 = max(0, int(math.floor(min(raw[:, 0].min(), fitted_clean[:, 0].min()))) - 4)
    by0 = max(0, int(math.floor(min(raw[:, 1].min(), fitted_clean[:, 1].min()))) - 4)
    bx1 = min(img_w, int(math.ceil(max(raw[:, 0].max(), fitted_clean[:, 0].max()))) + 4)
    by1 = min(img_h, int(math.ceil(max(raw[:, 1].max(), fitted_clean[:, 1].max()))) + 4)
    roi_h, roi_w = max(1, by1 - by0), max(1, bx1 - bx0)
    shift = np.array([bx0, by0], dtype=np.float64)

    m_raw = _rasterize_poly_mask(raw - shift, (roi_h, roi_w))
    m_fit = _rasterize_poly_mask(fitted_clean - shift, (roi_h, roi_w))
    raw_px = max(1, int(m_raw.sum()))
    containment = float((m_raw & m_fit).sum()) / float(raw_px)

    nb_delta = 0.0
    if neighbor_polys:
        nb_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
        for nb in neighbor_polys:
            nb_arr = np.asarray(nb, dtype=np.float64)
            if nb_arr.shape[0] >= 3:
                cv2.fillPoly(nb_mask, [np.round(nb_arr - shift).astype(np.int32)], 1)
        ov_raw = float((m_raw & nb_mask).sum()) / float(raw_px)
        ov_fit = float((m_fit & nb_mask).sum()) / float(raw_px)
        nb_delta = ov_fit - ov_raw

    revert_reason = None
    if containment < min_containment:
        revert_reason = f"containment_below_{min_containment:.2f}:{containment:.3f}"
    elif disp > max(disp_cap + outward_pad_px + 0.5, 2.5):
        revert_reason = f"displacement_exceeded:{disp:.2f}px"
    elif nb_delta > 0.02:
        revert_reason = f"neighbor_overlap_increased:{nb_delta:.3f}"
    elif area_ratio < 0.85 or area_ratio > 1.35:
        revert_reason = f"area_ratio_out_of_bounds:{area_ratio:.3f}"

    if revert_reason is not None:
        return _reverted_result(raw, line_h, revert_reason)

    return {
        "valid": True,
        "raw_polygon": raw.tolist(),
        "fitted_polygon": fitted_clean.tolist(),
        "is_curved": len(fitted_clean) > 4,
        "reverted": False,
        "review_required": False,
        "revert_reason": None,
        "line_height_px": round(line_h, 2),
        "max_displacement_px": round(disp, 3),
        "area_ratio": round(area_ratio, 4),
        "containment_ratio": round(containment, 4),
        "neighbor_overlap_delta": round(nb_delta, 4),
        "point_count_raw": len(raw),
        "point_count_fitted": len(fitted_clean),
    }


def _reverted_result(raw: np.ndarray, line_h: float, reason: str) -> dict[str, Any]:
    return {
        "valid": True,
        "raw_polygon": raw.tolist(),
        "fitted_polygon": raw.tolist(),
        "is_curved": len(raw) > 4,
        "reverted": True,
        "review_required": True,
        "revert_reason": reason,
        "line_height_px": round(line_h, 2),
        "max_displacement_px": 0.0,
        "area_ratio": 1.0,
        "containment_ratio": 1.0,
        "neighbor_overlap_delta": 0.0,
        "point_count_raw": len(raw),
        "point_count_fitted": len(raw),
    }


def _resample_polyline(pts: np.ndarray, n_samples: int) -> np.ndarray:
    diffs = np.diff(pts, axis=0)
    seglen = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seglen)])
    total = float(cum[-1])
    if total < 1e-6:
        return np.repeat(pts[:1], n_samples, axis=0)
    targets = np.linspace(0.0, total, n_samples)
    xs = np.interp(targets, cum, pts[:, 0])
    ys = np.interp(targets, cum, pts[:, 1])
    return np.stack([xs, ys], axis=1)


def _obb_fallback_rectify(
    rgb_np: np.ndarray,
    pts: np.ndarray,
    *,
    orientation_flag: int,
    target_h: int,
    fallback_reason: str,
    pad_frac: float = 0.10,
    include_source_grid: bool = False,
) -> dict[str, Any]:
    """Flagged OBB perspective rectification fallback (or straight-line OBB preservation) preserving natural background."""
    h_img, w_img = rgb_np.shape[:2]
    rect = cv2.minAreaRect(pts.astype(np.float32))
    (cx, cy), (rw, rh), angle = rect
    pad = max(2.0, min(rw, rh) * pad_frac)
    box = cv2.boxPoints(((cx, cy), (rw + 2.0 * pad, rh + 2.0 * pad), angle)).astype(np.float32)
    box[:, 0] = np.clip(box[:, 0], 0.0, float(w_img - 1))
    box[:, 1] = np.clip(box[:, 1], 0.0, float(h_img - 1))
    # Order box corners TL, TR, BR, BL
    s = box.sum(axis=1)
    d = np.diff(box, axis=1).reshape(-1)
    tl, br = box[np.argmin(s)], box[np.argmax(s)]
    tr, bl = box[np.argmin(d)], box[np.argmax(d)]
    w_est = max(4, int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))))
    h_est = max(4, int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))))
    dst = np.array([[0, 0], [w_est - 1, 0], [w_est - 1, h_est - 1], [0, h_est - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], dtype=np.float32), dst)
    warped = cv2.warpPerspective(rgb_np, M, (w_est, h_est), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    pil_crop = Image.fromarray(warped)
    # Native vertical gets exactly one 90° CCW conversion when tall
    rotate_ccw = orientation_flag == 1 and pil_crop.height > pil_crop.width
    if rotate_ccw:
        pil_crop = pil_crop.transpose(Image.Transpose.ROTATE_90)
    out_w = max(4, int(round(pil_crop.width * (target_h / max(1.0, float(pil_crop.height))))))
    strip = pil_crop.resize((out_w, target_h), Image.Resampling.BICUBIC)
    method = "straight_obb_preserved" if fallback_reason == "straight_line_envelope" else "obb_fallback"
    mapping = {}
    if include_source_grid:
        from src.detection.neighbor_mask import perspective_source_grid
        mapping["source_grid"] = perspective_source_grid(M, (w_est, h_est), strip.size, rotate_ccw)
    return {
        "strip": strip,
        "method": method,
        "fallback_reason": None if method == "straight_obb_preserved" else fallback_reason,
        "orientation_flag": orientation_flag,
        "strip_width": out_w,
        "strip_height": target_h,
        "source_polygon": pts.tolist(),
        **mapping,
    }


def rectify_curved_line_strip(
    rgb_image: Image.Image,
    polygon: Any,
    *,
    orientation_flag: int = 0,
    target_h: int = 64,
    force_obb: bool = False,
    include_source_grid: bool = False,
) -> dict[str, Any]:
    """Rectify a straight or curved text-line polygon into an H=64 natural-background RGB strip.

    Uses paired upper/lower boundary chains along the principal arc-length axis with
    piecewise bilinear grid sampling (`cv2.remap`, `BORDER_REPLICATE` — never whitening background).
    Rejects straight, short/fat, or branching/ambiguous envelopes cleanly to `_obb_fallback_rectify`.
    """
    rgb_np = np.asarray(rgb_image.convert("RGB"))
    img_h, img_w = rgb_np.shape[:2]
    ok, pts, err = validate_polygon(polygon, img_w, img_h)
    if not ok or pts is None:
        raise ValueError(f"Cannot rectify invalid polygon: {err}")

    if force_obb or len(pts) <= 4:
        return _obb_fallback_rectify(
            rgb_np,
            pts,
            orientation_flag=orientation_flag,
            target_h=target_h,
            fallback_reason="straight_non_curved_obb" if force_obb else "straight_4pt_envelope",
            include_source_grid=include_source_grid,
        )

    # PCA major axis to split contour into upper and lower paired boundaries
    mean = pts.mean(axis=0)
    centered = pts - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    major = vt[0]
    # Keep reading direction consistent: left->right for horizontal, top->bottom for vertical
    if orientation_flag == 0 and major[0] < 0:
        major = -major
    elif orientation_flag == 1 and major[1] < 0:
        major = -major

    # Sample polygon cross-sections along major axis (avoids single-vertex pinching at end caps!)
    minor = np.array([-major[1], major[0]], dtype=np.float64)
    if orientation_flag == 0 and minor[1] < 0:
        minor = -minor
    elif orientation_flag == 1 and minor[0] > 0:
        minor = -minor

    proj_u = centered @ major
    proj_v = centered @ minor
    u_min, u_max = float(proj_u.min()), float(proj_u.max())
    span = u_max - u_min
    if span < 4.0:
        return _obb_fallback_rectify(
            rgb_np, pts, orientation_flag=orientation_flag, target_h=target_h, fallback_reason="degenerate_major_axis",
            include_source_grid=include_source_grid,
        )

    # Intersect polygon edges with vertical slices at u_k to build pinch-free upper/lower envelopes
    n_slices = 24
    u_samples = np.linspace(u_min + 0.02 * span, u_max - 0.02 * span, n_slices)
    top_pts_2d: list[np.ndarray] = []
    bot_pts_2d: list[np.ndarray] = []
    mids_v: list[float] = []
    hs_v: list[float] = []
    n_verts = len(pts)
    for uk in u_samples:
        vs: list[float] = []
        for i in range(n_verts):
            u0, v0 = float(proj_u[i]), float(proj_v[i])
            u1, v1 = float(proj_u[(i + 1) % n_verts]), float(proj_v[(i + 1) % n_verts])
            if (u0 <= uk <= u1) or (u1 <= uk <= u0):
                du = u1 - u0
                if abs(du) > 1e-6:
                    t = (uk - u0) / du
                    if 0.0 <= t <= 1.0:
                        vs.append(v0 + t * (v1 - v0))
        if len(vs) < 2:
            continue
        v_lo, v_hi = min(vs), max(vs)
        h_local = v_hi - v_lo
        if h_local < 1.5:
            continue
        mids_v.append(0.5 * (v_lo + v_hi))
        hs_v.append(h_local)
        top_pts_2d.append(mean + uk * major + v_lo * minor)
        bot_pts_2d.append(mean + uk * major + v_hi * minor)

    if len(top_pts_2d) < 6:
        return _obb_fallback_rectify(
            rgb_np, pts, orientation_flag=orientation_flag, target_h=target_h, fallback_reason="degenerate_boundary_chain",
            include_source_grid=include_source_grid,
        )

    med_h = float(np.median(hs_v))
    # Short/fat blobs (e.g. 2-column vertical price blocks) are never curved single-line arcs
    if med_h <= 0.0 or (span / max(med_h, 1.0)) < 2.2:
        return _obb_fallback_rectify(
            rgb_np, pts, orientation_flag=orientation_flag, target_h=target_h, fallback_reason="short_aspect_obb",
            include_source_grid=include_source_grid,
        )

    # Measure true interior centerline curvature against a best-fit line (ignoring noisy rounded end caps)
    mids_arr = np.asarray(mids_v, dtype=np.float64)
    interior = mids_arr[2:-2] if len(mids_arr) >= 8 else mids_arr
    xs_idx = np.arange(len(interior), dtype=np.float64)
    slope, intercept = np.polyfit(xs_idx, interior, 1)
    fit_line = slope * xs_idx + intercept
    max_curve_dev = float(np.max(np.abs(interior - fit_line)))
    if max_curve_dev < 0.18 * med_h:
        # Straight-line path retains canonical OBB geometry behavior
        return _obb_fallback_rectify(
            rgb_np, pts, orientation_flag=orientation_flag, target_h=target_h, fallback_reason="straight_line_envelope",
            include_source_grid=include_source_grid,
        )

    # Extend outward by 10% of local thickness along minor axis so curved strokes are never clipped
    pad_v = max(1.5, 0.10 * med_h)
    top_chain = np.asarray(top_pts_2d, dtype=np.float64) - pad_v * minor[None, :]
    bot_chain = np.asarray(bot_pts_2d, dtype=np.float64) + pad_v * minor[None, :]

    arc_len = 0.5 * (
        float(np.sum(np.linalg.norm(np.diff(top_chain, axis=0), axis=1)))
        + float(np.sum(np.linalg.norm(np.diff(bot_chain, axis=0), axis=1)))
    )
    if med_h < 2.0 or arc_len < 4.0:
        return _obb_fallback_rectify(
            rgb_np, pts, orientation_flag=orientation_flag, target_h=target_h, fallback_reason="thin_or_short_curve",
            include_source_grid=include_source_grid,
        )

    out_w = max(4, int(round(arc_len * (target_h / (med_h + 2.0 * pad_v)))))
    top_u = _resample_polyline(top_chain, out_w)  # [out_w, 2]
    bot_u = _resample_polyline(bot_chain, out_w)  # [out_w, 2]
    v_grid = np.linspace(0.0, 1.0, target_h, dtype=np.float32)[:, None, None]  # [H, 1, 1]
    grid = (1.0 - v_grid) * top_u[None, :, :].astype(np.float32) + v_grid * bot_u[None, :, :].astype(np.float32)
    map_x = grid[:, :, 0]
    map_y = grid[:, :, 1]

    rectified = cv2.remap(
        rgb_np,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    strip = Image.fromarray(rectified)
    return {
        "strip": strip,
        "method": "paired_boundary_arc_length",
        "fallback_reason": None,
        "orientation_flag": orientation_flag,
        "strip_width": out_w,
        "strip_height": target_h,
        "arc_length_px": round(arc_len, 2),
        "median_thickness_px": round(med_h, 2),
        "source_polygon": pts.tolist(),
        "top_boundary_endpoints": [top_u[0].tolist(), top_u[-1].tolist()],
        "bottom_boundary_endpoints": [bot_u[0].tolist(), bot_u[-1].tolist()],
        **({"source_grid": grid} if include_source_grid else {}),
    }


def _order_obb_corners(box: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Order 4 OBB corners as [TL, TR, BR, BL] using the edge closer to the x-axis as width."""
    pts = np.asarray(box, dtype=np.float32).reshape(4, 2)
    e01 = pts[1] - pts[0]
    e12 = pts[2] - pts[1]
    l01 = float(np.linalg.norm(e01))
    l12 = float(np.linalg.norm(e12))
    # Pick the pair of opposite edges that are more horizontal (larger |dx|/len) as top/bottom edges.
    if l01 > 1e-4 and l12 > 1e-4 and (abs(float(e01[0])) / l01 >= abs(float(e12[0])) / l12):
        # Edges (0,1) and (2,3) are horizontal
        pairs = [(pts[0], pts[1]), (pts[3], pts[2])]
    else:
        # Edges (1,2) and (3,0) are horizontal
        pairs = [(pts[1], pts[2]), (pts[0], pts[3])]
    # Upper edge has smaller mean y
    pairs.sort(key=lambda ab: 0.5 * (float(ab[0][1]) + float(ab[1][1])))
    top_a, top_b = sorted(pairs[0], key=lambda p: float(p[0]))
    bot_a, bot_b = sorted(pairs[1], key=lambda p: float(p[0]))
    ordered = np.array([top_a, top_b, bot_b, bot_a], dtype=np.float32)
    w_est = max(1.0, 0.5 * (float(np.linalg.norm(top_b - top_a)) + float(np.linalg.norm(bot_b - bot_a))))
    h_est = max(1.0, 0.5 * (float(np.linalg.norm(bot_a - top_a)) + float(np.linalg.norm(bot_b - top_b))))
    return ordered, w_est, h_est


def split_packed_multiline_polygon(
    polygon: Any,
    prob_map: np.ndarray,
    orig_w: int,
    orig_h: int,
    *,
    orientation_flag: int | None = None,
    cross_thresh: float = 0.70,
    valley_thresh: float = 0.65,
    min_valley_drop: float = 0.10,
    min_subline_px: float = 4.0,
    min_subline_frac: float = 0.10,
    profile_percentile: float = 75.0,
    split_fontsize_jump: bool = True,
) -> list[np.ndarray]:
    """Split a packed multi-line DBNet polygon using an anisotropic (cross-axis) threshold on `prob_map`.

    For horizontal lines (`orientation_flag == 0`), applies the stricter `cross_thresh` along the
    vertical stacking axis only — preserving wide horizontal spaces between words on the same line
    while cutting weak vertical bridges between tightly stacked rows.
    For vertical lines (`orientation_flag == 1`), applies the exact transpose along the horizontal axis.

    When `split_fontsize_jump=True`, also runs `split_mixed_fontsize_polygon` on each resulting
    polygon to separate along-axis font-size step changes (e.g. large heading + smaller subtitle).

    Returns `[pts]` unchanged whenever no clear multi-line or font-size valley exists (preserving original curved polygons).
    """
    pts = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] < 3 or prob_map is None or prob_map.ndim != 2 or orig_w <= 0 or orig_h <= 0:
        return [pts]

    pm_h, pm_w = prob_map.shape[:2]
    sx = float(pm_w) / float(orig_w)
    sy = float(pm_h) / float(orig_h)
    pts_p = np.stack([pts[:, 0] * sx, pts[:, 1] * sy], axis=1).astype(np.float32)

    rect = cv2.minAreaRect(pts_p)
    box_p = cv2.boxPoints(rect)
    ordered_p, w_p, h_p = _order_obb_corners(box_p)

    # Determine orientation from OBB ratio in original image scale when not supplied
    if orientation_flag is None:
        w_orig = w_p / max(sx, 1e-6)
        h_orig = h_p / max(sy, 1e-6)
        orientation_flag = 1 if (w_orig / max(1.0, h_orig)) < 0.85 else 0

    def _finalize(polys: list[np.ndarray]) -> list[np.ndarray]:
        if not split_fontsize_jump:
            return polys
        out: list[np.ndarray] = []
        for p in polys:
            out.extend(
                split_mixed_fontsize_polygon(
                    p,
                    prob_map,
                    orig_w,
                    orig_h,
                    orientation_flag=orientation_flag,
                )
            )
        return out

    stack_len = h_p if orientation_flag == 0 else w_p
    if stack_len < 2.0 * float(min_subline_px):
        return _finalize([pts])

    rw = max(4, int(round(w_p)))
    rh = max(4, int(round(h_p)))
    dst = np.array([[0, 0], [rw - 1, 0], [rw - 1, rh - 1], [0, rh - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(ordered_p, dst)
    warped = cv2.warpPerspective(
        prob_map.astype(np.float32),
        M,
        (rw, rh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )

    # Collapse reading axis with high percentile so uneven line lengths (e.g. dish + short price) stay strong
    if orientation_flag == 0:
        profile = np.percentile(warped, profile_percentile, axis=1)  # shape (rh,)
        axis_n = rh
    else:
        profile = np.percentile(warped, profile_percentile, axis=0)  # shape (rw,)
        axis_n = rw

    active = profile >= float(cross_thresh)
    raw_segs: list[tuple[int, int]] = []
    i = 0
    while i < axis_n:
        if active[i]:
            j = i
            while j < axis_n and active[j]:
                j += 1
            raw_segs.append((i, j))
            i = j
        else:
            i += 1

    if len(raw_segs) <= 1:
        return _finalize([pts])

    # Filter out tiny noise slivers
    min_len = max(float(min_subline_px), float(min_subline_frac) * float(axis_n))
    segs = [(a, b) for a, b in raw_segs if (b - a) >= min_len]
    if len(segs) <= 1:
        return _finalize([pts])

    # Merge adjacent segments whose separating valley is too shallow
    merged: list[tuple[int, int]] = [segs[0]]
    for a, b in segs[1:]:
        pa, pb = merged[-1]
        valley = profile[pb:a]
        v_min = float(valley.min()) if valley.size > 0 else float(min(profile[pb - 1], profile[a]))
        peak_left = float(profile[pa:pb].max())
        peak_right = float(profile[a:b].max())
        drop = min(peak_left, peak_right) - v_min
        if v_min <= float(valley_thresh) and drop >= float(min_valley_drop):
            merged.append((a, b))
        else:
            merged[-1] = (pa, b)

    if len(merged) <= 1:
        return _finalize([pts])

    # Expand each segment cleanly to the valley midpoints so characters aren't clipped
    cuts: list[float] = [0.0]
    for (a1, b1), (a2, b2) in zip(merged[:-1], merged[1:]):
        if a2 > b1:
            valley_idx = b1 + int(np.argmin(profile[b1:a2]))
            cuts.append(float(valley_idx))
        else:
            cuts.append(0.5 * (float(b1) + float(a2)))
    cuts.append(float(axis_n - 1))

    try:
        M_inv = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        return _finalize([pts])

    out_polys: list[np.ndarray] = []
    for c0, c1 in zip(cuts[:-1], cuts[1:]):
        if (c1 - c0) < min_len * 0.8:
            continue
        if orientation_flag == 0:
            sub_rect = np.array([[0.0, c0], [float(rw - 1), c0], [float(rw - 1), c1], [0.0, c1]], dtype=np.float32)
        else:
            sub_rect = np.array([[c0, 0.0], [c1, 0.0], [c1, float(rh - 1)], [c0, float(rh - 1)]], dtype=np.float32)
        sub_h = np.hstack([sub_rect, np.ones((4, 1), dtype=np.float32)])
        mapped_p = sub_h @ M_inv.T
        mapped_p = mapped_p[:, :2] / np.maximum(mapped_p[:, 2:3], 1e-6)
        mapped_orig = np.stack(
            [
                np.clip(mapped_p[:, 0] / sx, 0.0, float(orig_w - 1)),
                np.clip(mapped_p[:, 1] / sy, 0.0, float(orig_h - 1)),
            ],
            axis=1,
        ).astype(np.float32)
        out_polys.append(mapped_orig)

    return _finalize(out_polys if len(out_polys) >= 2 else [pts])


def _hist_median(hist: list[int], total: int) -> float:
    """Exact median of positive integer values stored in a frequency histogram."""
    if total <= 0:
        return 0.0
    mid1 = (total - 1) // 2
    mid2 = total // 2
    acc = 0
    v1 = 0
    v2 = 0
    found1 = False
    for val in range(1, len(hist)):
        c = hist[val]
        if c == 0:
            continue
        acc += c
        if not found1 and acc > mid1:
            v1 = val
            found1 = True
        if acc > mid2:
            v2 = val
            break
    return 0.5 * float(v1 + v2)


def _hist_l1(hist: list[int], center: float) -> float:
    """Sum of |val - center| over positive integer values in `hist`."""
    err = 0.0
    for val in range(1, len(hist)):
        c = hist[val]
        if c:
            err += float(c) * abs(float(val) - center)
    return err


def split_mixed_fontsize_polygon(
    polygon: Any,
    prob_map: np.ndarray,
    orig_w: int,
    orig_h: int,
    *,
    orientation_flag: int | None = None,
    active_thresh: float = 0.50,
    col_peak_thresh: float = 0.45,
    valley_thresh: float = 0.45,
    min_valley_drop: float = 0.15,
    support_thresh: float = 0.30,
    min_ratio: float = 1.60,
    min_sustained_aspect: float = 1.8,
    search_margin_frac: float = 0.15,
    max_depth: int = 2,
    pad_frac: float = 0.10,
    min_pad_px: float = 1.0,
) -> list[np.ndarray]:
    """Split a text-line polygon along its reading axis when a sustained font-size step change occurs.

    Works identically for horizontal (`orientation_flag == 0`) and vertical (`orientation_flag == 1`)
    boxes by transforming `prob_map` into the polygon's local `(u, v)` frame where `u in [0, L)` is
    the long reading axis and `v in [0, H)` is the short cross-axis.

    Guardrails prevent false splits on single small kana (`っ`/`ゃ`), dashes, or short words:
      1. Median active thickness ratio between non-gap columns on left vs right >= `min_ratio` (1.60).
      2. Both halves have sustained length: `u* >= 1.8 * h_left` and `(L - u*) >= 1.8 * h_right`.
      3. `u*` snaps to a clean local valley of `p_max(u)` (`<= valley_thresh` or clear local minimum).
      4. Each half's cross-axis `[v_min, v_max]` is re-tightened from its own `prob_map >= support_thresh`
         support with small DBNet-style padding.
      5. Recursion is capped at `max_depth` (default 2).
    """
    pts = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    if (
        max_depth <= 0
        or pts.shape[0] < 3
        or prob_map is None
        or prob_map.ndim != 2
        or orig_w <= 0
        or orig_h <= 0
    ):
        return [pts]

    pm_h, pm_w = prob_map.shape[:2]
    sx = float(pm_w) / float(orig_w)
    sy = float(pm_h) / float(orig_h)
    pts_p = np.stack([pts[:, 0] * sx, pts[:, 1] * sy], axis=1).astype(np.float32)

    rect = cv2.minAreaRect(pts_p)
    box_p = cv2.boxPoints(rect)
    ordered_p, w_p, h_p = _order_obb_corners(box_p)

    if orientation_flag is None:
        w_orig = w_p / max(sx, 1e-6)
        h_orig = h_p / max(sy, 1e-6)
        orientation_flag = 1 if (w_orig / max(1.0, h_orig)) < 0.85 else 0

    rw = max(4, int(round(w_p)))
    rh = max(4, int(round(h_p)))
    L = rw if orientation_flag == 0 else rh
    H = rh if orientation_flag == 0 else rw
    if L < 8 or H < 4:
        return [pts]

    dst = np.array([[0, 0], [rw - 1, 0], [rw - 1, rh - 1], [0, rh - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(ordered_p, dst)
    warped = cv2.warpPerspective(
        prob_map.astype(np.float32),
        M,
        (rw, rh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )

    # Canonical (H, L) map: axis 0 = cross-axis v, axis 1 = reading axis u
    uv_map = warped if orientation_flag == 0 else warped.T

    p_max = uv_map.max(axis=0)  # shape (L,)
    h_active = np.zeros(L, dtype=np.int32)
    for u in range(L):
        if float(p_max[u]) < float(col_peak_thresh):
            continue
        col = uv_map[:, u]
        vs = np.flatnonzero(col >= float(active_thresh))
        if vs.size > 0:
            h_active[u] = int(vs[-1] - vs[0] + 1)

    u_lo = max(1, int(math.floor(float(search_margin_frac) * float(L))))
    u_hi = min(L - 2, int(math.ceil((1.0 - float(search_margin_frac)) * float(L))))
    if u_lo >= u_hi:
        return [pts]

    # Build full histogram for O(L * H) exact median + L1 step-function change-point search
    left_hist = [0] * (H + 1)
    right_hist = [0] * (H + 1)
    left_cnt = 0
    right_cnt = 0
    for u in range(L):
        hv = int(h_active[u])
        if hv > 0:
            right_hist[hv] += 1
            right_cnt += 1

    if right_cnt < 6:
        return [pts]

    h_all = _hist_median(right_hist, right_cnt)
    err_unsplit = _hist_l1(right_hist, h_all)

    # Advance up to u_lo
    for u in range(u_lo):
        hv = int(h_active[u])
        if hv > 0:
            right_hist[hv] -= 1
            right_cnt -= 1
            left_hist[hv] += 1
            left_cnt += 1

    best_u = -1
    best_err = float("inf")
    best_ratio = 0.0
    best_hl = 0.0
    best_hr = 0.0

    for u in range(u_lo, u_hi + 1):
        if left_cnt >= 3 and right_cnt >= 3:
            h_l = _hist_median(left_hist, left_cnt)
            h_r = _hist_median(right_hist, right_cnt)
            lo_h = min(h_l, h_r)
            hi_h = max(h_l, h_r)
            if lo_h >= 1.0:
                ratio = hi_h / lo_h
                if (
                    ratio >= float(min_ratio)
                    and float(u) >= float(min_sustained_aspect) * h_l
                    and float(L - u) >= float(min_sustained_aspect) * h_r
                ):
                    err = _hist_l1(left_hist, h_l) + _hist_l1(right_hist, h_r)
                    if err < best_err - 1e-6 or (
                        abs(err - best_err) <= 1e-6 and ratio > best_ratio
                    ):
                        best_err = err
                        best_u = u
                        best_ratio = ratio
                        best_hl = h_l
                        best_hr = h_r
        hv = int(h_active[u])
        if hv > 0:
            right_hist[hv] -= 1
            right_cnt -= 1
            left_hist[hv] += 1
            left_cnt += 1

    if best_u < 0 or (err_unsplit > 1e-6 and best_err > 0.75 * err_unsplit):
        return [pts]

    # Snap best_u to the cleanest local valley of p_max(u)
    snap_rad = max(3, int(round(0.4 * min(best_hl, best_hr))))
    w_lo = max(u_lo, best_u - snap_rad)
    w_hi = min(u_hi, best_u + snap_rad)
    window_p = p_max[w_lo : w_hi + 1]
    min_p = float(window_p.min())
    near_min = [w_lo + idx for idx, val in enumerate(window_p) if float(val) <= min_p + 0.02]
    # Pick the valley column closest to best_u (or midpoint of the closest contiguous valley run)
    runs: list[list[int]] = []
    for idx in near_min:
        if not runs or idx > runs[-1][-1] + 1:
            runs.append([idx])
        else:
            runs[-1].append(idx)
    best_run = min(runs, key=lambda r: abs(0.5 * (r[0] + r[-1]) - best_u))
    u_star = int(round(0.5 * (best_run[0] + best_run[-1])))

    # Re-verify ratio and sustained length at snapped u_star
    left_active = h_active[:u_star]
    left_active = left_active[left_active > 0]
    right_active = h_active[u_star:]
    right_active = right_active[right_active > 0]
    if left_active.size < 3 or right_active.size < 3:
        return [pts]
    h_l = float(np.median(left_active))
    h_r = float(np.median(right_active))
    if min(h_l, h_r) < 1.0:
        return [pts]
    if (max(h_l, h_r) / min(h_l, h_r)) < float(min_ratio):
        return [pts]
    if float(u_star) < float(min_sustained_aspect) * h_l or float(L - u_star) < float(min_sustained_aspect) * h_r:
        return [pts]

    # Guardrail: require clean local valley so we never slice through a kanji glyph
    p_at_cut = float(p_max[u_star])
    peak_win = max(4, int(round(0.8 * max(h_l, h_r))))
    peak_l = float(p_max[max(0, u_star - peak_win) : u_star].max()) if u_star > 0 else 0.0
    peak_r = float(p_max[u_star + 1 : min(L, u_star + 1 + peak_win)].max()) if u_star + 1 < L else 0.0
    is_clean_valley = (p_at_cut <= float(valley_thresh)) or (
        (min(peak_l, peak_r) - p_at_cut) >= float(min_valley_drop)
    )
    if not is_clean_valley:
        return [pts]

    try:
        M_inv = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        return [pts]

    def _tight_half_poly(u0: int, u1: int, sup_u0: int, sup_u1: int) -> np.ndarray | None:
        if u1 <= u0 or sup_u1 <= sup_u0:
            return None
        sub_slice = uv_map[:, sup_u0:sup_u1]
        row_peaks = sub_slice.max(axis=1)
        vs = np.flatnonzero(row_peaks >= float(support_thresh))
        if vs.size == 0:
            return None
        v_min = int(vs[0])
        v_max = int(vs[-1])
        h_sup = float(v_max - v_min + 1)
        pad = max(float(min_pad_px), float(pad_frac) * h_sup)
        v0 = max(0.0, float(v_min) - pad)
        v1 = min(float(H - 1), float(v_max) + pad)
        if (v1 - v0) < 2.0:
            return None
        if orientation_flag == 0:
            sub_rect = np.array(
                [[float(u0), v0], [float(u1), v0], [float(u1), v1], [float(u0), v1]],
                dtype=np.float32,
            )
        else:
            sub_rect = np.array(
                [[v0, float(u0)], [v1, float(u0)], [v1, float(u1)], [v0, float(u1)]],
                dtype=np.float32,
            )
        sub_h = np.hstack([sub_rect, np.ones((4, 1), dtype=np.float32)])
        mapped_p = sub_h @ M_inv.T
        mapped_p = mapped_p[:, :2] / np.maximum(mapped_p[:, 2:3], 1e-6)
        return np.stack(
            [
                np.clip(mapped_p[:, 0] / sx, 0.0, float(orig_w - 1)),
                np.clip(mapped_p[:, 1] / sy, 0.0, float(orig_h - 1)),
            ],
            axis=1,
        ).astype(np.float32)

    left_poly = _tight_half_poly(0, u_star, 0, max(1, u_star))
    right_poly = _tight_half_poly(u_star, L - 1, min(L - 1, u_star + 1), L)
    if left_poly is None or right_poly is None:
        return [pts]

    if max_depth <= 1:
        return [left_poly, right_poly]

    out: list[np.ndarray] = []
    for sub in (left_poly, right_poly):
        out.extend(
            split_mixed_fontsize_polygon(
                sub,
                prob_map,
                orig_w,
                orig_h,
                orientation_flag=orientation_flag,
                active_thresh=active_thresh,
                col_peak_thresh=col_peak_thresh,
                valley_thresh=valley_thresh,
                min_valley_drop=min_valley_drop,
                support_thresh=support_thresh,
                min_ratio=min_ratio,
                min_sustained_aspect=min_sustained_aspect,
                search_margin_frac=search_margin_frac,
                max_depth=max_depth - 1,
                pad_frac=pad_frac,
                min_pad_px=min_pad_px,
            )
        )
    return out


def measure_polygon_curvature(pts: Any, orientation_flag: int = 0) -> dict[str, Any]:
    """Measure true centerline curvature (max chord deviation / median local thickness).

    Distinguishes genuinely curved lines (`curvature_ratio >= 0.18`) from straight lines
    that merely happen to have `>4` polygon vertices.
    """
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(arr) < 4:
        return {"is_truly_curved": False, "curvature_ratio": 0.0, "arc_chord_ratio": 1.0, "vertex_count": int(len(arr))}

    mean = arr.mean(axis=0)
    centered = arr - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    major = vt[0]
    if orientation_flag == 0 and major[0] < 0:
        major = -major
    elif orientation_flag == 1 and major[1] < 0:
        major = -major
    minor = np.array([-major[1], major[0]], dtype=np.float64)

    proj_u = centered @ major
    proj_v = centered @ minor
    u_min, u_max = float(proj_u.min()), float(proj_u.max())
    span = u_max - u_min
    if span < 6.0:
        return {"is_truly_curved": False, "curvature_ratio": 0.0, "arc_chord_ratio": 1.0, "vertex_count": int(len(arr))}

    n_slices = 20
    u_samples = np.linspace(u_min + 0.04 * span, u_max - 0.04 * span, n_slices)
    mids_u: list[float] = []
    mids_v: list[float] = []
    hs: list[float] = []
    n = len(arr)
    for uk in u_samples:
        vs: list[float] = []
        for i in range(n):
            u0, v0 = float(proj_u[i]), float(proj_v[i])
            u1, v1 = float(proj_u[(i + 1) % n]), float(proj_v[(i + 1) % n])
            if (u0 <= uk <= u1) or (u1 <= uk <= u0):
                du = u1 - u0
                if abs(du) > 1e-6:
                    t = (uk - u0) / du
                    if 0.0 <= t <= 1.0:
                        vs.append(v0 + t * (v1 - v0))
        if len(vs) >= 2:
            h_loc = max(vs) - min(vs)
            if h_loc >= 1.5:
                mids_u.append(float(uk))
                mids_v.append(0.5 * (max(vs) + min(vs)))
                hs.append(h_loc)

    if len(mids_v) < 6:
        return {"is_truly_curved": False, "curvature_ratio": 0.0, "arc_chord_ratio": 1.0, "vertex_count": int(len(arr))}

    med_h = max(1.0, float(np.median(hs)))
    mv = np.asarray(mids_v, dtype=np.float64)
    mu = np.asarray(mids_u, dtype=np.float64)
    chord_v = np.linspace(mv[0], mv[-1], len(mv))
    max_dev = float(np.max(np.abs(mv - chord_v)))
    curv_ratio = max_dev / med_h

    pts_mid = np.stack([mu, mv], axis=1)
    arc_len = float(np.sum(np.linalg.norm(np.diff(pts_mid, axis=0), axis=1)))
    chord_len = max(1e-6, float(np.linalg.norm(pts_mid[-1] - pts_mid[0])))
    arc_chord = arc_len / chord_len

    return {
        "is_truly_curved": bool(curv_ratio >= 0.18),
        "curvature_ratio": round(curv_ratio, 4),
        "arc_chord_ratio": round(arc_chord, 4),
        "vertex_count": int(len(arr)),
        "median_thickness_px": round(med_h, 2),
    }
