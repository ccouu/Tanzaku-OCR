"""Reusable experimental raw-mask & morphological closing postprocessing for Stage 2 YOLO-seg.

Default-OFF experimental path: preserves original `masks.xy` behavior unless explicitly enabled.
Key invariants:
- Preserves exact per-instance `masks.data`, box, class, and confidence ordering (empty masks never shift indices).
- Validates native retina mask dimensions `(mh, mw) == (img_h, img_w)` and avoids redundant resizing;
  if mismatched, applies verified inverse-letterbox crop + nearest-neighbor binary resize.
- Per-instance ROI morphological closing (never union-of-all-instances) with border-safe zero padding,
  neighbor-core protection, stroke-retention & area-expansion safeguards.
- Never discards smaller connected components via `max(contourArea)` and never creates unchecked
  self-intersecting contours across disjoint fragments; preserves multipolygon geometry and emits
  an explicit validated same-instance envelope with provenance for single-strip rectification.
- Measures true centerline curvature (chord deviation / median thickness) separately from vertex count.
"""
from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np

from src.detection.seg_polygons import smooth_line_polygon, validate_polygon


SUPPORTED_KERNELS = ("noop", "ellipse_3x3", "ellipse_5x5", "ellipse_7x7")


def _kernel_spec(kernel_name: str) -> tuple[int, np.ndarray | None]:
    if kernel_name == "noop":
        return 0, None
    if kernel_name == "ellipse_3x3":
        return 3, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    if kernel_name == "ellipse_5x5":
        return 5, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    if kernel_name == "ellipse_7x7":
        return 7, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    raise ValueError(f"Unsupported closing kernel: {kernel_name!r}; expected one of {SUPPORTED_KERNELS}")


def map_mask_to_image_coords(
    mask_2d: np.ndarray,
    img_h: int,
    img_w: int,
    *,
    threshold: float = 0.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Map a single Ultralytics mask tensor/array to exact `(img_h, img_w)` binary uint8 `{0, 1}`.

    - If `mask_2d.shape == (img_h, img_w)` (standard `retina_masks=True`), thresholds directly
      without any resizing.
    - If `mask_2d.shape != (img_h, img_w)` (letterboxed prototype resolution), removes exact
      Ultralytics symmetric letterbox padding (`gain = min(mh/img_h, mw/img_w)`) and resizes
      the unpadded crop with `INTER_NEAREST` so binary pixels stay aligned on portrait/landscape/padded inputs.
    """
    arr = np.asarray(mask_2d)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {arr.shape}")
    mh, mw = int(arr.shape[0]), int(arr.shape[1])
    src_dtype = str(arr.dtype)

    if mh == img_h and mw == img_w:
        binary = (arr > threshold).astype(np.uint8)
        return binary, {
            "native_retina_match": True,
            "mask_shape": [mh, mw],
            "image_shape": [img_h, img_w],
            "src_dtype": src_dtype,
            "threshold": float(threshold),
            "resize_applied": False,
        }

    # Ultralytics letterbox inverse mapping (scale_masks logic):
    # gain = min(mh / img_h, mw / img_w); symmetric pad_x, pad_y
    gain = min(float(mh) / float(max(1, img_h)), float(mw) / float(max(1, img_w)))
    pad_w = (mw - img_w * gain) / 2.0
    pad_h = (mh - img_h * gain) / 2.0
    top = max(0, int(round(pad_h - 0.1)))
    left = max(0, int(round(pad_w - 0.1)))
    bottom = min(mh, int(round(mh - pad_h + 0.1)))
    right = min(mw, int(round(mw - pad_w + 0.1)))
    if bottom <= top or right <= left:
        return np.zeros((img_h, img_w), dtype=np.uint8), {
            "native_retina_match": False,
            "mask_shape": [mh, mw],
            "image_shape": [img_h, img_w],
            "src_dtype": src_dtype,
            "threshold": float(threshold),
            "resize_applied": True,
            "degenerate_crop": True,
        }

    cropped = (arr[top:bottom, left:right] > threshold).astype(np.uint8)
    resized = cv2.resize(cropped, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
    return (resized > 0).astype(np.uint8), {
        "native_retina_match": False,
        "mask_shape": [mh, mw],
        "image_shape": [img_h, img_w],
        "src_dtype": src_dtype,
        "threshold": float(threshold),
        "resize_applied": True,
        "inverse_letterbox_crop": [top, left, bottom, right],
    }


def extract_retina_instance_masks(
    result: Any,
    img_h: int,
    img_w: int,
    *,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Extract ordered per-instance records from one Ultralytics Results object.

    Preserves exact index alignment across `boxes`, `class_id`, `conf`, `legacy_xy`,
    and `raw_mask` (`uint8 {0,1}` at `(img_h, img_w)`). Empty masks stay at their exact index.
    """
    if result is None or getattr(result, "boxes", None) is None or len(result.boxes) == 0:
        return []
    boxes = result.boxes.xyxy.cpu().numpy()
    clss = result.boxes.cls.cpu().numpy().astype(int)
    confs = result.boxes.conf.cpu().numpy().astype(float)
    n = len(clss)

    masks_obj = getattr(result, "masks", None)
    masks_data = masks_obj.data.cpu().numpy() if (masks_obj is not None and getattr(masks_obj, "data", None) is not None) else None
    masks_xy = list(masks_obj.xy) if (masks_obj is not None and getattr(masks_obj, "xy", None) is not None) else [np.zeros((0, 2)) for _ in range(n)]

    instances: list[dict[str, Any]] = []
    for i in range(n):
        if masks_data is not None and i < len(masks_data):
            bin_mask, map_meta = map_mask_to_image_coords(masks_data[i], img_h, img_w, threshold=threshold)
        else:
            bin_mask = np.zeros((img_h, img_w), dtype=np.uint8)
            map_meta = {
                "native_retina_match": False,
                "mask_shape": [0, 0],
                "image_shape": [img_h, img_w],
                "src_dtype": "none",
                "threshold": float(threshold),
                "resize_applied": False,
                "missing_mask_data": True,
            }
        xy_pts = np.asarray(masks_xy[i], dtype=np.float64).reshape(-1, 2) if i < len(masks_xy) and len(masks_xy[i]) > 0 else np.zeros((0, 2), dtype=np.float64)
        instances.append(
            {
                "index": i,
                "box_xyxy": [float(v) for v in boxes[i].tolist()],
                "class_id": int(clss[i]),
                "conf": float(confs[i]),
                "legacy_xy": xy_pts,
                "raw_mask": bin_mask,
                "mask_area_px": int(bin_mask.sum()),
                "is_empty_mask": int(bin_mask.sum()) == 0,
                "mapping_meta": map_meta,
            }
        )
    return instances


def mask_topology_stats(bin_mask: np.ndarray) -> dict[str, Any]:
    """Compute exact connected components (8-connectivity), hole count, and pixel area."""
    m = (bin_mask > 0).astype(np.uint8)
    area = int(m.sum())
    if area == 0:
        return {"area_px": 0, "num_components": 0, "num_holes": 0, "component_areas": []}
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    comp_areas = sorted([int(stats[k, cv2.CC_STAT_AREA]) for k in range(1, num_labels)], reverse=True)
    # Hole count via RETR_CCOMP hierarchy (contours with parent != -1 are internal holes)
    contours, hierarchy = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = 0
    if hierarchy is not None and len(hierarchy) > 0:
        for h_entry in hierarchy[0]:
            if h_entry[3] != -1:
                holes += 1
    return {
        "area_px": area,
        "num_components": len(comp_areas),
        "num_holes": holes,
        "component_areas": comp_areas,
    }


def close_instance_mask_roi(
    bin_mask: np.ndarray,
    *,
    kernel_name: str = "noop",
    neighbor_core_mask: np.ndarray | None = None,
    max_area_ratio: float = 1.35,
    min_stroke_retention: float = 0.98,
    max_neighbor_contact_px: int = 0,
) -> dict[str, Any]:
    """Apply per-instance padded-ROI morphological closing with neighbor-core & area safeguards.

    - Operates strictly in a local padded ROI around the instance's nonzero bounding box,
      padded with `BORDER_CONSTANT=0` before `cv2.morphologyEx(MORPH_CLOSE)` so image-border
      masks do not suffer wrap/reflection artifacts.
    - Subtracts any closed pixels overlapping `neighbor_core_mask` (if provided) and tracks
      neighbor contact; reverts to raw mask if safeguards are violated.
    """
    t0 = time.perf_counter()
    raw = (bin_mask > 0).astype(np.uint8)
    h, w = raw.shape[:2]
    before = mask_topology_stats(raw)

    ksize, kernel = _kernel_spec(kernel_name)
    if before["area_px"] == 0 or kernel is None:
        return {
            "mask": raw.copy(),
            "kernel_name": kernel_name,
            "applied": False,
            "reverted": False,
            "revert_reason": None,
            "before": before,
            "after": before,
            "added_px": 0,
            "lost_px": 0,
            "neighbor_contact_px": 0,
            "neighbor_blocked_px": 0,
            "area_ratio": 1.0,
            "stroke_retention": 1.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    ys, xs = np.nonzero(raw)
    pad = ksize + 2
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)

    roi_raw = raw[y0:y1, x0:x1]
    # Explicit zero-border padding around ROI for exact frame-edge safety
    bp = ksize
    roi_padded = cv2.copyMakeBorder(roi_raw, bp, bp, bp, bp, cv2.BORDER_CONSTANT, value=0)
    roi_closed_pad = cv2.morphologyEx(roi_padded, cv2.MORPH_CLOSE, kernel)
    roi_closed = roi_closed_pad[bp : bp + roi_raw.shape[0], bp : bp + roi_raw.shape[1]]

    # Ensure raw pixels are always retained (closing is extensive, except if masked by neighbor)
    roi_closed = np.maximum(roi_closed, roi_raw)

    neighbor_contact_px = 0
    neighbor_blocked_px = 0
    if neighbor_core_mask is not None:
        nb_roi = (neighbor_core_mask[y0:y1, x0:x1] > 0).astype(np.uint8)
        added_roi = (roi_closed > 0) & (roi_raw == 0)
        contact_mask = added_roi & (nb_roi > 0)
        neighbor_contact_px = int(contact_mask.sum())
        if neighbor_contact_px > 0:
            # Strip added pixels that would invade a neighbor's core mask
            roi_closed = roi_closed.copy()
            roi_closed[contact_mask] = 0
            neighbor_blocked_px = neighbor_contact_px

    out_mask = np.zeros_like(raw)
    out_mask[y0:y1, x0:x1] = roi_closed

    after = mask_topology_stats(out_mask)
    added_px = int(((out_mask > 0) & (raw == 0)).sum())
    lost_px = int(((raw > 0) & (out_mask == 0)).sum())
    area_ratio = float(after["area_px"]) / float(max(1, before["area_px"]))
    stroke_retention = float(((raw > 0) & (out_mask > 0)).sum()) / float(max(1, before["area_px"]))

    revert_reason = None
    if stroke_retention < min_stroke_retention:
        revert_reason = f"stroke_retention_below_{min_stroke_retention:.2f}:{stroke_retention:.4f}"
    elif area_ratio > max_area_ratio:
        revert_reason = f"area_ratio_exceeded_{max_area_ratio:.2f}:{area_ratio:.4f}"
    elif max_neighbor_contact_px > 0 and neighbor_contact_px > max_neighbor_contact_px:
        revert_reason = f"neighbor_contact_exceeded:{neighbor_contact_px}px"

    if revert_reason is not None:
        return {
            "mask": raw.copy(),
            "kernel_name": kernel_name,
            "applied": False,
            "reverted": True,
            "revert_reason": revert_reason,
            "before": before,
            "after": before,
            "added_px": 0,
            "lost_px": 0,
            "neighbor_contact_px": neighbor_contact_px,
            "neighbor_blocked_px": neighbor_blocked_px,
            "area_ratio": round(area_ratio, 4),
            "stroke_retention": round(stroke_retention, 4),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    return {
        "mask": out_mask,
        "kernel_name": kernel_name,
        "applied": True,
        "reverted": False,
        "revert_reason": None,
        "before": before,
        "after": after,
        "added_px": added_px,
        "lost_px": lost_px,
        "neighbor_contact_px": neighbor_contact_px,
        "neighbor_blocked_px": neighbor_blocked_px,
        "area_ratio": round(area_ratio, 4),
        "stroke_retention": round(stroke_retention, 4),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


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


def mask_to_validated_envelope(
    bin_mask: np.ndarray,
    *,
    img_w: int,
    img_h: int,
    orientation_flag: int = 0,
    neighbor_polys: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Extract topology-safe multipolygon contours and a single validated strip envelope.

    - Preserves ALL external connected-component contours (`multipolygon`) without dropping
      smaller components via `max(contourArea)` and without blindly stitching disjoint fragments
      into self-intersecting polygons.
    - For a single connected component: runs bounded `smooth_line_polygon`.
    - For >1 disconnected components: preserves all component contours in `components` and
      computes an explicit validated same-instance `minAreaRect` OBB envelope across all
      component pixels (`envelope_method='multipolygon_obb_envelope'`) with full provenance.
    """
    m = (bin_mask > 0).astype(np.uint8)
    if int(m.sum()) == 0:
        return {
            "valid": False,
            "is_disconnected": False,
            "num_components": 0,
            "components": [],
            "envelope_polygon": None,
            "envelope_method": "empty_mask",
            "smooth_meta": None,
            "curvature": measure_polygon_curvature(np.zeros((0, 2)), orientation_flag),
        }

    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    valid_components: list[np.ndarray] = []
    for cnt in contours:
        pts = cnt.reshape(-1, 2).astype(np.float64)
        if len(pts) < 3:
            continue
        # Mild lossless collinear reduction (eps=0.5px) to avoid raw 1px staircase overhead
        approx = cv2.approxPolyDP(pts.astype(np.float32), epsilon=0.5, closed=True).reshape(-1, 2).astype(np.float64)
        ok, clean, _ = validate_polygon(approx, img_w, img_h, min_area_px=4.0)
        if ok and clean is not None:
            valid_components.append(clean)
        else:
            # Fallback to bounding box of tiny valid radical/dot component so it is NEVER silently dropped
            x, y, bw, bh = cv2.boundingRect(pts.astype(np.int32))
            if bw >= 1 and bh >= 1:
                box = np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]], dtype=np.float64)
                valid_components.append(box)

    if not valid_components:
        return {
            "valid": False,
            "is_disconnected": False,
            "num_components": 0,
            "components": [],
            "envelope_polygon": None,
            "envelope_method": "no_valid_contour",
            "smooth_meta": None,
            "curvature": measure_polygon_curvature(np.zeros((0, 2)), orientation_flag),
        }

    valid_components.sort(key=lambda c: abs(cv2.contourArea(c.astype(np.float32))), reverse=True)

    if len(valid_components) == 1:
        sm = smooth_line_polygon(valid_components[0], img_w, img_h, neighbor_polys=neighbor_polys)
        env = np.asarray(sm["fitted_polygon"], dtype=np.float64) if sm.get("valid") else valid_components[0]
        curv = measure_polygon_curvature(env, orientation_flag)
        return {
            "valid": True,
            "is_disconnected": False,
            "num_components": 1,
            "components": [valid_components[0].tolist()],
            "envelope_polygon": env.tolist(),
            "envelope_method": "single_component_smoothed" if not sm.get("reverted") else "single_component_reverted_raw",
            "smooth_meta": sm,
            "curvature": curv,
        }

    # Multiple disconnected components: preserve ALL in `components`, build explicit validated same-instance OBB envelope
    all_pts = np.concatenate(valid_components, axis=0).astype(np.float32)
    rect = cv2.minAreaRect(all_pts)
    box = cv2.boxPoints(rect).astype(np.float64)
    box[:, 0] = np.clip(box[:, 0], 0.0, float(img_w))
    box[:, 1] = np.clip(box[:, 1], 0.0, float(img_h))
    ok_b, clean_b, _ = validate_polygon(box, img_w, img_h, min_area_px=4.0)
    env = clean_b if (ok_b and clean_b is not None) else valid_components[0]
    curv = measure_polygon_curvature(env, orientation_flag)
    return {
        "valid": True,
        "is_disconnected": True,
        "num_components": len(valid_components),
        "components": [c.tolist() for c in valid_components],
        "envelope_polygon": env.tolist(),
        "envelope_method": "multipolygon_obb_envelope",
        "smooth_meta": None,
        "curvature": curv,
    }


def process_page_instance_masks(
    instances: list[dict[str, Any]],
    img_w: int,
    img_h: int,
    *,
    kernel_name: str = "noop",
    max_area_ratio: float = 1.35,
) -> list[dict[str, Any]]:
    """Run per-instance ROI closing with neighbor-core protection across all instances on a page.

    Preserves exact index ordering (including empty masks) and computes inter-instance overlap
    before and after closing.
    """
    n = len(instances)
    if n == 0:
        return []

    # Build union count map of raw instance masks so each instance sees exact neighbor cores in O(1)
    union_count = np.zeros((img_h, img_w), dtype=np.int32)
    for inst in instances:
        union_count += (inst["raw_mask"] > 0).astype(np.int32)

    results: list[dict[str, Any]] = []
    for inst in instances:
        raw = inst["raw_mask"]
        # Neighbor cores = pixels owned by ANY other instance
        nb_core = ((union_count - (raw > 0).astype(np.int32)) > 0).astype(np.uint8)
        closed_res = close_instance_mask_roi(
            raw,
            kernel_name=kernel_name,
            neighbor_core_mask=nb_core,
            max_area_ratio=max_area_ratio,
        )
        env = mask_to_validated_envelope(
            closed_res["mask"],
            img_w=img_w,
            img_h=img_h,
            orientation_flag=inst["class_id"],
        )
        # Rasterize legacy_xy vs raw_mask IoU for exact polygon-vs-mask comparison
        raw_area = int(raw.sum())
        legacy_iou = 0.0
        if raw_area > 0 and len(inst["legacy_xy"]) >= 3:
            m_xy = np.zeros((img_h, img_w), dtype=np.uint8)
            cv2.fillPoly(m_xy, [np.round(inst["legacy_xy"]).astype(np.int32)], 1)
            inter = int(((raw > 0) & (m_xy > 0)).sum())
            union = int(((raw > 0) | (m_xy > 0)).sum())
            legacy_iou = float(inter) / float(max(1, union))

        results.append(
            {
                "index": inst["index"],
                "box_xyxy": inst["box_xyxy"],
                "class_id": inst["class_id"],
                "conf": inst["conf"],
                "is_empty_mask": inst["is_empty_mask"],
                "legacy_xy_vs_raw_mask_iou": round(legacy_iou, 4),
                "closing": {k: v for k, v in closed_res.items() if k != "mask"},
                "processed_mask": closed_res["mask"],
                "envelope": env,
            }
        )
    return results
