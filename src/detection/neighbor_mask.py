"""Inspection-only removal of neighboring ink from rectified crop margins."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def perspective_source_grid(matrix, native_size, output_size, rotate_ccw=False):
    """Map output pixel centers through resize, rotation and the inverse perspective warp."""
    native_w, native_h = native_size
    out_w, out_h = output_size
    w, h = (native_h, native_w) if rotate_ccw else native_size
    x, y = np.meshgrid((np.arange(out_w, dtype=np.float32) + .5) * w / out_w - .5,
                       (np.arange(out_h, dtype=np.float32) + .5) * h / out_h - .5)
    x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
    if rotate_ccw:
        x, y = native_w - 1 - y, x
    points = np.stack((x, y), axis=-1).astype(np.float32)
    return cv2.perspectiveTransform(
        points.reshape(-1, 1, 2), np.linalg.inv(matrix),
    ).reshape(out_h, out_w, 2)


def mask_neighbors(image, source_grid, target, neighbors, source_size):
    """Replace only neighboring regions outside a protected target polygon."""
    source_w, source_h = source_size
    grid = np.clip(source_grid, 0, np.array([source_w - 1, source_h - 1], dtype=np.float32))
    x0, y0 = np.floor(grid.min(axis=(0, 1))).astype(int)
    x1, y1 = np.ceil(grid.max(axis=(0, 1))).astype(int)
    shape = (y1 - y0 + 1, x1 - x0 + 1)
    origin = np.array([x0, y0])
    candidates = np.zeros(shape, dtype=np.uint8)
    occupied = np.zeros(shape, dtype=np.uint8)

    def polygon_mask(points):
        raster = np.zeros(shape, dtype=np.uint8)
        cv2.fillPoly(raster, [np.rint(points - origin).astype(np.int32)], 1)
        return raster

    raster_target = polygon_mask(target)
    conflicts = 0
    for points in neighbors:
        left, top = points.min(axis=0)
        right, bottom = points.max(axis=0)
        if right < x0 or left > x1 or bottom < y0 or top > y1:
            continue
        neighbor = polygon_mask(points)
        occupied |= neighbor
        if np.any(neighbor & raster_target):
            conflicts += 1
            continue
        candidates |= neighbor

    info = {"masked_pixels": 0, "overlap_conflicts": conflicts}
    if not candidates.any():
        return image, info

    maps = (grid - origin).astype(np.float32)

    def sample(raster):
        return cv2.remap(raster, maps[:, :, 0], maps[:, :, 1], cv2.INTER_NEAREST).astype(bool)

    # Two source pixels of protection before sampling to the recognition strip.
    protected = cv2.dilate(raster_target, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = sample(candidates) & ~sample(protected)
    if not mask.any():
        return image, info

    # Prefer background near the intrusion, outside both the target and all neighbors.
    nearby = cv2.dilate(mask.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
    background = nearby & ~sample(protected | occupied)
    if np.count_nonzero(background) < 8:
        info["insufficient_background"] = True
        return image, info

    rgb = np.array(image)
    rgb[mask] = np.rint(np.median(rgb[background], axis=0)).astype(np.uint8)
    info["masked_pixels"] = int(mask.sum())
    return Image.fromarray(rgb), info
