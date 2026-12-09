import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[2] / ".stage2_packages"))
from src.detection.neighbor_mask import mask_neighbors, perspective_source_grid


def box(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


def test_mask_changes_only_intruding_neighbor_pixels():
    rgb = np.full((36, 64, 3), [220, 205, 188], dtype=np.uint8)
    rgb[12:19, 14:40] = 5
    rgb[24:28, 27:48] = 5
    target = box(8, 9, 57, 20)
    neighbor = box(26, 24, 49, 28)
    grid = perspective_source_grid(np.eye(3), (64, 36), (64, 36))
    masked, info = mask_neighbors(Image.fromarray(rgb), grid, target, [neighbor], (64, 36))

    assert masked.size == (64, 36)
    assert info["masked_pixels"] > 0
    changed = np.any(np.asarray(masked) != rgb, axis=-1)
    assert changed[24:28, 27:48].all() and not changed[:23].any()
    assert np.array_equal(np.asarray(masked)[25, 30], [220, 205, 188])


def test_overlapping_polygons_are_reported_and_left_alone():
    image = Image.new("RGB", (40, 30))
    grid = perspective_source_grid(np.eye(3), image.size, image.size)
    result, info = mask_neighbors(
        image, grid, box(4, 4, 30, 16), [box(12, 14, 32, 26)], image.size,
    )
    assert result is image
    assert info == {"masked_pixels": 0, "overlap_conflicts": 1}


def test_source_grid_preserves_vertical_ccw_geometry():
    grid = perspective_source_grid(np.eye(3), (4, 6), (6, 4), rotate_ccw=True)
    assert grid.shape == (4, 6, 2)
    np.testing.assert_array_equal(grid[0, 0], [3, 0])
    np.testing.assert_array_equal(grid[3, 5], [0, 5])
