"""Unit & geometry regression tests for experimental raw-mask + morphological closing postprocessing."""
from __future__ import annotations

import inspect
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
LOCAL_YOLO_PKGS = ROOT / ".stage2_packages"
if LOCAL_YOLO_PKGS.is_dir() and str(LOCAL_YOLO_PKGS) not in sys.path:
    sys.path.append(str(LOCAL_YOLO_PKGS))

from archive.yolo_legacy.src.detection.seg_eval import _predict_seg
from archive.yolo_legacy.src.detection.seg_mask_postproc import (
    close_instance_mask_roi,
    extract_retina_instance_masks,
    map_mask_to_image_coords,
    mask_to_validated_envelope,
    measure_polygon_curvature,
    process_page_instance_masks,
)


def _make_gapped_horizontal_bar(gap_px: int, h: int = 80, w: int = 160) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    left_end = 70
    right_start = left_end + gap_px
    m[30:46, 20:left_end] = 1
    m[30:46, right_start:130] = 1
    return m


@pytest.mark.parametrize(
    ("gap_px", "kernel", "expected_components"),
    [
        (2, "noop", 2),
        (2, "ellipse_3x3", 1),
        (4, "ellipse_3x3", 2),
        (4, "ellipse_5x5", 1),
        (6, "ellipse_5x5", 2),
        (6, "ellipse_7x7", 1),
    ],
)
def test_synthetic_known_2_4_6px_gap_bridging(gap_px: int, kernel: str, expected_components: int) -> None:
    raw = _make_gapped_horizontal_bar(gap_px)
    res = close_instance_mask_roi(raw, kernel_name=kernel)
    assert res["before"]["num_components"] == 2
    assert res["after"]["num_components"] == expected_components
    assert res["stroke_retention"] == 1.0
    assert res["lost_px"] == 0


def test_exact_frame_edge_and_border_touching_masks() -> None:
    m = np.zeros((64, 96), dtype=np.uint8)
    # Touch all four frame borders: top-left bar with 2px gap + bottom-right bar
    m[0:12, 0:20] = 1
    m[0:12, 22:42] = 1
    m[52:64, 70:96] = 1
    res = close_instance_mask_roi(m, kernel_name="ellipse_5x5")
    assert not res["reverted"]
    assert res["stroke_retention"] == 1.0
    # Top-left 2px gap bridged cleanly into 1 component without losing border pixels or wrapping
    assert int(res["mask"][0, 0]) == 1 and int(res["mask"][0, 19]) == 1
    assert int(res["mask"][4, 20]) == 1 and int(res["mask"][4, 21]) == 1
    assert int(res["mask"][63, 95]) == 1
    # Bottom-right separate component stayed separate (no wrap-around!)
    assert res["after"]["num_components"] == 2


def test_neighbor_core_protection_prevents_cross_line_bridging() -> None:
    # Two genuinely separate dense menu lines only 3px apart vertically
    h, w = 80, 140
    line_a = np.zeros((h, w), dtype=np.uint8)
    line_b = np.zeros((h, w), dtype=np.uint8)
    line_a[16:30, 15:125] = 1
    line_b[33:47, 15:125] = 1  # 3px vertical gap

    insts = [
        {"index": 0, "box_xyxy": [15, 16, 125, 30], "class_id": 0, "conf": 0.9, "legacy_xy": np.zeros((0, 2)), "raw_mask": line_a, "mask_area_px": int(line_a.sum()), "is_empty_mask": False},
        {"index": 1, "box_xyxy": [15, 33, 125, 47], "class_id": 0, "conf": 0.9, "legacy_xy": np.zeros((0, 2)), "raw_mask": line_b, "mask_area_px": int(line_b.sum()), "is_empty_mask": False},
    ]
    proc = process_page_instance_masks(insts, w, h, kernel_name="ellipse_7x7")
    # Neither line may invade the other's raw core mask
    assert int((proc[0]["processed_mask"] & line_b).sum()) == 0
    assert int((proc[1]["processed_mask"] & line_a).sum()) == 0
    assert proc[0]["envelope"]["num_components"] == 1
    assert proc[1]["envelope"]["num_components"] == 1


def test_disconnected_small_radical_and_isolated_dot_preserved_without_dropping() -> None:
    h, w = 100, 180
    m = np.zeros((h, w), dtype=np.uint8)
    # Main stem + separated radical 12px away + small isolated dot (3x3)
    m[35:55, 20:95] = 1
    m[38:52, 108:132] = 1
    m[32:36, 138:142] = 1
    env = mask_to_validated_envelope(m, img_w=w, img_h=h, orientation_flag=0)
    assert env["valid"] is True
    assert env["is_disconnected"] is True
    assert env["num_components"] == 3
    assert len(env["components"]) == 3
    assert env["envelope_method"] == "multipolygon_obb_envelope"
    assert env["envelope_polygon"] is not None
    # Single-strip envelope must span all 3 components (x from ~20 to ~142)
    arr = np.asarray(env["envelope_polygon"], dtype=np.float64)
    assert arr[:, 0].min() <= 22.0 and arr[:, 0].max() >= 139.0


def test_portrait_landscape_and_letterbox_coordinate_mapping() -> None:
    # 1. Native retina match (portrait 300x200) -> zero resizing
    native = np.zeros((300, 200), dtype=np.float32)
    native[50:80, 40:160] = 0.9
    b_nat, meta_nat = map_mask_to_image_coords(native, img_h=300, img_w=200)
    assert meta_nat["native_retina_match"] is True
    assert meta_nat["resize_applied"] is False
    assert b_nat.shape == (300, 200) and int(b_nat.sum()) == 30 * 120

    # 2. Letterboxed prototype mask for landscape image (img_h=400, img_w=800 -> gain=0.25 -> 100x200 inside 200x200 with pad_h=50)
    proto = np.zeros((200, 200), dtype=np.float32)
    proto[60:70, 50:150] = 1.0  # y_unpad=10..20 -> img_y=40..80; x=50..150 -> img_x=200..600
    b_land, meta_land = map_mask_to_image_coords(proto, img_h=400, img_w=800)
    assert meta_land["native_retina_match"] is False
    assert meta_land["resize_applied"] is True
    assert b_land.shape == (400, 800)
    ys, xs = np.nonzero(b_land)
    assert abs(int(ys.min()) - 40) <= 4 and abs(int(ys.max()) - 80) <= 4
    assert abs(int(xs.min()) - 200) <= 4 and abs(int(xs.max()) - 600) <= 4


def test_empty_mask_preserves_instance_index_alignment() -> None:
    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr
        def cpu(self) -> "_FakeTensor":
            return self
        def numpy(self) -> np.ndarray:
            return self._arr

    m0 = np.zeros((64, 64), dtype=np.float32); m0[10:20, 10:50] = 1.0
    m1 = np.zeros((64, 64), dtype=np.float32)  # EMPTY mask at index 1!
    m2 = np.zeros((64, 64), dtype=np.float32); m2[40:50, 10:50] = 1.0

    class _FakeBoxes:
        def __init__(self) -> None:
            self.xyxy = _FakeTensor(np.array([[10, 10, 50, 20], [5, 25, 15, 35], [10, 40, 50, 50]], dtype=np.float32))
            self.cls = _FakeTensor(np.array([0, 1, 0], dtype=np.int64))
            self.conf = _FakeTensor(np.array([0.9, 0.4, 0.85], dtype=np.float32))
        def __len__(self) -> int:
            return 3

    fake_res = SimpleNamespace(
        boxes=_FakeBoxes(),
        masks=SimpleNamespace(
            data=_FakeTensor(np.stack([m0, m1, m2], axis=0)),
            xy=[np.array([[10, 10], [50, 10], [50, 20], [10, 20]]), np.zeros((0, 2)), np.array([[10, 40], [50, 40], [50, 50], [10, 50]])],
        ),
    )
    insts = extract_retina_instance_masks(fake_res, img_h=64, img_w=64)
    assert len(insts) == 3
    assert [x["index"] for x in insts] == [0, 1, 2]
    assert [x["class_id"] for x in insts] == [0, 1, 0]
    assert insts[1]["is_empty_mask"] is True
    assert insts[0]["is_empty_mask"] is False and insts[2]["is_empty_mask"] is False


def test_true_curvature_distinguishes_multipoint_straight_from_real_curve() -> None:
    # Straight rectangle densified to 16 vertices -> >4 vertices, NOT truly curved!
    xs = np.linspace(20, 220, 8)
    straight_16 = np.concatenate([np.stack([xs, np.full_like(xs, 40)], axis=1), np.stack([xs[::-1], np.full_like(xs, 72)], axis=1)], axis=0)
    c_str = measure_polygon_curvature(straight_16, orientation_flag=0)
    assert c_str["vertex_count"] == 16
    assert c_str["is_truly_curved"] is False

    # Genuinely arched curved line (arch=28px on h=32px) -> truly curved!
    arch_top = np.stack([xs, 80 - 28 * np.sin(np.linspace(0, np.pi, 8))], axis=1)
    arch_bot = np.stack([xs[::-1], (112 - 28 * np.sin(np.linspace(0, np.pi, 8)))[::-1]], axis=1)
    curved_16 = np.concatenate([arch_top, arch_bot], axis=0)
    c_crv = measure_polygon_curvature(curved_16, orientation_flag=0)
    assert c_crv["is_truly_curved"] is True
    assert c_crv["curvature_ratio"] >= 0.18


def test_predict_seg_experimental_mask_mode_is_default_off() -> None:
    sig = inspect.signature(_predict_seg)
    assert sig.parameters["use_raw_mask_postproc"].default is False
    assert sig.parameters["closing_kernel"].default == "noop"


def test_paddleocr_det_adapter_preserves_official_defaults_vs_poly_override() -> None:
    from src.detection.seg_teacher import PPOCRv5PolygonTeacher, PaddleOCRDetAdapter

    # Official defaults arm: must NOT pass thresh/box_thresh/unclip_ratio or alter box_type
    ad_def = PaddleOCRDetAdapter(model_name="PP-OCRv6_small_det", use_official_defaults=True, device="cpu")
    kw_def = ad_def._build_init_kwargs()
    assert kw_def == {"model_name": "PP-OCRv6_small_det", "device": "cpu"}
    assert ad_def.box_type is None

    # Matched-1024 + explicit poly arm: passes limit_side_len=1024, limit_type='max', still preserves official thresholds!
    ad_1024 = PaddleOCRDetAdapter(
        model_name="PP-OCRv6_small_det",
        limit_side_len=1024,
        limit_type="max",
        box_type="poly",
        use_official_defaults=True,
        device="cpu",
    )
    kw_1024 = ad_1024._build_init_kwargs()
    assert kw_1024 == {"model_name": "PP-OCRv6_small_det", "device": "cpu", "limit_side_len": 1024, "limit_type": "max"}
    assert ad_1024.box_type == "poly"

    # Legacy PPOCRv5PolygonTeacher remains 100% backwards compatible
    v5 = PPOCRv5PolygonTeacher(box_thresh=0.45, unclip_ratio=1.3, device="cpu")
    assert v5.model_name == "PP-OCRv5_server_det"
    assert v5.box_type == "poly"
    assert v5._build_init_kwargs()["box_thresh"] == 0.45
