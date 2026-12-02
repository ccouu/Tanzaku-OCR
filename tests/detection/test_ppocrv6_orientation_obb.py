from __future__ import annotations

import math

import numpy as np

try:
    import pytest

    cv2 = pytest.importorskip("cv2")
except ImportError:
    import cv2  # noqa: F401

from src.data.ppocrv6_magazine_crops import _is_ultra_thin_long_strip, _orientation_by_fit_rect, _touches_image_border
from src.detection.seg_polygons import _obb_fallback_rectify, split_packed_multiline_polygon


def _rotated_rect(w: float, h: float, deg: float, cx: float = 200.0, cy: float = 200.0) -> np.ndarray:
    pts = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]], dtype=np.float32)
    rad = math.radians(deg)
    rot = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]], dtype=np.float32)
    return (pts @ rot.T) + np.array([cx, cy], dtype=np.float32)


def test_tilted_vertical_2char_is_vertical():
    # 30x61 vertical box tilted 32 deg has AABB w/h > 0.85, but true OBB w/h = 0.492 < 0.85
    for deg in (-35.0, -25.0, 0.0, 25.0, 35.0):
        ori, reason, ratio = _orientation_by_fit_rect(_rotated_rect(30.0, 61.0, deg))
        assert ori == 1, f"deg={deg} got ori={ori}, ratio={ratio}"
        assert reason == "fit_rect_vertical"
        assert abs(ratio - (30.0 / 61.0)) < 0.02


def test_tilted_horizontal_is_horizontal():
    for deg in (-35.0, -20.0, 0.0, 20.0, 35.0):
        ori, reason, ratio = _orientation_by_fit_rect(_rotated_rect(200.0, 40.0, deg))
        assert ori == 0, f"deg={deg} got ori={ori}, ratio={ratio}"
        assert reason == "fit_rect_horizontal"
        assert abs(ratio - 5.0) < 0.05


def test_obb_085_threshold_boundary():
    # 0.82 < 0.85 -> vertical (rescues tiny DBNet-padded 2-char verticals)
    ori_v, reason_v, ratio_v = _orientation_by_fit_rect(_rotated_rect(41.0, 50.0, 0.0))
    assert ori_v == 1 and reason_v == "fit_rect_vertical" and abs(ratio_v - 0.82) < 0.01

    # 0.90 >= 0.85 and < 1.3 -> ambiguous near-square upright default (horizontal)
    ori_h, reason_h, ratio_h = _orientation_by_fit_rect(_rotated_rect(45.0, 50.0, 0.0))
    assert ori_h == 0 and reason_h == "ambiguous_near_square_upright_default" and abs(ratio_h - 0.90) < 0.01


def test_touches_image_border_3px_or_03pct():
    # On 750x1000, max(3.0, 0.003 * 750) = 3.0 px; max(3.0, 0.003 * 1000) = 3.0 px
    right_touch = np.array([[731, 406], [748, 406], [748, 488], [731, 488]], dtype=np.float32)
    assert _touches_image_border(right_touch, 750, 1000) is True
    interior_750 = np.array([[10, 10], [200, 10], [200, 40], [10, 40]], dtype=np.float32)
    assert _touches_image_border(interior_750, 750, 1000) is False

    # On 3024x4032 (12MP), 0.3% of 3024 = 9.072 px > 3.0 px
    edge_12mp = np.array([[8, 200], [300, 200], [300, 260], [8, 260]], dtype=np.float32)
    assert _touches_image_border(edge_12mp, 3024, 4032) is True
    safe_12mp = np.array([[15, 200], [300, 200], [300, 260], [15, 260]], dtype=np.float32)
    assert _touches_image_border(safe_12mp, 3024, 4032) is False


def test_obb_fallback_rectify_clips_border_without_streaking():
    # Create a 100x200 image where column x=99 is bright red [255,0,0] and interior is white [255,255,255].
    # Without clipping, pad extends past x=99 and BORDER_REPLICATE smears red onto the top rows after ROTATE_90.
    img = np.full((200, 100, 3), 255, dtype=np.uint8)
    img[:, 99] = [255, 0, 0]
    pts = np.array([[79, 50], [99, 50], [99, 150], [79, 150]], dtype=np.float32)
    res = _obb_fallback_rectify(img, pts, orientation_flag=1, target_h=64, fallback_reason="straight_line_envelope")
    arr = np.asarray(res["strip"])
    # After clipping to [0, 99], at most the top ~3-4 rows (scaled 1px border) should be red, NOT a ~10px smeared band.
    red_rows = int((arr[:, :, 1].mean(axis=1) < 128).sum())
    assert red_rows <= 4, f"Expected <=4 red rows with clipped OBB, got {red_rows}"


def test_is_ultra_thin_long_strip():
    # short < 24 AND long/short > 9.5 -> filtered
    assert _is_ultra_thin_long_strip(20.0, 220.0) is True   # L/S = 11.0
    assert _is_ultra_thin_long_strip(23.5, 235.0) is True   # L/S = 10.0
    # short < 24 but normal length (L/S <= 9.5) -> kept
    assert _is_ultra_thin_long_strip(20.0, 180.0) is False  # L/S = 9.0
    # long/short > 9.5 but readable thickness (short >= 24) -> kept
    assert _is_ultra_thin_long_strip(24.0, 300.0) is False  # short == 24
    assert _is_ultra_thin_long_strip(32.0, 400.0) is False  # L/S = 12.5, short = 32


def test_inspection_retains_flagged_regions_without_changing_training_defaults(tmp_path, monkeypatch):
    import json
    from PIL import Image
    import src.data.ppocrv6_magazine_crops as module

    class Detector:
        def __init__(self, **kwargs): pass
        def _ensure_loaded(self): pass
        def inspect_runtime_config(self): return {}
        def predict_page(self, path):
            return {'raw_polygons': [
                [[50,50],[70,50],[70,350],[50,350]],
                [[150,50],[250,50],[250,80],[150,80]],
                [[300,50],[310,50],[310,200],[300,200]]],
                'raw_scores': [.92,.75,.95], 'anisotropic_splits':0}

    source = tmp_path/'source.png'
    Image.new('RGB',(500,500),'white').save(source)
    manifest = tmp_path/'pages.jsonl'
    manifest.write_text(json.dumps({'page_id':'sample','upright_png_rel':str(source),
        'upright_sha256':'test','original_sha256':'test','split':'test',
        'group_id':'inspection','domain_type':'menu'})+'\n')
    monkeypatch.setattr(module,'PaddleOCRDetAdapter',Detector)
    monkeypatch.setattr(module,'pack_canvases',lambda *a,**kw:{'canvases':[]})
    monkeypatch.setattr(module,'_is_blurry_or_low_contrast',lambda image:False)
    monkeypatch.setattr(module,'rectify_curved_line_strip',lambda *a,**kw:{
        'strip':Image.new('RGB',(200,64),'white'),'method':'obb_fallback'})
    baseline = module.build_ppv6_magazine_crops_and_canvases(
        pages_manifest=manifest,out_root=tmp_path/'baseline')
    inspected = module.build_ppv6_magazine_crops_and_canvases(
        pages_manifest=manifest,out_root=tmp_path/'inspection',inspection_mode=True)
    assert baseline['kept_crops_total']==0
    assert baseline['skipped_ultra_thin_long']==1 and baseline['skipped_low_score']==1
    assert inspected['kept_crops_total']==2
    assert inspected['skipped_invalid_or_tiny']==1
    assert inspected['inspection_flagged_count']==2
    rows=[json.loads(line) for line in (tmp_path/'inspection/crops_manifest.jsonl').read_text().splitlines()]
    assert {tuple(row['inspection_flags']) for row in rows}=={('ultra_thin_long',),('low_score',)}
    assert all(row['inspection_only'] for row in rows)


def test_anisotropic_split_horizontal_packed_multiline():
    # Two horizontal lines bridged vertically at prob=0.35 (above DBNet 0.30, below cross_thresh 0.48)
    pm = np.zeros((200, 400), dtype=np.float32)
    pm[40:60, 50:350] = 0.85   # Line 1
    pm[60:64, 50:350] = 0.35   # Weak vertical bridge between packed rows
    pm[64:84, 50:350] = 0.85   # Line 2
    poly = np.array([[50, 40], [350, 40], [350, 84], [50, 84]], dtype=np.float32)
    parts = split_packed_multiline_polygon(poly, pm, 400, 200, orientation_flag=0)
    assert len(parts) == 2
    # Each split box should cover one line (~20-24 px tall) and full horizontal width
    ys = sorted((float(p[:, 1].min()), float(p[:, 1].max())) for p in parts)
    assert ys[0][0] <= 42 and 58 <= ys[0][1] <= 64
    assert 60 <= ys[1][0] <= 66 and ys[1][1] >= 82


def test_anisotropic_split_preserves_horizontal_word_gaps():
    # Single horizontal line with a WIDE horizontal gap between dish name and price -> must NOT split!
    pm = np.zeros((200, 400), dtype=np.float32)
    pm[50:74, 40:180] = 0.85   # Dish name
    pm[50:74, 180:240] = 0.10  # Wide inter-word horizontal gap
    pm[50:74, 240:340] = 0.85  # Price
    poly = np.array([[40, 50], [340, 50], [340, 74], [40, 74]], dtype=np.float32)
    parts = split_packed_multiline_polygon(poly, pm, 400, 200, orientation_flag=0)
    assert len(parts) == 1


def test_anisotropic_split_vertical_packed_columns():
    # Two vertical columns bridged horizontally at prob=0.33 -> must split into 2 vertical columns!
    pm = np.zeros((400, 200), dtype=np.float32)
    pm[50:350, 40:60] = 0.85   # Column 1
    pm[50:350, 60:65] = 0.33   # Weak horizontal bridge
    pm[50:350, 65:85] = 0.85   # Column 2
    poly = np.array([[40, 50], [85, 50], [85, 350], [40, 350]], dtype=np.float32)
    parts = split_packed_multiline_polygon(poly, pm, 200, 400, orientation_flag=1)
    assert len(parts) == 2
    xs = sorted((float(p[:, 0].min()), float(p[:, 0].max())) for p in parts)
    assert xs[0][0] <= 42 and 58 <= xs[0][1] <= 65
    assert 60 <= xs[1][0] <= 67 and xs[1][1] >= 83


def test_anisotropic_split_tilted_horizontal_multiline():
    # Tilted 20 deg 2-line packed box -> OBB rectification should still cleanly separate both lines
    pm = np.zeros((300, 400), dtype=np.float32)
    pm[110:130, 80:320] = 0.88
    pm[130:134, 80:320] = 0.34
    pm[134:154, 80:320] = 0.88
    M_rot = cv2.getRotationMatrix2D((200.0, 132.0), 20.0, 1.0)
    pm_rot = cv2.warpAffine(pm, M_rot, (400, 300), flags=cv2.INTER_LINEAR)
    corners = np.array([[80, 110, 1], [320, 110, 1], [320, 154, 1], [80, 154, 1]], dtype=np.float32)
    poly_rot = (corners @ M_rot.T).astype(np.float32)
    parts = split_packed_multiline_polygon(poly_rot, pm_rot, 400, 300, orientation_flag=0)
    assert len(parts) == 2
