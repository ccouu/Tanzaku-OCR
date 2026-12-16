"""Unit tests for the toggleable vertical-tail horizontal-price split in decode_2ch_dbnet."""
from __future__ import annotations

import numpy as np

from src.detection.db_mobilenetv3 import decode_2ch_dbnet


def _make_synthetic_prob_map(*, tail_h_val: float = 0.40, body_h_noise: float = 0.0) -> np.ndarray:
    """Create a [2, 256, 256] prob map with a vertical stripe at x=100..124, y=20..220."""
    prob = np.zeros((2, 256, 256), dtype=np.float32)
    # Vertical stripe in ch1
    prob[1, 24:210, 104:120] = 0.90
    if body_h_noise > 0:
        prob[0, 30:160, 104:120] = body_h_noise
    if tail_h_val > 0:
        # Horizontal price blob at bottom tail of vertical stripe
        prob[0, 194:210, 100:126] = tail_h_val
    return prob


def test_tail_split_toggle_off_vs_on() -> None:
    prob = _make_synthetic_prob_map(tail_h_val=0.38)
    # Toggle OFF: only 1 vertical box (tail_h_val=0.38 < box_thresh=0.45 so no H box emitted)
    off = decode_2ch_dbnet(prob, 256, 256, 256, 256, split_v_tail_h_price=False)
    assert len([p for p in off if p["orientation_flag"] == 1]) == 1
    assert len([p for p in off if p["orientation_flag"] == 0]) == 0
    v_y1_off = max(pt[1] for pt in off[0]["polygon"])

    # Toggle ON: vertical box trimmed AND new horizontal tail box spawned!
    on = decode_2ch_dbnet(prob, 256, 256, 256, 256, split_v_tail_h_price=True)
    v_on = [p for p in on if p["orientation_flag"] == 1]
    h_on = [p for p in on if p["orientation_flag"] == 0]
    assert len(v_on) == 1
    assert len(h_on) == 1
    assert v_on[0].get("tail_split") is True
    assert h_on[0].get("spawned_from_v_tail") is True
    v_y1_on = max(pt[1] for pt in v_on[0]["polygon"])
    assert v_y1_on < v_y1_off - 10.0


def test_tail_split_body_silence_guard() -> None:
    prob = _make_synthetic_prob_map(tail_h_val=0.40, body_h_noise=0.25)
    on = decode_2ch_dbnet(prob, 256, 256, 256, 256, split_v_tail_h_price=True)
    v_on = [p for p in on if p["orientation_flag"] == 1]
    assert len(v_on) == 1
    assert not v_on[0].get("tail_split")


def test_tail_split_dedup_existing_h_box() -> None:
    # Strong tail_h_val=0.85 -> decode_2ch_dbnet ALREADY emits an H box; must trim V without duplicating H!
    prob = _make_synthetic_prob_map(tail_h_val=0.85)
    on = decode_2ch_dbnet(prob, 256, 256, 256, 256, split_v_tail_h_price=True)
    v_on = [p for p in on if p["orientation_flag"] == 1]
    h_on = [p for p in on if p["orientation_flag"] == 0]
    assert len(v_on) == 1 and v_on[0].get("tail_split") is True
    assert len(h_on) == 1
    assert not h_on[0].get("spawned_from_v_tail")


def test_split_merged_vertical_slabs() -> None:
    """Wide merged vertical slab with 3 distinct prob_v peaks splits into 3 separate vertical columns."""
    prob = np.zeros((2, 256, 256), dtype=np.float32)
    # 3 normal narrow vertical reference columns (to set med_v_w ~ 16px)
    for x0 in (20, 50, 80):
        prob[1, 20:100, x0:x0 + 8] = 0.90
    # 1 merged wide slab at bottom with 3 peaks (0.95) and valleys (0.45 > thresh=0.30 so contour fuses!)
    prob[1, 140:200, 120:180] = 0.45
    prob[1, 140:200, 124:132] = 0.95
    prob[1, 140:200, 146:154] = 0.95
    prob[1, 140:200, 168:176] = 0.95

    off = decode_2ch_dbnet(prob, 256, 256, 256, 256, split_merged_v_slabs=False)
    assert len(off) == 4  # 3 normal + 1 fused slab

    on = decode_2ch_dbnet(prob, 256, 256, 256, 256, split_merged_v_slabs=True)
    split_boxes = [p for p in on if p.get("slab_split")]
    assert len(split_boxes) == 3
    assert len(on) == 6  # 3 normal + 3 split columns
