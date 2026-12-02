"""Unit tests for the label-free 0° vs 180° page orientation verification guard."""
from __future__ import annotations

import pytest

from src.data.orientation_guard import OrientationGuardConfig, decide_180_flip


def test_confirmed_upside_down_flips() -> None:
    d = decide_180_flip(
        confs_0=[0.42, 0.38, 0.51, 0.45, 0.40],
        confs_180=[0.88, 0.91, 0.85, 0.90, 0.87],
    )
    assert d.should_flip_180 is True
    assert d.reason == "confirmed_upside_down"
    assert d.vote_180_fraction == 1.0
    assert d.conf_margin > 0.40


def test_upright_page_does_not_flip() -> None:
    d = decide_180_flip(
        confs_0=[0.90, 0.88, 0.85, 0.92, 0.87],
        confs_180=[0.41, 0.45, 0.39, 0.44, 0.42],
    )
    assert d.should_flip_180 is False
    assert d.reason == "low_180_confidence"


def test_blurry_low_confidence_page_rejected() -> None:
    # Mimics tabelog_13264260_393841120: 180° slightly higher than 0° but both low garbage confidence
    d = decide_180_flip(
        confs_0=[0.28, 0.31, 0.25, 0.33],
        confs_180=[0.39, 0.41, 0.38, 0.40],
    )
    assert d.should_flip_180 is False
    assert d.reason == "low_180_confidence"


def test_too_few_crops_rejected() -> None:
    d = decide_180_flip(confs_0=[0.35, 0.40], confs_180=[0.90, 0.92])
    assert d.should_flip_180 is False
    assert d.reason == "too_few_crops"


def test_split_vote_rejected() -> None:
    d = decide_180_flip(
        confs_0=[0.85, 0.82, 0.40, 0.42, 0.45],
        confs_180=[0.80, 0.78, 0.88, 0.90, 0.89],
        cfg=OrientationGuardConfig(min_vote_fraction=0.70),
    )
    assert d.should_flip_180 is False
    assert d.reason == "insufficient_crop_vote"


def test_mismatched_lengths_raises() -> None:
    with pytest.raises(ValueError, match="Mismatched"):
        decide_180_flip([0.5], [0.6, 0.7])
