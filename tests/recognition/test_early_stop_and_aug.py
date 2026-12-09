"""Regression tests for trainer_v2 online aug_mode and val-CER early stopping."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
import torch

from src.recognition.strategies import TrainConfig
from src.recognition.trainer_v2 import _apply_online_aug, _levenshtein


def test_online_aug_preserves_shape_and_range() -> None:
    x = torch.full((3, 64, 128), 0.5, dtype=torch.float32)
    for mode in ("none", "mild", "very_mild"):
        y = _apply_online_aug(x, mode)
        assert y.shape == x.shape
        assert float(y.min()) >= 0.0 and float(y.max()) <= 1.0
    assert torch.equal(_apply_online_aug(x, "none"), x)


def test_train_config_early_stop_fields(tmp_path: Path) -> None:
    val_p = tmp_path / "val.jsonl"
    val_p.write_text("", encoding="utf-8")
    cfg = TrainConfig(
        stage_name="s",
        base_dir=tmp_path,
        source_ckpt=tmp_path / "s.pt",
        out_dir=tmp_path / "out",
        rendered_manifest=tmp_path / "m.jsonl",
        val_manifest=val_p,
        early_stop_patience=3,
    )
    assert cfg.val_manifest == val_p
    assert cfg.early_stop_patience == 3
    assert _levenshtein("生ビール", "生ビ一ル") == 1
