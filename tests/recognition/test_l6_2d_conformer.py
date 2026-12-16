"""Unit & parity tests for L6 2D Conformer (`l6_mnv4m_2d_conformer2`) in `src/recognition/model.py`."""
from __future__ import annotations

import torch
import pytest

from src.recognition.model import ARCH_SPECS, MenuRecognizer, ResidualBiLSTM


@pytest.mark.parametrize("width", [128, 256, 384, 512])
def test_l6_2d_conformer_forward_shapes_and_no_bilstm(width: int) -> None:
    model = MenuRecognizer(classes=2327, pretrained=False, **ARCH_SPECS["l6_mnv4m_2d_conformer2"])
    model.eval()
    # Confirm zero ResidualBiLSTM anywhere in L6
    assert not any(isinstance(m, ResidualBiLSTM) for m in model.modules())
    # Confirm zero BatchNorm inside the 2D Conformer neck
    bn_in_neck = [m for m in model.recurrent.modules() if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))]
    assert len(bn_in_neck) == 0

    x = torch.randn(2, 3, 64, width)
    ori = torch.tensor([0, 1], dtype=torch.int64)
    lens = torch.tensor([width // 4, max(4, width // 8)], dtype=torch.int64)
    with torch.inference_mode():
        logits = model(x, ori, lens)
    assert logits.shape == (width // 4, 2, 2327)
    assert torch.isfinite(logits).all()


def test_l6_2d_conformer_padding_invariance_and_orientation_grad() -> None:
    model = MenuRecognizer(classes=64, pretrained=False, **ARCH_SPECS["l6_mnv4m_2d_conformer2"])
    model.eval()

    # Verify orientation conditioning runs BEFORE 2D Conformer and receives nonzero grad on flag=1
    x = torch.randn(2, 3, 64, 128)
    ori = torch.tensor([0, 1], dtype=torch.int64)
    lens = torch.tensor([20, 20], dtype=torch.int64)
    out = model(x, ori, lens)
    loss = out[:20].sum()
    loss.backward()
    cond_w = model.condition[0].weight
    assert cond_w.grad is not None
    assert float(cond_w.grad[:, 256].abs().sum().item()) > 0.0

    # Verify strict 2D Conformer padding invariance on valid frames when right-padded tokens change
    model.zero_grad()
    with torch.inference_mode():
        f1 = torch.randn(1, 256, 4, 32)
        f2 = f1.clone()
        f2[:, :, :, 20:] = torch.randn(1, 256, 4, 12) * 50.0
        y1 = model.recurrent(f1, torch.tensor([20]))
        y2 = model.recurrent(f2, torch.tensor([20]))
        max_diff = float((y1[:, :, :20] - y2[:, :, :20]).abs().max().item())
        assert max_diff < 1e-5, f"2D Conformer leaked padded frames: max_diff={max_diff}"
