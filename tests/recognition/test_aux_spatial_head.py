"""Regression tests for crop-level 2D AuxSpatialStrokeHead and Residual Spatial Gate."""
from __future__ import annotations

import torch

from src.recognition.model import ARCH_SPECS, MenuRecognizer
from src.recognition.trainer_v2 import _compute_aux_spatial_loss, _maybe_expand_stem_state


def test_aux_spatial_head_param_budget_and_step0_identity():
    torch.manual_seed(0)
    base = MenuRecognizer(120, use_bilstm=True, **ARCH_SPECS["l5_mnv4m_h4_conformer2"]).eval()
    gated = MenuRecognizer(120, use_bilstm=True, **ARCH_SPECS["l5_mnv4m_h4_conformer2_aux2d_gate"]).eval()

    aux_params = sum(p.numel() for p in gated.aux_spatial.parameters())
    assert aux_params < 35_000, f"Expected lightweight <35K aux head, got {aux_params}"
    # Zero BatchNorm buffers in aux_spatial
    bn_bufs = [n for n, _ in gated.aux_spatial.named_buffers() if "running_" in n]
    assert not bn_bufs, f"Unexpected BN buffers in aux_spatial: {bn_bufs}"

    expanded_sd = _maybe_expand_stem_state(base.state_dict(), gated)
    gated.load_state_dict(expanded_sd, strict=True)

    x = torch.randn(2, 3, 64, 128)
    ori = torch.tensor([0.0, 1.0])
    lens = torch.tensor([32, 24], dtype=torch.long)
    with torch.inference_mode():
        y_base = base(x, ori, lens)
        y_gate = gated(x, ori, lens)

    max_diff = float((y_base - y_gate).abs().max().item())
    assert max_diff < 1e-5, f"Expected Step-0 identity with alpha=0, got max_diff={max_diff}"
    assert gated.last_aux_spatial_logits is not None
    assert tuple(gated.last_aux_spatial_logits.shape) == (2, 2, 16, 64)


def test_aux_spatial_loss_flows_into_encoder_and_head():
    torch.manual_seed(1)
    model = MenuRecognizer(120, use_bilstm=True, **ARCH_SPECS["l5_mnv4m_h4_conformer2_aux2d_gate"]).train()
    x = torch.randn(2, 3, 64, 128)
    ori = torch.tensor([0.0, 1.0])
    lens = torch.tensor([32, 24], dtype=torch.long)
    _ = model(x, ori, lens)

    aux_masks = torch.zeros((2, 64, 128), dtype=torch.uint8)
    aux_masks[0, 16:48, 10:80] = 1
    aux_masks[0, 0:12, 10:80] = 2
    has_mask = torch.tensor([True, False], dtype=torch.bool)
    vws = torch.tensor([128, 96], dtype=torch.long)

    loss = _compute_aux_spatial_loss(model.last_aux_spatial_logits, aux_masks, has_mask, vws)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    loss.backward()

    aux_grad = sum(p.grad.abs().sum().item() for p in model.aux_spatial.parameters() if p.grad is not None)
    enc_grad = sum(p.grad.abs().sum().item() for p in model.encoder.conv_stem.parameters() if p.grad is not None)
    assert aux_grad > 0.0, "Expected non-zero grad in aux_spatial"
    assert enc_grad > 0.0, "Expected non-zero grad flowing into MobileNetV4 encoder"

    # Zero loss when no crop in batch has aux_mask
    loss_none = _compute_aux_spatial_loss(
        model.last_aux_spatial_logits.detach(), aux_masks, torch.tensor([False, False]), vws
    )
    assert float(loss_none.item()) == 0.0
