"""Single frozen-aware EMA helper shared across all recognition training stages."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from src.recognition.partial_classifier import GroupedCTCRows, SelectedCTCRows, export_state
from src.recognition.vocabulary import ExtendedCTCHead, fused_state


def export_canonical_model_state(model: nn.Module, state_override: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
    """Export canonical MenuRecognizer state with fused `classifier.weight`/`classifier.bias`.

    Works identically for plain `nn.Conv1d`, `ExtendedCTCHead`, `SelectedCTCRows`, and `GroupedCTCRows`.
    If `state_override` is supplied (e.g., an internal EMA dict), exports the canonical fused view of
    `state_override` without mutating `model`.
    """
    if state_override is None:
        if isinstance(model.classifier, ExtendedCTCHead):
            return fused_state(model)
        if isinstance(model.classifier, (SelectedCTCRows, GroupedCTCRows)):
            return export_state(model)
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    state = {k: v.detach().cpu().clone() for k, v in state_override.items()}
    if isinstance(model.classifier, ExtendedCTCHead):
        for suffix in ("weight", "bias"):
            old = state.pop("classifier.old." + suffix)
            new = state.pop("classifier.new." + suffix)
            state["classifier." + suffix] = torch.cat((old, new), dim=0)
        return state
    if isinstance(model.classifier, SelectedCTCRows):
        ids = state.pop("classifier.indices")
        for suffix in ("weight", "bias"):
            original = state.pop("classifier.base." + suffix)
            original.index_copy_(0, ids, state.pop("classifier.rows." + suffix))
            state["classifier." + suffix] = original
        return state
    if isinstance(model.classifier, GroupedCTCRows):
        for suffix in ("weight", "bias"):
            original = state.pop("classifier.base." + suffix)
            for name in model.classifier.heads:
                original.index_copy_(
                    0,
                    state["classifier.indices_" + name],
                    state.pop("classifier.heads." + name + "." + suffix),
                )
            state["classifier." + suffix] = original
        for name in model.classifier.heads:
            state.pop("classifier.indices_" + name)
        return state
    return state


class FrozenAwareEMA:
    """EMA tracker that averages ONLY floating-point trainable parameters.

    All buffers (including all 147 BatchNorm `running_mean`/`running_var`/`num_batches_tracked`)
    and all frozen parameters (`requires_grad=False`) are copied verbatim — never touched by
    `mul_(decay).add_(v, alpha=1-decay)` — preventing FP32 ULP drift over long runs.
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.999,
        *,
        trainable_param_names: set[str] | None = None,
        frozen_row_slices: dict[str, slice] | None = None,
    ) -> None:
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"EMA decay must be in [0, 1), got {decay}")
        self.decay = float(decay)
        self.trainable_param_names: set[str] = (
            set(trainable_param_names)
            if trainable_param_names is not None
            else {n for n, p in model.named_parameters() if p.requires_grad}
        )
        self.frozen_row_slices: dict[str, slice] = dict(frozen_row_slices or {})
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }
        self._frozen_row_snapshots: dict[str, torch.Tensor] = {
            k: self.shadow[k][sl].detach().clone()
            for k, sl in self.frozen_row_slices.items()
            if k in self.shadow
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update trainable floating-point parameters; preserve buffers & frozen tensors bit-identically."""
        one_minus = 1.0 - self.decay
        for k, v in model.state_dict().items():
            if k in self.trainable_param_names and v.is_floating_point():
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=one_minus)
                if k in self._frozen_row_snapshots:
                    self.shadow[k][self.frozen_row_slices[k]].copy_(
                        self._frozen_row_snapshots[k].to(self.shadow[k].device)
                    )
            else:
                # Buffers (BN stats, indices) and frozen parameters: exact copy, zero FP32 arithmetic!
                self.shadow[k].copy_(v.detach())

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Return internal shadow state dict on CPU for exact resume."""
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state: dict[str, torch.Tensor], device: torch.device | None = None) -> None:
        for k in self.shadow:
            if k not in state:
                raise KeyError(f"Missing EMA key on resume: {k}")
            target_dev = device if device is not None else self.shadow[k].device
            self.shadow[k].copy_(state[k].to(target_dev))

    def export_canonical(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """Export canonical fused `classifier.weight`/`classifier.bias` EMA state on CPU."""
        return export_canonical_model_state(model, self.shadow)

    def verify_invariants(
        self,
        model: nn.Module,
        *,
        bn_baseline: dict[str, torch.Tensor] | None = None,
        frozen_param_baseline: dict[str, torch.Tensor] | None = None,
        frozen_canonical_rows: dict[str, tuple[slice, torch.Tensor]] | None = None,
    ) -> dict[str, Any]:
        """Verify BOTH RAW model and EMA shadow preserve BN buffers, frozen params, and frozen rows bit-identically."""
        raw_canonical = export_canonical_model_state(model)
        ema_canonical = self.export_canonical(model)

        bn_checked = 0
        if bn_baseline:
            for k, v0 in bn_baseline.items():
                v0_cpu = v0.detach().cpu()
                if not torch.equal(raw_canonical[k], v0_cpu):
                    diff = float((raw_canonical[k].float() - v0_cpu.float()).abs().max().item())
                    raise RuntimeError(f"RAW BN buffer drifted: {k} (max_abs_diff={diff:.3e})")
                if not torch.equal(ema_canonical[k], v0_cpu):
                    diff = float((ema_canonical[k].float() - v0_cpu.float()).abs().max().item())
                    raise RuntimeError(f"EMA BN buffer drifted: {k} (max_abs_diff={diff:.3e})")
                bn_checked += 1

        frozen_checked = 0
        if frozen_param_baseline:
            raw_internal = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            ema_internal = self.state_dict()
            for k, v0 in frozen_param_baseline.items():
                v0_cpu = v0.detach().cpu()
                if k in raw_internal:
                    if not torch.equal(raw_internal[k], v0_cpu):
                        diff = float((raw_internal[k].float() - v0_cpu.float()).abs().max().item())
                        raise RuntimeError(f"RAW frozen parameter drifted: {k} (max_abs_diff={diff:.3e})")
                    if not torch.equal(ema_internal[k], v0_cpu):
                        diff = float((ema_internal[k].float() - v0_cpu.float()).abs().max().item())
                        raise RuntimeError(f"EMA frozen parameter drifted: {k} (max_abs_diff={diff:.3e})")
                else:
                    if not torch.equal(raw_canonical[k], v0_cpu):
                        diff = float((raw_canonical[k].float() - v0_cpu.float()).abs().max().item())
                        raise RuntimeError(f"RAW canonical frozen parameter drifted: {k} (max_abs_diff={diff:.3e})")
                    if not torch.equal(ema_canonical[k], v0_cpu):
                        diff = float((ema_canonical[k].float() - v0_cpu.float()).abs().max().item())
                        raise RuntimeError(f"EMA canonical frozen parameter drifted: {k} (max_abs_diff={diff:.3e})")
                frozen_checked += 1

        row_slices_checked = 0
        if frozen_canonical_rows:
            for k, (sl, v0) in frozen_canonical_rows.items():
                v0_cpu = v0.detach().cpu()
                if not torch.equal(raw_canonical[k][sl], v0_cpu):
                    diff = float((raw_canonical[k][sl].float() - v0_cpu.float()).abs().max().item())
                    raise RuntimeError(f"RAW frozen classifier rows drifted: {k}[{sl}] (max_abs_diff={diff:.3e})")
                if not torch.equal(ema_canonical[k][sl], v0_cpu):
                    diff = float((ema_canonical[k][sl].float() - v0_cpu.float()).abs().max().item())
                    raise RuntimeError(f"EMA frozen classifier rows drifted: {k}[{sl}] (max_abs_diff={diff:.3e})")
                row_slices_checked += 1

        return {
            "bn_buffers_exact": bn_checked,
            "frozen_params_exact": frozen_checked,
            "frozen_row_slices_exact": row_slices_checked,
            "raw_and_ema_verified": True,
        }
