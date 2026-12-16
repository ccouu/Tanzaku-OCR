"""Unified canonical FP32 CTC, valid-frame blank NLL, and masked full-softmax teacher KL losses."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

PAREN_PAIRS = (("（", "("), ("）", ")"))


@dataclass(frozen=True)
class MixedLossConfig:
    blank_nll_weight: float = 1.0
    teacher_kl_weight: float = 1.0
    teacher_kl_temperature: float = 2.0
    zero_infinity: bool = False
    strict_finite: bool = True


def _present_paren_pairs(char_to_id: dict[str, int]) -> list[tuple[int, int]]:
    """Return all complete (fullwidth_id, ascii_id) parenthesis pairs present in `char_to_id`."""
    pairs: list[tuple[int, int]] = []
    for wide, ascii_ch in PAREN_PAIRS:
        if wide in char_to_id and ascii_ch in char_to_id:
            pairs.append((int(char_to_id[wide]), int(char_to_id[ascii_ch])))
    return pairs


def _fold_logits_consistent(
    logits: torch.Tensor,
    char_to_id: dict[str, int],
    *,
    drop_aliases: bool = True,
) -> tuple[torch.Tensor, dict[int, int] | None]:
    """Fold every complete parenthesis pair present in `char_to_id` consistently and return `(folded, id_remap)`."""
    x = logits.float()
    pairs = _present_paren_pairs(char_to_id)
    if not pairs:
        return x, None

    columns = list(x.unbind(-1))
    aliases: set[int] = set()
    for wide_id, ascii_id in pairs:
        columns[ascii_id] = torch.logaddexp(x[..., wide_id], x[..., ascii_id])
        columns[wide_id] = torch.full_like(x[..., wide_id], float("-inf"))
        aliases.add(wide_id)
    result = torch.stack(columns, dim=-1)
    if not drop_aliases:
        return result, None

    keep = [i for i in range(x.shape[-1]) if i not in aliases]
    remap = {old_id: new_id for new_id, old_id in enumerate(keep)}
    return result[..., keep], remap


def _validate_input_lengths(input_lengths: torch.Tensor, t_max: int, batch_size: int) -> torch.Tensor:
    in_lens = input_lengths.to(dtype=torch.long)
    if in_lens.ndim != 1 or in_lens.shape[0] != batch_size:
        raise ValueError(f"input_lengths shape {tuple(in_lens.shape)} != ({batch_size},)")
    if int(in_lens.min().item()) <= 0 or int(in_lens.max().item()) > t_max:
        raise ValueError(
            f"input_lengths must satisfy 1 <= len <= T ({t_max}); got min={int(in_lens.min().item())}, max={int(in_lens.max().item())}"
        )
    return in_lens


def compute_mixed_ctc_and_blank_nll(
    logits: torch.Tensor,
    input_lengths: torch.Tensor,
    targets_list: list[list[int]],
    char_to_id: dict[str, int],
    *,
    blank_nll_weight: float = 1.0,
    zero_infinity: bool = False,
    strict_finite: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute canonical FP32 positive CTC + valid-frame mean blank NLL for mixed/positive/all-empty batches.

    - Validates `1 <= input_lengths <= T` strictly.
    - Folds all complete parenthesis pairs consistently (`_fold_logits_consistent`).
    - When `zero_infinity=False` (default): refuses structurally infeasible alignments and non-finite CTC losses.
    - When `zero_infinity=True`: uses native PyTorch `F.ctc_loss(..., zero_infinity=True)` for the differentiable
      training loss (guaranteeing finite gradients without `torch.where` on `+inf` autograd nodes), and runs a
      detached `torch.no_grad()` audit call with `zero_infinity=False` to count `nonfinite_pos_count` /
      `zeroed_pos_count` honestly.
    - Verified blank negatives (`len(target) == 0`, `valid_T > 0`): valid-frame mean blank NLL
      `-sum(logP_blank_valid) / valid_T`, multiplied by `blank_nll_weight` before batch averaging.
    """
    t_max, batch_size, num_classes = logits.shape
    device = logits.device
    in_lens = _validate_input_lengths(input_lengths, t_max, batch_size).to(device=device)

    if len(targets_list) != batch_size:
        raise ValueError(f"targets_list length {len(targets_list)} != batch_size {batch_size}")

    folded, remap = _fold_logits_consistent(logits, char_to_id, drop_aliases=True)
    log_probs = folded.log_softmax(dim=-1)  # [T, B, C_eff], finite everywhere

    pos_indices: list[int] = []
    neg_indices: list[int] = []
    pos_flat_targets: list[int] = []
    pos_tgt_lens: list[int] = []
    infeasible_pos_count = 0

    for b, tgt in enumerate(targets_list):
        vt = int(in_lens[b].item())
        if len(tgt) == 0:
            neg_indices.append(b)
        else:
            mapped_tgt: list[int] = []
            for tid in tgt:
                if tid <= 0 or tid >= num_classes:
                    raise ValueError(f"Sample {b} has invalid target class id {tid} (num_classes={num_classes})")
                if remap is not None:
                    if tid not in remap:
                        raise ValueError(
                            f"Sample {b} contains uncanonicalized alias id {tid}; canonicalize fullwidth parentheses first"
                        )
                    mapped_tgt.append(remap[tid])
                else:
                    mapped_tgt.append(int(tid))
            mctc = len(mapped_tgt) + sum(1 for a, c in zip(mapped_tgt, mapped_tgt[1:]) if a == c)
            if vt < mctc:
                infeasible_pos_count += 1
            pos_indices.append(b)
            pos_flat_targets.extend(mapped_tgt)
            pos_tgt_lens.append(len(mapped_tgt))

    if infeasible_pos_count > 0 and strict_finite and not zero_infinity:
        raise ValueError(
            f"Structurally infeasible CTC alignment in batch: {infeasible_pos_count} positive sample(s) have valid_T < min_ctc_steps"
        )

    zero_scalar = log_probs[0, 0, 0] * 0.0  # guaranteed finite, connected to graph

    per_sample_losses: list[torch.Tensor] = []
    pos_loss_mean_val = 0.0
    neg_loss_mean_val = 0.0
    nonfinite_pos_count = 0
    zeroed_pos_count = 0
    pos_valid_frames = 0
    neg_valid_frames = 0

    if pos_indices:
        idx_t = torch.tensor(pos_indices, dtype=torch.long, device=device)
        lp_pos = log_probs[:, idx_t, :]
        il_pos = in_lens[idx_t]
        pos_valid_frames = int(il_pos.sum().item())
        tg_pos = torch.tensor(pos_flat_targets, dtype=torch.long, device=device)
        tl_pos = torch.tensor(pos_tgt_lens, dtype=torch.long, device=device)

        if zero_infinity:
            # Detached audit call measures actual non-finite / zeroed positive losses honestly
            with torch.no_grad():
                audit_ctc = F.ctc_loss(lp_pos.detach(), tg_pos, il_pos, tl_pos, blank=0, reduction="none", zero_infinity=False)
                nonfinite_pos_count = int((~torch.isfinite(audit_ctc)).sum().item())
                zeroed_pos_count = nonfinite_pos_count
            # Differentiable train loss uses native PyTorch zero_infinity=True (safe finite gradients!)
            raw_ctc = F.ctc_loss(lp_pos, tg_pos, il_pos, tl_pos, blank=0, reduction="none", zero_infinity=True)
        else:
            raw_ctc = F.ctc_loss(lp_pos, tg_pos, il_pos, tl_pos, blank=0, reduction="none", zero_infinity=False)
            nonfinite_pos_count = int((~torch.isfinite(raw_ctc)).sum().item())
            if nonfinite_pos_count > 0 and strict_finite:
                raise RuntimeError(
                    f"Non-finite positive CTC loss on {nonfinite_pos_count}/{len(pos_indices)} sample(s) "
                    f"(infeasible={infeasible_pos_count})"
                )

        norm_ctc = raw_ctc / tl_pos.to(dtype=raw_ctc.dtype).clamp_min(1.0)
        pos_loss_mean_val = float(norm_ctc.detach().mean().item())
        per_sample_losses.append(norm_ctc)

    if neg_indices:
        neg_losses: list[torch.Tensor] = []
        for b in neg_indices:
            vt = int(in_lens[b].item())
            neg_valid_frames += vt
            nll = -log_probs[:vt, b, 0].mean() * float(blank_nll_weight)
            neg_losses.append(nll)
        neg_vec = torch.stack(neg_losses, dim=0)
        neg_loss_mean_val = float(neg_vec.detach().mean().item())
        per_sample_losses.append(neg_vec)

    total_sup = torch.cat(per_sample_losses, dim=0).mean() if per_sample_losses else zero_scalar
    if strict_finite and not torch.isfinite(total_sup).item():
        raise RuntimeError(f"Non-finite supervised loss: {total_sup.item()}")

    stats = {
        "pos_count": len(pos_indices),
        "neg_count": len(neg_indices),
        "pos_valid_frames": pos_valid_frames,
        "neg_valid_frames": neg_valid_frames,
        "pos_ctc_mean": pos_loss_mean_val,
        "neg_blank_nll_mean": neg_loss_mean_val,
        "infeasible_pos_count": infeasible_pos_count,
        "nonfinite_pos_count": nonfinite_pos_count,
        "zeroed_pos_count": zeroed_pos_count,
    }
    return total_sup, stats


def compute_masked_canonical_teacher_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor | None,
    input_lengths: torch.Tensor,
    kl_mask: torch.Tensor,
    student_char_to_id: dict[str, int],
    teacher_char_to_id: dict[str, int] | None = None,
    *,
    temperature: float = 2.0,
    strict_finite: bool = True,
    max_teacher_blank_prob: float | None = None,
    teacher_exact_targets: list[list[int]] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Masked full-softmax teacher KL with temperature-time alias pooling, append-only teacher prefix validation,
    and optional selective gates (`teacher_exact_targets` for teacher_pred == y_true and `max_teacher_blank_prob`
    for frame-level P_teacher(blank) < threshold)."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    device = student_logits.device
    t_max, batch_size, s_classes = student_logits.shape
    in_lens = _validate_input_lengths(input_lengths, t_max, batch_size).to(device=device)
    mask_b = kl_mask.to(device=device, dtype=torch.bool)
    if mask_b.shape != (batch_size,):
        raise ValueError(f"kl_mask shape {tuple(mask_b.shape)} != ({batch_size},)")

    zero_scalar = student_logits[0, 0, 0].float() * 0.0
    if teacher_logits is None or not bool(mask_b.any().item()):
        return zero_scalar, {"kl_sample_count": 0, "kl_valid_frames": 0, "kl_value": 0.0}

    t_classes = teacher_logits.shape[-1]
    if t_classes > s_classes:
        raise ValueError(f"teacher classes ({t_classes}) > student classes ({s_classes})")
    if teacher_logits.shape[:2] != (t_max, batch_size):
        raise ValueError(f"teacher_logits shape {tuple(teacher_logits.shape)} incompatible with student {tuple(student_logits.shape)}")

    t_map = teacher_char_to_id if teacher_char_to_id is not None else student_char_to_id
    if len(t_map) + 1 != t_classes:
        raise ValueError(f"teacher_char_to_id size+1 ({len(t_map)+1}) != teacher_logits classes ({t_classes})")
    if len(student_char_to_id) + 1 != s_classes:
        raise ValueError(f"student_char_to_id size+1 ({len(student_char_to_id)+1}) != student_logits classes ({s_classes})")
    # Validate append-only ID-preserving teacher prefix!
    for ch, tid in t_map.items():
        if student_char_to_id.get(ch) != tid:
            raise ValueError(
                f"Teacher vocab is not an append-only prefix of student vocab: char {ch!r} has teacher id={tid}, student id={student_char_to_id.get(ch)}"
            )

    s_folded, s_remap = _fold_logits_consistent(student_logits.float() / float(temperature), student_char_to_id, drop_aliases=True)
    t_folded, t_remap = _fold_logits_consistent(teacher_logits.detach().float() / float(temperature), t_map, drop_aliases=True)

    # Fail-closed if appending a missing wide/ASCII parenthesis counterpart altered canonical column prefix alignment
    t_kept_raw = list(range(t_classes)) if t_remap is None else [i for i in range(t_classes) if i in t_remap]
    s_kept_raw = list(range(s_classes)) if s_remap is None else [i for i in range(s_classes) if i in s_remap]
    if s_kept_raw[: len(t_kept_raw)] != t_kept_raw:
        raise ValueError(
            "Canonical parenthesis folding changed teacher->student column prefix alignment "
            "(e.g. student appended a missing ASCII/wide parenthesis counterpart); refusing misaligned teacher KL"
        )

    # Optional sample-level exact-match gate: only apply KL when teacher greedy decode == y_true
    if teacher_exact_targets is not None:
        t_raw_folded, t_raw_remap = _fold_logits_consistent(teacher_logits.detach().float(), t_map, drop_aliases=True)
        t_arg = t_raw_folded.argmax(dim=-1)  # [T, B]
        exact_mask = torch.zeros_like(mask_b)
        for b in range(batch_size):
            if not bool(mask_b[b].item()):
                continue
            tgt = teacher_exact_targets[b]
            if not tgt:
                continue
            vt = int(in_lens[b].item())
            seq = t_arg[:vt, b].tolist()
            pred_ids: list[int] = []
            prev = 0
            for cid in seq:
                if cid != 0 and cid != prev:
                    pred_ids.append(cid)
                prev = cid
            tgt_mapped = [t_raw_remap[tid] for tid in tgt] if t_raw_remap is not None else tgt
            if pred_ids == tgt_mapped:
                exact_mask[b] = True
        mask_b = exact_mask
        if not bool(mask_b.any().item()):
            return zero_scalar, {"kl_sample_count": 0, "kl_valid_frames": 0, "kl_value": 0.0}

    s_logp = s_folded.log_softmax(dim=-1)
    t_prob = t_folded.softmax(dim=-1)
    if t_prob.shape[-1] < s_logp.shape[-1]:
        pad_c = s_logp.shape[-1] - t_prob.shape[-1]
        t_prob = torch.cat([t_prob, torch.zeros((t_max, batch_size, pad_c), dtype=t_prob.dtype, device=device)], dim=-1)
    elif t_prob.shape[-1] != s_logp.shape[-1]:
        raise ValueError(f"Canonical teacher classes ({t_prob.shape[-1]}) != student classes ({s_logp.shape[-1]})")

    kl_per_frame = F.kl_div(s_logp, t_prob, reduction="none").sum(dim=-1) * (float(temperature) ** 2)
    valid_t = torch.arange(t_max, device=device)[:, None] < in_lens[None, :]
    valid_mask = valid_t & mask_b[None, :]
    if max_teacher_blank_prob is not None and float(max_teacher_blank_prob) < 1.0:
        # Frame-level gate on raw (T=1) teacher blank probability: P_teacher(blank) < max_teacher_blank_prob
        t_blank_p = teacher_logits.detach().float().softmax(dim=-1)[..., 0]
        valid_mask = valid_mask & (t_blank_p < float(max_teacher_blank_prob))
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        return zero_scalar, {"kl_sample_count": int(mask_b.sum().item()), "kl_valid_frames": 0, "kl_value": 0.0}

    kl_loss = kl_per_frame[valid_mask].mean()
    if strict_finite and not torch.isfinite(kl_loss).item():
        raise RuntimeError(f"Non-finite teacher KL loss: {kl_loss.item()}")
    return kl_loss, {
        "kl_sample_count": int(mask_b.sum().item()),
        "kl_valid_frames": n_valid,
        "kl_value": float(kl_loss.detach().item()),
    }
