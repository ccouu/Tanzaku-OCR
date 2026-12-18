"""Unified parameter-controlled CTC trainer using Strategy pattern & src/recognition core.

Single authoritative update loop supporting:
- Legacy V68-V75 full/frozen-module fine-tuning (`v72_arm_a`, `v72_arm_b`, `v73`)
- Row-only Stage A (`row_policy="new_rows_only"` via `ExtendedCTCHead` or `"selected_rows"` via `SelectedCTCRows`)
- Full-weight / BN-frozen Stage B (`row_policy="all"`, `two_stage_b2_full`)
- Canonical FP32 positive CTC + valid-frame blank NLL + masked full-softmax canonical teacher KL
- Single `FrozenAwareEMA` with RAW+EMA invariant verification before every checkpoint save
- Central manifest preflight, content-hashed `config_signature`, and exact full-state resume
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

from src.recognition.bn_calibration import (
    audit_live_bn_buffers,
    freeze_all_bn_eval,
    snapshot_bn_buffers,
)
from src.recognition.checkpointing import load_checkpoint, resolve_checkpoint_state, save_atomic_with_sha256, sha256_file
from src.recognition.preprocessing import normalize_crop_tensor
from src.recognition.data import IMAGENET_MEAN, IMAGENET_STD, decode
from src.recognition.ema import FrozenAwareEMA, export_canonical_model_state
from src.recognition.losses import compute_masked_canonical_teacher_kl, compute_mixed_ctc_and_blank_nll
from src.recognition.manifest_schema import (
    compute_manifest_content_hash,
    load_manifest_records,
    model_output_frames,
    validate_manifest_preflight,
)
from src.recognition.model import ARCH_SPECS, MenuRecognizer
from src.recognition.optimization import (
    build_parameter_controlled_optimizer,
    cosine_warmup_lr_scale,
    snapshot_frozen_params,
)
from src.recognition.new_char_gate import (
    assert_stage_a_excludes_pending_real_crops,
    build_stage_a_receipt,
    build_stage_b_receipt,
    load_and_verify_ledger,
    verify_stage_a_receipt,
)
from src.recognition.partial_classifier import SelectedCTCRows
from src.recognition.strategies import (
    BatchSamplingStrategy,
    BucketEpochBatchStrategy,
    FixedPlanBatchStrategy,
    TrainConfig,
    audit_epoch_coverage,
    preset_module_policy,
)
from src.recognition.vocabulary import ExtendedCTCHead, split_existing_classifier


def _load_crop_rgb_f32(img_path: Path, r: dict[str, Any]) -> np.ndarray:
    """Load RGB crop as float32 [0, 1], optionally applying virtual horizontal slice `[crop_x0, crop_x1]`
    and edge-padding to the record's target bucket width for uniform bucketed batching."""
    with Image.open(img_path) as im:
        im_rgb = im.convert("RGB")
        if r.get("crop_x1") is not None:
            if im_rgb.height != 64:
                nw = max(8, int(round(im_rgb.width * 64.0 / im_rgb.height)))
                im_rgb = im_rgb.resize((nw, 64), Image.BILINEAR)
            cx0 = max(0, int(r.get("crop_x0", 0)))
            cx1 = min(im_rgb.width, int(r["crop_x1"]))
            if cx1 > cx0 + 4:
                im_rgb = im_rgb.crop((cx0, 0, cx1, im_rgb.height))
            arr = np.asarray(im_rgb, dtype=np.float32) / 255.0
            target_w = int(r.get("bucket") or r.get("physical_width") or arr.shape[1])
            if arr.shape[1] < target_w:
                pad = np.repeat(arr[:, -1:, :], target_w - arr.shape[1], axis=1)
                arr = np.concatenate([arr, pad], axis=1)
            elif arr.shape[1] > target_w:
                arr = arr[:, :target_w, :]
            return arr
        return np.asarray(im_rgb, dtype=np.float32) / 255.0


def _resolve_record_image(base_dir: Path, images_dir: Path, image_rel: str) -> Path:
    p = Path(image_rel)
    if p.is_absolute():
        return p
    cand = images_dir / p
    if cand.is_file():
        return cand
    alt = base_dir / p
    if alt.is_file():
        return alt
    return cand



def _apply_online_aug(raw_chw: torch.Tensor, aug_mode: str, valid_width: int | None = None) -> torch.Tensor:
    """Online augmentation for real menu crops.

    `mild` / `very_mild`: fast geometry-preserving photometric jitter.
    `heavy_real`: spatial + structural augmentation that survives `per_crop_std` normalization:
      - Mild random affine (rotation +/-2.5 deg, shear +/-0.06, scale 0.93-1.05, y-shift +/-4%)
      - Random downsize->upsize camera blur (0.50-0.82x)
      - Random Cutout / Erasing (1-3 small 5-13px patches filled with local mean)
      - Non-linear gamma (0.65-1.55) + uneven lighting gradient + channel tint + noise
    """
    if aug_mode not in ("mild", "very_mild", "heavy_real"):
        return raw_chw
    x = raw_chw.clone()
    C, H, W = x.shape
    vw = min(W, int(valid_width)) if (valid_width is not None and valid_width > 0) else W
    if aug_mode == "heavy_real":
        xv = x[:, :, :vw]  # (3, H, vw)
        # 1. Mild random affine (rotation, shear, scale, y-shift) strictly inside valid_width
        if vw >= 24 and random.random() < 0.70:
            ang = math.radians(random.uniform(-2.5, 2.5))
            shear = random.uniform(-0.06, 0.06)
            sx = random.uniform(0.93, 1.05)
            sy = random.uniform(0.93, 1.05)
            ty = random.uniform(-0.06, 0.06)
            ca, sa = math.cos(ang), math.sin(ang)
            theta = torch.tensor(
                [[[ca / sx, (-sa + shear) / sy, 0.0], [sa / sx, ca / sy, ty]]],
                dtype=torch.float32,
            )
            grid = torch.nn.functional.affine_grid(theta, (1, C, H, vw), align_corners=False)
            xv = torch.nn.functional.grid_sample(
                xv.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=False
            ).squeeze(0)
        # 2. Random downsize->upsize camera blur (survives per_crop_std!)
        if vw >= 16 and random.random() < 0.60:
            sc = random.uniform(0.50, 0.82)
            dh = max(12, int(round(H * sc)))
            dw = max(8, int(round(vw * sc)))
            xv = torch.nn.functional.interpolate(
                xv.unsqueeze(0), size=(dh, dw), mode="area"
            )
            xv = torch.nn.functional.interpolate(
                xv, size=(H, vw), mode="bilinear", align_corners=False
            ).squeeze(0)
        # 3. Non-linear gamma + uneven lighting gradient + channel tint + sensor noise
        if random.random() < 0.65:
            gamma = random.uniform(0.65, 1.55)
            xv = xv.clamp(1e-4, 1.0).pow(gamma)
        if random.random() < 0.55:
            gx = torch.linspace(random.uniform(-0.12, 0.08), random.uniform(-0.08, 0.12), vw).view(1, 1, vw)
            gy = torch.linspace(random.uniform(-0.10, 0.06), random.uniform(-0.06, 0.10), H).view(1, H, 1)
            xv = xv + gx + gy
        if random.random() < 0.45:
            tint = torch.tensor([random.uniform(0.90, 1.10) for _ in range(3)], dtype=torch.float32).view(3, 1, 1)
            xv = xv * tint
        if random.random() < 0.55:
            xv = xv + torch.randn_like(xv) * random.uniform(0.008, 0.035)
        # 4. Random Cutout / Erasing (1-3 small patches filled with local crop mean)
        if vw >= 28 and random.random() < 0.55:
            fill_val = xv.mean(dim=(1, 2), keepdim=True)
            n_holes = random.randint(1, 3)
            for _ in range(n_holes):
                hh = random.randint(5, 13)
                ww = random.randint(5, min(14, max(6, vw // 6)))
                y0 = random.randint(0, max(0, H - hh))
                x0 = random.randint(0, max(0, vw - ww))
                xv[:, y0 : y0 + hh, x0 : x0 + ww] = fill_val
        x[:, :, :vw] = xv.clamp(0.0, 1.0)
        if vw < W:
            x[:, :, vw:] = x[:, :, vw - 1 : vw]
        return x
    if aug_mode == "mild":
        # Brightness / contrast / gamma / mild Gaussian noise / mild channel tint
        c_scale = random.uniform(0.82, 1.18)
        b_shift = random.uniform(-0.08, 0.08)
        x = (x - 0.5) * c_scale + 0.5 + b_shift
        if random.random() < 0.4:
            gamma = random.uniform(0.85, 1.18)
            x = x.clamp(1e-4, 1.0).pow(gamma)
        if random.random() < 0.35:
            sigma = random.uniform(0.005, 0.025)
            x = x + torch.randn_like(x) * sigma
        if random.random() < 0.3:
            tint = torch.tensor(
                [random.uniform(0.94, 1.06) for _ in range(3)],
                dtype=torch.float32,
            ).view(3, 1, 1)
            x = x * tint
    else:
        # very_mild (for handwritten crops): preserve delicate ink strokes
        c_scale = random.uniform(0.92, 1.08)
        b_shift = random.uniform(-0.04, 0.04)
        x = (x - 0.5) * c_scale + 0.5 + b_shift
        if random.random() < 0.25:
            sigma = random.uniform(0.003, 0.012)
            x = x + torch.randn_like(x) * sigma
    return x.clamp(0.0, 1.0)


class RenderedLineDataset(Dataset):
    """Dataset reading schema-v1 or adapted legacy manifests (positives + verified blank negatives)."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        images_dir: Path,
        char_to_id: dict[str, int],
        *,
        base_dir: Path | None = None,
        width_stride: int = 4,
        input_norm_mode: str = "imagenet",
        input_norm_std_floor: float = 1e-3,
        input_norm_valid_only: bool = False,
        teacher_input_norm_mode: str | None = None,
        in_channels: int = 3,
        mask_dropout_prob: float = 0.20,
        aux_spatial_head: bool = False,
    ):
        self.records = records
        self.images_dir = Path(images_dir)
        self.base_dir = Path(base_dir) if base_dir is not None else self.images_dir.parent
        self.char_to_id = char_to_id
        self.width_stride = int(width_stride)
        self.input_norm_mode = str(input_norm_mode)
        self.input_norm_std_floor = float(input_norm_std_floor)
        self.input_norm_valid_only = bool(input_norm_valid_only)
        self.teacher_input_norm_mode = str(teacher_input_norm_mode) if teacher_input_norm_mode else self.input_norm_mode
        self.in_channels = int(in_channels)
        self.mask_dropout_prob = float(mask_dropout_prob)
        self.aux_spatial_head = bool(aux_spatial_head)
        self.mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.records[idx]
        img_path = _resolve_record_image(self.base_dir, self.images_dir, str(r["image_rel"]))
        arr = _load_crop_rgb_f32(img_path, r)
        raw_chw = torch.from_numpy(arr).permute(2, 0, 1)
        is_neg = bool(r.get("is_negative", False))
        valid_width = min(int(r.get("valid_width") or arr.shape[1]), arr.shape[1])
        aug_mode = str(r.get("aug_mode") or "none")
        if not is_neg and aug_mode in ("mild", "very_mild", "heavy_real"):
            raw_chw = _apply_online_aug(raw_chw, aug_mode, valid_width=valid_width)
        img = normalize_crop_tensor(
            raw_chw,
            self.input_norm_mode,
            mean=self.mean,
            std=self.std,
            std_floor=self.input_norm_std_floor,
            valid_width=valid_width if self.input_norm_valid_only else None,
        )
        if self.in_channels == 4:
            H_i, W_i = img.shape[-2], img.shape[-1]
            m_rel = r.get("mask_rel")
            m_ch = None
            if m_rel and not is_neg and (self.mask_dropout_prob <= 0.0 or random.random() >= self.mask_dropout_prob):
                mp = _resolve_record_image(self.base_dir, self.images_dir, str(m_rel))
                if mp.is_file():
                    with Image.open(mp) as mim:
                        if mim.size != (W_i, H_i):
                            mim = mim.resize((W_i, H_i), Image.BILINEAR)
                        m_arr = np.asarray(mim.convert("L"), dtype=np.float32) / 255.0
                    m_ch = torch.from_numpy(m_arr).unsqueeze(0)
            if m_ch is None:
                m_ch = torch.zeros((1, H_i, W_i), dtype=torch.float32)
                m_ch[:, :, : min(valid_width, W_i)] = 1.0
            else:
                if valid_width < W_i:
                    m_ch[:, :, valid_width:] = 0.0
            img = torch.cat((img, m_ch), dim=0)
        text = "" if is_neg else str(r["canonical_text"])
        target_ids = [] if is_neg else [int(self.char_to_id[c]) for c in text]
        out = {
            "image": img,
            "target_ids": target_ids,
            "orientation": float(r.get("orientation_flag", 0)),
            "valid_width": valid_width,
            "input_length": model_output_frames(valid_width, self.width_stride),
            "text": text,
            "kl_mask": bool(r.get("kl_mask", False)) and not is_neg,
            "is_negative": is_neg,
            "record_id": str(r.get("record_id", idx)),
            "stream": str(r.get("stream", "unknown")),
        }
        if self.teacher_input_norm_mode != self.input_norm_mode:
            out["teacher_image"] = normalize_crop_tensor(
                raw_chw,
                self.teacher_input_norm_mode,
                mean=self.mean,
                std=self.std,
                std_floor=self.input_norm_std_floor,
                valid_width=valid_width if self.input_norm_valid_only else None,
            )
        if self.aux_spatial_head:
            H_i, W_i = img.shape[-2], img.shape[-1]
            am_rel = r.get("aux_mask_rel")
            am_t = torch.zeros((H_i, W_i), dtype=torch.uint8)
            has_am = False
            if am_rel and not is_neg:
                amp = _resolve_record_image(self.base_dir, self.images_dir, str(am_rel))
                if amp.is_file():
                    with Image.open(amp) as aim:
                        if aim.size != (W_i, H_i):
                            aim = aim.resize((W_i, H_i), Image.NEAREST)
                        am_arr = np.asarray(aim.convert("L"), dtype=np.uint8)
                    am_t = torch.from_numpy(am_arr)
                    if valid_width < W_i:
                        am_t[:, valid_width:] = 0
                    has_am = True
            out["aux_mask"] = am_t
            out["has_aux_mask"] = has_am
        return out


def _collate_unified(samples: list[dict[str, Any]]) -> dict[str, Any]:
    max_w = max(s["image"].shape[-1] for s in samples)
    images = []
    t_images = []
    has_t = "teacher_image" in samples[0]
    has_am = "aux_mask" in samples[0]
    aux_masks = []
    for s in samples:
        im = s["image"]
        if im.shape[-1] < max_w:
            im = torch.cat((im, im[:, :, -1:].expand(-1, -1, max_w - im.shape[-1])), dim=2)
        images.append(im)
        if has_t:
            tim = s["teacher_image"]
            if tim.shape[-1] < max_w:
                tim = torch.cat((tim, tim[:, :, -1:].expand(-1, -1, max_w - tim.shape[-1])), dim=2)
            t_images.append(tim)
        if has_am:
            am = s["aux_mask"]
            if am.shape[-1] < max_w:
                pad_am = torch.zeros((am.shape[0], max_w - am.shape[-1]), dtype=am.dtype)
                am = torch.cat((am, pad_am), dim=1)
            aux_masks.append(am)
    batch = {
        "images": torch.stack(images, dim=0),
        "targets_list": [s["target_ids"] for s in samples],
        "orientation": torch.tensor([s["orientation"] for s in samples], dtype=torch.float32),
        "valid_widths": torch.tensor([s["valid_width"] for s in samples], dtype=torch.long),
        "input_lengths": torch.tensor([s["input_length"] for s in samples], dtype=torch.long),
        "texts": [s["text"] for s in samples],
        "kl_mask": torch.tensor([s["kl_mask"] for s in samples], dtype=torch.bool),
        "is_negative": [s["is_negative"] for s in samples],
        "record_ids": [s["record_id"] for s in samples],
        "streams": [s["stream"] for s in samples],
    }
    if has_t:
        batch["teacher_images"] = torch.stack(t_images, dim=0)
    if has_am:
        batch["aux_masks"] = torch.stack(aux_masks, dim=0)
        batch["has_aux_mask"] = torch.tensor([s["has_aux_mask"] for s in samples], dtype=torch.bool)
    return batch


class _SkipFirstBatchesSampler(Sampler[list[int]]):
    """Skips the first `skip_batches` batches of an underlying batch sampler on resume."""

    def __init__(self, inner: Sampler[list[int]], skip_batches: int):
        self.inner = inner
        self.skip_batches = max(0, int(skip_batches))

    def __iter__(self):
        it = iter(self.inner)
        for _ in range(self.skip_batches):
            next(it, None)
        yield from it

    def __len__(self) -> int:
        return max(0, len(self.inner) - self.skip_batches)


def _update_ema(
    ema_state: dict[str, torch.Tensor],
    model: nn.Module,
    decay: float,
    trainable_param_names: set[str],
) -> None:
    """Backwards-compatible EMA step delegating directly to FrozenAwareEMA (no duplicate arithmetic loop)."""
    helper = FrozenAwareEMA(model, decay=decay, trainable_param_names=trainable_param_names)
    helper.shadow = ema_state
    helper.update(model)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _capture_rng_state() -> dict[str, Any]:
    algo, keys, pos, has_gauss, cached = np.random.get_state()
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": (algo, keys.tolist(), pos, has_gauss, cached),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _config_signature(
    config: TrainConfig,
    *,
    source_sha256: str,
    resolved_source_key: str,
    manifest_content_hash: str,
    vocab_sha256: str,
    teacher_sha256: str | None,
    resolved_teacher_key: str | None,
    teacher_vocab_sha256: str | None,
    plan_content_hash: str | None,
    batch_strategy_name: str,
    sampler_plan_hash: str,
    num_records: int,
) -> str:
    payload = {
        "stage_name": config.stage_name,
        "source_sha256": source_sha256,
        "resolved_source_key": resolved_source_key,
        "manifest_content_hash": manifest_content_hash,
        "vocab_sha256": vocab_sha256,
        "teacher_sha256": teacher_sha256,
        "resolved_teacher_key": resolved_teacher_key,
        "teacher_vocab_sha256": teacher_vocab_sha256,
        "plan_content_hash": plan_content_hash,
        "batch_strategy_name": batch_strategy_name,
        "sampler_plan_hash": sampler_plan_hash,
        "num_records": num_records,
        "arch_name": config.arch_name,
        "height_pool": config.height_pool,
        "stage_strides": [list(s) for s in config.stage_strides],
        "expected_h": config.expected_h,
        "bilstm_layers": config.bilstm_layers,
        "temporal": config.temporal,
        "orientation": config.orientation,
        "temporal_norm": config.temporal_norm,
        "use_bilstm": config.use_bilstm,
        "width_stride": config.width_stride,
        "use_bf16": bool(config.use_bf16),
        "row_policy": config.row_policy,
        "selected_row_ids": list(config.selected_row_ids),
        "new_row_init": config.new_row_init,
        "new_row_blank_margin": config.new_row_blank_margin,
        "frozen_modules": list(config.frozen_modules),
        "freeze_bn_affine": config.freeze_bn_affine,
        "freeze_bn_buffers": config.freeze_bn_buffers,
        "unfreeze_bn_after_epoch": config.unfreeze_bn_after_epoch,
        "module_lrs": dict(sorted(config.module_lrs.items())),
        "default_lr": config.default_lr,
        "weight_decay": config.weight_decay,
        "weight_decay_policy": config.weight_decay_policy,
        "grad_clip_norm": config.grad_clip_norm,
        "blank_nll_weight": config.blank_nll_weight,
        "teacher_kl_weight": config.teacher_kl_weight,
        "teacher_kl_temperature": config.teacher_kl_temperature,
        "ctc_zero_infinity": config.ctc_zero_infinity,
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "warmup_steps": config.warmup_steps,
        "min_lr_ratio": config.min_lr_ratio,
        "ema_decay": config.ema_decay,
        "seed": config.seed,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _hash_sampler_schedule(sampler: Sampler[list[int]], batch_strategy: BatchSamplingStrategy, epochs: int) -> str:
    h = hashlib.sha256()
    for ep in range(1, epochs + 1):
        batch_strategy.on_epoch_start(sampler, ep)
        h.update(f"ep:{ep}\n".encode("utf-8"))
        for b in sampler:
            h.update((",".join(str(int(i)) for i in b) + "\n").encode("utf-8"))
    return h.hexdigest()


def _build_recognizer(num_classes: int, config: TrainConfig) -> MenuRecognizer:
    return MenuRecognizer(
        classes=num_classes,
        pretrained=False,
        temporal=config.temporal,
        orientation=config.orientation,
        temporal_norm=config.temporal_norm,
        use_bilstm=config.use_bilstm,
        height_pool=config.height_pool,
        stage_strides=config.stage_strides,
        expected_h=config.expected_h,
        bilstm_layers=config.bilstm_layers,
        sequence_head=config.sequence_head,
        conformer_layers=config.conformer_layers,
        conformer_heads=config.conformer_heads,
        conformer_ffn_mult=config.conformer_ffn_mult,
        conformer_conv_kernel=config.conformer_conv_kernel,
        conformer_dropout=config.conformer_dropout,
        conformer_alibi_x=config.conformer_alibi_x,
        column_attention=config.column_attention,
        backbone=config.backbone,
        drop_path_rate=config.drop_path_rate,
        in_channels=config.in_channels,
        aux_spatial_head=config.aux_spatial_head,
        aux_spatial_gate=config.aux_spatial_gate,
        self_cond_refiner=config.self_cond_refiner,
    )


def _compute_aux_spatial_loss(
    aux_logits: torch.Tensor | None,
    aux_masks: torch.Tensor | None,
    has_aux_mask: torch.Tensor | None,
    valid_widths: torch.Tensor,
) -> torch.Tensor:
    """2-ch BCE + Dice loss for crop-level AuxSpatialStrokeHead (ch0=target stroke, ch1=foreign/distractor)."""
    if aux_logits is None or aux_masks is None or has_aux_mask is None:
        return torch.zeros((), dtype=torch.float32, device=valid_widths.device)
    sel = has_aux_mask.bool()
    if not bool(sel.any().item()):
        return aux_logits.sum() * 0.0
    lg = aux_logits[sel].float()  # [Bs, 2, 16, W/2]
    am = aux_masks[sel]           # [Bs, 64, W]
    vws = valid_widths[sel]       # [Bs]
    Bs, _, Hs, Ws = lg.shape
    gt_fg = (am == 1).float().unsqueeze(1)
    gt_bg = (am == 2).float().unsqueeze(1)
    # Max-pool from (64, W) -> (16, W/2) so thin 1-2px strokes never vanish
    gt_fg_s = torch.nn.functional.max_pool2d(gt_fg, kernel_size=(4, 2), stride=(4, 2))[:, :, :Hs, :Ws]
    gt_bg_s = torch.nn.functional.max_pool2d(gt_bg, kernel_size=(4, 2), stride=(4, 2))[:, :, :Hs, :Ws]
    gt_2ch = torch.cat((gt_fg_s, gt_bg_s), dim=1)  # [Bs, 2, Hs, Ws]
    # Valid spatial mask (zero out right-padded tail)
    vw_s = torch.clamp((vws + 1) // 2, min=1, max=Ws)
    w_mask = (torch.arange(Ws, device=lg.device)[None, :] < vw_s[:, None]).float()[:, None, None, :]  # [Bs, 1, 1, Ws]
    pos_w = torch.tensor([3.0, 4.0], device=lg.device, dtype=torch.float32).view(1, 2, 1, 1)
    bce_raw = torch.nn.functional.binary_cross_entropy_with_logits(lg, gt_2ch, pos_weight=pos_w, reduction="none")
    bce = (bce_raw * w_mask).sum() / torch.clamp(w_mask.sum() * 2.0 * Hs, min=1.0)
    probs = torch.sigmoid(lg) * w_mask
    gt_m = gt_2ch * w_mask
    inter = (probs * gt_m).sum(dim=(0, 2, 3))
    denom = probs.sum(dim=(0, 2, 3)) + gt_m.sum(dim=(0, 2, 3)) + 1.0
    dice = (1.0 - (2.0 * inter + 1.0) / denom).mean()
    return 0.5 * bce + 0.5 * dice


def _maybe_expand_stem_state(
    source_state: dict[str, torch.Tensor],
    model: MenuRecognizer,
) -> dict[str, torch.Tensor]:
    """Zero-init 4th input channel (M affinity) and/or fresh aux_spatial weights when warm-starting from a base checkpoint."""
    out_sd = dict(source_state)
    stem_key = "encoder.conv_stem.weight"
    if stem_key in out_sd and stem_key in model.state_dict():
        src_w = out_sd[stem_key]
        dst_w = model.state_dict()[stem_key]
        if src_w.ndim == 4 and dst_w.ndim == 4 and src_w.shape[1] == 3 and dst_w.shape[1] == 4:
            expanded = torch.zeros_like(dst_w, dtype=src_w.dtype, device=src_w.device)
            expanded[:, :3, :, :] = src_w
            out_sd[stem_key] = expanded
    for k, v in model.state_dict().items():
        if (k.startswith("aux_spatial.") or k == "spatial_gate_alpha" or k.startswith("sc_refiner.")) and k not in out_sd:
            out_sd[k] = v.detach().clone()
    return out_sd


def _configure_model_and_optimizer(
    config: TrainConfig,
    source_state: dict[str, torch.Tensor],
    target_num_classes: int,
    source_char_to_id: dict[str, int] | None,
    device: torch.device,
) -> tuple[MenuRecognizer, torch.optim.Optimizer, dict[str, Any], dict[str, tuple[slice, torch.Tensor]], bool]:
    """Build model, apply optional vocab/head expansion + row policy, and build optimizer cleanly."""
    src_num_classes = int(source_state["classifier.weight"].shape[0])
    uses_wrapper = False
    frozen_row_baselines: dict[str, tuple[slice, torch.Tensor]] = {}

    if config.row_policy == "new_rows_only":
        if src_num_classes < target_num_classes:
            model = _build_recognizer(src_num_classes, config)
            model.load_state_dict(source_state, strict=True)
            extra = target_num_classes - src_num_classes
            model.classifier = ExtendedCTCHead(
                model.classifier,
                extra,
                initialization=config.new_row_init,
                blank_margin=config.new_row_blank_margin,
            )
            old_out = src_num_classes
        elif src_num_classes == target_num_classes and source_char_to_id is not None:
            old_out = len(source_char_to_id) + 1
            if old_out >= target_num_classes:
                raise ValueError(
                    f"row_policy='new_rows_only' requires extra new rows (old_out={old_out}, target={target_num_classes})"
                )
            model = _build_recognizer(target_num_classes, config)
            model.load_state_dict(source_state, strict=True)
            model.classifier = split_existing_classifier(model.classifier, old_out)
        else:
            raise ValueError(
                f"row_policy='new_rows_only' requires source classes ({src_num_classes}) < target classes "
                f"({target_num_classes}) or explicit source_vocab_path"
            )
        uses_wrapper = True
        model.to(device)
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.classifier.new.parameters():
            p.requires_grad_(True)
        lr_cls = float(config.module_lrs.get("classifier", config.default_lr))
        if config.weight_decay_policy == "exclude_norm_bias":
            groups = [
                {"name": "classifier_new_decay", "role": "classifier", "group_name": "classifier_new_decay",
                 "params": [model.classifier.new.weight], "lr": lr_cls, "weight_decay": float(config.weight_decay)},
                {"name": "classifier_new_no_decay", "role": "classifier", "group_name": "classifier_new_no_decay",
                 "params": [model.classifier.new.bias], "lr": lr_cls, "weight_decay": 0.0},
            ]
        else:
            groups = [
                {"name": "classifier_new", "role": "classifier", "group_name": "classifier_new",
                 "params": list(model.classifier.new.parameters()), "lr": lr_cls, "weight_decay": float(config.weight_decay)},
            ]
        opt = torch.optim.AdamW(groups, weight_decay=float(config.weight_decay))
        opt_summary = {
            "row_policy": "new_rows_only",
            "old_out": old_out,
            "target_out": target_num_classes,
            "weight_decay_policy": config.weight_decay_policy,
            "trainable_tensors": sum(1 for p in model.parameters() if p.requires_grad),
            "frozen_tensors": sum(1 for p in model.parameters() if not p.requires_grad),
            "groups": [{"name": g["name"], "lr": g["lr"], "weight_decay": g["weight_decay"], "tensors": len(g["params"])} for g in groups],
        }
        frozen_row_baselines = {
            "classifier.weight": (slice(0, old_out), source_state["classifier.weight"][:old_out].detach().cpu().clone()),
            "classifier.bias": (slice(0, old_out), source_state["classifier.bias"][:old_out].detach().cpu().clone()),
        }
        return model, opt, opt_summary, frozen_row_baselines, uses_wrapper

    if config.row_policy == "selected_rows":
        if not config.selected_row_ids:
            raise ValueError("row_policy='selected_rows' requires non-empty selected_row_ids")
        if src_num_classes != target_num_classes:
            raise ValueError(
                f"row_policy='selected_rows' requires matching source ({src_num_classes}) and target ({target_num_classes}) classes"
            )
        model = _build_recognizer(target_num_classes, config)
        model.load_state_dict(source_state, strict=True)
        model.classifier = SelectedCTCRows(model.classifier, list(config.selected_row_ids))
        uses_wrapper = True
        model.to(device)
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.classifier.rows.parameters():
            p.requires_grad_(True)
        lr_cls = float(config.module_lrs.get("classifier", config.default_lr))
        if config.weight_decay_policy == "exclude_norm_bias":
            groups = [
                {"name": "classifier_rows_decay", "role": "classifier", "group_name": "classifier_rows_decay",
                 "params": [model.classifier.rows.weight], "lr": lr_cls, "weight_decay": float(config.weight_decay)},
                {"name": "classifier_rows_no_decay", "role": "classifier", "group_name": "classifier_rows_no_decay",
                 "params": [model.classifier.rows.bias], "lr": lr_cls, "weight_decay": 0.0},
            ]
        else:
            groups = [
                {"name": "classifier_rows", "role": "classifier", "group_name": "classifier_rows",
                 "params": list(model.classifier.rows.parameters()), "lr": lr_cls, "weight_decay": float(config.weight_decay)},
            ]
        opt = torch.optim.AdamW(groups, weight_decay=float(config.weight_decay))
        opt_summary = {
            "row_policy": "selected_rows",
            "selected_row_ids": list(config.selected_row_ids),
            "weight_decay_policy": config.weight_decay_policy,
            "trainable_tensors": sum(1 for p in model.parameters() if p.requires_grad),
            "frozen_tensors": sum(1 for p in model.parameters() if not p.requires_grad),
            "groups": [{"name": g["name"], "lr": g["lr"], "weight_decay": g["weight_decay"], "tensors": len(g["params"])} for g in groups],
        }
        return model, opt, opt_summary, frozen_row_baselines, uses_wrapper

    # row_policy == "all": standard full or module-frozen training (refuses direct head expansion bypassing Stage A)
    if src_num_classes < target_num_classes:
        if not config.allow_direct_head_expansion:
            raise ValueError(
                f"Direct all-weight head expansion ({src_num_classes} -> {target_num_classes}) with "
                "row_policy='all' is refused by the standing new-character curriculum gate. "
                "Run Stage A (row_policy='new_rows_only') first and publish a verified stage_a_receipt.json."
            )
        tmp = _build_recognizer(src_num_classes, config)
        tmp.load_state_dict(source_state, strict=True)
        tmp.classifier = ExtendedCTCHead(
            tmp.classifier,
            target_num_classes - src_num_classes,
            initialization=config.new_row_init,
            blank_margin=config.new_row_blank_margin,
        )
        fused = export_canonical_model_state(tmp)
        model = _build_recognizer(target_num_classes, config)
        model.load_state_dict(fused, strict=True)
    elif src_num_classes == target_num_classes:
        model = _build_recognizer(target_num_classes, config)
        st_load = _maybe_expand_stem_state(source_state, model)
        if getattr(model, "aux_spatial", None) is None:
            st_load = {k: v for k, v in st_load.items() if not k.startswith("aux_spatial.") and k != "spatial_gate_alpha"}
        model.load_state_dict(st_load, strict=True)
    else:
        raise ValueError(f"Source checkpoint classes ({src_num_classes}) > target classes ({target_num_classes})")

    model.to(device)
    opt, opt_summary = build_parameter_controlled_optimizer(
        model,
        module_lrs=config.module_lrs,
        frozen_modules=config.frozen_modules,
        freeze_bn_affine=config.freeze_bn_affine,
        weight_decay=config.weight_decay,
        default_lr=config.default_lr,
        weight_decay_policy=config.weight_decay_policy,
    )
    opt_summary["row_policy"] = "all"
    return model, opt, opt_summary, frozen_row_baselines, uses_wrapper


def _build_epoch_summary(epoch: int, global_step: int, acc: dict[str, Any]) -> dict[str, Any]:
    total_presented = acc["pos_samples"] + acc["neg_samples"]
    return {
        "epoch": epoch,
        "steps": acc["batches"],
        "global_step": global_step,
        "epoch_avg_loss": round(acc["loss_sum"] / max(1, acc["batches"]), 5),
        "pos_ctc_avg": round(acc["pos_ctc_sum"] / max(1, acc["batches"]), 5),
        "neg_blank_nll_avg": round(acc["neg_nll_sum"] / max(1, acc["batches"]), 5),
        "kl_avg": round(acc["kl_sum"] / max(1, acc["batches"]), 5),
        "pos_samples": acc["pos_samples"],
        "neg_samples": acc["neg_samples"],
        "actual_negative_fraction": round(acc["neg_samples"] / max(1, total_presented), 6),
        "kl_samples": acc["kl_samples"],
        "kl_valid_frames": acc["kl_valid_frames"],
        "infeasible_pos_count": acc["infeasible_pos_count"],
        "nonfinite_pos_count": acc["nonfinite_pos_count"],
        "zeroed_pos_count": acc["zeroed_pos_count"],
        "orientations": dict(acc["orientations"]),
        "stream_presentations": dict(sorted(acc["stream_presentations"].items())),
        "unique_chars_presented": len(acc["char_presentations"]),
    }


def _bn_frozen_for_epoch(config: TrainConfig, epoch: int) -> bool:
    """Return True if BN running buffers must remain frozen during `epoch` (1-indexed)."""
    if not config.freeze_bn_buffers:
        return False
    if config.unfreeze_bn_after_epoch is not None and epoch > int(config.unfreeze_bn_after_epoch):
        return False
    return True


def _apply_train_mode_policy(model: nn.Module, config: TrainConfig, epoch: int = 1) -> list[nn.Module]:
    """Single train-mode policy: classifier-only keeps backbone eval; reapplies frozen BN eval per epoch phase."""
    if config.bn_momentum is not None:
        mom = float(config.bn_momentum)
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.momentum = mom
    if config.row_policy in ("new_rows_only", "selected_rows"):
        model.eval()
        model.classifier.train()
    else:
        model.train()
    return freeze_all_bn_eval(model) if _bn_frozen_for_epoch(config, epoch) else []


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _eval_val_cer(
    model: nn.Module,
    ema: FrozenAwareEMA,
    val_manifest: Path,
    id_to_char: dict[int, str],
    config: TrainConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate EMA greedy CTC CER on a validation manifest."""
    val_records = [
        r for r in load_manifest_records(val_manifest)
        if not bool(r.get("is_negative", False)) and str(r.get("canonical_text", "")).strip()
    ]
    if not val_records:
        return {"val_cer": 0.0, "val_exact": 0.0, "val_samples": 0, "val_edits": 0, "val_chars": 0}

    ema_state = ema.export_canonical(model)
    num_classes = int(ema_state["classifier.weight"].shape[0])
    eval_model = _build_recognizer(num_classes, config).to(device).eval()
    eval_model.load_state_dict(ema_state, strict=True)

    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    images_dir = config.base_dir / "images"
    total_edits = 0
    total_chars = 0
    exact = 0
    bs = max(1, int(config.batch_size))
    with torch.inference_mode():
        for start in range(0, len(val_records), bs):
            batch_recs = val_records[start : start + bs]
            imgs = []
            max_w = 0
            valid_ws = []
            orients = []
            for rec in batch_recs:
                img_path = _resolve_record_image(config.base_dir, images_dir, str(rec["image_rel"]))
                arr = _load_crop_rgb_f32(img_path, rec)
                raw_chw = torch.from_numpy(arr).permute(2, 0, 1)
                vw = min(int(rec.get("valid_width") or raw_chw.shape[-1]), raw_chw.shape[-1])
                t_img = normalize_crop_tensor(
                    raw_chw,
                    config.input_norm_mode,
                    mean=mean,
                    std=std,
                    std_floor=config.input_norm_std_floor,
                    valid_width=vw if config.input_norm_valid_only else None,
                )
                if config.in_channels == 4:
                    H_i, W_i = t_img.shape[-2], t_img.shape[-1]
                    m_rel = rec.get("mask_rel")
                    m_ch = None
                    if m_rel:
                        mp = _resolve_record_image(config.base_dir, images_dir, str(m_rel))
                        if mp.is_file():
                            with Image.open(mp) as mim:
                                if mim.size != (W_i, H_i):
                                    mim = mim.resize((W_i, H_i), Image.BILINEAR)
                                m_arr = np.asarray(mim.convert("L"), dtype=np.float32) / 255.0
                            m_ch = torch.from_numpy(m_arr).unsqueeze(0)
                    if m_ch is None:
                        m_ch = torch.zeros((1, H_i, W_i), dtype=torch.float32)
                        m_ch[:, :, : min(vw, W_i)] = 1.0
                    elif vw < W_i:
                        m_ch[:, :, vw:] = 0.0
                    t_img = torch.cat((t_img, m_ch), dim=0)
                imgs.append(t_img)
                max_w = max(max_w, int(t_img.shape[-1]))
                valid_ws.append(vw)
                orients.append(float(rec.get("orientation_flag", 0)))
            x = torch.zeros((len(imgs), config.in_channels, 64, max_w), dtype=torch.float32, device=device)
            for bi, t_img in enumerate(imgs):
                x[bi, :, :, : t_img.shape[-1]] = t_img.to(device)
            orient_t = torch.tensor(orients, dtype=torch.float32, device=device)
            logits = eval_model(x, orient_t)
            # MenuRecognizer returns [T, B, C]; normalize to [B, T, C]
            if logits.ndim == 3 and logits.shape[1] == len(batch_recs) and logits.shape[0] != len(batch_recs):
                logits = logits.transpose(0, 1)
            elif logits.ndim == 3 and logits.shape[0] == len(batch_recs) and logits.shape[1] == len(batch_recs):
                # Square [T==B] case: MenuRecognizer always returns [T, B, C]
                logits = logits.transpose(0, 1)
            pred_ids = logits.argmax(dim=-1).cpu().tolist()
            stride = int(getattr(eval_model, "width_stride", 4))
            for bi, rec in enumerate(batch_recs):
                t_len = max(1, min(len(pred_ids[bi]), (valid_ws[bi] + stride - 1) // stride))
                prev = 0
                chars = []
                for cid in pred_ids[bi][:t_len]:
                    if cid != 0 and cid != prev:
                        chars.append(id_to_char.get(int(cid), ""))
                    prev = cid
                pred = "".join(chars)
                gt = str(rec.get("canonical_text", "")).strip()
                ed = _levenshtein(pred, gt)
                total_edits += ed
                total_chars += len(gt)
                if pred == gt:
                    exact += 1
    del eval_model
    cer = float(total_edits) / max(1, total_chars)
    return {
        "val_cer": round(cer, 6),
        "val_exact": round(exact / max(1, len(val_records)), 6),
        "val_samples": len(val_records),
        "val_edits": total_edits,
        "val_chars": total_chars,
    }


def run_training(config: TrainConfig, batch_strategy: BatchSamplingStrategy | None = None) -> dict[str, Any]:
    """Execute parameter-controlled training with preflight, mixed CTC+blank+KL loss, frozen-exact EMA & full resume."""
    t0 = time.time()
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(config.use_bf16 and device.type == "cuda")

    vocab_path = config.vocab_path or (config.base_dir / "payload" / "vocab.json")
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    char_to_id: dict[str, int] = vocab["char_to_id"]
    id_to_char: dict[int, str] = {int(v): str(k) for k, v in char_to_id.items()}
    vocab_sha256 = _sha256_json(char_to_id)
    num_classes = len(char_to_id) + 1

    source_char_to_id: dict[str, int] | None = None
    if config.source_vocab_path is not None:
        source_char_to_id = json.loads(config.source_vocab_path.read_text(encoding="utf-8"))["char_to_id"]

    # Load and centrally preflight ALL manifest records before touching GPU/training!
    records = load_manifest_records(config.rendered_manifest)
    if config.smoke_only:
        records = records[: min(len(records), config.batch_size)]

    images_dir = config.base_dir / "images"
    preflight = validate_manifest_preflight(
        records,
        char_to_id,
        images_root=images_dir,
        width_stride=config.width_stride,
        check_images=True,
        strict_negative_verification=config.strict_negative_verification,
        source_char_to_id=source_char_to_id,
        num_model_outputs=num_classes,
        raise_on_error=config.preflight_strict,
    )

    source_state, resolved_key, actual_source_sha, _ = resolve_checkpoint_state(
        config.source_ckpt, arm_key=config.source_key, expected_sha256=config.expected_source_sha
    )

    # Mandatory new-CTC-character curriculum gate (Stage A row-only -> Stage B full)
    vocab_file_sha256 = sha256_file(config.vocab_path) if config.vocab_path is not None else vocab_sha256
    active_ledger: dict[str, Any] | None = None
    verified_stage_a_receipt: dict[str, Any] | None = None
    effective_coverage_floors: dict[str, dict[str, Any]] = dict(config.coverage_floors)
    if config.new_char_ledger_path is not None:
        active_ledger = load_and_verify_ledger(config.new_char_ledger_path)
        if active_ledger["target_vocab_sha256"] != vocab_file_sha256:
            raise ValueError(
                f"Active vocab SHA ({vocab_file_sha256}) != new_char_ledger target_vocab_sha256 "
                f"({active_ledger['target_vocab_sha256']})"
            )
        if config.row_policy in ("new_rows_only", "selected_rows"):
            if not active_ledger.get("stage_a_required", False):
                raise ValueError(
                    "Refusing empty Stage A: new_char_ledger status is 'no_new_characters' (stage_a_required=False). "
                    "Skip Stage A explicitly and run Stage B directly."
                )
            if active_ledger["source_ckpt_sha256"] != actual_source_sha:
                raise ValueError(
                    f"Stage A source checkpoint SHA ({actual_source_sha}) != ledger source_ckpt_sha256 "
                    f"({active_ledger['source_ckpt_sha256']})"
                )
            assert_stage_a_excludes_pending_real_crops(records, active_ledger)
        elif config.row_policy == "all":
            if active_ledger["status"] == "no_new_characters":
                if active_ledger.get("added_chars"):
                    raise ValueError("Inconsistent no_new_characters ledger has non-empty added_chars")
                if active_ledger["source_ckpt_sha256"] != actual_source_sha:
                    raise ValueError(
                        f"Stage B (no_new_characters) source SHA ({actual_source_sha}) != ledger source SHA "
                        f"({active_ledger['source_ckpt_sha256']})"
                    )
            else:
                if config.stage_a_receipt_path is None:
                    raise ValueError(
                        "Stage B with new_characters_pending ledger REQUIRES a verified stage_a_receipt_path; "
                        "cannot bypass Stage A."
                    )
                verified_stage_a_receipt = verify_stage_a_receipt(
                    config.stage_a_receipt_path,
                    ledger=active_ledger,
                    stage_b_source_ckpt_sha256=actual_source_sha,
                    stage_b_source_key=resolved_key,
                    stage_b_vocab_sha256=vocab_file_sha256,
                    min_required_synth_coverage=config.min_new_char_synth_per_epoch,
                )
                if (not config.freeze_bn_buffers and not config.allow_live_bn_buffers) or config.freeze_bn_affine or len(config.frozen_modules) > 0:
                    raise ValueError(
                        "Stage B new-character gate requires all student weights including BN affine to learn "
                        "and ONLY BN running buffers frozen (freeze_bn_buffers=True, freeze_bn_affine=False, frozen_modules=()) "
                        "unless allow_live_bn_buffers=True is explicitly declared."
                    )
        # Ensure mandatory positive synthetic coverage of every added char in BOTH Stage A and Stage B
        if active_ledger.get("added_chars") and not config.smoke_only:
            req_floor = int(
                config.min_new_char_synth_per_epoch
                if config.min_new_char_synth_per_epoch is not None
                else active_ledger.get("min_synth_per_char_per_epoch", 100)
            )
            if "new_char_gate_synth" not in effective_coverage_floors and req_floor > 0:
                effective_coverage_floors["new_char_gate_synth"] = {
                    "chars": list(active_ledger["added_chars"]),
                    "min_per_epoch": req_floor,
                    "stream_prefix": "synth",
                }

    model, opt, opt_summary, frozen_row_baselines, uses_wrapper = _configure_model_and_optimizer(
        config, source_state, num_classes, source_char_to_id, device
    )
    bns = _apply_train_mode_policy(model, config, epoch=1)
    bn_initial_snapshot = snapshot_bn_buffers(model)
    bn_baseline = bn_initial_snapshot if config.freeze_bn_buffers else {}
    trainable_param_names = {n for n, p in model.named_parameters() if p.requires_grad}
    frozen_baseline = snapshot_frozen_params(model)
    base_lrs = [g["lr"] for g in opt.param_groups]
    ema = FrozenAwareEMA(model, decay=config.ema_decay, trainable_param_names=trainable_param_names)

    # Optional frozen teacher for masked canonical KL
    teacher: MenuRecognizer | None = None
    teacher_sha256: str | None = None
    resolved_teacher_key: str | None = None
    teacher_char_to_id: dict[str, int] | None = None
    teacher_vocab_sha256: str | None = None
    if config.teacher_ckpt is not None:
        t_state, resolved_teacher_key, teacher_sha256, _ = resolve_checkpoint_state(
            config.teacher_ckpt, arm_key=config.teacher_key, expected_sha256=config.expected_teacher_sha
        )
        t_classes = int(t_state["classifier.weight"].shape[0])
        if config.teacher_arch_name is not None:
            if config.teacher_arch_name not in ARCH_SPECS:
                raise ValueError(f"Unknown teacher_arch_name={config.teacher_arch_name!r}")
            teacher = MenuRecognizer(t_classes, pretrained=False, **ARCH_SPECS[config.teacher_arch_name]).to(device).eval()
        else:
            teacher = _build_recognizer(t_classes, config).to(device).eval()
        teacher.load_state_dict(t_state, strict=True)
        for p in teacher.parameters():
            p.requires_grad_(False)
        if config.teacher_vocab_path is not None:
            teacher_char_to_id = json.loads(config.teacher_vocab_path.read_text(encoding="utf-8"))["char_to_id"]
        elif source_char_to_id is not None and len(source_char_to_id) + 1 == t_classes:
            teacher_char_to_id = source_char_to_id
        else:
            teacher_char_to_id = char_to_id
        teacher_vocab_sha256 = _sha256_json(teacher_char_to_id)

    plan_content_hash: str | None = None
    if config.plan_path is not None and not config.smoke_only:
        plan_content_hash = hashlib.sha256(config.plan_path.read_bytes()).hexdigest()

    if batch_strategy is None:
        if config.requires_fixed_plan and not config.smoke_only and config.plan_path is None:
            raise ValueError(f"Stage {config.stage_name!r} requires a validated fixed batch plan (--plan-path)")
        if config.plan_path is not None and not config.smoke_only:
            batch_strategy = FixedPlanBatchStrategy(
                config.plan_path, expected_batches=config.expected_fixed_batches
            )
        else:
            batch_strategy = BucketEpochBatchStrategy()
    elif config.requires_fixed_plan and not config.smoke_only and not isinstance(batch_strategy, FixedPlanBatchStrategy):
        raise ValueError(
            f"Stage {config.stage_name!r} requires FixedPlanBatchStrategy; got {type(batch_strategy).__name__}"
        )

    sampler = batch_strategy.make_sampler(records, config)
    total_steps = 2 if config.smoke_only else batch_strategy.total_steps(sampler, config)
    save_steps = set(config.save_every_steps) if not config.smoke_only else set()
    planned_epochs = 1 if config.smoke_only else config.epochs
    best_val_cer = float("inf")
    best_epoch: int | None = None
    no_improve_epochs = 0
    early_stopped = False
    last_completed_epoch = 0
    sampler_plan_hash = _hash_sampler_schedule(sampler, batch_strategy, planned_epochs)

    # Audit ACTUAL planned presentations per epoch from sampler BEFORE any weight updates!
    effective_audit_scope = "smoke_override" if config.smoke_only else config.audit_scope
    planned_epoch_coverage: dict[int, dict[str, Any]] = {}
    for ep_i in range(1, planned_epochs + 1):
        batch_strategy.on_epoch_start(sampler, ep_i)
        ep_presented_records = [records[int(idx)] for b in sampler for idx in b]
        planned_epoch_coverage[ep_i] = audit_epoch_coverage(
            ep_presented_records,
            coverage_floors=effective_coverage_floors,
            expected_negative_fraction=config.expected_negative_fraction,
            negative_fraction_tolerance=config.negative_fraction_tolerance,
            audit_scope=effective_audit_scope,
            raise_on_violation=(not config.smoke_only and config.preflight_strict),
        )
    coverage_audit = {
        "audit_scope": effective_audit_scope,
        "basis": "actual_sampler_presentations_per_epoch",
        "per_epoch": {f"epoch_{k:02d}": v for k, v in planned_epoch_coverage.items()},
        "passed": all(v["passed"] for v in planned_epoch_coverage.values()),
    }

    manifest_content_hash = preflight.manifest_content_hash
    cfg_sig = _config_signature(
        config,
        source_sha256=actual_source_sha,
        resolved_source_key=resolved_key,
        manifest_content_hash=manifest_content_hash,
        vocab_sha256=vocab_sha256,
        teacher_sha256=teacher_sha256,
        resolved_teacher_key=resolved_teacher_key,
        teacher_vocab_sha256=teacher_vocab_sha256,
        plan_content_hash=plan_content_hash,
        batch_strategy_name=type(batch_strategy).__name__,
        sampler_plan_hash=sampler_plan_hash,
        num_records=len(records),
    )

    ds = RenderedLineDataset(
        records,
        images_dir,
        char_to_id,
        base_dir=config.base_dir,
        width_stride=config.width_stride,
        input_norm_mode=config.input_norm_mode,
        input_norm_std_floor=config.input_norm_std_floor,
        input_norm_valid_only=config.input_norm_valid_only,
        teacher_input_norm_mode=config.teacher_input_norm_mode,
        in_channels=config.in_channels,
        mask_dropout_prob=config.mask_dropout_prob,
        aux_spatial_head=config.aux_spatial_head,
    )

    checksums: dict[str, str] = {}
    step_logs: list[dict[str, Any]] = []
    epoch_history: list[dict[str, Any]] = []
    global_step = 0
    start_epoch = 1
    resume_batch_cursor = 0
    cond_grad_norm_step1: float | None = None
    first_decode_sample: dict[str, str] | None = None
    pending_rng_state: dict[str, Any] | None = None
    resumed_epoch_acc: dict[str, Any] | None = None
    resumed_prior_artifacts_not_in_outdir: dict[str, str] = {}

    if config.resume_ckpt is not None and not config.smoke_only:
        ckpt = load_checkpoint(config.resume_ckpt)
        if ckpt.get("config_signature") != cfg_sig:
            raise ValueError(
                f"Resume checkpoint {config.resume_ckpt} config_signature mismatch: "
                f"{ckpt.get('config_signature')} != {cfg_sig}"
            )
        if ckpt.get("source_sha256") != actual_source_sha:
            raise ValueError(
                f"Resume checkpoint source_sha256 mismatch: {ckpt.get('source_sha256')} != {actual_source_sha}"
            )
        if ckpt.get("manifest_content_hash") is not None and ckpt.get("manifest_content_hash") != manifest_content_hash:
            raise ValueError(
                f"Resume checkpoint manifest_content_hash mismatch: "
                f"{ckpt.get('manifest_content_hash')} != {manifest_content_hash}"
            )
        if ckpt.get("vocab_sha256") is not None and ckpt.get("vocab_sha256") != vocab_sha256:
            raise ValueError(f"Resume checkpoint vocab_sha256 mismatch: {ckpt.get('vocab_sha256')} != {vocab_sha256}")
        if ckpt.get("teacher_sha256") != teacher_sha256:
            raise ValueError(f"Resume checkpoint teacher_sha256 mismatch: {ckpt.get('teacher_sha256')} != {teacher_sha256}")

        raw_load = ckpt.get("raw_internal") if uses_wrapper and "raw_internal" in ckpt else ckpt["raw"]
        ema_load = ckpt.get("ema_internal") if uses_wrapper and "ema_internal" in ckpt else ckpt["ema"]
        model.load_state_dict(raw_load, strict=True)
        ema.load_state_dict(ema_load, device=device)
        opt.load_state_dict(ckpt["optimizer"])
        global_step = int(ckpt["step"])
        ckpt_epoch = int(ckpt["epoch"])
        ckpt_cursor = int(ckpt.get("batch_cursor", 0))
        batches_per_epoch = len(sampler)
        if ckpt_cursor >= batches_per_epoch:
            start_epoch = ckpt_epoch + 1
            resume_batch_cursor = 0
        else:
            start_epoch = ckpt_epoch
            resume_batch_cursor = ckpt_cursor
            resumed_epoch_acc = dict(ckpt.get("epoch_accumulator", {})) or None

        # Reconcile checksums against ACTUAL on-disk files in config.out_dir (never advertise absent files!)
        config.out_dir.mkdir(parents=True, exist_ok=True)
        for cname, csha in dict(ckpt.get("checksums", {})).items():
            cand_p = config.out_dir / cname
            if cand_p.is_file() and sha256_file(cand_p) == csha:
                checksums[cname] = csha
            else:
                resumed_prior_artifacts_not_in_outdir[cname] = csha
        # Also include the resume checkpoint itself if it resides in config.out_dir
        if config.resume_ckpt.resolve().parent == config.out_dir.resolve() and config.resume_ckpt.is_file():
            checksums[config.resume_ckpt.name] = sha256_file(config.resume_ckpt)
            resumed_prior_artifacts_not_in_outdir.pop(config.resume_ckpt.name, None)

        step_logs = list(ckpt.get("step_logs", []))
        epoch_history = list(ckpt.get("epoch_history", []))
        # If resuming from a step_N checkpoint saved on the exact final batch of ckpt_epoch
        # before ep_summary was appended, finalize that epoch summary once so history/coverage is never lost.
        if ckpt_cursor >= batches_per_epoch and not any(e.get("epoch") == ckpt_epoch for e in epoch_history):
            saved_acc = ckpt.get("epoch_accumulator")
            if isinstance(saved_acc, dict) and saved_acc.get("batches", 0) > 0:
                epoch_history.append(_build_epoch_summary(ckpt_epoch, global_step, saved_acc))

        # If resuming an already-completed final epoch (zero remaining epochs) into a fresh out_dir,
        # materialize epoch_{epochs:02d}.pt atomically in config.out_dir so inventory & Stage B chaining stay valid.
        final_name = f"epoch_{config.epochs:02d}.pt"
        if start_epoch > config.epochs and config.save_each_epoch and final_name not in checksums:
            dst_final = config.out_dir / final_name
            tmp_final = dst_final.with_suffix(".pt.tmp")
            tmp_final.write_bytes(config.resume_ckpt.read_bytes())
            tmp_final.replace(dst_final)
            checksums[final_name] = sha256_file(dst_final)
            resumed_prior_artifacts_not_in_outdir.pop(final_name, None)
            _write_json_atomic(config.out_dir / "checksums.json", checksums)

        cond_grad_norm_step1 = ckpt.get("cond_grad_norm_step1")
        first_decode_sample = ckpt.get("first_decode_sample")
        pending_rng_state = ckpt.get("rng_state")

    epoch_list = [1] if config.smoke_only else list(range(start_epoch, config.epochs + 1))
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    def _save_ckpt(
        ckpt_name: str,
        epoch_idx: int,
        batch_cursor: int,
        epoch_acc: dict[str, Any],
        extra: dict[str, Any] | None = None,
    ) -> None:
        # Strict RAW + EMA invariant verification BEFORE saving any eligible checkpoint!
        bn_frozen_now = _bn_frozen_for_epoch(config, epoch_idx)
        inv = ema.verify_invariants(
            model,
            bn_baseline=bn_baseline if bn_frozen_now else None,
            frozen_param_baseline=frozen_baseline or None,
            frozen_canonical_rows=frozen_row_baselines or None,
        )
        inv["bn_frozen_phase"] = bn_frozen_now
        if not bn_frozen_now:
            live_bn = audit_live_bn_buffers(model, bn_initial_snapshot, strict_finite=config.strict_finite_loss)
            # Verify EMA copied live BN buffers verbatim (never numerically averaged!)
            raw_cur = export_canonical_model_state(model)
            ema_cur = ema.export_canonical(model)
            for bkey in bn_initial_snapshot:
                if bkey in raw_cur and bkey in ema_cur and not torch.equal(raw_cur[bkey], ema_cur[bkey]):
                    raise RuntimeError(f"Live-BN EMA buffer drift detected on {bkey}")
            live_bn["ema_bn_exact_match_raw"] = True
            inv["bn_live_audit"] = live_bn
        payload: dict[str, Any] = {
            "stage": config.stage_name,
            "step": global_step,
            "epoch": epoch_idx,
            "batch_cursor": batch_cursor,
            "source_sha256": actual_source_sha,
            "teacher_sha256": teacher_sha256,
            "vocab_sha256": vocab_sha256,
            "manifest_content_hash": manifest_content_hash,
            "config_signature": cfg_sig,
            "row_policy": config.row_policy,
            "input_norm_mode": config.input_norm_mode,
            "input_norm_std_floor": float(config.input_norm_std_floor),
            "input_norm_valid_only": bool(config.input_norm_valid_only),
            "raw": export_canonical_model_state(model),
            "ema": ema.export_canonical(model),
            "optimizer": opt.state_dict(),
            "rng_state": _capture_rng_state(),
            "bn_buffer_count": inv["bn_buffers_exact"],
            "frozen_tensor_count": inv["frozen_params_exact"],
            "invariants": inv,
            "checksums": dict(checksums),
            "step_logs": list(step_logs),
            "epoch_history": list(epoch_history),
            "epoch_accumulator": dict(epoch_acc),
            "cond_grad_norm_step1": cond_grad_norm_step1,
            "first_decode_sample": first_decode_sample,
        }
        if uses_wrapper:
            payload["raw_internal"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            payload["ema_internal"] = ema.state_dict()
        if extra:
            payload.update(extra)
        checksums[ckpt_name] = save_atomic_with_sha256(config.out_dir / ckpt_name, payload)
        _write_json_atomic(config.out_dir / "checksums.json", checksums)

    # Restore RNG state right before entering the loop so no setup code overwrites it
    if pending_rng_state is not None:
        _restore_rng_state(pending_rng_state)

    for epoch in epoch_list:
        _apply_train_mode_policy(model, config, epoch=epoch)
        batch_strategy.on_epoch_start(sampler, epoch)
        skip = resume_batch_cursor if epoch == start_epoch else 0
        epoch_sampler = _SkipFirstBatchesSampler(sampler, skip) if skip > 0 else sampler
        dl_gen = torch.Generator()
        dl_gen.manual_seed(config.seed + epoch * 10007)
        loader = DataLoader(
            ds,
            batch_sampler=epoch_sampler,
            collate_fn=_collate_unified,
            num_workers=config.num_workers,
            pin_memory=(device.type == "cuda"),
            generator=dl_gen,
        )
        if resumed_epoch_acc is not None and epoch == start_epoch and skip > 0:
            acc = dict(resumed_epoch_acc)
            resumed_epoch_acc = None
        else:
            acc = {
                "loss_sum": 0.0,
                "pos_ctc_sum": 0.0,
                "neg_nll_sum": 0.0,
                "kl_sum": 0.0,
                "batches": 0,
                "pos_samples": 0,
                "neg_samples": 0,
                "kl_samples": 0,
                "kl_valid_frames": 0,
                "infeasible_pos_count": 0,
                "nonfinite_pos_count": 0,
                "zeroed_pos_count": 0,
                "orientations": {"0": 0, "1": 0},
                "stream_presentations": {},
                "char_presentations": {},
            }
        batch_cursor = skip

        for batch in loader:
            global_step += 1
            batch_cursor += 1
            lr_scale = cosine_warmup_lr_scale(
                global_step, total_steps, warmup_steps=config.warmup_steps, min_ratio=config.min_lr_ratio
            )
            for g, blr in zip(opt.param_groups, base_lrs):
                g["lr"] = blr * lr_scale

            images = batch["images"].to(device, non_blocking=True)
            t_images = batch["teacher_images"].to(device, non_blocking=True) if "teacher_images" in batch else images
            ori = batch["orientation"].to(device, non_blocking=True)
            in_lens = batch["input_lengths"]
            kl_mask = batch["kl_mask"]

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(images, ori, in_lens)
                if teacher is not None and bool(kl_mask.any().item()):
                    with torch.no_grad():
                        t_logits = teacher(t_images, ori, in_lens)
                else:
                    t_logits = None

            sup_loss, sup_stats = compute_mixed_ctc_and_blank_nll(
                logits,
                in_lens,
                batch["targets_list"],
                char_to_id,
                blank_nll_weight=config.blank_nll_weight,
                zero_infinity=config.ctc_zero_infinity,
                strict_finite=config.strict_finite_loss,
            )
            kl_loss, kl_stats = compute_masked_canonical_teacher_kl(
                logits,
                t_logits,
                in_lens,
                kl_mask,
                char_to_id,
                teacher_char_to_id,
                temperature=config.teacher_kl_temperature,
                strict_finite=config.strict_finite_loss,
                max_teacher_blank_prob=config.teacher_kl_max_blank_prob,
                teacher_exact_targets=batch["targets_list"] if config.teacher_kl_exact_only else None,
            )
            total_loss = sup_loss + float(config.teacher_kl_weight) * kl_loss
            sc_draft_logits = getattr(model, "last_sc_draft_logits", None)
            if sc_draft_logits is not None and float(config.sc_aux_ctc_weight) > 0.0:
                sc_aux_loss, _ = compute_mixed_ctc_and_blank_nll(
                    sc_draft_logits,
                    in_lens,
                    batch["targets_list"],
                    char_to_id,
                    blank_nll_weight=config.blank_nll_weight,
                    zero_infinity=config.ctc_zero_infinity,
                    strict_finite=config.strict_finite_loss,
                )
                w_sc = float(config.sc_aux_ctc_weight)
                total_loss = (1.0 - w_sc) * sup_loss + w_sc * sc_aux_loss + float(config.teacher_kl_weight) * kl_loss
            if config.aux_spatial_head and float(config.aux_spatial_loss_weight) > 0.0:
                aux_loss = _compute_aux_spatial_loss(
                    getattr(model, "last_aux_spatial_logits", None),
                    batch.get("aux_masks").to(device, non_blocking=True) if "aux_masks" in batch else None,
                    batch.get("has_aux_mask").to(device, non_blocking=True) if "has_aux_mask" in batch else None,
                    batch["valid_widths"].to(device, non_blocking=True),
                )
                total_loss = total_loss + float(config.aux_spatial_loss_weight) * aux_loss
            if config.strict_finite_loss and not torch.isfinite(total_loss).item():
                raise RuntimeError(f"Non-finite total loss at step {global_step}: {total_loss.item()}")

            total_loss.backward()

            if global_step == 1:
                decoded = decode(logits.detach().float(), char_to_id, in_lens)
                first_decode_sample = {"truth": batch["texts"][0], "pred": decoded[0]}

            # Defer condition-grad check until the first batch that actually contains an orientation_flag==1 sample
            if (
                cond_grad_norm_step1 is None
                and config.verify_nonzero_cond_grad
                and "condition.0.weight" in trainable_param_names
                and any(ov >= 0.5 for ov in batch["orientation"].tolist())
            ):
                cond_w = model.condition[0].weight
                cond_grad_norm_step1 = float(cond_w.grad[:, 256, 0].norm().item()) if cond_w.grad is not None else 0.0
                if cond_grad_norm_step1 <= 0.0:
                    raise RuntimeError(
                        f"Expected non-zero condition.0.weight[:, 256, 0] grad on flag=1 batch (step {global_step}), got {cond_grad_norm_step1}"
                    )

            torch.nn.utils.clip_grad_norm_(
                trainable_params, config.grad_clip_norm, error_if_nonfinite=config.strict_finite_loss
            )
            opt.step()
            ema.update(model)

            loss_val = float(total_loss.detach().item())
            acc["loss_sum"] += loss_val
            acc["pos_ctc_sum"] += float(sup_stats["pos_ctc_mean"])
            acc["neg_nll_sum"] += float(sup_stats["neg_blank_nll_mean"])
            acc["kl_sum"] += float(kl_stats["kl_value"])
            acc["batches"] += 1
            acc["pos_samples"] += int(sup_stats["pos_count"])
            acc["neg_samples"] += int(sup_stats["neg_count"])
            acc["kl_samples"] += int(kl_stats["kl_sample_count"])
            acc["kl_valid_frames"] += int(kl_stats["kl_valid_frames"])
            acc["infeasible_pos_count"] += int(sup_stats["infeasible_pos_count"])
            acc["nonfinite_pos_count"] += int(sup_stats["nonfinite_pos_count"])
            acc["zeroed_pos_count"] += int(sup_stats["zeroed_pos_count"])
            for ov in batch["orientation"].tolist():
                acc["orientations"]["1" if ov >= 0.5 else "0"] += 1
            for strm, txt, is_n in zip(batch["streams"], batch["texts"], batch["is_negative"]):
                acc["stream_presentations"][strm] = acc["stream_presentations"].get(strm, 0) + 1
                if not is_n:
                    for ch in txt:
                        acc["char_presentations"][ch] = acc["char_presentations"].get(ch, 0) + 1

            if global_step == 1 or global_step % 250 == 0 or global_step in save_steps:
                msg = {
                    "step": global_step,
                    "epoch": epoch,
                    "loss": round(loss_val, 5),
                    "pos_ctc": round(float(sup_stats["pos_ctc_mean"]), 5),
                    "neg_nll": round(float(sup_stats["neg_blank_nll_mean"]), 5),
                    "kl": round(float(kl_stats["kl_value"]), 5),
                    "lr_scale": round(lr_scale, 5),
                }
                step_logs.append(msg)
                print(f"[{config.stage_name}] {json.dumps(msg)}", flush=True)

            if global_step in save_steps:
                if batch_cursor >= len(sampler) and not any(e.get("epoch") == epoch for e in epoch_history):
                    epoch_history.append(_build_epoch_summary(epoch, global_step, acc))
                _save_ckpt(f"step_{global_step:04d}.pt", epoch, batch_cursor, acc)

            if config.smoke_only and global_step >= 2:
                break

        ep_summary = next((e for e in epoch_history if e.get("epoch") == epoch), None)
        if ep_summary is None:
            ep_summary = _build_epoch_summary(epoch, global_step, acc)
            epoch_history.append(ep_summary)

        if not config.smoke_only and epoch in planned_epoch_coverage:
            planned_ep = planned_epoch_coverage[epoch]
            actual_tot = ep_summary["pos_samples"] + ep_summary["neg_samples"]
            if actual_tot != planned_ep["total_records"] or ep_summary["neg_samples"] != planned_ep["negative_count"]:
                raise RuntimeError(
                    f"Epoch {epoch} actual presented counts (total={actual_tot}, neg={ep_summary['neg_samples']}) "
                    f"!= planned sampler counts (total={planned_ep['total_records']}, neg={planned_ep['negative_count']})"
                )

        last_completed_epoch = epoch

        if config.val_manifest is not None and not config.smoke_only:
            val_metrics = _eval_val_cer(model, ema, config.val_manifest, id_to_char, config, device)
            ep_summary.update(val_metrics)
            cur_cer = float(val_metrics["val_cer"])
            if cur_cer < best_val_cer - float(config.early_stop_min_delta):
                best_val_cer = cur_cer
                best_epoch = epoch
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1
            print(
                f"[{config.stage_name}] epoch={epoch} val_cer={cur_cer:.4f} "
                f"val_exact={val_metrics['val_exact']:.4f} best_cer={best_val_cer:.4f} "
                f"(ep={best_epoch}) no_improve={no_improve_epochs}/{config.early_stop_patience}",
                flush=True,
            )

        if config.save_each_epoch and not config.smoke_only:
            _save_ckpt(
                f"epoch_{epoch:02d}.pt",
                epoch,
                batch_cursor,
                acc,
                extra={"epoch_avg_loss": ep_summary["epoch_avg_loss"], "epoch_metrics": ep_summary},
            )

        if config.smoke_only:
            break
        if (
            config.val_manifest is not None
            and config.early_stop_patience > 0
            and no_improve_epochs >= config.early_stop_patience
        ):
            early_stopped = True
            print(
                f"[{config.stage_name}] EARLY STOP at epoch={epoch} "
                f"(no val_cer improvement for {no_improve_epochs} successive epochs; best_epoch={best_epoch}, best_cer={best_val_cer:.4f})",
                flush=True,
            )
            break

    bn_frozen_end = _bn_frozen_for_epoch(config, last_completed_epoch or planned_epochs)
    inv_end = ema.verify_invariants(
        model,
        bn_baseline=bn_baseline if bn_frozen_end else None,
        frozen_param_baseline=frozen_baseline or None,
        frozen_canonical_rows=frozen_row_baselines or None,
    )
    inv_end["bn_frozen_phase"] = bn_frozen_end
    if not bn_frozen_end:
        live_bn_end = audit_live_bn_buffers(model, bn_initial_snapshot, strict_finite=config.strict_finite_loss)
        raw_end = export_canonical_model_state(model)
        ema_end = ema.export_canonical(model)
        for bkey in bn_initial_snapshot:
            if bkey in raw_end and bkey in ema_end and not torch.equal(raw_end[bkey], ema_end[bkey]):
                raise RuntimeError(f"Live-BN final EMA buffer drift detected on {bkey}")
        live_bn_end["ema_bn_exact_match_raw"] = True
        inv_end["bn_live_audit"] = live_bn_end

    audit: dict[str, Any] = {
        "stage": config.stage_name,
        "job_id": config.job_id,
        "smoke_only": config.smoke_only,
        "audit_scope": coverage_audit["audit_scope"],
        "row_policy": config.row_policy,
        "resumed_from": str(config.resume_ckpt) if config.resume_ckpt else None,
        "resumed_prior_artifacts_not_in_outdir": dict(resumed_prior_artifacts_not_in_outdir),
        "config_signature": cfg_sig,
        "manifest_content_hash": manifest_content_hash,
        "vocab_sha256": vocab_sha256,
        "teacher_sha256": teacher_sha256,
        "device": str(device),
        "bf16": use_bf16,
        "source_ckpt": str(config.source_ckpt),
        "source_key": resolved_key,
        "source_sha256": actual_source_sha,
        "total_steps": global_step,
        "planned_total_steps": total_steps,
        "bn_module_count": len(bns),
        "bn_buffer_count": inv_end["bn_buffers_exact"],
        "bn_bit_identical": bool(config.freeze_bn_buffers),
        "frozen_tensor_count": inv_end["frozen_params_exact"],
        "frozen_bit_identical": bool(frozen_baseline),
        "ema_frozen_bit_identical": True,
        "invariants": inv_end,
        "preflight": preflight.to_dict(),
        "coverage_audit": coverage_audit,
        "cond_grad_norm_step1": cond_grad_norm_step1,
        "first_decode_sample": first_decode_sample,
        "optimizer_summary": opt_summary,
        "elapsed_seconds": round(time.time() - t0, 2),
        "checksums": checksums,
        "last_completed_epoch": last_completed_epoch,
        "final_ckpt_name": f"epoch_{last_completed_epoch:02d}.pt" if last_completed_epoch > 0 else f"epoch_{config.epochs:02d}.pt",
        "early_stopped": early_stopped,
        "best_val_cer": best_val_cer if best_epoch is not None else None,
        "best_epoch": best_epoch,
        "epoch_history": epoch_history,
        "step_logs": step_logs,
    }
    stage_a_receipt_out: dict[str, Any] | None = None
    stage_b_receipt_out: dict[str, Any] | None = None
    if active_ledger is not None and not config.smoke_only:
        final_ckpt_name = str(audit["final_ckpt_name"])
        final_ckpt_path = config.out_dir / final_ckpt_name
        final_ckpt_sha = checksums.get(final_ckpt_name) or (sha256_file(final_ckpt_path) if final_ckpt_path.is_file() else "")
        canonical_end = export_canonical_model_state(model)

        # Compute min per-epoch positive synthetic coverage across all planned epochs for added_chars
        min_synth_cov: dict[str, int] = {}
        for ch in active_ledger.get("added_chars", []):
            ep_counts = []
            for ep_rep in planned_epoch_coverage.values():
                floors = ep_rep.get("coverage_floors", {})
                if "new_char_gate_synth" in floors and "per_char" in floors["new_char_gate_synth"]:
                    ep_counts.append(int(floors["new_char_gate_synth"]["per_char"].get(ch, 0)))
                else:
                    # Fallback direct count from records
                    ep_counts.append(
                        sum(
                            str(r.get("canonical_text", "")).count(ch)
                            for r in records
                            if not bool(r.get("is_negative", False)) and str(r.get("stream", "")).startswith("synth")
                        )
                    )
            min_synth_cov[ch] = min(ep_counts) if ep_counts else 0

        if config.row_policy in ("new_rows_only", "selected_rows"):
            src_w = source_state["classifier.weight"].float()
            src_b = source_state["classifier.bias"].float()
            end_w = canonical_end["classifier.weight"].float()
            end_b = canonical_end["classifier.bias"].float()
            new_row_deltas: dict[int, float] = {}
            for rid in active_ledger.get("added_ids", []):
                rid_i = int(rid)
                if rid_i < src_w.shape[0]:
                    dw = float((end_w[rid_i] - src_w[rid_i]).abs().max().item())
                    db = float((end_b[rid_i] - src_b[rid_i]).abs().item())
                    new_row_deltas[rid_i] = max(dw, db)
                else:
                    # Newly appended row: verify weight/bias moved from zero/init
                    dw = float(end_w[rid_i].abs().max().item())
                    db = float((end_b[rid_i] - (src_b[0] - float(config.new_row_blank_margin))).abs().item())
                    new_row_deltas[rid_i] = max(dw, db)
            stage_a_receipt_out = build_stage_a_receipt(
                ledger=active_ledger,
                source_ckpt_sha256=actual_source_sha,
                final_ckpt_path=str(final_ckpt_path),
                final_ckpt_sha256=final_ckpt_sha,
                target_vocab_sha256=vocab_file_sha256,
                completed_epochs=len(epoch_history),
                required_epochs=int(active_ledger.get("required_stage_a_epochs", config.epochs)),
                bn_buffers_exact=int(inv_end["bn_buffers_exact"]),
                frozen_old_weights_exact_raw_and_ema=True,
                new_row_max_abs_deltas=new_row_deltas,
                min_per_epoch_synth_coverage=min_synth_cov,
                manifest_content_hash=manifest_content_hash,
                config_signature=cfg_sig,
                out_path=config.out_dir / "stage_a_receipt.json",
            )
            audit["stage_a_receipt_path"] = str(config.out_dir / "stage_a_receipt.json")
            audit["stage_a_receipt_sha256"] = stage_a_receipt_out["receipt_sha256"]
        elif config.row_policy == "all":
            mod_updates: dict[str, float] = {}
            bn_aff_max = 0.0
            for k, v0 in source_state.items():
                if k in bn_baseline or k not in canonical_end:
                    continue
                if v0.shape != canonical_end[k].shape:
                    continue
                d = float((canonical_end[k].float() - v0.float()).abs().max().item())
                pref = k.split(".")[0]
                mod_updates[pref] = max(mod_updates.get(pref, 0.0), d)
                if ("bn" in k or "norm" in k) and k.endswith((".weight", ".bias")):
                    bn_aff_max = max(bn_aff_max, d)
            mod_updates["bn_affine"] = bn_aff_max
            req_mods = ("encoder", "projection", "condition", "recurrent", "classifier", "bn_affine") + (("temporal",) if config.temporal else ())
            all_upd = all(mod_updates.get(m, 0.0) > 0.0 for m in req_mods)
            stage_b_receipt_out = build_stage_b_receipt(
                ledger=active_ledger,
                stage_a_receipt=verified_stage_a_receipt,
                final_ckpt_path=str(final_ckpt_path),
                final_ckpt_sha256=final_ckpt_sha,
                target_vocab_sha256=vocab_file_sha256,
                completed_epochs=len(epoch_history),
                bn_buffers_exact=int(inv_end["bn_buffers_exact"]),
                all_modules_and_bn_affine_updated=all_upd,
                module_max_updates=mod_updates,
                min_per_epoch_synth_coverage=min_synth_cov,
                manifest_content_hash=manifest_content_hash,
                config_signature=cfg_sig,
                out_path=config.out_dir / "stage_b_receipt.json",
            )
            audit["stage_b_receipt_path"] = str(config.out_dir / "stage_b_receipt.json")
            audit["stage_b_receipt_sha256"] = stage_b_receipt_out["receipt_sha256"]

    if not config.smoke_only:
        _write_json_atomic(config.out_dir / "checksums.json", checksums)
        _write_json_atomic(config.out_dir / "train_audit.json", audit)
        if config.job_id:
            _write_json_atomic(
                config.base_dir / "DONE.json",
                {
                    "job_id": config.job_id,
                    "stage": config.stage_name,
                    "checksums": checksums,
                    "total_steps": global_step,
                    "elapsed_seconds": audit["elapsed_seconds"],
                },
            )
    return audit


def _parse_cli() -> tuple[TrainConfig, argparse.Namespace]:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--preset",
        choices=["v72_arm_a", "v72_arm_b", "v73", "two_stage_a4_new_rows", "two_stage_b2_full"],
        default="v73",
    )
    p.add_argument("--arch", choices=sorted(ARCH_SPECS.keys()), default=None)
    p.add_argument("--stage-name", default=None)
    p.add_argument("--base-dir", required=True)
    p.add_argument("--source-ckpt", required=True)
    p.add_argument("--source-key", default="ema")
    p.add_argument("--expected-source-sha", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--rendered-manifest", required=True)
    p.add_argument("--vocab-path", default=None)
    p.add_argument("--source-vocab-path", default=None)
    p.add_argument("--row-policy", choices=["all", "new_rows_only", "selected_rows"], default=None)
    p.add_argument("--selected-row-ids", nargs="*", type=int, default=None)
    p.add_argument("--teacher-ckpt", default=None)
    p.add_argument("--teacher-key", default="raw")
    p.add_argument("--expected-teacher-sha", default=None)
    p.add_argument("--teacher-vocab-path", default=None)
    p.add_argument("--teacher-kl-weight", type=float, default=None)
    p.add_argument("--teacher-kl-temperature", type=float, default=None)
    p.add_argument("--blank-nll-weight", type=float, default=None)
    p.add_argument("--plan-path", default=None)
    p.add_argument("--resume-ckpt", default=None)
    p.add_argument("--job-id", default=None)
    p.add_argument("--freeze", nargs="*", default=None, help="Override frozen module prefixes")
    p.add_argument("--freeze-bn-affine", action="store_true", default=None)
    p.add_argument("--no-freeze-bn-buffers", action="store_true")
    p.add_argument("--lr", nargs="*", default=[], help="Override module LRs as module=lr (e.g. encoder=2e-7)")
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--weight-decay-policy", choices=["all", "exclude_norm_bias"], default=None)
    p.add_argument("--grad-clip-norm", type=float, default=None)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--ema-decay", type=float, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261173)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--audit-scope", choices=["full", "smoke_override"], default="full")
    p.add_argument("--render-replay-count", type=int, default=None, help="If set, render replay manifest before training")
    p.add_argument("--render-workers", type=int, default=8)
    p.add_argument("--no-combine-yolo", action="store_true", help="Skip YOLO combine & 521-term check during render")
    args = p.parse_args()

    policy = preset_module_policy(args.preset)
    arch_name = args.arch or policy.get("arch_name") or "v60_ref"
    arch_spec = ARCH_SPECS[arch_name]
    module_lrs = dict(policy["module_lrs"])
    for item in args.lr:
        k, v = item.split("=", 1)
        module_lrs[k] = float(v)

    cfg = TrainConfig(
        stage_name=args.stage_name or args.preset,
        base_dir=Path(args.base_dir),
        source_ckpt=Path(args.source_ckpt),
        source_key=args.source_key,
        expected_source_sha=args.expected_source_sha,
        out_dir=Path(args.out_dir),
        rendered_manifest=Path(args.rendered_manifest),
        vocab_path=Path(args.vocab_path) if args.vocab_path else None,
        source_vocab_path=Path(args.source_vocab_path) if args.source_vocab_path else None,
        row_policy=args.row_policy or str(policy.get("row_policy", "all")),
        selected_row_ids=tuple(args.selected_row_ids) if args.selected_row_ids else (),
        teacher_ckpt=Path(args.teacher_ckpt) if args.teacher_ckpt else None,
        teacher_key=args.teacher_key,
        expected_teacher_sha=args.expected_teacher_sha,
        teacher_vocab_path=Path(args.teacher_vocab_path) if args.teacher_vocab_path else None,
        teacher_kl_weight=args.teacher_kl_weight if args.teacher_kl_weight is not None else float(policy.get("teacher_kl_weight", 1.0)),
        teacher_kl_temperature=args.teacher_kl_temperature if args.teacher_kl_temperature is not None else float(policy.get("teacher_kl_temperature", 2.0)),
        blank_nll_weight=args.blank_nll_weight if args.blank_nll_weight is not None else float(policy.get("blank_nll_weight", 1.0)),
        plan_path=Path(args.plan_path) if args.plan_path else None,
        resume_ckpt=Path(args.resume_ckpt) if args.resume_ckpt else None,
        job_id=args.job_id,
        arch_name=arch_name,
        height_pool=arch_spec["height_pool"],
        stage_strides=arch_spec["stage_strides"],
        expected_h=arch_spec["expected_h"],
        bilstm_layers=int(arch_spec.get("bilstm_layers", 0)),
        frozen_modules=tuple(args.freeze) if args.freeze is not None else tuple(policy["frozen_modules"]),
        freeze_bn_affine=args.freeze_bn_affine if args.freeze_bn_affine is not None else bool(policy["freeze_bn_affine"]),
        freeze_bn_buffers=not args.no_freeze_bn_buffers,
        module_lrs=module_lrs,
        weight_decay=args.weight_decay if args.weight_decay is not None else float(policy.get("weight_decay", 1e-4)),
        weight_decay_policy=args.weight_decay_policy or str(policy.get("weight_decay_policy", "all")),
        grad_clip_norm=args.grad_clip_norm if args.grad_clip_norm is not None else float(policy.get("grad_clip_norm", 5.0)),
        warmup_steps=args.warmup_steps if args.warmup_steps is not None else int(policy.get("warmup_steps", 200)),
        min_lr_ratio=args.min_lr_ratio,
        ema_decay=args.ema_decay if args.ema_decay is not None else float(policy.get("ema_decay", 0.998)),
        epochs=args.epochs if args.epochs is not None else int(policy["epochs"]),
        save_every_steps=tuple(policy["save_every_steps"]),
        save_each_epoch=bool(policy["save_each_epoch"]),
        requires_fixed_plan=bool(policy.get("requires_fixed_plan", False)),
        expected_fixed_batches=policy.get("expected_fixed_batches"),
        expected_negative_fraction=policy.get("expected_negative_fraction"),
        audit_scope=args.audit_scope,
        batch_size=args.batch_size if args.batch_size is not None else int(policy.get("batch_size", 32)),
        num_workers=args.num_workers,
        seed=args.seed,
        use_bf16=not args.no_bf16,
        smoke_only=args.smoke_only,
    )
    return cfg, args


if __name__ == "__main__":
    cfg, cli_args = _parse_cli()
    if cli_args.render_replay_count is not None and not cfg.smoke_only:
        from src.recognition.render.renderer_v74 import render_v74_replay_and_combine

        render_audit = render_v74_replay_and_combine(
            cfg.base_dir,
            workers=cli_args.render_workers,
            expected_replay_count=cli_args.render_replay_count,
            combine_with_yolo=not cli_args.no_combine_yolo,
        )
        print(f"[{cfg.stage_name}] RENDER_OK {json.dumps(render_audit)}", flush=True)
    out = run_training(cfg)
    if cfg.smoke_only:
        print(f"E2E_SMOKE_OK {json.dumps({'stage': out['stage'], 'total_steps': out['total_steps']})}", flush=True)
    else:
        print(json.dumps(out, indent=2), flush=True)
