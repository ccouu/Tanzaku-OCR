"""Strategy-pattern abstractions and parameter-controlled configs for recognition training & evaluation."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
from typing import Any

from torch.utils.data import Sampler

from src.recognition.model import ARCH_SPECS


@dataclass
class TrainConfig:
    """Purely parameter-driven training specification (replaces per-experiment trainer copies)."""

    stage_name: str
    base_dir: Path
    source_ckpt: Path
    out_dir: Path
    rendered_manifest: Path
    source_key: str | None = "ema"
    expected_source_sha: str | None = None
    vocab_path: Path | None = None
    plan_path: Path | None = None
    resume_ckpt: Path | None = None
    job_id: str | None = None

    # Model architecture parameters
    arch_name: str | None = None
    backbone: str = "mobilenetv4_conv_small.e2400_r224_in1k"
    drop_path_rate: float = 0.0
    in_channels: int = 3
    mask_dropout_prob: float = 0.20
    aux_spatial_head: bool = False
    aux_spatial_gate: bool = False
    aux_spatial_loss_weight: float = 0.0
    self_cond_refiner: bool = False  # 3rd 1D Conformer refiner conditioned on weight-tied Draft CTC (L5B-SC3)
    sc_aux_ctc_weight: float = 0.30  # intermediate draft CTC weight when arch has SelfConditionedRefiner (L5B-SC3)
    height_pool: str = "conv2d"
    stage_strides: tuple[tuple[int, int], ...] = ((2, 2), (2, 2), (2, 1), (2, 1), (2, 1))
    expected_h: int = 2
    bilstm_layers: int = 1
    temporal: bool = True
    orientation: bool = True
    temporal_norm: str = "batch"
    use_bilstm: bool = True
    sequence_head: str = "bilstm"
    conformer_layers: int = 2
    conformer_heads: int = 4
    conformer_ffn_mult: float = 1.5
    conformer_conv_kernel: int = 9
    conformer_dropout: float | None = None
    conformer_alibi_x: bool = False
    column_attention: bool = False
    width_stride: int = 4

    # Vocabulary, row-only policy & teacher distillation parameters
    source_vocab_path: Path | None = None
    row_policy: str = "all"  # "all" | "new_rows_only" | "selected_rows"
    selected_row_ids: tuple[int, ...] = ()
    new_row_init: str = "below_blank"  # "below_blank" | "constant"
    new_row_blank_margin: float = 8.0
    teacher_ckpt: Path | None = None
    teacher_key: str | None = "raw"
    expected_teacher_sha: str | None = None
    teacher_vocab_path: Path | None = None
    teacher_kl_weight: float = 1.0
    teacher_kl_temperature: float = 2.0
    teacher_kl_exact_only: bool = False  # apply KL only on samples where teacher greedy pred == y_true
    teacher_kl_max_blank_prob: float | None = None  # frame-level gate: only apply KL where P_teacher(blank) < thresh
    teacher_arch_name: str | None = None  # optional distinct ARCH_SPECS key for cross-arch distillation (e.g. L5 -> L6)

    # Mixed CTC + verified blank NLL & preflight/coverage policies
    blank_nll_weight: float = 1.0
    ctc_zero_infinity: bool = False
    strict_finite_loss: bool = True
    preflight_strict: bool = True
    strict_negative_verification: bool = True
    audit_scope: str = "full"  # "full" | "smoke_override"
    expected_negative_fraction: float | None = None
    negative_fraction_tolerance: float = 0.01
    coverage_floors: dict[str, dict[str, Any]] = field(default_factory=dict)

    # Mandatory new-CTC-character curriculum gate (Stage A row-only -> Stage B full)
    new_char_ledger_path: Path | None = None
    stage_a_receipt_path: Path | None = None
    allow_direct_head_expansion: bool = False
    min_new_char_synth_per_epoch: int | None = None

    # Freeze / unfreeze & per-module LR parameters
    frozen_modules: tuple[str, ...] = ()
    freeze_bn_affine: bool = False
    freeze_bn_buffers: bool = True
    unfreeze_bn_after_epoch: int | None = None
    allow_live_bn_buffers: bool = False
    bn_momentum: float | None = None
    input_norm_mode: str = "imagenet"  # "imagenet" | "per_crop_std"
    input_norm_std_floor: float = 1e-3
    input_norm_valid_only: bool = False
    teacher_input_norm_mode: str | None = None  # defaults to input_norm_mode when None
    module_lrs: dict[str, float] = field(default_factory=lambda: {
        "encoder": 2e-7,
        "projection": 1e-6,
        "condition": 1e-6,
        "temporal": 1e-6,
        "recurrent": 1e-6,
        "classifier": 1e-6,
    })
    default_lr: float = 1e-6
    weight_decay: float = 1e-4
    weight_decay_policy: str = "all"
    grad_clip_norm: float = 5.0

    # Schedule, EMA & saving parameters
    epochs: int = 5
    batch_size: int = 32
    warmup_steps: int = 200
    min_lr_ratio: float = 0.1
    ema_decay: float = 0.998
    save_every_steps: tuple[int, ...] = ()
    save_each_epoch: bool = True
    requires_fixed_plan: bool = False
    expected_fixed_batches: int | None = None
    num_workers: int = 4
    seed: int = 20261173
    use_bf16: bool = True
    verify_nonzero_cond_grad: bool = True
    smoke_only: bool = False
    val_manifest: Path | None = None
    early_stop_patience: int = 0
    early_stop_min_delta: float = 1e-4

    def __post_init__(self):
        self.base_dir = Path(self.base_dir)
        self.source_ckpt = Path(self.source_ckpt)
        self.out_dir = Path(self.out_dir)
        self.rendered_manifest = Path(self.rendered_manifest)
        if self.vocab_path is not None:
            self.vocab_path = Path(self.vocab_path)
        if self.source_vocab_path is not None:
            self.source_vocab_path = Path(self.source_vocab_path)
        if self.val_manifest is not None:
            self.val_manifest = Path(self.val_manifest)
        if self.teacher_ckpt is not None:
            self.teacher_ckpt = Path(self.teacher_ckpt)
        if self.teacher_vocab_path is not None:
            self.teacher_vocab_path = Path(self.teacher_vocab_path)
        if self.plan_path is not None:
            self.plan_path = Path(self.plan_path)
        if self.resume_ckpt is not None:
            self.resume_ckpt = Path(self.resume_ckpt)
        if self.new_char_ledger_path is not None:
            self.new_char_ledger_path = Path(self.new_char_ledger_path)
        if self.stage_a_receipt_path is not None:
            self.stage_a_receipt_path = Path(self.stage_a_receipt_path)
        if self.arch_name is not None:
            if self.arch_name not in ARCH_SPECS:
                raise ValueError(f"Unknown arch_name={self.arch_name!r}; available={sorted(ARCH_SPECS)}")
            spec = ARCH_SPECS[self.arch_name]
            self.height_pool = spec["height_pool"]
            self.stage_strides = tuple(tuple(s) for s in spec["stage_strides"])
            self.expected_h = int(spec["expected_h"])
            self.bilstm_layers = int(spec.get("bilstm_layers", 0))
            if "use_bilstm" in spec:
                self.use_bilstm = bool(spec["use_bilstm"])
            if "temporal" in spec:
                self.temporal = bool(spec["temporal"])
            if "sequence_head" in spec:
                self.sequence_head = str(spec["sequence_head"])
            if "conformer_layers" in spec:
                self.conformer_layers = int(spec["conformer_layers"])
            if "conformer_heads" in spec:
                self.conformer_heads = int(spec["conformer_heads"])
            if "conformer_ffn_mult" in spec:
                self.conformer_ffn_mult = float(spec["conformer_ffn_mult"])
            if "conformer_conv_kernel" in spec:
                self.conformer_conv_kernel = int(spec["conformer_conv_kernel"])
            if self.conformer_dropout is None:
                self.conformer_dropout = float(spec.get("conformer_dropout", 0.1))
            if "conformer_alibi_x" in spec:
                self.conformer_alibi_x = bool(spec["conformer_alibi_x"])
            if "column_attention" in spec:
                self.column_attention = bool(spec["column_attention"])
            if "backbone" in spec:
                self.backbone = str(spec["backbone"])
            if "drop_path_rate" in spec:
                self.drop_path_rate = float(spec["drop_path_rate"])
            if "in_channels" in spec:
                self.in_channels = int(spec["in_channels"])
            if "aux_spatial_head" in spec:
                self.aux_spatial_head = bool(spec["aux_spatial_head"])
            if "self_cond_refiner" in spec:
                self.self_cond_refiner = bool(spec["self_cond_refiner"])
            if "aux_spatial_gate" in spec:
                self.aux_spatial_gate = bool(spec["aux_spatial_gate"])
        if self.conformer_dropout is None:
            self.conformer_dropout = 0.1
        if self.row_policy not in ("all", "new_rows_only", "selected_rows"):
            raise ValueError(f"Unknown row_policy={self.row_policy!r}")
        if self.row_policy in ("new_rows_only", "selected_rows"):
            # Row-only stage freezes condition/encoder/etc.
            self.verify_nonzero_cond_grad = False
        if "condition" in self.frozen_modules:
            self.verify_nonzero_cond_grad = False


def preset_module_policy(preset: str) -> dict[str, Any]:
    """Return parameter-control presets matching V68-V73 recipes."""
    presets = {
        "v72_arm_a": {
            "frozen_modules": ("encoder", "projection", "condition", "temporal"),
            "freeze_bn_affine": True,
            "module_lrs": {"recurrent": 1e-5, "classifier": 1e-6},
            "epochs": 1,
            "save_every_steps": (500, 1000, 1500, 2000),
            "save_each_epoch": False,
            "requires_fixed_plan": True,
            "expected_fixed_batches": 2000,
        },
        "v72_arm_b": {
            "frozen_modules": (),
            "freeze_bn_affine": False,
            "module_lrs": {
                "encoder": 2e-7,
                "projection": 1e-6,
                "condition": 1e-6,
                "temporal": 1e-6,
                "recurrent": 1e-5,
                "classifier": 1e-6,
            },
            "epochs": 1,
            "save_every_steps": (500, 1000, 1500, 2000),
            "save_each_epoch": False,
            "requires_fixed_plan": True,
            "expected_fixed_batches": 2000,
        },
        "v73": {
            "frozen_modules": (),
            "freeze_bn_affine": False,
            "module_lrs": {
                "encoder": 2e-7,
                "projection": 1e-6,
                "condition": 1e-6,
                "temporal": 1e-6,
                "recurrent": 1e-6,
                "classifier": 1e-6,
            },
            "epochs": 5,
            "save_every_steps": (),
            "save_each_epoch": True,
            "requires_fixed_plan": False,
            "expected_fixed_batches": None,
        },
        "two_stage_a4_new_rows": {
            "arch_name": "h4_k41",
            "row_policy": "new_rows_only",
            "frozen_modules": ("encoder", "projection", "condition", "temporal", "recurrent"),
            "freeze_bn_affine": True,
            "freeze_bn_buffers": True,
            "module_lrs": {"classifier": 1e-3},
            "weight_decay": 0.01,
            "weight_decay_policy": "exclude_norm_bias",
            "grad_clip_norm": 1.0,
            "ema_decay": 0.999,
            "epochs": 4,
            "batch_size": 64,
            "warmup_steps": 100,
            "blank_nll_weight": 1.0,
            "teacher_kl_weight": 1.0,
            "teacher_kl_temperature": 2.0,
            "expected_negative_fraction": 0.05,
            "save_every_steps": (),
            "save_each_epoch": True,
            "requires_fixed_plan": False,
            "expected_fixed_batches": None,
            "default_stream_ratios": {
                "synth_newchar": 0.40,
                "synth_broad_retention": 0.35,
                "old_yolo": 0.20,
                "verified_blank_negative": 0.05,
            },
        },
        "two_stage_b2_full": {
            "arch_name": "h4_k41",
            "row_policy": "all",
            "frozen_modules": (),
            "freeze_bn_affine": False,
            "freeze_bn_buffers": True,
            "module_lrs": {
                "encoder": 5e-7,
                "recurrent": 1e-6,
                "projection": 1e-5,
                "condition": 1e-5,
                "temporal": 1e-5,
                "classifier": 1e-4,
            },
            "weight_decay": 0.01,
            "weight_decay_policy": "exclude_norm_bias",
            "grad_clip_norm": 1.0,
            "ema_decay": 0.999,
            "epochs": 2,
            "batch_size": 64,
            "warmup_steps": 200,
            "blank_nll_weight": 1.0,
            "teacher_kl_weight": 1.0,
            "teacher_kl_temperature": 2.0,
            "expected_negative_fraction": 0.05,
            "save_every_steps": (),
            "save_each_epoch": True,
            "requires_fixed_plan": False,
            "expected_fixed_batches": None,
            "default_stream_ratios": {
                "new_real_train": 0.40,
                "old_yolo": 0.20,
                "synth_newchar": 0.20,
                "synth_broad_retention": 0.15,
                "verified_blank_negative": 0.05,
            },
        },
    }
    if preset not in presets:
        raise ValueError(f"Unknown preset {preset!r}; available={sorted(presets)}")
    return presets[preset]


def audit_epoch_coverage(
    records: list[dict[str, Any]],
    *,
    coverage_floors: dict[str, dict[str, Any]] | None = None,
    expected_negative_fraction: float | None = None,
    negative_fraction_tolerance: float = 0.01,
    audit_scope: str = "full",
    raise_on_violation: bool = True,
) -> dict[str, Any]:
    """Audit per-epoch stream mix, negative quota, and required per-character coverage floors."""
    total = len(records)
    stream_counts = Counter(str(r.get("stream", "unknown")) for r in records)
    neg_count = sum(1 for r in records if bool(r.get("is_negative", False)))
    neg_frac = neg_count / max(1, total)

    violations: list[str] = []
    if expected_negative_fraction is not None and audit_scope == "full":
        if abs(neg_frac - expected_negative_fraction) > negative_fraction_tolerance + 1e-12:
            violations.append(
                f"negative_fraction={neg_frac:.4f} outside target {expected_negative_fraction:.4f} +/- {negative_fraction_tolerance:.4f}"
            )

    floor_reports: dict[str, Any] = {}
    for group_name, spec in (coverage_floors or {}).items():
        chars = list(spec.get("chars", []))
        min_occ = int(spec.get("min_per_epoch", 100))
        stream_filter = spec.get("stream_filter")
        stream_prefix = spec.get("stream_prefix")
        counts: Counter[str] = Counter()
        for r in records:
            if bool(r.get("is_negative", False)):
                continue
            st = str(r.get("stream", ""))
            if stream_filter and st != str(stream_filter):
                continue
            if stream_prefix and not st.startswith(str(stream_prefix)):
                continue
            for ch in str(r.get("canonical_text", "")):
                counts[ch] += 1
        per_char = {ch: int(counts.get(ch, 0)) for ch in chars}
        below = {ch: cnt for ch, cnt in per_char.items() if cnt < min_occ}
        floor_reports[group_name] = {
            "n_chars": len(chars),
            "min_per_epoch_required": min_occ,
            "stream_filter": stream_filter,
            "stream_prefix": stream_prefix,
            "min_observed": min(per_char.values()) if per_char else 0,
            "max_observed": max(per_char.values()) if per_char else 0,
            "below_floor": below,
        }
        if len(chars) <= 256:
            floor_reports[group_name]["per_char"] = per_char
        if below and audit_scope == "full":
            violations.append(f"{group_name} has {len(below)} char(s) below floor {min_occ}: {list(below.items())[:5]}")

    report = {
        "audit_scope": audit_scope,
        "total_records": total,
        "negative_count": neg_count,
        "negative_fraction": round(neg_frac, 6),
        "expected_negative_fraction": expected_negative_fraction,
        "stream_counts": dict(stream_counts),
        "coverage_floors": floor_reports,
        "violations": violations,
        "passed": len(violations) == 0,
    }
    if raise_on_violation and violations:
        raise ValueError(f"Epoch coverage audit failed ({audit_scope}): {violations}")
    return report


# ---------------------------------------------------------------------------
# Batch Sampling Strategies
# ---------------------------------------------------------------------------


class BatchSamplingStrategy(ABC):
    """Strategy that constructs a PyTorch Sampler and reports planned total steps."""

    @abstractmethod
    def make_sampler(self, records: list[dict], config: TrainConfig) -> Sampler[list[int]]:
        ...

    @abstractmethod
    def total_steps(self, sampler: Sampler[list[int]], config: TrainConfig) -> int:
        ...

    def on_epoch_start(self, sampler: Sampler[list[int]], epoch: int) -> None:
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)


class _FixedPlanSampler(Sampler[list[int]]):
    def __init__(self, batches: list[list[int]]):
        self.batches = batches

    def __iter__(self):
        yield from self.batches

    def __len__(self) -> int:
        return len(self.batches)


class FixedPlanBatchStrategy(BatchSamplingStrategy):
    """Replays an exact precomputed batch plan (e.g. V64/V72 2,000x32 matched plan)."""

    def __init__(self, plan_path: Path, expected_batches: int | None = None):
        self.plan_path = Path(plan_path)
        self.expected_batches = expected_batches

    def make_sampler(self, records: list[dict], config: TrainConfig) -> Sampler[list[int]]:
        plan = json.loads(self.plan_path.read_text(encoding="utf-8"))
        batches = plan.get("batches")
        if not isinstance(batches, list) or not batches:
            raise ValueError(f"Fixed plan {self.plan_path} has no batches")
        expected = self.expected_batches if self.expected_batches is not None else config.expected_fixed_batches
        if expected is not None and len(batches) != expected:
            raise ValueError(
                f"Fixed plan {self.plan_path} has {len(batches)} batches, expected {expected}"
            )
        n_records = len(records)
        for bi, b in enumerate(batches):
            if not b or any((not isinstance(idx, int) or idx < 0 or idx >= n_records) for idx in b):
                raise ValueError(f"Fixed plan {self.plan_path} batch {bi} contains out-of-range indices for {n_records} records")
        return _FixedPlanSampler(batches)

    def total_steps(self, sampler: Sampler[list[int]], config: TrainConfig) -> int:
        return len(sampler) * config.epochs


class _BucketEpochSampler(Sampler[list[int]]):
    def __init__(self, records: list[dict], batch_size: int = 32, seed: int = 20261173):
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        self.by_bucket: dict[int, list[int]] = defaultdict(list)
        for i, r in enumerate(records):
            self.by_bucket[int(r.get("bucket", r.get("canvas", 512)))].append(i)
        self._num_batches = sum((len(idxs) + batch_size - 1) // batch_size for idxs in self.by_bucket.values())

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 9973)
        batches: list[list[int]] = []
        for _, idxs in sorted(self.by_bucket.items()):
            pool = list(idxs)
            rng.shuffle(pool)
            for s in range(0, len(pool), self.batch_size):
                batches.append(pool[s : s + self.batch_size])
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return self._num_batches


class BucketEpochBatchStrategy(BatchSamplingStrategy):
    """Full-pass bucketed batching with drop_last=False (used in V65, V68-V71, V73)."""

    def make_sampler(self, records: list[dict], config: TrainConfig) -> Sampler[list[int]]:
        return _BucketEpochSampler(records, batch_size=config.batch_size, seed=config.seed)

    def total_steps(self, sampler: Sampler[list[int]], config: TrainConfig) -> int:
        return len(sampler) * config.epochs


# ---------------------------------------------------------------------------
# Evaluation Guard Strategies
# ---------------------------------------------------------------------------


class GuardStrategy(ABC):
    """Strategy for evaluating candidate eligibility against a source baseline vector."""

    @abstractmethod
    def check(self, cand_vec: dict[str, Any], src_vec: dict[str, Any]) -> dict[str, Any]:
        ...


class V65ShortGuardStrategy(GuardStrategy):
    """Standard V65/V72/V73 regression guards on heldout cohorts + V65 probe improvement."""

    def check(self, cand_vec: dict[str, Any], src_vec: dict[str, Any]) -> dict[str, Any]:
        guards = {
            "g1_digits_heldout_le_src_plus_001": cand_vec["digits_heldout_cer"] <= src_vec["digits_heldout_cer"] + 0.01 + 1e-12,
            "g2_price_exact_ge_src_minus_002": cand_vec["price_exact_rate"] >= src_vec["price_exact_rate"] - 0.02 - 1e-12,
            "g3_brackets_heldout_le_src_plus_001": cand_vec["brackets_heldout_cer"] <= src_vec["brackets_heldout_cer"] + 0.01 + 1e-12,
            "g4_long512_clean_le_src_plus_001": cand_vec["long512_clean_cer"] <= src_vec["long512_clean_cer"] + 0.01 + 1e-12,
            "g5_long512_noisy_le_src_plus_001": cand_vec["long512_noisy_cer"] <= src_vec["long512_noisy_cer"] + 0.01 + 1e-12,
            "g6_original_bucket_le_src_plus_001": cand_vec["original_bucket_cer"] <= src_vec["original_bucket_cer"] + 0.01 + 1e-12,
            "g7_probe_v65_macro_cer_improves": cand_vec["probe_v65_macro_cer_1_2_sml"] < src_vec["probe_v65_macro_cer_1_2_sml"] - 1e-12,
        }
        return {"passed_all": all(guards.values()), "guards": guards}


class NativeHVGuardStrategy(GuardStrategy):
    """Original V68-V71 native-vertical & horizontal 2400-sample source-relative guards."""

    def check(self, cand_vec: dict[str, Any], src_vec: dict[str, Any]) -> dict[str, Any]:
        guards = {
            "g_vert_probe_vertical_le_src_plus_001": cand_vec["vert_probe_vertical_cer"] <= src_vec["vert_probe_vertical_cer"] + 0.01 + 1e-12,
            "g_vert_probe_horiz_le_src_plus_001": cand_vec["vert_probe_horizontal_cer"] <= src_vec["vert_probe_horizontal_cer"] + 0.01 + 1e-12,
        }
        return {"passed_all": all(guards.values()), "guards": guards}


class CompositeGuardStrategy(GuardStrategy):
    """Combines multiple GuardStrategy instances with logical AND."""

    def __init__(self, *strategies: GuardStrategy):
        self.strategies = strategies

    def check(self, cand_vec: dict[str, Any], src_vec: dict[str, Any]) -> dict[str, Any]:
        merged: dict[str, bool] = {}
        for strat in self.strategies:
            merged.update(strat.check(cand_vec, src_vec)["guards"])
        return {"passed_all": all(merged.values()), "guards": merged}
