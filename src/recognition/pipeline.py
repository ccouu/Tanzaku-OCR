"""Unified recognition pipeline CLI (`python -m src.recognition.pipeline`).

Delegates 100% of rendering, preflight, loss, EMA, and training execution to `src/recognition/`.
Supports:
- `render`: deterministic rendering via `unified_renderer.render_specs`
- `assemble`: declarative manifest assembly (combining rendered synth + real/verified-negative streams with quotas)
- `preflight`: central CTC/geometry/vocab/negative preflight via `manifest_schema.validate_manifest_preflight`
- `smoke`: short 2-step preflight+train smoke via `trainer_v2.run_training`
- `train`: single-stage training / resume via `trainer_v2.run_training`
- `pipeline`: full config-driven render -> assemble -> Stage A -> Stage B sequence with runner-compatible
  `checkpoints/stage_*/{checksums.json,train_audit.json}`, root `artifact_checksums.json`, and outer `DONE.json` last.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import random
from typing import Any

from src.common.paths import resolve_path
from src.recognition.checkpointing import sha256_file
from src.recognition.manifest_schema import (
    load_manifest_records,
    validate_manifest_preflight,
    write_manifest_records,
)
from src.recognition.new_char_gate import load_and_verify_ledger
from src.recognition.render.real_view_augment import RealAugConfig, materialize_real_views
from src.recognition.render.unified_renderer import RendererConfig, render_specs
from src.recognition.strategies import TrainConfig, preset_module_policy
from src.recognition.trainer_v2 import run_training

REQUIRED_PACKAGES = ("torch", "numpy", "Pillow", "timm", "fonttools")


def collect_runtime_environment() -> dict[str, Any]:
    """Capture Python/platform and required package versions (including timm and fonttools)."""
    versions: dict[str, str | None] = {}
    missing: list[str] = []
    for pkg in REQUIRED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
            missing.append(pkg)
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "required_packages": list(REQUIRED_PACKAGES),
        "installed_versions": versions,
        "missing_required_packages": missing,
    }


def _resolve_path(base_dir: Path, raw: str | None) -> Path | None:
    if raw is None:
        return None
    p = Path(raw)
    return resolve_path(p if p.is_absolute() else base_dir / p)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _expand_stream_quota(
    records: list[dict[str, Any]],
    target_count: int | None,
    *,
    seed: int,
    stream_override: str | None = None,
    kl_mask_override: bool | None = None,
) -> list[dict[str, Any]]:
    """Expand/sample a stream deterministically, covering every unique record once before balanced repeats."""
    if not records:
        if target_count and target_count > 0:
            raise ValueError(f"Cannot expand empty stream to target_count={target_count}")
        return []
    rng = random.Random(seed)
    n = len(records)
    want = n if target_count is None else int(target_count)
    if want <= 0:
        return []

    selected_indices: list[int] = []
    full_passes, rem = divmod(want, n)
    for _ in range(full_passes):
        order = list(range(n))
        rng.shuffle(order)
        selected_indices.extend(order)
    if rem > 0:
        order = list(range(n))
        rng.shuffle(order)
        selected_indices.extend(order[:rem])

    out: list[dict[str, Any]] = []
    occ_counter: dict[str, int] = {}
    for idx in selected_indices:
        rec = dict(records[idx])
        base_id = str(rec["record_id"])
        rep_k = occ_counter.get(base_id, 0)
        occ_counter[base_id] = rep_k + 1
        if rep_k > 0:
            rec["record_id"] = f"{base_id}__rep{rep_k:04d}"
        if stream_override is not None:
            rec["stream"] = stream_override
        if kl_mask_override is not None and not bool(rec.get("is_negative", False)):
            rec["kl_mask"] = bool(kl_mask_override)
        out.append(rec)
    return out


def assemble_manifest_job(job: dict[str, Any], base_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Declaratively assemble a combined training manifest from multiple input manifests with quotas."""
    seed = int(job.get("seed", 20261122))
    combined: list[dict[str, Any]] = []
    input_summaries: list[dict[str, Any]] = []
    for idx, src in enumerate(job.get("inputs", [])):
        in_path = _resolve_path(base_dir, src["manifest"])
        if in_path is None or not in_path.is_file():
            if src.get("optional", False):
                continue
            raise FileNotFoundError(f"Assemble input manifest not found: {in_path}")
        recs = load_manifest_records(in_path)
        s_filter = src.get("stream_filter")
        if s_filter is not None:
            recs = [r for r in recs if str(r.get("stream", "")) == str(s_filter)]
        target_n = src.get("target_count")
        expanded = _expand_stream_quota(
            recs,
            int(target_n) if target_n is not None else None,
            seed=seed + idx * 1009,
            stream_override=src.get("stream"),
            kl_mask_override=src.get("kl_mask"),
        )
        combined.extend(expanded)
        input_summaries.append({
            "manifest": str(src["manifest"]),
            "stream_filter": s_filter,
            "source_records": len(recs),
            "assembled_records": len(expanded),
            "stream": src.get("stream"),
        })

    out_path = _resolve_path(base_dir, job["out_manifest"])
    assert out_path is not None
    sha = write_manifest_records(out_path, combined)

    plan_info: dict[str, Any] | None = None
    if job.get("out_fixed_plan"):
        plan_bs = int(job.get("fixed_plan_batch_size", 64))
        if plan_bs <= 0 or len(combined) % plan_bs != 0:
            raise ValueError(
                f"Cannot build exact fixed plan for {len(combined)} records with batch_size={plan_bs} (not divisible)"
            )
        plan_rng = random.Random(seed + 7919)
        by_bucket: dict[int, list[int]] = {}
        for i, r in enumerate(combined):
            b = int(r.get("bucket", r.get("canvas", 512)))
            by_bucket.setdefault(b, []).append(i)
        batches: list[list[int]] = []
        leftovers: list[int] = []
        for b in sorted(by_bucket):
            idxs = list(by_bucket[b])
            plan_rng.shuffle(idxs)
            full_end = (len(idxs) // plan_bs) * plan_bs
            for s in range(0, full_end, plan_bs):
                batches.append(idxs[s : s + plan_bs])
            leftovers.extend(idxs[full_end:])
        for s in range(0, len(leftovers), plan_bs):
            batches.append(leftovers[s : s + plan_bs])
        plan_rng.shuffle(batches)
        expected_b = len(combined) // plan_bs
        if len(batches) != expected_b or any(len(b) != plan_bs for b in batches):
            raise RuntimeError(f"Fixed plan invariant violated: {len(batches)} batches vs expected {expected_b}")
        plan_path = _resolve_path(base_dir, job["out_fixed_plan"])
        assert plan_path is not None
        _write_json_atomic(
            plan_path,
            {
                "schema_version": 1,
                "seed": seed,
                "batch_size": plan_bs,
                "total_records": len(combined),
                "total_batches": len(batches),
                "mixed_bucket_tail_batches": len(leftovers) // plan_bs,
                "batches": batches,
            },
        )
        plan_info = {
            "out_fixed_plan": str(job["out_fixed_plan"]),
            "out_fixed_plan_sha256": sha256_file(plan_path),
            "batch_size": plan_bs,
            "total_batches": len(batches),
            "mixed_bucket_tail_batches": len(leftovers) // plan_bs,
        }

    audit = {
        "name": job.get("name", "assemble"),
        "out_manifest": str(job["out_manifest"]),
        "out_manifest_sha256": sha,
        "total_records": len(combined),
        "negative_count": sum(1 for r in combined if bool(r.get("is_negative", False))),
        "kl_positive_count": sum(1 for r in combined if bool(r.get("kl_mask", False)) and not bool(r.get("is_negative", False))),
        "kl_unmasked_positive_count": sum(1 for r in combined if not bool(r.get("kl_mask", False)) and not bool(r.get("is_negative", False))),
        "inputs": input_summaries,
        "fixed_plan": plan_info,
    }
    if job.get("out_audit"):
        _write_json_atomic(_resolve_path(base_dir, job["out_audit"]), audit)
    return combined, audit


def _resolve_coverage_floors(raw_floors: dict[str, Any], base_dir: Path) -> dict[str, dict[str, Any]]:
    """Resolve declarative coverage floor specs (including `chars_from_vocab_diff`)."""
    resolved: dict[str, dict[str, Any]] = {}
    for group_name, spec in (raw_floors or {}).items():
        s = dict(spec)
        diff_cfg = s.pop("chars_from_vocab_diff", None)
        if diff_cfg is not None:
            src_v_path = _resolve_path(base_dir, diff_cfg["source_vocab"])
            tgt_v_path = _resolve_path(base_dir, diff_cfg["target_vocab"])
            assert src_v_path is not None and tgt_v_path is not None
            src_c2i = json.loads(src_v_path.read_text(encoding="utf-8"))["char_to_id"]
            tgt_c2i = json.loads(tgt_v_path.read_text(encoding="utf-8"))["char_to_id"]
            s["chars"] = sorted(set(tgt_c2i.keys()) - set(src_c2i.keys()), key=ord)
        resolved[group_name] = s
    return resolved


def _train_config_from_dict(
    stage_cfg: dict[str, Any],
    base_dir: Path,
    *,
    smoke_override: bool = False,
    job_id_override: str | None = None,
) -> TrainConfig:
    preset_name = stage_cfg.get("preset")
    policy = preset_module_policy(preset_name) if preset_name else {}
    merged_lrs = dict(policy.get("module_lrs", {}))
    merged_lrs.update(stage_cfg.get("module_lrs", {}))

    return TrainConfig(
        stage_name=str(stage_cfg.get("stage_name") or preset_name or "stage"),
        base_dir=base_dir,
        source_ckpt=_resolve_path(base_dir, stage_cfg.get("source_ckpt", "payload/source_ckpt.pt")),
        source_key=stage_cfg.get("source_key", "raw"),
        expected_source_sha=stage_cfg.get("expected_source_sha"),
        out_dir=_resolve_path(base_dir, stage_cfg["out_dir"]),
        rendered_manifest=_resolve_path(base_dir, stage_cfg["rendered_manifest"]),
        vocab_path=_resolve_path(base_dir, stage_cfg.get("vocab_path")),
        source_vocab_path=_resolve_path(base_dir, stage_cfg.get("source_vocab_path")),
        plan_path=_resolve_path(base_dir, stage_cfg.get("plan_path")),
        resume_ckpt=_resolve_path(base_dir, stage_cfg.get("resume_ckpt")),
        job_id=job_id_override if job_id_override is not None else stage_cfg.get("job_id"),
        arch_name=stage_cfg.get("arch_name", policy.get("arch_name")),
        width_stride=int(stage_cfg.get("width_stride", 4)),
        row_policy=str(stage_cfg.get("row_policy", policy.get("row_policy", "all"))),
        selected_row_ids=tuple(int(x) for x in stage_cfg.get("selected_row_ids", ())),
        new_row_init=str(stage_cfg.get("new_row_init", "below_blank")),
        new_row_blank_margin=float(stage_cfg.get("new_row_blank_margin", 8.0)),
        teacher_ckpt=_resolve_path(base_dir, stage_cfg.get("teacher_ckpt")),
        teacher_key=stage_cfg.get("teacher_key", "raw"),
        expected_teacher_sha=stage_cfg.get("expected_teacher_sha"),
        teacher_vocab_path=_resolve_path(base_dir, stage_cfg.get("teacher_vocab_path")),
        teacher_kl_weight=float(stage_cfg.get("teacher_kl_weight", policy.get("teacher_kl_weight", 1.0))),
        teacher_kl_temperature=float(stage_cfg.get("teacher_kl_temperature", policy.get("teacher_kl_temperature", 2.0))),
        blank_nll_weight=float(stage_cfg.get("blank_nll_weight", policy.get("blank_nll_weight", 1.0))),
        ctc_zero_infinity=bool(stage_cfg.get("ctc_zero_infinity", False)),
        strict_finite_loss=bool(stage_cfg.get("strict_finite_loss", True)),
        preflight_strict=bool(stage_cfg.get("preflight_strict", True)),
        strict_negative_verification=bool(stage_cfg.get("strict_negative_verification", True)),
        audit_scope="smoke_override" if smoke_override else str(stage_cfg.get("audit_scope", "full")),
        expected_negative_fraction=stage_cfg.get("expected_negative_fraction", policy.get("expected_negative_fraction")),
        new_char_ledger_path=_resolve_path(base_dir, stage_cfg.get("new_char_ledger_path")),
        stage_a_receipt_path=_resolve_path(base_dir, stage_cfg.get("stage_a_receipt_path")),
        allow_direct_head_expansion=bool(stage_cfg.get("allow_direct_head_expansion", False)),
        min_new_char_synth_per_epoch=(
            int(stage_cfg["min_new_char_synth_per_epoch"])
            if stage_cfg.get("min_new_char_synth_per_epoch") is not None
            else None
        ),
        negative_fraction_tolerance=float(stage_cfg.get("negative_fraction_tolerance", 0.01)),
        coverage_floors=_resolve_coverage_floors(stage_cfg.get("coverage_floors", {}), base_dir),
        frozen_modules=tuple(stage_cfg.get("frozen_modules", policy.get("frozen_modules", ()))),
        freeze_bn_affine=bool(stage_cfg.get("freeze_bn_affine", policy.get("freeze_bn_affine", False))),
        freeze_bn_buffers=bool(stage_cfg.get("freeze_bn_buffers", policy.get("freeze_bn_buffers", True))),
        unfreeze_bn_after_epoch=(
            int(stage_cfg["unfreeze_bn_after_epoch"])
            if stage_cfg.get("unfreeze_bn_after_epoch") is not None
            else None
        ),
        allow_live_bn_buffers=bool(stage_cfg.get("allow_live_bn_buffers", False)),
        bn_momentum=(
            float(stage_cfg["bn_momentum"])
            if stage_cfg.get("bn_momentum") is not None
            else None
        ),
        input_norm_mode=str(stage_cfg.get("input_norm_mode", "imagenet")),
        input_norm_std_floor=float(stage_cfg.get("input_norm_std_floor", 1e-3)),
        input_norm_valid_only=bool(stage_cfg.get("input_norm_valid_only", False)),
        teacher_input_norm_mode=(
            str(stage_cfg["teacher_input_norm_mode"])
            if stage_cfg.get("teacher_input_norm_mode") is not None
            else None
        ),
        module_lrs=merged_lrs,
        default_lr=float(stage_cfg.get("default_lr", 1e-6)),
        weight_decay=float(stage_cfg.get("weight_decay", policy.get("weight_decay", 1e-4))),
        weight_decay_policy=str(stage_cfg.get("weight_decay_policy", policy.get("weight_decay_policy", "all"))),
        grad_clip_norm=float(stage_cfg.get("grad_clip_norm", policy.get("grad_clip_norm", 5.0))),
        epochs=int(stage_cfg.get("epochs", policy.get("epochs", 1))),
        batch_size=int(stage_cfg.get("batch_size", policy.get("batch_size", 32))),
        warmup_steps=int(stage_cfg.get("warmup_steps", policy.get("warmup_steps", 200))),
        min_lr_ratio=float(stage_cfg.get("min_lr_ratio", 0.1)),
        ema_decay=float(stage_cfg.get("ema_decay", policy.get("ema_decay", 0.999))),
        save_every_steps=tuple(int(x) for x in stage_cfg.get("save_every_steps", policy.get("save_every_steps", ()))),
        save_each_epoch=bool(stage_cfg.get("save_each_epoch", policy.get("save_each_epoch", True))),
        requires_fixed_plan=bool(stage_cfg.get("requires_fixed_plan", policy.get("requires_fixed_plan", False))),
        expected_fixed_batches=stage_cfg.get("expected_fixed_batches", policy.get("expected_fixed_batches")),
        num_workers=int(stage_cfg.get("num_workers", 0)),
        seed=int(stage_cfg.get("seed", 20261122)),
        use_bf16=bool(stage_cfg.get("use_bf16", True)),
        smoke_only=smoke_override or bool(stage_cfg.get("smoke_only", False)),
        val_manifest=_resolve_path(base_dir, stage_cfg.get("val_manifest")),
        early_stop_patience=int(stage_cfg.get("early_stop_patience", 0)),
        early_stop_min_delta=float(stage_cfg.get("early_stop_min_delta", 1e-4)),
    )


def _record_artifact(inventory: dict[str, str], base_dir: Path, path: Path | None) -> None:
    if path is None:
        return
    p = Path(path).resolve()
    root = base_dir.resolve()
    if p.is_file() and p.is_relative_to(root):
        rel = p.relative_to(root).as_posix()
        inventory[rel] = sha256_file(p)


def _cmd_render(args: argparse.Namespace) -> dict[str, Any]:
    specs = [json.loads(l) for l in Path(args.specs_manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
    vocab_chars = None
    if args.vocab_path:
        v = json.loads(Path(args.vocab_path).read_text(encoding="utf-8"))
        vocab_chars = list(v["char_to_id"].keys())
    cfg = RendererConfig(
        base_seed=args.seed,
        enforce_ctc_min_width=not args.no_enforce_ctc_min_width,
        reuse_cached=not args.no_reuse_cached,
    )
    _, audit = render_specs(
        specs,
        fonts_dir=Path(args.fonts_dir),
        out_images_dir=Path(args.out_images_dir),
        rel_prefix=args.rel_prefix,
        vocab_chars=vocab_chars,
        config=cfg,
        workers=args.workers,
        manifest_out_path=Path(args.out_manifest),
        audit_out_path=Path(args.out_audit) if args.out_audit else None,
    )
    return audit


def _cmd_preflight(args: argparse.Namespace) -> dict[str, Any]:
    records = load_manifest_records(Path(args.manifest))
    vocab = json.loads(Path(args.vocab_path).read_text(encoding="utf-8"))
    src_vocab = json.loads(Path(args.source_vocab_path).read_text(encoding="utf-8"))["char_to_id"] if args.source_vocab_path else None
    report = validate_manifest_preflight(
        records,
        vocab["char_to_id"],
        images_root=Path(args.images_root) if args.images_root else None,
        width_stride=args.width_stride,
        check_images=bool(args.images_root),
        strict_negative_verification=not args.allow_unverified_negatives,
        source_char_to_id=src_vocab,
        raise_on_error=not args.no_raise,
    )
    return report.to_dict()


def _cmd_train_or_smoke(args: argparse.Namespace, *, smoke_override: bool) -> dict[str, Any]:
    cfg_path = resolve_path(args.config)
    cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    base_dir = resolve_path(args.base_dir or cfg_raw.get("base_dir", cfg_path.parent))
    stage_cfg = dict(cfg_raw)
    if args.resume_ckpt:
        stage_cfg["resume_ckpt"] = args.resume_ckpt
    tcfg = _train_config_from_dict(
        stage_cfg,
        base_dir,
        smoke_override=smoke_override,
        job_id_override=args.job_id,
    )
    return run_training(tcfg)


def _cmd_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    cfg_path = resolve_path(args.config)
    recipe = json.loads(cfg_path.read_text(encoding="utf-8"))
    base_dir = resolve_path(args.base_dir or recipe.get("base_dir", cfg_path.parent))
    job_id = args.job_id or recipe.get("job_id")
    artifact_inventory: dict[str, str] = {}
    _record_artifact(artifact_inventory, base_dir, cfg_path)

    results: dict[str, Any] = {
        "recipe": recipe.get("name", "unnamed"),
        "job_id": job_id,
        "runtime_environment": collect_runtime_environment(),
        "augment_real_audits": {},
        "render_audits": {},
        "assemble_audits": {},
        "stages": {},
    }

    # 0. Optional deterministic native-H64 mild photometric real-view augmentation jobs
    for aug_job in recipe.get("augment_real_jobs", []):
        in_mf = _resolve_path(base_dir, aug_job["input_manifest"])
        assert in_mf is not None
        in_recs = load_manifest_records(in_mf)
        acfg = RealAugConfig(**aug_job.get("aug_config", {}))
        out_mf = _resolve_path(base_dir, aug_job["out_manifest"])
        out_au = _resolve_path(base_dir, aug_job.get("out_audit")) if aug_job.get("out_audit") else None
        _, aaudit = materialize_real_views(
            in_recs,
            base_dir=base_dir,
            images_root=_resolve_path(base_dir, aug_job.get("images_root", "images")),
            out_images_dir=_resolve_path(base_dir, aug_job["out_images_dir"]),
            rel_prefix=str(aug_job.get("rel_prefix", "")),
            views_per_record=int(aug_job.get("views_per_record", 3)),
            target_total_count=int(aug_job["target_total_count"]) if aug_job.get("target_total_count") is not None else None,
            config=acfg,
            workers=int(aug_job.get("workers", 1)),
            manifest_out_path=out_mf,
            audit_out_path=out_au,
        )
        results["augment_real_audits"][aug_job["name"]] = aaudit
        _record_artifact(artifact_inventory, base_dir, out_mf)
        _record_artifact(artifact_inventory, base_dir, out_au)

    # 1. Optional render jobs
    for rjob in recipe.get("render_jobs", []):
        specs_p = _resolve_path(base_dir, rjob["specs_manifest"])
        specs = [json.loads(l) for l in specs_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        v_path = _resolve_path(base_dir, rjob.get("vocab_path"))
        vocab_chars = list(json.loads(v_path.read_text(encoding="utf-8"))["char_to_id"].keys()) if v_path else None
        rcfg = RendererConfig(**rjob.get("renderer_config", {}))
        out_mf = _resolve_path(base_dir, rjob["out_manifest"])
        out_au = _resolve_path(base_dir, rjob.get("out_audit")) if rjob.get("out_audit") else None
        _, raudit = render_specs(
            specs,
            fonts_dir=_resolve_path(base_dir, rjob["fonts_dir"]),
            out_images_dir=_resolve_path(base_dir, rjob["out_images_dir"]),
            rel_prefix=str(rjob.get("rel_prefix", "")),
            vocab_chars=vocab_chars,
            config=rcfg,
            workers=int(rjob.get("workers", 1)),
            manifest_out_path=out_mf,
            audit_out_path=out_au,
        )
        results["render_audits"][rjob["name"]] = raudit
        _record_artifact(artifact_inventory, base_dir, out_mf)
        _record_artifact(artifact_inventory, base_dir, out_au)
        _record_artifact(artifact_inventory, base_dir, v_path)

    # 2. Optional declarative manifest assembly jobs (combines rendered synth + real/neg streams with quotas)
    for ajob in recipe.get("assemble_jobs", []):
        _, aaudit = assemble_manifest_job(ajob, base_dir)
        results["assemble_audits"][ajob["name"]] = aaudit
        _record_artifact(artifact_inventory, base_dir, _resolve_path(base_dir, ajob["out_manifest"]))
        if ajob.get("out_audit"):
            _record_artifact(artifact_inventory, base_dir, _resolve_path(base_dir, ajob["out_audit"]))
        if ajob.get("out_fixed_plan"):
            _record_artifact(artifact_inventory, base_dir, _resolve_path(base_dir, ajob["out_fixed_plan"]))

    # 3. Sequential stages: NEVER write root DONE.json during individual stages (job_id=None on stage TrainConfig)
    prev_ckpt_path: Path | None = None
    prev_ckpt_sha: str | None = None
    prev_ckpt_arm: str = "raw"
    prev_receipt_path: Path | None = None
    stage_checksums: dict[str, dict[str, str]] = {}
    for scfg_raw in recipe.get("stages", []):
        scfg = dict(scfg_raw)
        skip_if_no_new = bool(scfg.pop("skip_if_no_new_chars", False))
        if skip_if_no_new and scfg.get("new_char_ledger_path"):
            ledger_p = _resolve_path(base_dir, scfg["new_char_ledger_path"])
            assert ledger_p is not None
            ledger = load_and_verify_ledger(ledger_p)
            _record_artifact(artifact_inventory, base_dir, ledger_p)
            if ledger["status"] == "no_new_characters" and not ledger.get("stage_a_required", False):
                st_name = str(scfg.get("stage_name") or "stage_a")
                src_p = _resolve_path(base_dir, scfg.get("source_ckpt", "payload/source_ckpt.pt"))
                assert src_p is not None
                prev_ckpt_path = src_p
                prev_ckpt_sha = sha256_file(src_p)
                prev_ckpt_arm = str(scfg.get("source_key", "raw"))
                prev_receipt_path = None
                results["stages"][st_name] = {
                    "stage": st_name,
                    "skipped": True,
                    "reason": "verified_no_new_characters",
                    "ledger_sha256": ledger["ledger_sha256"],
                    "passthrough_source_ckpt": str(src_p),
                    "passthrough_source_sha256": prev_ckpt_sha,
                    "passthrough_source_arm": prev_ckpt_arm,
                }
                continue

        if scfg.get("source_ckpt") == "@prev_stage_final_raw":
            if prev_ckpt_path is None:
                raise ValueError("Stage requested @prev_stage_final_raw but no previous stage ran")
            scfg["source_ckpt"] = str(prev_ckpt_path)
            scfg["source_key"] = prev_ckpt_arm
            if prev_ckpt_sha:
                scfg["expected_source_sha"] = prev_ckpt_sha
        if scfg.get("teacher_ckpt") == "@prev_stage_final_raw":
            if prev_ckpt_path is None:
                raise ValueError("Stage requested @prev_stage_final_raw teacher but no previous stage ran")
            scfg["teacher_ckpt"] = str(prev_ckpt_path)
            scfg["teacher_key"] = prev_ckpt_arm
            if prev_ckpt_sha:
                scfg["expected_teacher_sha"] = prev_ckpt_sha
        if scfg.get("stage_a_receipt_path") == "@prev_stage_receipt":
            scfg["stage_a_receipt_path"] = str(prev_receipt_path) if prev_receipt_path is not None else None

        # Pass job_id_override=None so trainer_v2 never writes outer DONE.json early
        scfg["job_id"] = None
        tcfg = _train_config_from_dict(scfg, base_dir, smoke_override=False, job_id_override=None)
        audit = run_training(tcfg)
        results["stages"][tcfg.stage_name] = audit
        stage_checksums[tcfg.stage_name] = dict(audit.get("checksums", {}))

        _record_artifact(artifact_inventory, base_dir, tcfg.vocab_path)
        _record_artifact(artifact_inventory, base_dir, tcfg.source_vocab_path)
        _record_artifact(artifact_inventory, base_dir, tcfg.new_char_ledger_path)
        _record_artifact(artifact_inventory, base_dir, tcfg.out_dir / "train_audit.json")
        _record_artifact(artifact_inventory, base_dir, tcfg.out_dir / "checksums.json")
        if audit.get("stage_a_receipt_path"):
            prev_receipt_path = Path(audit["stage_a_receipt_path"]).resolve()
            _record_artifact(artifact_inventory, base_dir, prev_receipt_path)
        if audit.get("stage_b_receipt_path"):
            _record_artifact(artifact_inventory, base_dir, Path(audit["stage_b_receipt_path"]).resolve())

        final_name = str(audit.get("final_ckpt_name") or f"epoch_{tcfg.epochs:02d}.pt")
        if final_name in audit["checksums"]:
            prev_ckpt_path = (tcfg.out_dir / final_name).resolve()
            prev_ckpt_sha = audit["checksums"][final_name]
            prev_ckpt_arm = "raw"

    # 4. Write pipeline summary, flat root artifact_checksums.json, and outer DONE.json LAST!
    summary_path = base_dir / "pipeline_summary.json"
    _write_json_atomic(summary_path, results)
    _record_artifact(artifact_inventory, base_dir, summary_path)

    inv_path = base_dir / "artifact_checksums.json"
    _write_json_atomic(inv_path, dict(sorted(artifact_inventory.items())))

    if job_id:
        _write_json_atomic(
            base_dir / "DONE.json",
            {
                "job_id": job_id,
                "recipe": results["recipe"],
                "artifact_manifest": "artifact_checksums.json",
                "stages": list(results["stages"].keys()),
                "checksums": stage_checksums,
            },
        )
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Unified recognition render / assemble / preflight / train / pipeline CLI")
    sub = ap.add_subparsers(dest="command", required=True)

    p_ren = sub.add_parser("render", help="Render positive + verified procedural-blank specs via unified_renderer")
    p_ren.add_argument("--specs-manifest", required=True)
    p_ren.add_argument("--fonts-dir", required=True)
    p_ren.add_argument("--out-images-dir", required=True)
    p_ren.add_argument("--out-manifest", required=True)
    p_ren.add_argument("--out-audit", default=None)
    p_ren.add_argument("--rel-prefix", default="")
    p_ren.add_argument("--vocab-path", default=None)
    p_ren.add_argument("--workers", type=int, default=1)
    p_ren.add_argument("--seed", type=int, default=20261122)
    p_ren.add_argument("--no-enforce-ctc-min-width", action="store_true")
    p_ren.add_argument("--no-reuse-cached", action="store_true")

    p_pre = sub.add_parser("preflight", help="Run central CTC/geometry/vocab/negative preflight on a manifest")
    p_pre.add_argument("--manifest", required=True)
    p_pre.add_argument("--vocab-path", required=True)
    p_pre.add_argument("--source-vocab-path", default=None)
    p_pre.add_argument("--images-root", default=None)
    p_pre.add_argument("--width-stride", type=int, default=4)
    p_pre.add_argument("--allow-unverified-negatives", action="store_true")
    p_pre.add_argument("--no-raise", action="store_true")

    p_smk = sub.add_parser("smoke", help="Run short preflight + 2-step smoke via trainer_v2")
    p_smk.add_argument("--config", required=True)
    p_smk.add_argument("--base-dir", default=None)
    p_smk.add_argument("--resume-ckpt", default=None)
    p_smk.add_argument("--job-id", default=None)

    p_trn = sub.add_parser("train", help="Run single training stage (or resume) via trainer_v2")
    p_trn.add_argument("--config", required=True)
    p_trn.add_argument("--base-dir", default=None)
    p_trn.add_argument("--resume-ckpt", default=None)
    p_trn.add_argument("--job-id", default=None)

    p_pip = sub.add_parser("pipeline", help="Run full config-driven render -> assemble -> Stage A -> Stage B sequence")
    p_pip.add_argument("--config", required=True)
    p_pip.add_argument("--base-dir", default=None)
    p_pip.add_argument("--job-id", default=None)

    args = ap.parse_args(argv)
    if args.command == "render":
        out = _cmd_render(args)
    elif args.command == "preflight":
        out = _cmd_preflight(args)
    elif args.command == "smoke":
        out = _cmd_train_or_smoke(args, smoke_override=True)
    elif args.command == "train":
        out = _cmd_train_or_smoke(args, smoke_override=False)
    elif args.command == "pipeline":
        out = _cmd_pipeline(args)
    else:
        raise ValueError(f"Unknown command: {args.command}")

    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
