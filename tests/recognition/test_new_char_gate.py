"""Regression tests for the mandatory new-CTC-character curriculum gate (Stage A row-only -> Stage B full)."""
from __future__ import annotations

import json
from pathlib import Path
import pytest
import torch
from PIL import Image

from src.recognition.checkpointing import sha256_file
from src.recognition.manifest_schema import make_manifest_record, write_manifest_records
from src.recognition.model import ARCH_SPECS, MenuRecognizer
from src.recognition.new_char_gate import (
    assert_stage_a_excludes_pending_real_crops,
    build_new_character_ledger,
    load_and_verify_ledger,
    verify_stage_a_receipt,
)
from src.recognition.pipeline import main as pipeline_main
from src.recognition.strategies import TrainConfig
from src.recognition.trainer_v2 import run_training


def _make_tiny_vocab(chars: list[str], path: Path) -> tuple[dict, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    c2i = {ch: i + 1 for i, ch in enumerate(chars)}
    vocab = {"characters": list(chars), "char_to_id": c2i, "id_to_char": {str(v): k for k, v in c2i.items()}}
    path.write_text(json.dumps(vocab, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return vocab, sha256_file(path)


def _make_tiny_ckpt(num_classes: int, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    m = MenuRecognizer(num_classes, pretrained=False, use_bilstm=True, **ARCH_SPECS["h4_k41"])
    torch.save({"raw": m.state_dict(), "ema": m.state_dict()}, path)
    return sha256_file(path)


def _make_png(path: Path, width: int = 128, height: int = 64, color: tuple[int, int, int] = (240, 235, 225)) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height), color).save(path)
    return sha256_file(path)


def _rec(rid: str, text: str, img_rel: str, img_sha: str, *, stream: str = "real_new", split: str = "train", is_neg: bool = False, kl_mask: bool = False) -> dict:
    return make_manifest_record(
        record_id=rid,
        original_text=text,
        canonical_text=text,
        image_rel=img_rel,
        image_sha256=img_sha,
        native_width=128,
        native_height=64,
        physical_width=128,
        physical_height=64,
        valid_width=128,
        bucket=128,
        orientation_flag=0,
        split=split,
        source="test",
        parent_id="p1",
        provider="retty",
        stream=stream,
        kl_mask=kl_mask,
        is_negative=is_neg,
        negative_verified=is_neg,
        negative_verification_source="test_verified" if is_neg else "",
    )


def test_ledger_refuses_llm_terms_and_heldout_labels(tmp_path: Path):
    src_v, src_v_sha = _make_tiny_vocab(["あ", "い", "う"], tmp_path / "src_v.json")
    img_sha = _make_png(tmp_path / "img.png")
    train_r = [_rec("r1", "あ新", "img.png", img_sha)]

    # Must refuse LLM terms / trie label sources
    with pytest.raises(ValueError, match="Forbidden label_source"):
        build_new_character_ledger(
            train_r,
            source_vocab=src_v,
            source_vocab_sha256=src_v_sha,
            source_ckpt_sha256="abc",
            supported_chars_override={"新"},
            label_source="llm_terms",
        )

    # Must refuse held-out val/test records
    val_r = [_rec("v1", "あ新", "img.png", img_sha, split="val")]
    with pytest.raises(ValueError, match="non-TRAIN"):
        build_new_character_ledger(
            val_r,
            source_vocab=src_v,
            source_vocab_sha256=src_v_sha,
            source_ckpt_sha256="abc",
            supported_chars_override={"新"},
        )


def test_ledger_quarantines_unsupported_and_marks_pending(tmp_path: Path):
    src_v, src_v_sha = _make_tiny_vocab(["あ", "い", "う"], tmp_path / "src_v.json")
    img_sha = _make_png(tmp_path / "img.png")
    recs = [
        _rec("r_old", "あい", "img.png", img_sha),
        _rec("r_new", "あ新", "img.png", img_sha),
        _rec("r_bad", "あ𠀋", "img.png", img_sha),  # unsupported glyph
    ]
    ledger_p = tmp_path / "ledger.json"
    tgt_v_p = tmp_path / "tgt_v.json"
    ledger, tgt_v = build_new_character_ledger(
        recs,
        source_vocab=src_v,
        source_vocab_sha256=src_v_sha,
        source_ckpt_sha256="src_sha",
        supported_chars_override={"新"},
        out_ledger_path=ledger_p,
        out_target_vocab_path=tgt_v_p,
    )
    assert ledger["status"] == "new_characters_pending"
    assert ledger["stage_a_required"] is True
    assert ledger["added_chars"] == ["新"]
    assert ledger["added_ids"] == [4]
    assert ledger["pending_record_ids"] == ["r_new"]
    assert ledger["quarantined_chars"] == ["𠀋"]
    assert ledger["quarantined_record_ids"] == ["r_bad"]
    assert tgt_v["char_to_id"]["新"] == 4
    assert load_and_verify_ledger(ledger_p)["ledger_sha256"] == ledger["ledger_sha256"]

    # Stage A must refuse pending or quarantined real crops
    with pytest.raises(ValueError, match="Stage A new-character gate violation"):
        assert_stage_a_excludes_pending_real_crops([recs[0], recs[1]], ledger)
    with pytest.raises(ValueError, match="Stage A new-character gate violation"):
        assert_stage_a_excludes_pending_real_crops([recs[0], recs[2]], ledger)


def test_direct_all_weight_head_expansion_refused(tmp_path: Path):
    src_v, _ = _make_tiny_vocab(["あ", "い", "う"], tmp_path / "src_v.json")
    tgt_v, _ = _make_tiny_vocab(["あ", "い", "う", "新"], tmp_path / "tgt_v.json")
    ckpt_p = tmp_path / "src.pt"
    _make_tiny_ckpt(4, ckpt_p)
    img_sha = _make_png(tmp_path / "images/a.png")
    mf_p = tmp_path / "mf.jsonl"
    write_manifest_records(mf_p, [_rec("r1", "あ新", "a.png", img_sha, stream="synth_new")])

    cfg = TrainConfig(
        stage_name="illegal_direct_b",
        base_dir=tmp_path,
        source_ckpt=ckpt_p,
        source_key="raw",
        out_dir=tmp_path / "out",
        rendered_manifest=mf_p,
        vocab_path=tmp_path / "tgt_v.json",
        source_vocab_path=tmp_path / "src_v.json",
        row_policy="all",
        epochs=1,
        batch_size=1,
        num_workers=0,
        use_bf16=False,
    )
    with pytest.raises(ValueError, match="Direct all-weight head expansion"):
        run_training(cfg)


def test_valid_a_to_b_receipt_handoff_and_stale_bypass_rejection(tmp_path: Path):
    src_v, src_v_sha = _make_tiny_vocab(["あ", "い", "う"], tmp_path / "src_v.json")
    ckpt_p = tmp_path / "payload/source_ckpt.pt"
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    src_sha = _make_tiny_ckpt(4, ckpt_p)

    img_sha_old = _make_png(tmp_path / "images/old.png", color=(240, 235, 225))
    img_sha_new = _make_png(tmp_path / "images/new.png", color=(230, 220, 210))
    img_sha_syn = _make_png(tmp_path / "images/syn.png", color=(220, 210, 200))
    img_sha_neg = _make_png(tmp_path / "images/neg.png", color=(210, 200, 190))

    train_real = [
        _rec("real_old_1", "あい", "old.png", img_sha_old, stream="real_old", kl_mask=True),
        _rec("real_new_pending_1", "あ新", "new.png", img_sha_new, stream="real_new", kl_mask=False),
    ]
    ledger_p = tmp_path / "payload/ledger.json"
    tgt_v_p = tmp_path / "payload/tgt_v.json"
    ledger, _ = build_new_character_ledger(
        train_real,
        source_vocab=src_v,
        source_vocab_sha256=src_v_sha,
        source_ckpt_sha256=src_sha,
        supported_chars_override={"新"},
        required_stage_a_epochs=1,
        min_synth_per_char_per_epoch=2,
        out_ledger_path=ledger_p,
        out_target_vocab_path=tgt_v_p,
    )

    # Stage A manifest: excludes real_new_pending_1; includes 2 synth_new + 1 old + 1 neg
    sa_mf = tmp_path / "manifests/sa.jsonl"
    write_manifest_records(sa_mf, [
        _rec("sa_syn_1", "新", "syn.png", img_sha_syn, stream="synth_new"),
        _rec("sa_syn_2", "あ新", "syn.png", img_sha_syn, stream="synth_new"),
        _rec("sa_old_1", "あい", "old.png", img_sha_old, stream="real_old", kl_mask=True),
        _rec("sa_neg_1", "", "neg.png", img_sha_neg, stream="proc_blank_negative", is_neg=True),
    ])
    # Stage B manifest: consumes staged real_new_pending_1 + 2 synth_new + old + neg
    sb_mf = tmp_path / "manifests/sb.jsonl"
    write_manifest_records(sb_mf, [
        train_real[1],
        _rec("sb_syn_1", "新", "syn.png", img_sha_syn, stream="synth_new"),
        _rec("sb_syn_2", "い新", "syn.png", img_sha_syn, stream="synth_new"),
        _rec("sb_old_1", "あい", "old.png", img_sha_old, stream="real_old", kl_mask=True),
        _rec("sb_neg_1", "", "neg.png", img_sha_neg, stream="proc_blank_negative", is_neg=True),
    ])

    # 1. Run full pipeline Stage A -> Stage B via @prev_stage_receipt
    recipe = {
        "name": "test_gate_e2e",
        "stages": [
            {
                "stage_name": "stage_a",
                "arch_name": "h4_k41",
                "source_ckpt": "payload/source_ckpt.pt",
                "source_key": "raw",
                "vocab_path": "payload/tgt_v.json",
                "source_vocab_path": "src_v.json",
                "rendered_manifest": "manifests/sa.jsonl",
                "out_dir": "checkpoints/stage_a",
                "row_policy": "new_rows_only",
                "new_char_ledger_path": "payload/ledger.json",
                "min_new_char_synth_per_epoch": 2,
                "module_lrs": {"classifier": 1e-2},
                "epochs": 1,
                "batch_size": 2,
                "warmup_steps": 1,
                "num_workers": 0,
                "use_bf16": False,
                "verify_nonzero_cond_grad": False,
            },
            {
                "stage_name": "stage_b",
                "arch_name": "h4_k41",
                "source_ckpt": "@prev_stage_final_raw",
                "source_key": "raw",
                "vocab_path": "payload/tgt_v.json",
                "rendered_manifest": "manifests/sb.jsonl",
                "out_dir": "checkpoints/stage_b",
                "row_policy": "all",
                "frozen_modules": [],
                "freeze_bn_affine": False,
                "freeze_bn_buffers": True,
                "new_char_ledger_path": "payload/ledger.json",
                "stage_a_receipt_path": "@prev_stage_receipt",
                "min_new_char_synth_per_epoch": 2,
                "module_lrs": {"encoder": 1e-4, "projection": 1e-4, "condition": 1e-4, "temporal": 1e-4, "recurrent": 1e-4, "classifier": 1e-4},
                "epochs": 1,
                "batch_size": 2,
                "warmup_steps": 1,
                "num_workers": 0,
                "use_bf16": False,
                "verify_nonzero_cond_grad": False,
            },
        ],
    }
    recipe_p = tmp_path / "payload/recipe.json"
    recipe_p.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    rc = pipeline_main(["pipeline", "--config", str(recipe_p), "--base-dir", str(tmp_path), "--job-id", "gate_test"])
    assert rc == 0

    sa_rec_p = tmp_path / "checkpoints/stage_a/stage_a_receipt.json"
    sb_rec_p = tmp_path / "checkpoints/stage_b/stage_b_receipt.json"
    assert sa_rec_p.is_file() and sb_rec_p.is_file()
    sa_rec = json.loads(sa_rec_p.read_text(encoding="utf-8"))
    sb_rec = json.loads(sb_rec_p.read_text(encoding="utf-8"))
    assert sa_rec["all_new_rows_nonzero_update"] is True
    assert sa_rec["min_per_epoch_synth_coverage"]["新"] == 2
    assert sb_rec["stage_a_receipt_sha256"] == sa_rec["receipt_sha256"]
    assert sb_rec["curriculum_completed_record_ids"] == ["real_new_pending_1"]

    # 2. Stale/missing Stage A receipt must be refused in Stage B
    cfg_missing = TrainConfig(
        stage_name="stage_b_no_receipt",
        arch_name="h4_k41",
        base_dir=tmp_path,
        source_ckpt=tmp_path / "checkpoints/stage_a/epoch_01.pt",
        source_key="raw",
        out_dir=tmp_path / "checkpoints/stage_b_fail1",
        rendered_manifest=sb_mf,
        vocab_path=tgt_v_p,
        row_policy="all",
        new_char_ledger_path=ledger_p,
        stage_a_receipt_path=None,
        epochs=1,
        batch_size=2,
        num_workers=0,
        use_bf16=False,
    )
    with pytest.raises(ValueError, match="REQUIRES a verified stage_a_receipt_path"):
        run_training(cfg_missing)

    # 3. Stage B missing mandatory new-char synthetic coverage floor must fail!
    sb_mf_no_synth = tmp_path / "manifests/sb_no_synth.jsonl"
    write_manifest_records(sb_mf_no_synth, [train_real[1], train_real[0]])
    cfg_no_synth = TrainConfig(
        stage_name="stage_b_no_synth",
        arch_name="h4_k41",
        base_dir=tmp_path,
        source_ckpt=tmp_path / "checkpoints/stage_a/epoch_01.pt",
        source_key="raw",
        out_dir=tmp_path / "checkpoints/stage_b_fail2",
        rendered_manifest=sb_mf_no_synth,
        vocab_path=tgt_v_p,
        row_policy="all",
        new_char_ledger_path=ledger_p,
        stage_a_receipt_path=sa_rec_p,
        min_new_char_synth_per_epoch=2,
        epochs=1,
        batch_size=2,
        num_workers=0,
        use_bf16=False,
    )
    with pytest.raises(ValueError, match="Epoch coverage audit failed"):
        run_training(cfg_no_synth)

    # 4. Tampered Stage A receipt checksum must fail!
    tampered = dict(sa_rec)
    tampered["completed_epochs"] = 99
    bad_rec_p = tmp_path / "bad_receipt.json"
    bad_rec_p.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_stage_a_receipt(
            bad_rec_p,
            ledger=ledger,
            stage_b_source_ckpt_sha256=sa_rec["final_ckpt_sha256"],
            stage_b_source_key="raw",
            stage_b_vocab_sha256=sa_rec["target_vocab_sha256"],
        )


def test_no_new_characters_skips_stage_a_cleanly(tmp_path: Path):
    src_v, src_v_sha = _make_tiny_vocab(["あ", "い", "う"], tmp_path / "payload/vocab.json")
    ckpt_p = tmp_path / "payload/source_ckpt.pt"
    src_sha = _make_tiny_ckpt(4, ckpt_p)
    img_sha = _make_png(tmp_path / "images/a.png")
    recs = [_rec("r1", "あい", "a.png", img_sha, stream="real_new")]

    ledger_p = tmp_path / "payload/ledger.json"
    ledger, _ = build_new_character_ledger(
        recs,
        source_vocab=src_v,
        source_vocab_sha256=src_v_sha,
        source_ckpt_sha256=src_sha,
        out_ledger_path=ledger_p,
        out_target_vocab_path=tmp_path / "payload/vocab.json",
    )
    assert ledger["status"] == "no_new_characters"
    assert ledger["stage_a_required"] is False

    mf_p = tmp_path / "manifests/sb.jsonl"
    write_manifest_records(mf_p, recs)

    recipe = {
        "name": "test_no_new_chars",
        "stages": [
            {
                "stage_name": "stage_a",
                "skip_if_no_new_chars": True,
                "source_ckpt": "payload/source_ckpt.pt",
                "source_key": "raw",
                "vocab_path": "payload/vocab.json",
                "rendered_manifest": "manifests/sb.jsonl",
                "out_dir": "checkpoints/stage_a",
                "row_policy": "new_rows_only",
                "new_char_ledger_path": "payload/ledger.json",
            },
            {
                "stage_name": "stage_b",
                "arch_name": "h4_k41",
                "source_ckpt": "@prev_stage_final_raw",
                "source_key": "raw",
                "vocab_path": "payload/vocab.json",
                "rendered_manifest": "manifests/sb.jsonl",
                "out_dir": "checkpoints/stage_b",
                "row_policy": "all",
                "new_char_ledger_path": "payload/ledger.json",
                "stage_a_receipt_path": "@prev_stage_receipt",
                "epochs": 1,
                "batch_size": 1,
                "warmup_steps": 1,
                "num_workers": 0,
                "use_bf16": False,
                "verify_nonzero_cond_grad": False,
            },
        ],
    }
    recipe_p = tmp_path / "payload/recipe.json"
    recipe_p.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    assert pipeline_main(["pipeline", "--config", str(recipe_p), "--base-dir", str(tmp_path), "--job-id", "no_new_test"]) == 0
    summary = json.loads((tmp_path / "pipeline_summary.json").read_text(encoding="utf-8"))
    assert summary["stages"]["stage_a"]["skipped"] is True
    assert summary["stages"]["stage_a"]["reason"] == "verified_no_new_characters"
    sb_rec = json.loads((tmp_path / "checkpoints/stage_b/stage_b_receipt.json").read_text(encoding="utf-8"))
    assert sb_rec["stage_a_skipped_reason"] == "verified_no_new_characters"
