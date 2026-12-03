"""Prepare assets, heavy-aug calibration board, frozen independent-font challenge probe,
and declarative shared pipeline recipe for `l2_magazine_heavy_synth40_replay50_real10_full10`.

Mandatory pinned init: ORIGINAL pre-magazine Step1000 RAW (2105 vocab) ONLY.
Main 10-epoch contract: 120,000/ep x 10 = 1,200,000 presentations:
  - 54,000 (45%) positive old replay (kl_mask=True)
  -  6,000 ( 5%) verified blank negatives (kl_mask=False)
  - 48,000 (40%) heavy-augmented synthetic positive lines (kl_mask=False)
  - 12,000 (10%) corrected magazine TRAIN replay (kl_mask=False, ~20-21 views/item)
ALL 10 main epochs: 147 BN buffers bit-identical frozen, all weights + BN affine trainable.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.manifest_schema import canonicalize_text, ctc_min_frames, model_output_frames
from src.recognition.new_char_gate import build_new_character_ledger
from src.recognition.render.renderer_v65 import check_font_covers
from src.recognition.render.unified_renderer import RendererConfig, discover_fonts, render_specs, scan_font_cmaps

EXP_NAME = "l2_magazine_heavy_synth40_replay50_real10_full10"
EXP_DIR = ROOT / "outputs/recognition/training_runs" / EXP_NAME
STEP1000_DIR = ROOT / "outputs/recognition/training_runs/l2_selected2105_short_recovery_1000"
CORR_MAG_DIR = ROOT / "outputs/recognition/training_runs/l2_magazine_corrected_ppv6_real40_3x_bn_frozen4"

SOURCE_CKPT = STEP1000_DIR / "downloads/short_recovery/step_1000.pt"
SOURCE_CKPT_SHA = "737cd2f82ebba5c85d95a3eb466040b5511de900db6e4ace3a7ee42de8b6c7c8"
SOURCE_VOCAB = STEP1000_DIR / "payload/target_vocab_active.json"
SOURCE_VOCAB_SHA = "9e73532f1e6a9435a169ddab937cf736d66e1e57ce52eced13169172bee1ad9e"

HELDOUT_WIN_FONTS = [
    Path(r"C:\Windows\Fonts\UDDigiKyokashoN-R.ttc"),
    Path(r"C:\Windows\Fonts\YuGothR.ttc"),
    Path(r"C:\Windows\Fonts\meiryo.ttc"),
    Path(r"C:\Windows\Fonts\yumin.ttf"),
]
STALE_V1_RE = re.compile(r"mag_img_(1036|1047|1050|1051|1056|1063|1065|1066)__ppv6_")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_dir_files(src: Path, dst: Path) -> int:
    dst.mkdir(parents=True, exist_ok=True)
    cnt = 0
    for p in sorted(src.rglob("*")):
        if p.is_file():
            rel = p.relative_to(src)
            out = dst / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.is_file():
                shutil.copy2(p, out)
            cnt += 1
    return cnt


def _safe_ctc_text(txt: str, c2i: dict[str, int]) -> bool:
    c = canonicalize_text(txt)
    if not c or len(c) > 26:
        return False
    if any(ch not in c2i for ch in c):
        return False
    return ctc_min_frames(c) <= model_output_frames(512, 4) - 2


def prepare_experiment() -> dict[str, Any]:
    assert _sha256_file(SOURCE_CKPT) == SOURCE_CKPT_SHA, "Pinned Step1000 RAW SHA mismatch!"
    assert _sha256_file(SOURCE_VOCAB) == SOURCE_VOCAB_SHA, "Pinned 2105 vocab SHA mismatch!"

    payload_dir = EXP_DIR / "payload"
    manifests_dir = EXP_DIR / "manifests"
    images_dir = EXP_DIR / "images"
    prep_dir = EXP_DIR / "prep"
    probe_dir = EXP_DIR / "challenge_probe"
    probe_fonts_dir = probe_dir / "heldout_fonts"
    for d in (payload_dir, manifests_dir, images_dir, prep_dir, probe_dir, probe_fonts_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Copy shared fonts, pinned 2105 vocab, old replay assets, and verified corrected magazine TRAIN assets (584)
    _copy_dir_files(STEP1000_DIR / "payload/fonts", payload_dir / "fonts")
    shutil.copy2(SOURCE_VOCAB, payload_dir / "source_vocab_2105.json")
    _copy_dir_files(STEP1000_DIR / "images/selected_train_real", images_dir / "selected_train_real")
    _copy_dir_files(STEP1000_DIR / "images/negatives", images_dir / "negatives")
    for mf in (
        "selected_train_real_clean.jsonl",
        "real_neg_clean.jsonl",
        "specs_proc_blank_2800.jsonl",
        "specs_replay_pos_16000.jsonl",
        "specs_focus_1char_16000.jsonl",
        "specs_focus_2char_9600.jsonl",
    ):
        shutil.copy2(STEP1000_DIR / "manifests" / mf, manifests_dir / mf)

    # Reuse & revalidate corrected magazine TRAIN (584 items, zero stale v1 IDs!)
    _copy_dir_files(CORR_MAG_DIR / "images/magazine_train_real", images_dir / "magazine_train_real")
    shutil.copy2(CORR_MAG_DIR / "manifests/magazine_train_real_clean.jsonl", manifests_dir / "magazine_train_real_clean.jsonl")
    mag_rows = [
        json.loads(l)
        for l in (manifests_dir / "magazine_train_real_clean.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    assert len(mag_rows) == 584, f"Expected 584 corrected magazine TRAIN items, got {len(mag_rows)}"
    for r in mag_rows:
        assert not STALE_V1_RE.search(r["record_id"]) and not STALE_V1_RE.search(r["image_rel"]), f"Stale v1 leaked: {r['record_id']}"
        img_p = images_dir / r["image_rel"]
        assert img_p.is_file() and _sha256_file(img_p) == r["image_sha256"], f"Corrupt mag train img: {img_p}"

    # 2. Build FRESH TRAIN-only new-character ledger from pinned 2105 parent
    src_vocab_obj = json.loads(SOURCE_VOCAB.read_text(encoding="utf-8"))
    ledger_inputs = [
        {
            "crop_id": r["record_id"],
            "original_text": r["original_text"],
            "canonical_text": r["canonical_text"],
            "text": r["canonical_text"],
            "split": "train",
            "status": "OK",
        }
        for r in mag_rows
    ]
    ledger, target_vocab = build_new_character_ledger(
        ledger_inputs,
        source_vocab=src_vocab_obj,
        source_vocab_sha256=SOURCE_VOCAB_SHA,
        source_ckpt_sha256=SOURCE_CKPT_SHA,
        fonts_dir=payload_dir / "fonts/train",
        label_source="complete_vlm_ctc_labels_train_only",
        required_stage_a_epochs=4,
        min_synth_per_char_per_epoch=100,
        out_ledger_path=payload_dir / "new_char_ledger.json",
        out_target_vocab_path=payload_dir / "target_vocab_expanded.json",
    )
    target_c2i: dict[str, int] = target_vocab["char_to_id"]
    added_chars: list[str] = list(ledger.get("added_chars", []))
    assert len(added_chars) == 65, f"Expected 65 TRAIN-only new chars, got {len(added_chars)}"

    # 3. Build Stage A/B new-char synth specs (>=110 encounters/char/ep, standalone + multi-char context)
    rng = random.Random(2026112501)
    anchors = ["の", "と", "を", "に", "で", "・", "1", "0", "円", "「", "」"]
    new_char_specs: list[dict[str, Any]] = []
    spec_idx = 0
    for rep in range(110):
        shuf = list(added_chars)
        rng.shuffle(shuf)
        if rep < 20:
            # 20 standalone + 2-char short occurrences per added char
            for ch in shuf:
                txt = ch if (rep % 2 == 0) else (ch + rng.choice(anchors))
                new_char_specs.append({
                    "record_id": f"heavy10_newchar_{spec_idx:06d}",
                    "original_text": txt,
                    "orientation_flag": 1 if (spec_idx % 4 == 0) else 0,
                    "stream": "synth_new_chars",
                    "kl_mask": False,
                    "is_negative": False,
                    "negative_verified": False,
                    "negative_verification_source": None,
                    "slot": "new_char_gate",
                    "appearance": rng.choice(["clean", "mild"]),
                    "target_gh_bin": rng.choice(["small", "medium", "large"]),
                    "provider": "synthetic",
                })
                spec_idx += 1
        else:
            for i in range(0, len(shuf), 3):
                chunk = shuf[i : i + 3]
                txt = "".join(chunk) + rng.choice(anchors)
                if rng.random() < 0.35:
                    txt = rng.choice(anchors) + txt
                new_char_specs.append({
                    "record_id": f"heavy10_newchar_{spec_idx:06d}",
                    "original_text": txt,
                    "orientation_flag": 1 if (spec_idx % 4 == 0) else 0,
                    "stream": "synth_new_chars",
                    "kl_mask": False,
                    "is_negative": False,
                    "negative_verified": False,
                    "negative_verification_source": None,
                    "slot": "new_char_gate",
                    "appearance": rng.choice(["clean", "mild"]),
                    "target_gh_bin": rng.choice(["small", "medium", "large"]),
                    "provider": "synthetic",
                })
                spec_idx += 1

    (manifests_dir / "specs_new_chars_synth.jsonl").write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in new_char_specs) + "\n", encoding="utf-8"
    )

    # 4. Build 48,000 Heavy-Augmented Synthetic Specs (40% low-contrast, 20% uneven-bg, 15% blur, 25% combined)
    # Gather safe positive text pools from TRAIN magazine + existing replay specs + digits/prices/brackets + new65
    mag_texts = [r["canonical_text"] for r in mag_rows if _safe_ctc_text(r["canonical_text"], target_c2i)]
    replay_texts = [
        json.loads(l)["original_text"]
        for l in (manifests_dir / "specs_replay_pos_16000.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    replay_texts = [t for t in replay_texts if _safe_ctc_text(t, target_c2i)]
    short1_texts = [
        json.loads(l)["original_text"]
        for l in (manifests_dir / "specs_focus_1char_16000.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    short1_texts = [t for t in short1_texts if _safe_ctc_text(t, target_c2i)]
    price_templates = [
        lambda: f"{rng.randint(1, 29) * 100}円",
        lambda: f"¥{rng.randint(3, 98) * 100:,}",
        lambda: f"({rng.randint(1, 12)}個) {rng.randint(2, 45) * 100}円",
        lambda: f"税込{rng.randint(1, 35) * 100}円",
        lambda: f"「{rng.choice(mag_texts)[:6]}」{rng.randint(1, 20)}00円",
        lambda: f"{rng.randint(1, 12)}月{rng.randint(1, 28)}日",
    ]

    heavy_mode_plan = (
        ["heavy_low_contrast"] * 19200
        + ["heavy_uneven_bg"] * 9600
        + ["heavy_blur"] * 7200
        + ["heavy_combined"] * 12000
    )
    assert len(heavy_mode_plan) == 48000
    rng_h = random.Random(2026112502)
    rng_h.shuffle(heavy_mode_plan)

    # Guarantee >=120 encounters/epoch of every new-65 char inside the 48k heavy stream too!
    forced_new65_texts: list[str] = []
    for _ in range(120):
        shuf = list(added_chars)
        rng_h.shuffle(shuf)
        for i in range(0, len(shuf), 3):
            forced_new65_texts.append("".join(shuf[i : i + 3]) + rng_h.choice(anchors))

    heavy_specs: list[dict[str, Any]] = []
    for idx, mode in enumerate(heavy_mode_plan):
        if idx < len(forced_new65_texts):
            txt = forced_new65_texts[idx]
            slot = "heavy_new65"
        else:
            u = rng_h.random()
            if u < 0.32:
                txt = rng_h.choice(mag_texts)
                slot = "heavy_mag_text"
            elif u < 0.72:
                txt = rng_h.choice(replay_texts)
                slot = "heavy_replay_text"
            elif u < 0.90:
                txt = rng_h.choice(price_templates)()
                if not _safe_ctc_text(txt, target_c2i):
                    txt = f"{rng_h.randint(1, 25) * 100}円"
                slot = "heavy_price_digit"
            else:
                txt = rng_h.choice(short1_texts)
                slot = "heavy_short1"
        heavy_specs.append({
            "record_id": f"heavy48k_{idx:06d}",
            "original_text": txt,
            "orientation_flag": 1 if (idx % 4 == 0) else 0,
            "stream": "synth_heavy_aug",
            "kl_mask": False,
            "is_negative": False,
            "negative_verified": False,
            "negative_verification_source": None,
            "slot": slot,
            "appearance": mode,
            "target_gh_bin": rng_h.choice(["small", "medium", "large"]),
            "provider": "synthetic_heavy",
        })

    (manifests_dir / "specs_heavy_synth_48000.jsonl").write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in heavy_specs) + "\n", encoding="utf-8"
    )

    # 5. Build & render local TRAIN-only Heavy Calibration Contact Sheet (24 samples: 6 per heavy mode)
    cal_specs = []
    for mode in ("heavy_low_contrast", "heavy_uneven_bg", "heavy_blur", "heavy_combined"):
        pool_m = [s for s in heavy_specs if s["appearance"] == mode]
        cal_specs.extend(pool_m[:6])
    cal_dir = prep_dir / "calibration_samples"
    cal_dir.mkdir(parents=True, exist_ok=True)
    cal_manifest = prep_dir / "calibration_rendered.jsonl"
    cal_audit = prep_dir / "calibration_audit.json"
    cal_specs_p = prep_dir / "calibration_specs.jsonl"
    cal_specs_p.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in cal_specs) + "\n", encoding="utf-8")
    render_specs(
        cal_specs,
        fonts_dir=payload_dir / "fonts/train",
        out_images_dir=cal_dir,
        rel_prefix="calibration_samples",
        manifest_out_path=cal_manifest,
        audit_out_path=cal_audit,
        config=RendererConfig(base_seed=2026112510, recipe_version="heavy_cal_v1", reuse_cached=False),
        workers=4,
    )
    cal_rows = [json.loads(l) for l in cal_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    board = Image.new("RGB", (1120, 12 * 86), (18, 22, 28))
    dr = ImageDraw.Draw(board)
    for i, r in enumerate(cal_rows[:24]):
        col = i // 12
        row = i % 12
        with Image.open(prep_dir / r["image_rel"]) as im_c:
            im_v = im_c.crop((0, 0, min(520, int(r["valid_width"])), 64))
        x0, y0 = col * 560 + 8, row * 86
        board.paste(im_v, (x0, y0 + 18))
        mode_lbl = cal_specs[i]["appearance"]
        dr.text((x0, y0 + 2), f"{mode_lbl} (ori={r['orientation_flag']}) | {r['canonical_text'][:22]}", fill=(235, 240, 245))
    board.save(prep_dir / "heavy_aug_calibration_board.jpg", format="JPEG", quality=92)

    # 6. Build & freeze INDEPENDENT-FONT 5-View Challenge Probe (300 base lines x 5 views = 1,500 records)
    train_font_shas = {
        _sha256_file(p)
        for p in (payload_dir / "fonts/train").iterdir()
        if p.is_file() and p.suffix.lower() in (".ttf", ".otf", ".ttc")
    }
    heldout_font_shas: dict[str, str] = {}
    for wf in HELDOUT_WIN_FONTS:
        assert wf.is_file(), f"Missing heldout Windows font: {wf}"
        fsha = _sha256_file(wf)
        assert fsha not in train_font_shas, f"Font SHA collision with train fonts: {wf.name}"
        shutil.copy2(wf, probe_fonts_dir / wf.name)
        heldout_font_shas[wf.name] = fsha

    # Pick 300 stratified base lines supported by >=1 heldout font (lengths 1, 2, 3-7, 8-14, 15+, H/V)
    p_font_paths = discover_fonts(probe_fonts_dir)
    p_cmaps = scan_font_cmaps(p_font_paths, list(target_c2i.keys()))
    def _heldout_ok(t: str) -> bool:
        return any(check_font_covers(fp, t, p_cmaps) for fp in p_font_paths)

    rng_p = random.Random(2026112599)
    len1 = [t for t in short1_texts if len(canonicalize_text(t)) == 1 and _heldout_ok(t)]
    len2 = [t for t in replay_texts + mag_texts if len(canonicalize_text(t)) == 2 and _heldout_ok(t)]
    len3_7 = [t for t in replay_texts + mag_texts if 3 <= len(canonicalize_text(t)) <= 7 and _heldout_ok(t)]
    len8_14 = [t for t in replay_texts + mag_texts if 8 <= len(canonicalize_text(t)) <= 14 and _heldout_ok(t)]
    len15p = [t for t in replay_texts + mag_texts if len(canonicalize_text(t)) >= 15 and _heldout_ok(t)]
    base_pool = (
        rng_p.sample(len1, min(40, len(len1)))
        + rng_p.sample(len2, min(40, len(len2)))
        + rng_p.sample(len3_7, min(100, len(len3_7)))
        + rng_p.sample(len8_14, min(80, len(len8_14)))
        + rng_p.sample(len15p, min(40, len(len15p)))
    )
    probe_views = ("clean", "heavy_low_contrast", "heavy_uneven_bg", "heavy_blur", "heavy_combined")
    probe_specs: list[dict[str, Any]] = []
    heldout_names = sorted(heldout_font_shas.keys())
    for b_idx, txt in enumerate(base_pool):
        ori = 1 if (b_idx % 4 == 0) else 0
        # Let unified_renderer pick an eligible heldout font deterministically via base seed
        for view in probe_views:
            probe_specs.append({
                "record_id": f"cprobe_{b_idx:04d}__{view}",
                "original_text": txt,
                "parent_id": f"cprobe_{b_idx:04d}",
                "orientation_flag": ori,
                "stream": f"challenge_probe_{view}",
                "split": "val_probe",
                "kl_mask": False,
                "is_negative": False,
                "negative_verified": False,
                "negative_verification_source": None,
                "slot": view,
                "appearance": view,
                "target_gh_bin": ["small", "medium", "large"][b_idx % 3],
                "provider": "frozen_challenge_probe",
            })

    probe_specs_p = probe_dir / "probe_specs.jsonl"
    probe_specs_p.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in probe_specs) + "\n", encoding="utf-8")
    probe_manifest_p = probe_dir / "rendered_manifest.jsonl"
    probe_audit_p = probe_dir / "render_audit.json"
    render_specs(
        probe_specs,
        fonts_dir=probe_fonts_dir,
        out_images_dir=probe_dir / "images",
        rel_prefix="images",
        manifest_out_path=probe_manifest_p,
        audit_out_path=probe_audit_p,
        config=RendererConfig(base_seed=2026112599, recipe_version="heavy_challenge_probe_v1", reuse_cached=True),
        workers=4,
    )
    (probe_dir / "probe_provenance.json").write_text(
        json.dumps(
            {
                "base_lines": len(base_pool),
                "views": list(probe_views),
                "total_records": len(probe_specs),
                "heldout_font_shas": heldout_font_shas,
                "train_font_sha_overlap": 0,
                "manifest_sha256": _sha256_file(probe_manifest_p),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 7. Build shared declarative `payload/recipe.json` & `payload/colab_job.json`
    stage_a_new_cnt = len(new_char_specs)
    stage_ab_total = max(3200, int(round(stage_a_new_cnt / 0.50)))
    stage_ab_blank = int(round(0.05 * stage_ab_total))
    stage_ab_replay = stage_ab_total - stage_a_new_cnt - stage_ab_blank
    stage_ab_old_real = int(round(0.45 * stage_ab_replay))
    stage_ab_synth_rep = stage_ab_replay - stage_ab_old_real

    render_jobs = [
        {
            "name": "render_replay_pos",
            "specs_manifest": "manifests/specs_replay_pos_16000.jsonl",
            "fonts_dir": "payload/fonts/train",
            "out_images_dir": "images/synth_replay_pos",
            "rel_prefix": "synth_replay_pos",
            "vocab_path": "payload/target_vocab_expanded.json",
            "workers": 6,
            "renderer_config": {"base_seed": 2026112521, "recipe_version": "heavy10_replay_v1"},
            "out_manifest": "manifests/rendered_replay_pos.jsonl",
            "out_audit": "manifests/render_replay_pos_audit.json",
        },
        {
            "name": "render_focus_1char",
            "specs_manifest": "manifests/specs_focus_1char_16000.jsonl",
            "fonts_dir": "payload/fonts/train",
            "out_images_dir": "images/synth_focus_1char",
            "rel_prefix": "synth_focus_1char",
            "vocab_path": "payload/target_vocab_expanded.json",
            "workers": 6,
            "renderer_config": {"base_seed": 2026112522, "recipe_version": "heavy10_short1_v1"},
            "out_manifest": "manifests/rendered_focus_1char.jsonl",
            "out_audit": "manifests/render_focus_1char_audit.json",
        },
        {
            "name": "render_focus_2char",
            "specs_manifest": "manifests/specs_focus_2char_9600.jsonl",
            "fonts_dir": "payload/fonts/train",
            "out_images_dir": "images/synth_focus_2char",
            "rel_prefix": "synth_focus_2char",
            "vocab_path": "payload/target_vocab_expanded.json",
            "workers": 6,
            "renderer_config": {"base_seed": 2026112523, "recipe_version": "heavy10_short2_v1"},
            "out_manifest": "manifests/rendered_focus_2char.jsonl",
            "out_audit": "manifests/render_focus_2char_audit.json",
        },
        {
            "name": "render_proc_blank",
            "specs_manifest": "manifests/specs_proc_blank_2800.jsonl",
            "fonts_dir": "payload/fonts/train",
            "out_images_dir": "images/proc_blank",
            "rel_prefix": "proc_blank",
            "vocab_path": "payload/target_vocab_expanded.json",
            "workers": 4,
            "renderer_config": {"base_seed": 2026112524, "recipe_version": "heavy10_blank_v1"},
            "out_manifest": "manifests/rendered_proc_blank.jsonl",
            "out_audit": "manifests/render_proc_blank_audit.json",
        },
        {
            "name": "render_new_chars_synth",
            "specs_manifest": "manifests/specs_new_chars_synth.jsonl",
            "fonts_dir": "payload/fonts/train",
            "out_images_dir": "images/synth_new_chars",
            "rel_prefix": "synth_new_chars",
            "vocab_path": "payload/target_vocab_expanded.json",
            "workers": 6,
            "renderer_config": {"base_seed": 2026112525, "recipe_version": "heavy10_newchar_v1"},
            "out_manifest": "manifests/rendered_new_chars_synth.jsonl",
            "out_audit": "manifests/render_new_chars_synth_audit.json",
        },
        {
            "name": "render_heavy_synth_48k",
            "specs_manifest": "manifests/specs_heavy_synth_48000.jsonl",
            "fonts_dir": "payload/fonts/train",
            "out_images_dir": "images/synth_heavy_aug",
            "rel_prefix": "synth_heavy_aug",
            "vocab_path": "payload/target_vocab_expanded.json",
            "workers": 6,
            "renderer_config": {"base_seed": 2026112526, "recipe_version": "heavy10_heavy48k_v1"},
            "out_manifest": "manifests/rendered_heavy_synth_48k.jsonl",
            "out_audit": "manifests/render_heavy_synth_48k_audit.json",
        },
    ]

    # 12,000 corrected magazine TRAIN presentations/epoch (~20-21 views/item across all 584 items, >=1 clean/item!)
    augment_real_jobs = [
        {
            "name": "magazine_train_real_12k",
            "input_manifest": "manifests/magazine_train_real_clean.jsonl",
            "images_root": "images",
            "out_images_dir": "images/magazine_train_real_aug12k",
            "rel_prefix": "magazine_train_real_aug12k",
            "target_total_count": 12000,
            "workers": 6,
            "aug_config": {"base_seed": 2026112530, "recipe_version": "heavy10_mag12k_v1"},
            "out_manifest": "manifests/magazine_train_real_12k.jsonl",
            "out_audit": "manifests/magazine_train_real_12k_audit.json",
        }
    ]

    assemble_jobs = [
        {
            "name": "assemble_stage_ab_prereq",
            "out_manifest": "manifests/stage_ab_manifest.jsonl",
            "out_audit": "manifests/stage_ab_assemble_audit.json",
            "seed": 2026112540,
            "inputs": [
                {"manifest": "manifests/rendered_new_chars_synth.jsonl", "target_count": stage_a_new_cnt, "stream": "synth_new_chars", "kl_mask": False},
                {"manifest": "manifests/selected_train_real_clean.jsonl", "target_count": stage_ab_old_real, "stream": "selected_real_replay", "kl_mask": True},
                {"manifest": "manifests/rendered_replay_pos.jsonl", "target_count": stage_ab_synth_rep, "stream": "synth_replay_pos", "kl_mask": True},
                {"manifest": "manifests/real_neg_clean.jsonl", "target_count": min(25, stage_ab_blank // 2), "stream": "real_blank_negative", "kl_mask": False},
                {"manifest": "manifests/rendered_proc_blank.jsonl", "target_count": stage_ab_blank - min(25, stage_ab_blank // 2), "stream": "proc_blank_negative", "kl_mask": False},
            ],
        },
        {
            "name": "assemble_main_120k",
            "out_manifest": "manifests/main10_120k_manifest.jsonl",
            "out_audit": "manifests/main10_120k_assemble_audit.json",
            "seed": 2026112545,
            "inputs": [
                # 54,000 (45.0%) positive old replay (kl_mask=True)
                {"manifest": "manifests/selected_train_real_clean.jsonl", "target_count": 14000, "stream": "selected_real_replay", "kl_mask": True},
                {"manifest": "manifests/rendered_replay_pos.jsonl", "target_count": 24000, "stream": "synth_replay_pos", "kl_mask": True},
                {"manifest": "manifests/rendered_focus_1char.jsonl", "target_count": 9000, "stream": "synth_focus_1char", "kl_mask": True},
                {"manifest": "manifests/rendered_focus_2char.jsonl", "target_count": 7000, "stream": "synth_focus_2char", "kl_mask": True},
                # 6,000 (5.0%) verified blank negatives (kl_mask=False, inside user's 50% replay)
                {"manifest": "manifests/real_neg_clean.jsonl", "target_count": 500, "stream": "real_blank_negative", "kl_mask": False},
                {"manifest": "manifests/rendered_proc_blank.jsonl", "target_count": 5500, "stream": "proc_blank_negative", "kl_mask": False},
                # 48,000 (40.0%) heavy-augmented synthetic positive lines (kl_mask=False)
                {"manifest": "manifests/rendered_heavy_synth_48k.jsonl", "target_count": 48000, "stream": "synth_heavy_aug", "kl_mask": False},
                # 12,000 (10.0%) corrected magazine TRAIN replay (kl_mask=False)
                {"manifest": "manifests/magazine_train_real_12k.jsonl", "target_count": 12000, "stream": "magazine_train_real", "kl_mask": False},
            ],
        },
    ]

    stages = [
        {
            "stage_name": "stage_a",
            "preset": "two_stage_a4_new_rows",
            "source_ckpt": "payload/source_ckpt.pt",
            "source_key": "raw",
            "expected_source_sha": SOURCE_CKPT_SHA,
            "source_vocab_path": "payload/source_vocab_2105.json",
            "vocab_path": "payload/target_vocab_expanded.json",
            "new_char_ledger_path": "payload/new_char_ledger.json",
            "rendered_manifest": "manifests/stage_ab_manifest.jsonl",
            "out_dir": "checkpoints/stage_a",
            "teacher_ckpt": "payload/source_ckpt.pt",
            "teacher_key": "raw",
            "teacher_vocab_path": "payload/source_vocab_2105.json",
            "teacher_kl_weight": 1.0,
            "teacher_kl_temperature": 2.0,
            "freeze_bn_buffers": True,
            "unfreeze_bn_after_epoch": None,
            "epochs": 4,
            "batch_size": 64,
            "warmup_steps": 50,
            "ema_decay": 0.999,
            "expected_negative_fraction": 0.05,
            "negative_fraction_tolerance": 0.015,
            "min_new_char_synth_per_epoch": 100,
            "seed": 2026112550,
            "num_workers": 4,
        },
        {
            "stage_name": "stage_b",
            "preset": "two_stage_b2_full",
            "source_ckpt": "@prev_stage_final_raw",
            "source_key": "raw",
            "source_vocab_path": "payload/source_vocab_2105.json",
            "vocab_path": "payload/target_vocab_expanded.json",
            "new_char_ledger_path": "payload/new_char_ledger.json",
            "stage_a_receipt_path": "@prev_stage_receipt",
            "rendered_manifest": "manifests/stage_ab_manifest.jsonl",
            "out_dir": "checkpoints/stage_b",
            "teacher_ckpt": "payload/source_ckpt.pt",
            "teacher_key": "raw",
            "teacher_vocab_path": "payload/source_vocab_2105.json",
            "teacher_kl_weight": 1.0,
            "teacher_kl_temperature": 2.0,
            "freeze_bn_affine": False,
            "freeze_bn_buffers": True,
            "unfreeze_bn_after_epoch": None,
            "module_lrs": {
                "encoder": 1e-6,
                "projection": 5e-6,
                "condition": 5e-6,
                "temporal": 5e-6,
                "recurrent": 2e-6,
                "classifier": 1e-5,
            },
            "epochs": 2,
            "batch_size": 64,
            "warmup_steps": 50,
            "ema_decay": 0.999,
            "expected_negative_fraction": 0.05,
            "negative_fraction_tolerance": 0.015,
            "min_new_char_synth_per_epoch": 100,
            "seed": 2026112551,
            "num_workers": 4,
        },
        {
            "stage_name": "main_heavy_full10",
            "preset": "two_stage_b2_full",
            "source_ckpt": "@prev_stage_final_raw",
            "source_key": "raw",
            "vocab_path": "payload/target_vocab_expanded.json",
            "rendered_manifest": "manifests/main10_120k_manifest.jsonl",
            "out_dir": "checkpoints/main_heavy_full10",
            "teacher_ckpt": "payload/source_ckpt.pt",
            "teacher_key": "raw",
            "teacher_vocab_path": "payload/source_vocab_2105.json",
            "teacher_kl_weight": 1.0,
            "teacher_kl_temperature": 2.0,
            "freeze_bn_affine": False,
            "freeze_bn_buffers": True,
            "unfreeze_bn_after_epoch": None,
            "module_lrs": {
                "encoder": 1e-6,
                "projection": 5e-6,
                "condition": 5e-6,
                "temporal": 5e-6,
                "recurrent": 2e-6,
                "classifier": 1e-5,
            },
            "epochs": 10,
            "batch_size": 64,
            "warmup_steps": 200,
            "min_lr_ratio": 0.1,
            "ema_decay": 0.999,
            "expected_negative_fraction": 0.05,
            "negative_fraction_tolerance": 0.015,
            "seed": 2026112560,
            "num_workers": 4,
        },
    ]

    recipe = {
        "name": EXP_NAME,
        "base_dir": ".",
        "augment_real_jobs": augment_real_jobs,
        "render_jobs": render_jobs,
        "assemble_jobs": assemble_jobs,
        "stages": stages,
    }
    (payload_dir / "recipe.json").write_text(json.dumps(recipe, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    expected_ckpts = ["stage_a/epoch_04.pt", "stage_b/epoch_02.pt"] + [
        f"main_heavy_full10/epoch_{e:02d}.pt" for e in range(1, 11)
    ]
    colab_job = {
        "stage": EXP_NAME,
        "session": "mag_heavy10_a100",
        "stage_dir": "..",
        "source_ckpt": "../../l2_selected2105_short_recovery_1000/downloads/short_recovery/step_1000.pt",
        "remote_entrypoint": "-m src.recognition.pipeline",
        "remote_args": ["pipeline", "--config", "payload/recipe.json", "--base-dir", "."],
        "ckpt_subdirs": ["stage_a", "stage_b", "main_heavy_full10"],
        "bundle_dirs": ["payload", "manifests", "images/magazine_train_real", "images/selected_train_real", "images/negatives"],
        "expected_checkpoints": expected_ckpts,
        "notification_session": "default",
        "gpu": "A100",
        "poll_interval_s": 45,
        "stall_timeout_s": 1800,
        "stop_on_done": True,
        "allocation_retry_delays_s": [60, 180, 300, 600],
        "reuse_existing_bundle": False,
    }
    (payload_dir / "colab_job.json").write_text(json.dumps(colab_job, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    audit = {
        "experiment": EXP_NAME,
        "pinned_source_sha": SOURCE_CKPT_SHA,
        "pinned_vocab_sha": SOURCE_VOCAB_SHA,
        "eligible_mag_train_N": len(mag_rows),
        "new_chars_added": len(added_chars),
        "stage_ab_total_per_epoch": stage_ab_total,
        "main_10ep_contract": {
            "total_per_epoch": 120000,
            "ten_epoch_total": 1200000,
            "pos_old_replay_45pct_kl1": 54000,
            "verified_blanks_5pct_kl0": 6000,
            "heavy_synth_40pct_kl0": 48000,
            "mag_train_replay_10pct_kl0": 12000,
            "heavy_mode_counts": dict(Counter(heavy_mode_plan)),
            "bn_policy": "ALL_147_BN_FROZEN_ALL_10_EPOCHS",
        },
        "calibration_board": str((prep_dir / "heavy_aug_calibration_board.jpg").relative_to(ROOT).as_posix()),
        "challenge_probe_records": len(probe_specs),
    }
    (prep_dir / "heavy10_prep_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


if __name__ == "__main__":
    print(json.dumps(prepare_experiment(), indent=2, ensure_ascii=False))
