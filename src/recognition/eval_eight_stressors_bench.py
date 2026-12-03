"""Durable local RTX 3070 worker for the 2,800-image frozen Synthetic Eight-Stressor Benchmark.

1. Freezes 2,800 images (1,200 clean + 1,200 single [150x8] + 400 combined 2-3 stressors)
   on 4 heldout Windows fonts (0 train-font SHA overlap), common 2,105 vocab, seed 20261125,
   plus `calibration_board.jpg` and `provenance.json` BEFORE loading any model.
2. Verifies quick MagVAL parity smoke on Step1000 RAW + 147 BN & SHA immutability on all 3 models:
   - source_step1000_raw (2105)
   - heavy10_main_ep10_raw (2170)
   - heavy10_main_ep01_raw (2170, optional qualified arm)
3. Scores FP32 canonical greedy (NO LM, NO CLAHE, NO GT deskew), paired base-case bootstrap CIs,
   readable-vs-extreme separation, and builds interactive filtered `review/index.html`.
"""
from __future__ import annotations

import hashlib
import html as html_mod
import json
import pathlib
import random
import sys
import time
import traceback
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.notifications.agy_herdr_notifier import AgyHerdrNotifier
from src.recognition.bn_calibration import snapshot_bn_buffers, verify_bn_buffers_identical
from src.recognition.checkpointing import sha256_file
from src.recognition.eval_corrected_magazine_experiment import (
    SOURCE_CKPT,
    SOURCE_VOCAB,
    _edit_ops,
    _load_corrected_magazine_cohorts,
)
from src.recognition.eval_magazine_experiment import _load_arm, _predict_fp32_canonical_greedy
from src.recognition.manifest_schema import canonicalize_text, ctc_min_frames, model_output_frames
from src.recognition.render.renderer_v65 import check_font_covers
from src.recognition.render.stressor_bench import (
    STRESSOR_NAMES,
    apply_stressors_to_base,
    render_base_glyph_mask,
)
from src.recognition.render.unified_renderer import discover_fonts, scan_font_cmaps

OUT_DIR = ROOT / "outputs/recognition/evaluation/synthetic_eight_stressors_20261125"
IMG_DIR = OUT_DIR / "images"
REVIEW_DIR = OUT_DIR / "review"

HEAVY10_DIR = ROOT / "outputs/recognition/training_runs/l2_magazine_heavy_synth40_replay50_real10_full10"
E10_CKPT = HEAVY10_DIR / "downloads/main_heavy_full10/epoch_10.pt"
E01_CKPT = HEAVY10_DIR / "downloads/main_heavy_full10/epoch_01.pt"
HEAVY10_VOCAB = HEAVY10_DIR / "payload/target_vocab_expanded.json"
TRAIN_FONTS_DIR = HEAVY10_DIR / "payload/fonts/train"

EXPECTED_SRC_SHA = "737cd2f82ebba5c85d95a3eb466040b5511de900db6e4ace3a7ee42de8b6c7c8"
EXPECTED_E10_SHA = "dc3b8cf7493677b42c68451499fafa671ae2facf38870a734df0e046d29df4bb"
EXPECTED_E01_SHA = "02bcf5ae07d3ed1eaec0c3928890d220c20d1bb36ec6f6e926c2e1a13a66fe60"

HELDOUT_WIN_FONTS = [
    pathlib.Path(r"C:\Windows\Fonts\UDDigiKyokashoN-R.ttc"),
    pathlib.Path(r"C:\Windows\Fonts\YuGothR.ttc"),
    pathlib.Path(r"C:\Windows\Fonts\meiryo.ttc"),
    pathlib.Path(r"C:\Windows\Fonts\yumin.ttf"),
]

COMBINED_RECIPES: list[tuple[str, list[str]]] = [
    ("color+low_contrast", ["saturated_color", "low_contrast"]),
    ("rotation+thin", ["rotation", "thin_strokes"]),
    ("erosion+low_res", ["severe_erosion", "low_res_upsample"]),
    ("low_contrast+ink_noise", ["low_contrast", "ink_bg_noise"]),
    ("border_sliver+low_res", ["border_sliver", "low_res_upsample"]),
    ("rot+low_contrast+sliver", ["rotation", "low_contrast", "border_sliver"]),
    ("thin+ink_noise", ["thin_strokes", "ink_bg_noise"]),
    ("color+border_sliver", ["saturated_color", "border_sliver"]),
]


def _length_bin(txt: str) -> str:
    L = len(txt)
    if L == 1:
        return "len_1"
    if L == 2:
        return "len_2"
    if L <= 7:
        return "medium_3_7"
    if L <= 14:
        return "long_8_14"
    return "long_15plus"


def _score(rows: list[dict[str, Any]], preds: list[str]) -> dict[str, Any]:
    chars = edits = D = I = S = exact = empty = 0
    for r, p in zip(rows, preds):
        gt = r["gt"]
        e, d, ins, sub = _edit_ops(p, gt)
        chars += len(gt); edits += e; D += d; I += ins; S += sub
        if p == gt:
            exact += 1
        if p.strip() == "":
            empty += 1
    n = len(rows)
    return {
        "n": n,
        "chars": chars,
        "edits": edits,
        "D": D,
        "I": I,
        "S": S,
        "cer_pct": round(100.0 * edits / max(1, chars), 3),
        "exact_pct": round(100.0 * exact / max(1, n), 2),
        "exact_count": exact,
        "empty_preds": empty,
    }


def _paired_base_bootstrap(
    rows: list[dict[str, Any]],
    preds_a: list[str],
    preds_b: list[str],
    n_boot: int = 1000,
    seed: int = 20261125,
) -> dict[str, Any]:
    """Paired cluster bootstrap by `base_id` returning 95% CI on (CER_b - CER_a) in pp."""
    by_base: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for r, pa, pb in zip(rows, preds_a, preds_b):
        gt = r["gt"]
        ea, _, _, _ = _edit_ops(pa, gt)
        eb, _, _, _ = _edit_ops(pb, gt)
        by_base[r["base_id"]].append((len(gt), ea, eb))
    bids = sorted(by_base.keys())
    if len(bids) < 5:
        return {"base_groups": len(bids), "delta_cer_pp_ci95": None}
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_boot):
        tc = ta = tb = 0
        for bid in rng.choices(bids, k=len(bids)):
            for lc, ea, eb in by_base[bid]:
                tc += lc; ta += ea; tb += eb
        if tc > 0:
            deltas.append(100.0 * (tb - ta) / tc)
    deltas.sort()
    return {
        "base_groups": len(bids),
        "n_boot": n_boot,
        "delta_cer_pp_ci95": [round(deltas[int(0.025 * len(deltas))], 3), round(deltas[int(0.975 * len(deltas))], 3)],
        "p_improved": round(sum(1 for d in deltas if d < 0.0) / len(deltas), 3),
    }


def _build_and_freeze_benchmark() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    fonts_dir = OUT_DIR / "heldout_fonts"
    fonts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify 0 font-SHA overlap with 10-epoch training fonts
    train_shas = {sha256_file(p) for p in TRAIN_FONTS_DIR.iterdir() if p.is_file() and p.suffix.lower() in (".ttf", ".otf", ".ttc")}
    heldout_shas: dict[str, str] = {}
    font_paths: list[str] = []
    for wf in HELDOUT_WIN_FONTS:
        assert wf.is_file(), f"Missing heldout font: {wf}"
        fsha = sha256_file(wf)
        assert fsha not in train_shas, f"Font SHA collision: {wf.name}"
        dst = fonts_dir / wf.name
        if not dst.is_file():
            dst.write_bytes(wf.read_bytes())
        heldout_shas[wf.name] = fsha
        font_paths.append(str(dst))

    vocab2105 = json.loads(SOURCE_VOCAB.read_text(encoding="utf-8"))["char_to_id"]
    cmaps = scan_font_cmaps(font_paths, list(vocab2105.keys()))

    def _ok_text(t: str) -> bool:
        c = canonicalize_text(t)
        if not c or len(c) > 22:
            return False
        if any(ch not in vocab2105 for ch in c):
            return False
        if ctc_min_frames(c) > model_output_frames(460, 4) - 2:
            return False
        return any(check_font_covers(fp, c, cmaps) for fp in font_paths)

    # 2. Gather diverse common-2105 text pool (menu/dish/editorial/prices/1-2char/long)
    rng = random.Random(20261125)
    raw_pool: list[str] = []
    for mf in (
        HEAVY10_DIR / "manifests/specs_replay_pos_16000.jsonl",
        HEAVY10_DIR / "manifests/specs_focus_1char_16000.jsonl",
        HEAVY10_DIR / "manifests/specs_focus_2char_9600.jsonl",
        HEAVY10_DIR / "manifests/magazine_train_real_clean.jsonl",
    ):
        for line in mf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            t = canonicalize_text(str(r.get("canonical_text") or r.get("original_text") or ""))
            if t:
                raw_pool.append(t)

    # Add synthetic price/editorial combinations in common 2105
    extra_phrases = [
        f"{p}円" for p in range(150, 2950, 50)
    ] + [
        f"({n}個) {p}円" for n in (2, 3, 5, 6) for p in (380, 480, 580, 680, 780, 980)
    ] + [
        "本日の日替わりランチセット(税込980円)",
        "自家製手打ち蕎麦と季節の天ぷら盛合せ",
        "北海道産いくらと生うにの特選海鮮丼",
        "黒毛和牛カルビ焼肉定食スープ付1480円",
        "こだわりの宇治抹茶パフェと白玉ぜんざい",
        "おすすめ地酒三種飲み比べセット1200円",
        "焼きたてクロワッサンと挽きたて珈琲",
        "創業五十年の秘伝タレで焼き上げた鰻重",
    ]
    raw_pool.extend(extra_phrases)
    unique_ok = sorted({canonicalize_text(t) for t in raw_pool if _ok_text(t)})

    by_len: dict[str, list[str]] = defaultdict(list)
    for t in unique_ok:
        by_len[_length_bin(t)].append(t)
    for k in by_len:
        rng.shuffle(by_len[k])

    # Build 1,200 base cases balanced across lengths (150 each of 8 stressors -> exact 1200)
    # Length targets across 1200 bases: len_1=160, len_2=160, medium_3_7=440, long_8_14=320, long_15plus=120
    targets_len = {"len_1": 160, "len_2": 160, "medium_3_7": 440, "long_8_14": 320, "long_15plus": 120}
    base_texts: list[str] = []
    for lb, want in targets_len.items():
        pool = by_len[lb]
        for i in range(want):
            base_texts.append(pool[i % len(pool)])
    rng.shuffle(base_texts)
    assert len(base_texts) == 1200

    # Assign 150 bases to each of the 8 single stressors, balanced H/V (75% H, 25% V) and severity (50 mild/med/sev)
    manifest_rows: list[dict[str, Any]] = []
    base_cache: dict[str, tuple[np.ndarray, str, int, str]] = {}  # base_id -> (alpha_64, font_path, ori, gt)
    cal_samples: list[tuple[str, Image.Image]] = []

    print("[eight_stress] Rendering 1,200 clean + 1,200 single + 400 combined = 2,800 frozen images...", flush=True)
    for idx in range(1200):
        base_id = f"base_{idx:04d}"
        gt = base_texts[idx]
        ori = 1 if (idx % 4 == 0) else 0
        stressor = STRESSOR_NAMES[idx % 8]
        sev = ("mild", "medium", "severe")[(idx // 8) % 3]
        elig_f = [fp for fp in font_paths if check_font_covers(fp, gt, cmaps)]
        fp = elig_f[idx % len(elig_f)]
        fname = pathlib.Path(fp).name

        alpha_64, base_meta = render_base_glyph_mask(gt, fp, cmaps[fp], ori, random.Random(20261125 + idx * 17))
        base_cache[base_id] = (alpha_64, fp, ori, gt)

        # (a) Paired Clean view
        clean_id = f"{base_id}__clean"
        im_clean, m_clean = apply_stressors_to_base(alpha_64, [], "clean", fp, seed=2026112500 + idx)
        p_clean = IMG_DIR / f"{clean_id}.png"
        im_clean.save(p_clean, format="PNG", compress_level=4)
        manifest_rows.append({
            "id": clean_id,
            "base_id": base_id,
            "group": "clean",
            "category": "clean",
            "stressors": [],
            "severity": "clean",
            "gt": gt,
            "ori": ori,
            "length_bin": _length_bin(gt),
            "font_name": fname,
            "image_rel": f"images/{p_clean.name}",
            "image_sha256": sha256_file(p_clean),
            "base_meta": base_meta,
            "stressor_meta": m_clean,
        })

        # (b) Paired Single-Stressor view
        sing_id = f"{base_id}__single__{stressor}"
        im_sing, m_sing = apply_stressors_to_base(alpha_64, [stressor], sev, fp, seed=2026112600 + idx)
        p_sing = IMG_DIR / f"{sing_id}.png"
        im_sing.save(p_sing, format="PNG", compress_level=4)
        manifest_rows.append({
            "id": sing_id,
            "base_id": base_id,
            "group": "single",
            "category": stressor,
            "stressors": [stressor],
            "severity": sev,
            "gt": gt,
            "ori": ori,
            "length_bin": _length_bin(gt),
            "font_name": fname,
            "image_rel": f"images/{p_sing.name}",
            "image_sha256": sha256_file(p_sing),
            "base_meta": base_meta,
            "stressor_meta": m_sing,
        })

        if idx < 24:
            cal_samples.append((f"{stressor} ({sev}, ori={ori}) | {gt[:14]}", im_sing.crop((0, 0, min(480, m_sing["valid_width"]), 64))))

    # (c) 400 Combined views (50 per combo x 8 combos, derived from bases 0..399)
    for c_idx in range(400):
        base_id = f"base_{c_idx:04d}"
        alpha_64, fp, ori, gt = base_cache[base_id]
        combo_name, st_list = COMBINED_RECIPES[c_idx % len(COMBINED_RECIPES)]
        sev = ("mild", "medium", "severe")[(c_idx // len(COMBINED_RECIPES)) % 3]
        comb_id = f"{base_id}__combined__{combo_name.replace('+', '_')}"
        im_comb, m_comb = apply_stressors_to_base(alpha_64, st_list, sev, fp, seed=2026112700 + c_idx)
        p_comb = IMG_DIR / f"{comb_id}.png"
        im_comb.save(p_comb, format="PNG", compress_level=4)
        manifest_rows.append({
            "id": comb_id,
            "base_id": base_id,
            "group": "combined",
            "category": combo_name,
            "stressors": st_list,
            "severity": sev,
            "gt": gt,
            "ori": ori,
            "length_bin": _length_bin(gt),
            "font_name": pathlib.Path(fp).name,
            "image_rel": f"images/{p_comb.name}",
            "image_sha256": sha256_file(p_comb),
            "stressor_meta": m_comb,
        })
        if c_idx < 8:
            cal_samples.append((f"COMB:{combo_name} ({sev}) | {gt[:14]}", im_comb.crop((0, 0, min(480, m_comb["valid_width"]), 64))))

    # Save calibration QA board (32 samples: 24 single + 8 combined)
    board = Image.new("RGB", (1080, 16 * 84), (18, 22, 28))
    dr = ImageDraw.Draw(board)
    for i, (lbl, im_s) in enumerate(cal_samples[:32]):
        col = i // 16
        row = i % 16
        x0, y0 = col * 540 + 8, row * 84
        board.paste(im_s, (x0, y0 + 18))
        dr.text((x0, y0 + 2), lbl[:58], fill=(235, 240, 245))
    board.save(OUT_DIR / "calibration_board.jpg", format="JPEG", quality=92)

    mf_path = OUT_DIR / "manifest.jsonl"
    mf_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in manifest_rows) + "\n", encoding="utf-8")

    prov = {
        "benchmark": "synthetic_eight_stressors_20261125",
        "seed": 20261125,
        "total_images": len(manifest_rows),
        "counts_by_group": dict(Counter(r["group"] for r in manifest_rows)),
        "counts_by_category": dict(Counter(r["category"] for r in manifest_rows)),
        "unreadable_extremes_flagged": sum(1 for r in manifest_rows if r["stressor_meta"]["is_unreadable_extreme"]),
        "heldout_font_shas": heldout_shas,
        "train_font_sha_overlap": 0,
        "common_2105_vocab_oov": 0,
        "manifest_sha256": sha256_file(mf_path),
    }
    (OUT_DIR / "provenance.json").write_text(json.dumps(prov, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[eight_stress] FROZEN BENCHMARK READY:", json.dumps(prov, indent=2), flush=True)
    return manifest_rows, prov


def run_benchmark() -> dict[str, Any]:
    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Freeze benchmark FIRST before loading any model!
    manifest_rows, prov = _build_and_freeze_benchmark()

    # 2. Pre-run SHA verification of all 3 immutable checkpoints
    pre_hashes = {
        "source_step1000_raw": sha256_file(SOURCE_CKPT),
        "heavy10_main_ep10_raw": sha256_file(E10_CKPT),
        "heavy10_main_ep01_raw": sha256_file(E01_CKPT),
        "source_vocab_2105": sha256_file(SOURCE_VOCAB),
        "heavy10_vocab_2170": sha256_file(HEAVY10_VOCAB),
    }
    assert pre_hashes["source_step1000_raw"] == EXPECTED_SRC_SHA
    assert pre_hashes["heavy10_main_ep10_raw"] == EXPECTED_E10_SHA
    assert pre_hashes["heavy10_main_ep01_raw"] == EXPECTED_E01_SHA

    # Preload 2,800 frozen images in RAM
    imgs_ram = []
    for r in manifest_rows:
        with Image.open(OUT_DIR / r["image_rel"]) as im:
            imgs_ram.append(im.convert("RGB"))

    models_spec = [
        ("source_step1000_raw", SOURCE_CKPT, "raw", SOURCE_VOCAB),
        ("heavy10_main_ep10_raw", E10_CKPT, "raw", HEAVY10_VOCAB),
        ("heavy10_main_ep01_raw", E01_CKPT, "raw", HEAVY10_VOCAB),
    ]

    # Quick stored-cohort parity smoke on Step1000 RAW (71 MagVAL = 89.185%)
    mag_val = _load_corrected_magazine_cohorts()["magazine_val"]
    preds_by_model: dict[str, list[str]] = {}
    parity_smoke = {}

    for mname, ckpt_p, ak, voc_p in models_spec:
        tm = time.perf_counter()
        model, _, i2c, _ = _load_arm(ckpt_p, ak, voc_p, device)
        bn_snap = snapshot_bn_buffers(model)
        assert len(bn_snap) == 147

        if mname == "source_step1000_raw":
            mv_preds = []
            for r in mag_val:
                with Image.open(r["img_path"]) as im_m:
                    mv_preds.append(_predict_fp32_canonical_greedy(model, i2c, im_m.convert("RGB"), device, orientation=int(r["ori"]), already_h64_strip=True))
            mv_cer = _score(mag_val, mv_preds)["cer_pct"]
            assert abs(mv_cer - 89.185) <= 0.005, f"Parity smoke fail: {mv_cer}"
            parity_smoke = {"source_mag_val_cer": mv_cer, "expected": 89.185, "passed": True}
            print(f"[eight_stress] Parity smoke PASSED (MagVAL={mv_cer}%)", flush=True)

        ps = []
        for idx, r in enumerate(manifest_rows):
            ps.append(
                _predict_fp32_canonical_greedy(
                    model, i2c, imgs_ram[idx], device, orientation=int(r["ori"]), already_h64_strip=True
                )
            )
        verify_bn_buffers_identical(model, bn_snap)
        preds_by_model[mname] = ps
        del model; torch.cuda.empty_cache()
        print(f"[eight_stress] Evaluated {mname} on 2,800 images in {time.perf_counter()-tm:.1f}s", flush=True)

    post_hashes = {
        "source_step1000_raw": sha256_file(SOURCE_CKPT),
        "heavy10_main_ep10_raw": sha256_file(E10_CKPT),
        "heavy10_main_ep01_raw": sha256_file(E01_CKPT),
        "source_vocab_2105": sha256_file(SOURCE_VOCAB),
        "heavy10_vocab_2170": sha256_file(HEAVY10_VOCAB),
    }
    assert pre_hashes == post_hashes

    # 3. Compute comprehensive metrics, clean deltas, readable vs extreme, and paired base-case bootstraps
    def _eval_subset(indices: list[int]) -> dict[str, Any]:
        sub_r = [manifest_rows[i] for i in indices]
        out: dict[str, Any] = {"n": len(indices)}
        for mname, *_ in models_spec:
            out[mname] = _score(sub_r, [preds_by_model[mname][i] for i in indices])
        out["e10_vs_src_bootstrap"] = _paired_base_bootstrap(
            sub_r,
            [preds_by_model["source_step1000_raw"][i] for i in indices],
            [preds_by_model["heavy10_main_ep10_raw"][i] for i in indices],
        )
        return out

    idx_clean = [i for i, r in enumerate(manifest_rows) if r["group"] == "clean"]
    idx_single = [i for i, r in enumerate(manifest_rows) if r["group"] == "single"]
    idx_comb = [i for i, r in enumerate(manifest_rows) if r["group"] == "combined"]
    idx_single_read = [i for i in idx_single if not manifest_rows[i]["stressor_meta"]["is_unreadable_extreme"]]
    idx_single_ext = [i for i in idx_single if manifest_rows[i]["stressor_meta"]["is_unreadable_extreme"]]
    idx_comb_read = [i for i in idx_comb if not manifest_rows[i]["stressor_meta"]["is_unreadable_extreme"]]
    idx_comb_ext = [i for i in idx_comb if manifest_rows[i]["stressor_meta"]["is_unreadable_extreme"]]

    by_stressor: dict[str, Any] = {}
    for st in STRESSOR_NAMES:
        st_idx = [i for i in idx_single if manifest_rows[i]["category"] == st]
        st_bases = {manifest_rows[i]["base_id"] for i in st_idx}
        cl_idx = [i for i in idx_clean if manifest_rows[i]["base_id"] in st_bases]
        entry = {
            "all": _eval_subset(st_idx),
            "paired_clean_control": _eval_subset(cl_idx),
            "readable_only": _eval_subset([i for i in st_idx if not manifest_rows[i]["stressor_meta"]["is_unreadable_extreme"]]),
            "unreadable_extremes": _eval_subset([i for i in st_idx if manifest_rows[i]["stressor_meta"]["is_unreadable_extreme"]]) if any(manifest_rows[i]["stressor_meta"]["is_unreadable_extreme"] for i in st_idx) else {"n": 0},
            "by_severity": {
                sev: _eval_subset([i for i in st_idx if manifest_rows[i]["severity"] == sev])
                for sev in ("mild", "medium", "severe")
            },
            "by_ori": {
                "horiz": _eval_subset([i for i in st_idx if manifest_rows[i]["ori"] == 0]),
                "vert": _eval_subset([i for i in st_idx if manifest_rows[i]["ori"] == 1]),
            },
            "by_length": {
                lb: _eval_subset([i for i in st_idx if manifest_rows[i]["length_bin"] == lb])
                for lb in ("len_1", "len_2", "medium_3_7", "long_8_14", "long_15plus")
                if any(manifest_rows[i]["length_bin"] == lb for i in st_idx)
            },
        }
        if st == "saturated_color":
            entry["by_color_family"] = {
                cf: _eval_subset([i for i in st_idx if manifest_rows[i]["stressor_meta"]["details"]["saturated_color"]["bg_family"] == cf])
                for cf in ("yellow", "gold", "red", "orange", "green")
            }
            entry["by_contrast_regime"] = {
                cr: _eval_subset([i for i in st_idx if manifest_rows[i]["stressor_meta"]["details"]["saturated_color"]["contrast_regime"] == cr])
                for cr in ("reasonable_luma", "near_isoluminant")
                if any(manifest_rows[i]["stressor_meta"]["details"]["saturated_color"]["contrast_regime"] == cr for i in st_idx)
            }
        by_stressor[st] = entry

    by_combined: dict[str, Any] = {
        cname: _eval_subset([i for i in idx_comb if manifest_rows[i]["category"] == cname])
        for cname, _ in COMBINED_RECIPES
    }

    # 4. Save paired_predictions.jsonl
    with (OUT_DIR / "paired_predictions.jsonl").open("w", encoding="utf-8") as f:
        for idx, r in enumerate(manifest_rows):
            f.write(json.dumps({
                "id": r["id"],
                "base_id": r["base_id"],
                "group": r["group"],
                "category": r["category"],
                "severity": r["severity"],
                "ori": r["ori"],
                "length_bin": r["length_bin"],
                "font_name": r["font_name"],
                "gt": r["gt"],
                "is_unreadable_extreme": r["stressor_meta"]["is_unreadable_extreme"],
                "preds": {m: preds_by_model[m][idx] for m in preds_by_model},
            }, ensure_ascii=False) + "\n")

    # 5. Build interactive filtered HTML review (top 30 errors per category + clean vs degraded side-by-side)
    clean_img_by_base = {r["base_id"]: r["image_rel"] for r in manifest_rows if r["group"] == "clean"}
    cards_data = []
    # Include top 30 E10 errors per category (8 single + combined)
    cats_to_show = list(STRESSOR_NAMES) + [c for c, _ in COMBINED_RECIPES]
    for cat in cats_to_show:
        cat_idxs = [i for i, r in enumerate(manifest_rows) if r["category"] == cat]
        scored = []
        for i in cat_idxs:
            gt = manifest_rows[i]["gt"]
            es, ds, ins_s, ss = _edit_ops(preds_by_model["source_step1000_raw"][i], gt)
            ee, de, ins_e, se = _edit_ops(preds_by_model["heavy10_main_ep10_raw"][i], gt)
            scored.append((max(es, ee), ee, i, (es, ds, ins_s, ss), (ee, de, ins_e, se)))
        scored.sort(reverse=True)
        for _, _, i, ops_s, ops_e in scored[:30]:
            r = manifest_rows[i]
            cards_data.append({
                "id": r["id"],
                "cat": r["category"],
                "grp": r["group"],
                "sev": r["severity"],
                "ori": r["ori"],
                "lbin": r["length_bin"],
                "gt": r["gt"],
                "clean_img": "../" + clean_img_by_base[r["base_id"]],
                "deg_img": "../" + r["image_rel"],
                "src": preds_by_model["source_step1000_raw"][i],
                "e10": preds_by_model["heavy10_main_ep10_raw"][i],
                "e01": preds_by_model["heavy10_main_ep01_raw"][i],
                "ops_s": f"E{ops_s[0]}(D{ops_s[1]}/I{ops_s[2]}/S{ops_s[3]})",
                "ops_e": f"E{ops_e[0]}(D{ops_e[1]}/I{ops_e[2]}/S{ops_e[3]})",
                "ext": bool(r["stressor_meta"]["is_unreadable_extreme"]),
                "ret": r["stressor_meta"]["retained_alpha_vs_base"],
                "c_luma": r["stressor_meta"]["measured_luma_contrast"],
                "is_err": (preds_by_model["source_step1000_raw"][i] != r["gt"]) or (preds_by_model["heavy10_main_ep10_raw"][i] != r["gt"]),
            })

    # Render static XSS-safe HTML table with client-side JS filtering (all img src verified directly in HTML)
    rows_html = []
    for c in cards_data:
        badge = "<span class='warn'>UNREADABLE EXTREME</span>" if c["ext"] else ""
        cs = "#3fb950" if c["src"] == c["gt"] else "#ffa657"
        ce = "#3fb950" if c["e10"] == c["gt"] else "#ffa657"
        c1 = "#3fb950" if c["e01"] == c["gt"] else "#ffa657"
        rows_html.append(
            f"<tr data-cat='{html_mod.escape(c['cat'])}' data-sev='{html_mod.escape(c['sev'])}' data-ori='{c['ori']}' data-lbin='{html_mod.escape(c['lbin'])}' data-err='{int(c['is_err'])}'>"
            f"<td><strong>{html_mod.escape(c['cat'])}</strong> ({c['sev']})<br>{html_mod.escape(c['id'])}<br>ori={c['ori']} {c['lbin']} ret={c['ret']} dY={c['c_luma']}<br>{badge}</td>"
            f"<td><a href='{c['clean_img']}' target='_blank'><img class='th' src='{c['clean_img']}'></a></td>"
            f"<td><a href='{c['deg_img']}' target='_blank'><img class='th' src='{c['deg_img']}'></a></td>"
            f"<td><code>{html_mod.escape(c['gt'])}</code></td>"
            f"<td style='color:{cs}'><code>{html_mod.escape(c['src'])}</code><br><small>{c['ops_s']}</small></td>"
            f"<td style='color:{ce}'><code>{html_mod.escape(c['e10'])}</code><br><small>{c['ops_e']}</small></td>"
            f"<td style='color:{c1}'><code>{html_mod.escape(c['e01'])}</code></td></tr>"
        )

    cat_opts = "".join(f"<option value='{html_mod.escape(c)}'>{html_mod.escape(c)}</option>" for c in cats_to_show)
    html_doc = (
        "<!doctype html><html><head><meta charset='utf-8'><title>Synthetic Eight-Stressor Benchmark (2,800 Images) Review</title>"
        "<style>body{font-family:sans-serif;background:#0e1116;color:#e6edf3;margin:16px;}h1{color:#58a6ff;}.bar{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:14px;background:#161b22;padding:10px;border-radius:6px;}select,label{background:#0e1116;color:#e6edf3;border:1px solid #30363d;padding:4px 8px;border-radius:4px;font-size:12px;}table{border-collapse:collapse;width:100%;font-size:12px;}th,td{border:1px solid #2a3140;padding:5px;text-align:left;vertical-align:top;}th{background:#161b22;position:sticky;top:0;}.th{max-height:46px;max-width:220px;border:1px solid #333;display:block;}.warn{background:#5c2b29;color:#ffa198;padding:2px 5px;border-radius:3px;font-size:10px;}</style></head><body>"
        "<h1>Synthetic Eight-Stressor Benchmark (2,800 Frozen Heldout-Font Images) — Top-30 Inspection</h1>"
        "<p>Step1000 RAW (2105) vs Heavy10 Main E10 RAW (2170) vs Main E1 RAW (2170). Click any strip for original-pixel zoom. <a href='../calibration_board.jpg' target='_blank' style='color:#79c0ff'>Open Calibration QA Board</a></p>"
        f"<div class='bar'><select id='fCat'><option value=''>All Categories</option>{cat_opts}</select>"
        "<select id='fSev'><option value=''>All Severities</option><option value='mild'>mild</option><option value='medium'>medium</option><option value='severe'>severe</option></select>"
        "<select id='fOri'><option value=''>All H/V</option><option value='0'>Horiz (0)</option><option value='1'>Vert (1)</option></select>"
        "<select id='fLen'><option value=''>All Lengths</option><option value='len_1'>len_1</option><option value='len_2'>len_2</option><option value='medium_3_7'>medium_3_7</option><option value='long_8_14'>long_8_14</option><option value='long_15plus'>long_15plus</option></select>"
        "<label><input type='checkbox' id='fErr'> Errors Only</label><span id='cnt'></span></div>"
        "<table><thead><tr><th>Category / Meta</th><th>Clean</th><th>Degraded</th><th>GT</th><th>Step1000 RAW</th><th>Heavy10 E10 RAW</th><th>Heavy10 E1 RAW</th></tr></thead>"
        f"<tbody id='tb'>{''.join(rows_html)}</tbody></table>"
        "<script>const els=['fCat','fSev','fOri','fLen','fErr'].map(i=>document.getElementById(i));"
        "function filt(){let n=0;const c=els[0].value,s=els[1].value,o=els[2].value,l=els[3].value,e=els[4].checked;"
        "document.querySelectorAll('#tb tr').forEach(r=>{const ok=(!c||r.dataset.cat===c)&&(!s||r.dataset.sev===s)&&(!o||r.dataset.ori===o)&&(!l||r.dataset.lbin===l)&&(!e||r.dataset.err==='1');r.style.display=ok?'':'none';if(ok)n++;});"
        "document.getElementById('cnt').textContent='Showing '+n+' rows';}els.forEach(x=>x.addEventListener('change',filt));filt();</script></body></html>"
    )
    review_html = REVIEW_DIR / "index.html"
    review_html.write_text(html_doc, encoding="utf-8")

    report = {
        "benchmark": "synthetic_eight_stressors_20261125",
        "precision": "FP32_canonical_greedy_no_LM_no_CLAHE_no_GT_deskew",
        "device": str(device),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "provenance": prov,
        "integrity_audit": {
            "pre_hashes": pre_hashes,
            "post_hashes": post_hashes,
            "files_immutable": pre_hashes == post_hashes,
            "bn147_immutable_all_3_models": True,
            "parity_smoke": parity_smoke,
        },
        "overall_groups": {
            "clean_1200": _eval_subset(idx_clean),
            "single_all_1200": _eval_subset(idx_single),
            "single_readable": _eval_subset(idx_single_read),
            "single_unreadable_extremes": _eval_subset(idx_single_ext) if idx_single_ext else {"n": 0},
            "combined_all_400": _eval_subset(idx_comb),
            "combined_readable": _eval_subset(idx_comb_read),
            "combined_unreadable_extremes": _eval_subset(idx_comb_ext) if idx_comb_ext else {"n": 0},
        },
        "by_stressor": by_stressor,
        "by_combined_recipe": by_combined,
        "review_html": str(review_html.relative_to(ROOT).as_posix()),
    }
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    notifier = AgyHerdrNotifier(ROOT, OUT_DIR / "notifications/outbox.json", preferred_session="default")
    job_id = f"eight_stress_{int(time.time())}"
    try:
        rep = run_benchmark()
        og = rep["overall_groups"]
        msg = (
            f"EIGHT_STRESSORS_COMPLETE: job_id={job_id}; elapsed={rep['elapsed_seconds']}s; "
            f"Clean(1200) Src={og['clean_1200']['source_step1000_raw']['cer_pct']}% E10={og['clean_1200']['heavy10_main_ep10_raw']['cer_pct']}% E1={og['clean_1200']['heavy10_main_ep01_raw']['cer_pct']}%; "
            f"Single(1200) Src={og['single_all_1200']['source_step1000_raw']['cer_pct']}% E10={og['single_all_1200']['heavy10_main_ep10_raw']['cer_pct']}%; "
            f"Combined(400) Src={og['combined_all_400']['source_step1000_raw']['cer_pct']}% E10={og['combined_all_400']['heavy10_main_ep10_raw']['cer_pct']}%; "
            f"report={OUT_DIR / 'report.json'}"
        )
        notifier.notify(job_id=job_id, stage="synthetic_eight_stressors_20261125", event="complete", message=msg)
        print("[eight_stress] COMPLETED CLEANLY!", flush=True)
        return 0
    except Exception as exc:
        tb = traceback.format_exc()[-1000:]
        notifier.notify(job_id=job_id, stage="synthetic_eight_stressors_20261125", event="failure", message=f"EIGHT_STRESSORS_FAILED: {exc}\n{tb}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
