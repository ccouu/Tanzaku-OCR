#!/usr/bin/env python3
"""Prepare the complete local RTX 3070 two-stage L4_v16 training run (`l4_v16_batch8_20261206`).

Builds:
  - Expanded CTC vocab (`2,326 -> 2,330`: 嵐, 駒, 杜, 茨) + official `new_char_ledger.json`
  - Stage A (4 epochs, row-only) & Stage B (up to 10 epochs, early_stop_patience=3 on val_cer)
    specs, real manifests (with p=0.75 neighbor-masking + online mild/very_mild aug), and recipes
  - Tiny-budget local `render -> Stage A -> Stage B` smoke recipe
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import tarfile
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.checkpointing import sha256_file
from src.recognition.manifest_schema import SCHEMA_VERSION
from src.recognition.new_char_gate import build_new_character_ledger

RUN_DIR = ROOT / "outputs/recognition/training_runs/l4_v16_batch8_20261206"
SRC_CKPT = ROOT / "outputs/recognition/training_runs/l4_v15_batch7_20261203/train_2ep/epoch_02.pt"
STAGE4_TARBALL = ROOT / "outputs/deployment/l4_v15_v180_v6multilang_ipa/l4_v15_v180_v6multilang_stage4_assets.tar.gz"

B8_DIR = ROOT / "data/processed/recognition/retty_batch8_500jp_20261205"
B8_TRAIN = B8_DIR / "final_dataset/batch8_r35_train_ppv6.jsonl"
B8_VAL = B8_DIR / "final_dataset/eval_val.jsonl"
B8_BLANKS = B8_DIR / "final_dataset/batch8_r35_verified_blanks.jsonl"
B8_MASKED_DIR = B8_DIR / "ppv6_crops/crops_ctc_masked"

PRIOR_REAL_SOURCES = [
    ("batch7_r45", ROOT / "data/processed/recognition/retty_quality_batch7_ppv6_20261202/ppv6_crops_r45/batch7_r45_train_ppv6.jsonl"),
    ("batch6_r35", ROOT / "data/processed/recognition/retty_quality_batch6_ppv6_20261130/ppv6_crops_r35/batch6_r35_train_ppv6.jsonl"),
    ("batch5", ROOT / "data/processed/recognition/retty_quality_batch5_ppv6_20261128/ppv6_crops/labeled_crops.jsonl"),
    ("phase2_b3b4", ROOT / "outputs/recognition/curation/selected_menu_recrop_20261127/phase2_retty_b3_b4_recrop/ppv6_crops/labeled_crops.jsonl"),
    ("phase1_sel", ROOT / "outputs/recognition/curation/selected_menu_recrop_20261127/ppv6_recrop_selected_yolo/ppv6_crops/labeled_crops.jsonl"),
]

NORM_TABLE = str.maketrans({
    "￥": "¥", "·": "・", "•": "・",
    "单": "単", "黑": "黒", "烧": "焼", "纯": "純",
    "鲜": "鮮", "绿": "緑", "鱼": "魚", "盖": "蓋", "饭": "飯",
    "（": "(", "）": ")",
})

NEW_CHARS_TARGET = ["嵐", "駒", "杜", "茨"]


def norm_text(s: str) -> str:
    return str(s or "").strip().translate(NORM_TABLE)


def pick_bucket(w: int) -> int:
    for b in (128, 256, 384, 512):
        if w <= b:
            return b
    return 512


def can_ctc_fit(text: str, valid_width: int, stride: int = 4) -> bool:
    if not text:
        return True
    t_frames = valid_width // stride
    min_req = len(text) + sum(1 for a, b in zip(text, text[1:]) if a == b)
    return t_frames >= min_req + 1


def make_v1_real_record(
    *,
    record_id: str,
    text: str,
    img_path: Path,
    valid_width: int,
    orient: int,
    split: str,
    source: str,
    parent_id: str,
    provider: str,
    stream: str,
    aug_mode: str = "none",
    is_negative: bool = False,
    neg_source: str = "",
) -> dict[str, Any]:
    phys_w = pick_bucket(valid_width)
    return {
        "schema_version": SCHEMA_VERSION,
        "record_id": record_id,
        "original_text": text,
        "canonical_text": text,
        "image_rel": str(img_path.resolve()),
        "image_sha256": "",
        "native_width": int(valid_width),
        "native_height": 64,
        "physical_width": int(phys_w),
        "physical_height": 64,
        "valid_width": int(valid_width),
        "bucket": int(phys_w),
        "orientation_flag": int(orient),
        "split": split,
        "source": source,
        "parent_id": parent_id,
        "provider": provider,
        "stream": stream,
        "aug_mode": aug_mode,
        "kl_mask": False,
        "is_negative": bool(is_negative),
        "negative_verified": bool(is_negative),
        "negative_verification_source": neg_source if is_negative else "",
    }


def materialize_bucketed_pngs(rows: list[dict[str, Any]], out_dir: Path) -> None:
    """Right-pad unique real crop PNGs to exact bucket width (128/256/384/512, H=64) and rewrite image_rel."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs: dict[tuple[str, int], Path] = {}
    for r in rows:
        src = str(r["image_rel"])
        bkt = int(r["bucket"])
        key = (src, bkt)
        if key not in jobs:
            h = hashlib.sha256(f"{src}:{bkt}".encode("utf-8")).hexdigest()[:16]
            jobs[key] = out_dir / f"{h}_{bkt}.png"

    def _pad_one(item: tuple[tuple[str, int], Path]) -> None:
        (src_s, bkt), dst = item
        if dst.is_file():
            return
        with Image.open(src_s) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if h != 64:
                nw = max(1, min(bkt, int(round(w * (64.0 / h)))))
                rgb = rgb.resize((nw, 64), Image.Resampling.BICUBIC)
                w = nw
            if w > bkt:
                rgb = rgb.crop((0, 0, bkt, 64))
                w = bkt
            if w == bkt:
                rgb.save(dst, format="PNG")
            else:
                canvas = Image.new("RGB", (bkt, 64), (255, 255, 255))
                canvas.paste(rgb, (0, 0))
                canvas.save(dst, format="PNG")

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(_pad_one, jobs.items()))

    for r in rows:
        dst = jobs[(str(r["image_rel"]), int(r["bucket"]))]
        r["image_rel"] = str(dst.resolve())
        r["physical_width"] = int(r["bucket"])
        r["physical_height"] = 64
        r["valid_width"] = min(int(r["valid_width"]), int(r["bucket"]))
        r["native_width"] = int(r["valid_width"])


def make_synth_spec(spec_id: str, text: str, stream: str, orient: int, is_neg: bool = False) -> dict[str, Any]:
    return {
        "record_id": spec_id,
        "original_text": "" if is_neg else text,
        "canonical_text": "" if is_neg else text,
        "orientation_flag": int(orient),
        "split": "train",
        "source": stream,
        "parent_id": spec_id,
        "provider": "unified_renderer_l4_v16",
        "stream": stream,
        "kl_mask": False,
        "is_negative": bool(is_neg),
        "negative_verified": bool(is_neg),
        "negative_verification_source": "procedural_text_free_bg_v16" if is_neg else "",
    }


def main() -> int:
    rng = random.Random(20261206)
    payload_dir = RUN_DIR / "payload"
    manifests_dir = RUN_DIR / "manifests"
    fonts_dir = payload_dir / "fonts/train"
    for d in (payload_dir, manifests_dir, fonts_dir, RUN_DIR / "images", RUN_DIR / "checkpoints"):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Copy all 15 train fonts
    font_count = 0
    for src_fd in (ROOT / "data/resources/fonts", ROOT / "data/resources/fonts_v26"):
        if not src_fd.is_dir():
            continue
        for fp in src_fd.iterdir():
            if fp.suffix.lower() in (".ttf", ".otf", ".ttc"):
                shutil.copy2(fp, fonts_dir / fp.name)
                font_count += 1
    print(f"[PREP] Copied {font_count} fonts -> {fonts_dir}", flush=True)

    # 2. Extract exact 2,326-char parent vocab & compute source checkpoint sha
    with tarfile.open(STAGE4_TARBALL, "r:gz") as tf:
        parent_vocab_raw = json.loads(tf.extractfile("vocab.json").read().decode("utf-8"))
    parent_chars = list(parent_vocab_raw["characters"])
    parent_vocab = {
        "characters": parent_chars,
        "char_to_id": {c: i + 1 for i, c in enumerate(parent_chars)},
        "num_classes": len(parent_chars) + 1,
    }
    parent_vocab_path = payload_dir / "parent_vocab.json"
    parent_vocab_path.write_text(json.dumps(parent_vocab, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    src_ckpt_sha = sha256_file(SRC_CKPT)
    parent_vocab_sha = sha256_file(parent_vocab_path)

    # 3. Build official new_char_ledger.json + target_vocab_expanded.json (2,326 -> 2,330: 嵐, 駒, 杜, 茨)
    ledger_seed_records = [{"canonical_text": ch, "split": "train"} for ch in NEW_CHARS_TARGET]
    ledger_path = payload_dir / "new_char_ledger.json"
    target_vocab_path = payload_dir / "target_vocab_expanded.json"
    ledger, target_vocab = build_new_character_ledger(
        ledger_seed_records,
        source_vocab=parent_vocab,
        source_vocab_sha256=parent_vocab_sha,
        source_ckpt_sha256=src_ckpt_sha,
        fonts_dir=fonts_dir,
        label_source="complete_vlm_ctc_labels_train_only",
        required_stage_a_epochs=4,
        min_synth_per_char_per_epoch=200,
        out_ledger_path=ledger_path,
        out_target_vocab_path=target_vocab_path,
    )
    target_char_set = set(target_vocab["char_to_id"].keys())
    added_chars = list(ledger.get("added_chars", []))
    print(
        f"[PREP] Vocab: {len(parent_chars)} -> {len(target_char_set)} | added={added_chars} | "
        f"ledger_sha={ledger['ledger_sha256'][:12]}",
        flush=True,
    )

    # 4. Build Batch 8 weighted Stage B real manifest (with p=0.75 neighbor-masking + online aug_mode)
    b8_train_raw = [json.loads(l) for l in B8_TRAIN.read_text(encoding="utf-8").splitlines() if l.strip()]
    b8_weighted_rows: list[dict[str, Any]] = []
    b8_stats = Counter()
    b8_masked_used = 0
    b8_unmasked_used = 0
    menu_text_pool: list[str] = []

    for r in b8_train_raw:
        txt = norm_text(r.get("text", ""))
        if not txt or any(c not in target_char_set for c in txt):
            b8_stats["skipped_oov_or_empty"] += 1
            continue
        vw = int(r.get("valid_width") or 0)
        if vw <= 0 or vw > 512 or not can_ctc_fit(txt, vw):
            b8_stats["skipped_width"] += 1
            continue
        cid = str(r["crop_id"])
        orig_p = Path(r["image_abs"])
        if not orig_p.is_file():
            continue
        masked_p = B8_MASKED_DIR / f"{cid}.png"
        has_masked = masked_p.is_file()
        menu_text_pool.append(txt)

        rat = str(r.get("manual_rating") or "5")
        is_hw = bool(r.get("heavily_handwritten", False))
        orient = int(r.get("orientation_flag", 0))
        pid = str(r.get("page_id") or cid)

        if rat == "5" and not is_hw:
            copies = [("none", "b8_r5_std_orig"), ("mild", "b8_r5_std_aug1"), ("mild", "b8_r5_std_aug2")]
        elif rat == "5" and is_hw:
            copies = [("none", "b8_r5_hw_orig"), ("very_mild", "b8_r5_hw_aug1")]
        elif rat == "4" and not is_hw:
            copies = [("none", "b8_r4_std_orig"), ("mild", "b8_r4_std_aug1")]
        elif rat == "4" and is_hw:
            copies = [("very_mild", "b8_r4_hw_orig")]
        else:
            copies = [("none", "b8_r3_orig")]

        for ci, (aug_m, st_name) in enumerate(copies):
            # p=0.75 neighbor-masking when a masked variant exists
            h = int(hashlib.sha256(f"{cid}:{ci}".encode("utf-8")).hexdigest()[:8], 16) % 100
            use_masked = has_masked and (h < 75)
            chosen_p = masked_p if use_masked else orig_p
            if has_masked:
                if use_masked:
                    b8_masked_used += 1
                else:
                    b8_unmasked_used += 1
            b8_weighted_rows.append(
                make_v1_real_record(
                    record_id=f"{cid}__c{ci}",
                    text=txt,
                    img_path=chosen_p,
                    valid_width=vw,
                    orient=orient,
                    split="train",
                    source=st_name,
                    parent_id=pid,
                    provider="retty_batch8",
                    stream=st_name,
                    aug_mode=aug_m,
                )
            )
            b8_stats[st_name] += 1

    # 5. Collect 1x Replay of all prior real PP-OCRv6 TRAIN crops (Batches 1-7)
    prior_rows: list[dict[str, Any]] = []
    seen_prior_paths: set[str] = set()
    prior_stats = Counter()
    for tag, mp in PRIOR_REAL_SOURCES:
        if not mp.is_file():
            continue
        base_dir = mp.parent
        for ln in mp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            sp = str(r.get("split") or "train")
            if sp != "train":
                continue
            if "status" in r and str(r.get("status")) != "OK":
                continue
            txt = norm_text(r.get("text") or r.get("canonical_text") or "")
            if not txt or any(c not in target_char_set for c in txt):
                continue
            img_p = Path(r["image_abs"]) if r.get("image_abs") else (base_dir / str(r.get("ctc_crop") or r.get("image_rel") or ""))
            img_p = img_p.resolve()
            if not img_p.is_file() or str(img_p) in seen_prior_paths:
                continue
            vw = int(r.get("valid_width") or (r.get("ctc_wh")[0] if r.get("ctc_wh") else 0))
            if vw <= 0:
                with Image.open(img_p) as im:
                    if im.height != 64:
                        continue
                    vw = int(im.width)
            if vw <= 0 or vw > 512 or not can_ctc_fit(txt, vw):
                continue
            seen_prior_paths.add(str(img_p))
            menu_text_pool.append(txt)
            cid = str(r.get("crop_id") or r.get("record_id") or img_p.stem)
            prior_rows.append(
                make_v1_real_record(
                    record_id=f"prior_{tag}__{cid}",
                    text=txt,
                    img_path=img_p,
                    valid_width=vw,
                    orient=int(r.get("orientation_flag", 0)),
                    split="train",
                    source=f"prior_{tag}",
                    parent_id=str(r.get("page_id") or r.get("source_menu") or cid),
                    provider=f"prior_{tag}",
                    stream="prior_real_replay",
                    aug_mode="none",
                )
            )
            prior_stats[tag] += 1

    # 6. Collect real verified blank negatives (Batch 8 train blanks)
    real_blanks: list[dict[str, Any]] = []
    for ln in B8_BLANKS.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if str(r.get("split")) != "train":
            continue
        img_p = Path(r["image_abs"]).resolve()
        if not img_p.is_file():
            continue
        vw = int(r.get("valid_width") or 128)
        if vw <= 0 or vw > 512:
            continue
        real_blanks.append(
            make_v1_real_record(
                record_id=f"blank_b8__{r['crop_id']}",
                text="",
                img_path=img_p,
                valid_width=vw,
                orient=int(r.get("orientation_flag", 0)),
                split="train",
                source="real_blank_negative",
                parent_id=str(r.get("page_id") or r["crop_id"]),
                provider="retty_batch8_vlm_noise",
                stream="real_blank_negative",
                is_negative=True,
                neg_source="batch8_verified_blank_vlm_noise",
            )
        )

    # 7. Build validation manifest (Batch 8 eval_val, masked where available for iOS v1.9.0 parity!)
    val_rows: list[dict[str, Any]] = []
    for ln in B8_VAL.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        txt = norm_text(r.get("text", ""))
        if not txt or any(c not in target_char_set for c in txt):
            continue
        vw = int(r.get("valid_width") or 0)
        if vw <= 0 or vw > 512:
            continue
        cid = str(r["crop_id"])
        masked_p = B8_MASKED_DIR / f"{cid}.png"
        chosen_p = masked_p if masked_p.is_file() else Path(r["image_abs"])
        if not chosen_p.is_file():
            continue
        val_rows.append(
            make_v1_real_record(
                record_id=cid,
                text=txt,
                img_path=chosen_p,
                valid_width=vw,
                orient=int(r.get("orientation_flag", 0)),
                split="val",
                source="batch8_eval_val",
                parent_id=str(r.get("page_id") or cid),
                provider="retty_batch8",
                stream="eval_val",
            )
        )

    # 8. Build synthetic specs for Stage A & Stage B
    # Deduplicated clean Japanese phrases for synthetic sampling
    uniq_texts = sorted({t for t in menu_text_pool if 1 <= len(t) <= 18})
    newchar_templates = [
        "{c}", "{c}焼", "{c}山", "特選{c}", "{c}盛り", "{c}定食", "{c}御膳",
        "名物{c}", "{c}コース", "{c}セット", "{c} 880円", "{c} 1,200円",
        "純米{c}", "本醸造{c}", "{c}風", "{c}煮", "{c}揚げ", "{c}刺し",
    ]
    digit_templates = [
        "¥{p}", "{p}円", "{p}円(税込)", "税込{p}円", "+{d}円", "{p}〜{p2}円",
        "{p}", "各{p}円", "{n}個 {p}円", "{n}本 {p}円", "{ml}ml {p}円",
    ]

    def sample_newchar_specs(n_per_char: int, prefix: str) -> list[dict[str, Any]]:
        specs = []
        idx = 0
        for ch in added_chars:
            for k in range(n_per_char):
                tmpl = newchar_templates[k % len(newchar_templates)]
                t = norm_text(tmpl.format(c=ch))
                if any(c not in target_char_set for c in t):
                    t = ch
                orient = 1 if (k % 3 == 0) else 0
                specs.append(make_synth_spec(f"{prefix}_{idx:06d}", t, "synth_newchar", orient))
                idx += 1
        return specs

    def sample_digit_specs(n: int, prefix: str) -> list[dict[str, Any]]:
        specs = []
        for i in range(n):
            p = rng.choice([100, 150, 200, 250, 280, 300, 350, 380, 400, 450, 480, 500, 550, 580, 600, 650, 680, 700, 750, 780, 800, 850, 880, 900, 950, 980, 1000, 1100, 1200, 1280, 1350, 1500, 1800, 2000, 2500, 3000, 3800, 5000])
            p_str = f"{p:,}" if (p >= 1000 and rng.random() < 0.5) else str(p)
            p2 = p + rng.choice([100, 200, 300, 500])
            d = rng.choice([50, 100, 150, 200, 300])
            n_cnt = rng.randint(1, 9)
            ml = rng.choice([180, 300, 350, 500, 720])
            t = norm_text(rng.choice(digit_templates).format(p=p_str, p2=p2, d=d, n=n_cnt, ml=ml))
            if any(c not in target_char_set for c in t):
                t = f"¥{p}"
            specs.append(make_synth_spec(f"{prefix}_{i:06d}", t, "synth_digits_prices", 0))
        return specs

    def sample_broad_specs(n: int, prefix: str) -> list[dict[str, Any]]:
        specs = []
        for i in range(n):
            t = rng.choice(uniq_texts)
            orient = 1 if (i % 4 == 0 and len(t) <= 12) else 0
            specs.append(make_synth_spec(f"{prefix}_{i:06d}", t, "synth_broad_retention", orient))
        return specs

    def sample_proc_blanks(n: int, prefix: str) -> list[dict[str, Any]]:
        return [make_synth_spec(f"{prefix}_{i:06d}", "", "proc_blank_negative", i % 2, is_neg=True) for i in range(n)]

    # Stage A specs: 4,000 newchar (1,000/char) + 4,000 broad + 450 proc blanks (+ real blanks -> 5% exact)
    sa_specs = (
        sample_newchar_specs(1000, "sa_nc")
        + sample_broad_specs(4000, "sa_br")
        + sample_proc_blanks(450, "sa_bl")
    )

    # Stage B totals:
    #   Batch 8 weighted = len(b8_weighted_rows) (~131k)
    #   Prior real 1x    = len(prior_rows) (~60k)
    #   Synth replay     = 60,000 (4,000 newchar + 20,000 digits/prices + 36,000 broad)
    #   Standing 5% verified blanks = round(total_pos * 0.05 / 0.95)
    sb_synth_pos = 60000
    sb_total_pos = len(b8_weighted_rows) + len(prior_rows) + sb_synth_pos
    sb_neg_target = int(round(sb_total_pos * 0.05 / 0.95))
    sb_real_neg_target = min(len(real_blanks) * 4, sb_neg_target // 2)
    sb_proc_neg_target = sb_neg_target - sb_real_neg_target

    sb_specs = (
        sample_newchar_specs(1000, "sb_nc")
        + sample_digit_specs(20000, "sb_dg")
        + sample_broad_specs(36000, "sb_br")
        + sample_proc_blanks(sb_proc_neg_target, "sb_bl")
    )

    # Write manifests
    def write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    # Materialize bucket-padded PNGs for all unique real crops & blanks (exact L4_v15 parity)
    bucketed_dir = RUN_DIR / "images/real_bucketed"
    print(f"[PREP] Right-padding unique real crops to exact bucket widths -> {bucketed_dir}", flush=True)
    materialize_bucketed_pngs(b8_weighted_rows + prior_rows + real_blanks + val_rows, bucketed_dir)

    write_jsonl(manifests_dir / "stage_a_specs.jsonl", sa_specs)
    write_jsonl(manifests_dir / "stage_b_specs.jsonl", sb_specs)
    write_jsonl(manifests_dir / "b8_weighted_train.jsonl", b8_weighted_rows)
    write_jsonl(manifests_dir / "prior_real_replay.jsonl", prior_rows)
    write_jsonl(manifests_dir / "real_blanks_train.jsonl", real_blanks)
    write_jsonl(manifests_dir / "val_eval.jsonl", val_rows)

    # Smoke tiny-budget specs (80 synth + 8 blanks)
    smoke_sa_specs = sample_newchar_specs(16, "sm_sa_nc") + sample_broad_specs(16, "sm_sa_br") + sample_proc_blanks(6, "sm_sa_bl")
    smoke_sb_specs = sample_newchar_specs(16, "sm_sb_nc") + sample_broad_specs(16, "sm_sb_br") + sample_proc_blanks(6, "sm_sb_bl")
    write_jsonl(manifests_dir / "smoke_sa_specs.jsonl", smoke_sa_specs)
    write_jsonl(manifests_dir / "smoke_sb_specs.jsonl", smoke_sb_specs)
    write_jsonl(manifests_dir / "smoke_real.jsonl", b8_weighted_rows[:64])
    write_jsonl(manifests_dir / "smoke_val.jsonl", val_rows[:32])

    # 9. Write full two-stage recipe (`manifests/l4_v16_full_recipe.json`)
    full_recipe = {
        "name": "l4_v16_batch8_two_stage",
        "schema_version": SCHEMA_VERSION,
        "render_jobs": [
            {
                "name": "stage_a_synth",
                "specs_manifest": "manifests/stage_a_specs.jsonl",
                "fonts_dir": "payload/fonts/train",
                "out_images_dir": "images/sa_synth",
                "rel_prefix": "sa_synth",
                "vocab_path": "payload/target_vocab_expanded.json",
                "out_manifest": "manifests/stage_a_rendered.jsonl",
                "out_audit": "manifests/stage_a_render_audit.json",
                "workers": 8,
                "renderer_config": {
                    "recipe_version": "l4_v16_synth_v1",
                    "enforce_ctc_min_width": True,
                    "ctc_safety_frames": 1,
                    "reuse_cached": True,
                    "base_seed": 202612061,
                },
            },
            {
                "name": "stage_b_synth",
                "specs_manifest": "manifests/stage_b_specs.jsonl",
                "fonts_dir": "payload/fonts/train",
                "out_images_dir": "images/sb_synth",
                "rel_prefix": "sb_synth",
                "vocab_path": "payload/target_vocab_expanded.json",
                "out_manifest": "manifests/stage_b_rendered.jsonl",
                "out_audit": "manifests/stage_b_render_audit.json",
                "workers": 8,
                "renderer_config": {
                    "recipe_version": "l4_v16_synth_v1",
                    "enforce_ctc_min_width": True,
                    "ctc_safety_frames": 1,
                    "reuse_cached": True,
                    "base_seed": 202612062,
                },
            },
        ],
        "assemble_jobs": [
            {
                "name": "stage_a_epoch_mix",
                "out_manifest": "manifests/stage_a_epoch_combined.jsonl",
                "out_audit": "manifests/stage_a_assemble_audit.json",
                "seed": 202612061,
                "inputs": [
                    {"manifest": "manifests/stage_a_rendered.jsonl", "stream_filter": "synth_newchar", "target_count": 4000},
                    {"manifest": "manifests/stage_a_rendered.jsonl", "stream_filter": "synth_broad_retention", "target_count": 4000},
                    {"manifest": "manifests/stage_a_rendered.jsonl", "stream_filter": "proc_blank_negative", "target_count": 210},
                    {"manifest": "manifests/real_blanks_train.jsonl", "target_count": 211, "stream": "real_blank_negative", "kl_mask": False},
                ],
            },
            {
                "name": "stage_b_epoch_mix",
                "out_manifest": "manifests/stage_b_epoch_combined.jsonl",
                "out_audit": "manifests/stage_b_assemble_audit.json",
                "seed": 202612062,
                "inputs": [
                    {"manifest": "manifests/b8_weighted_train.jsonl", "target_count": len(b8_weighted_rows)},
                    {"manifest": "manifests/prior_real_replay.jsonl", "target_count": len(prior_rows)},
                    {"manifest": "manifests/stage_b_rendered.jsonl", "stream_filter": "synth_newchar", "target_count": 4000},
                    {"manifest": "manifests/stage_b_rendered.jsonl", "stream_filter": "synth_digits_prices", "target_count": 20000},
                    {"manifest": "manifests/stage_b_rendered.jsonl", "stream_filter": "synth_broad_retention", "target_count": 36000},
                    {"manifest": "manifests/stage_b_rendered.jsonl", "stream_filter": "proc_blank_negative", "target_count": sb_proc_neg_target},
                    {"manifest": "manifests/real_blanks_train.jsonl", "target_count": sb_real_neg_target, "stream": "real_blank_negative", "kl_mask": False},
                ],
            },
        ],
        "stages": [
            {
                "stage_name": "stage_a",
                "arch_name": "l4_h4_conformer2",
                "source_ckpt": str(SRC_CKPT.resolve()),
                "source_key": "ema",
                "expected_source_sha": src_ckpt_sha,
                "source_vocab_path": "payload/parent_vocab.json",
                "vocab_path": "payload/target_vocab_expanded.json",
                "new_char_ledger_path": "payload/new_char_ledger.json",
                "rendered_manifest": "manifests/stage_a_epoch_combined.jsonl",
                "out_dir": "checkpoints/stage_a",
                "row_policy": "new_rows_only",
                "new_row_init": "below_blank",
                "new_row_blank_margin": 8.0,
                "frozen_modules": ["encoder", "projection", "condition", "temporal", "recurrent"],
                "freeze_bn_buffers": True,
                "freeze_bn_affine": True,
                "epochs": 4,
                "batch_size": 32,
                "warmup_steps": 50,
                "module_lrs": {"classifier": 5e-4},
                "default_lr": 5e-4,
                "min_lr_ratio": 0.1,
                "weight_decay": 1e-4,
                "ema_decay": 0.998,
                "blank_nll_weight": 1.0,
                "teacher_kl_weight": 0.0,
                "expected_negative_fraction": 0.05,
                "negative_fraction_tolerance": 0.005,
                "input_norm_mode": "per_crop_std",
                "input_norm_std_floor": 0.05,
                "input_norm_valid_only": True,
                "num_workers": 4,
                "seed": 202612061,
                "preflight_strict": True,
                "audit_scope": "full",
            },
            {
                "stage_name": "stage_b",
                "arch_name": "l4_h4_conformer2",
                "source_ckpt": "@prev_stage_final_raw",
                "source_key": "raw",
                "vocab_path": "payload/target_vocab_expanded.json",
                "new_char_ledger_path": "payload/new_char_ledger.json",
                "stage_a_receipt_path": "@prev_stage_receipt",
                "rendered_manifest": "manifests/stage_b_epoch_combined.jsonl",
                "val_manifest": "manifests/val_eval.jsonl",
                "early_stop_patience": 3,
                "early_stop_min_delta": 0.0001,
                "out_dir": "checkpoints/stage_b",
                "row_policy": "all",
                "frozen_modules": [],
                "freeze_bn_buffers": True,
                "freeze_bn_affine": False,
                "epochs": 10,
                "batch_size": 32,
                "warmup_steps": 250,
                "module_lrs": {
                    "encoder": 3e-5,
                    "projection": 1e-4,
                    "condition": 1e-4,
                    "temporal": 1e-4,
                    "recurrent": 1e-4,
                    "classifier": 1e-4,
                },
                "default_lr": 1e-4,
                "min_lr_ratio": 0.1,
                "weight_decay": 1e-4,
                "ema_decay": 0.999,
                "blank_nll_weight": 1.0,
                "teacher_kl_weight": 0.0,
                "expected_negative_fraction": 0.05,
                "negative_fraction_tolerance": 0.005,
                "input_norm_mode": "per_crop_std",
                "input_norm_std_floor": 0.05,
                "input_norm_valid_only": True,
                "num_workers": 4,
                "seed": 202612062,
                "preflight_strict": True,
                "audit_scope": "full",
            },
        ],
    }

    # Tiny-budget isolated render -> Stage A -> Stage B smoke recipe
    smoke_recipe = {
        "name": "l4_v16_batch8_smoke",
        "schema_version": SCHEMA_VERSION,
        "render_jobs": [
            {
                "name": "smoke_sa",
                "specs_manifest": "manifests/smoke_sa_specs.jsonl",
                "fonts_dir": "payload/fonts/train",
                "out_images_dir": "images/smoke_sa",
                "rel_prefix": "smoke_sa",
                "vocab_path": "payload/target_vocab_expanded.json",
                "out_manifest": "manifests/smoke_sa_rendered.jsonl",
                "out_audit": "manifests/smoke_sa_render_audit.json",
                "workers": 4,
                "renderer_config": {"recipe_version": "l4_v16_synth_v1", "enforce_ctc_min_width": True, "ctc_safety_frames": 1, "reuse_cached": True, "base_seed": 2026991},
            },
            {
                "name": "smoke_sb",
                "specs_manifest": "manifests/smoke_sb_specs.jsonl",
                "fonts_dir": "payload/fonts/train",
                "out_images_dir": "images/smoke_sb",
                "rel_prefix": "smoke_sb",
                "vocab_path": "payload/target_vocab_expanded.json",
                "out_manifest": "manifests/smoke_sb_rendered.jsonl",
                "out_audit": "manifests/smoke_sb_render_audit.json",
                "workers": 4,
                "renderer_config": {"recipe_version": "l4_v16_synth_v1", "enforce_ctc_min_width": True, "ctc_safety_frames": 1, "reuse_cached": True, "base_seed": 2026992},
            },
        ],
        "assemble_jobs": [
            {
                "name": "smoke_sa_mix",
                "out_manifest": "manifests/smoke_sa_combined.jsonl",
                "out_audit": "manifests/smoke_sa_assemble_audit.json",
                "seed": 2026991,
                "inputs": [
                    {"manifest": "manifests/smoke_sa_rendered.jsonl", "stream_filter": "synth_newchar", "target_count": 64},
                    {"manifest": "manifests/smoke_sa_rendered.jsonl", "stream_filter": "synth_broad_retention", "target_count": 16},
                    {"manifest": "manifests/smoke_sa_rendered.jsonl", "stream_filter": "proc_blank_negative", "target_count": 4},
                ],
            },
            {
                "name": "smoke_sb_mix",
                "out_manifest": "manifests/smoke_sb_combined.jsonl",
                "out_audit": "manifests/smoke_sb_assemble_audit.json",
                "seed": 2026992,
                "inputs": [
                    {"manifest": "manifests/smoke_real.jsonl", "target_count": 64},
                    {"manifest": "manifests/smoke_sb_rendered.jsonl", "stream_filter": "synth_newchar", "target_count": 64},
                    {"manifest": "manifests/smoke_sb_rendered.jsonl", "stream_filter": "proc_blank_negative", "target_count": 7},
                ],
            },
        ],
        "stages": [
            {
                **full_recipe["stages"][0],
                "stage_name": "smoke_stage_a",
                "rendered_manifest": "manifests/smoke_sa_combined.jsonl",
                "out_dir": "checkpoints/smoke_stage_a",
                "epochs": 1,
                "batch_size": 16,
                "warmup_steps": 2,
                "min_new_char_synth_per_epoch": 1,
                "audit_scope": "smoke_override",
                "num_workers": 0,
            },
            {
                **full_recipe["stages"][1],
                "stage_name": "smoke_stage_b",
                "rendered_manifest": "manifests/smoke_sb_combined.jsonl",
                "val_manifest": "manifests/smoke_val.jsonl",
                "out_dir": "checkpoints/smoke_stage_b",
                "epochs": 1,
                "batch_size": 16,
                "warmup_steps": 2,
                "min_new_char_synth_per_epoch": 1,
                "audit_scope": "smoke_override",
                "num_workers": 0,
            },
        ],
    }

    (manifests_dir / "l4_v16_full_recipe.json").write_text(json.dumps(full_recipe, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (manifests_dir / "l4_v16_smoke_recipe.json").write_text(json.dumps(smoke_recipe, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = {
        "run_dir": str(RUN_DIR),
        "source_ckpt": str(SRC_CKPT),
        "vocab_expansion": f"{len(parent_chars)} -> {len(target_char_set)} ({added_chars})",
        "b8_weighted_total": len(b8_weighted_rows),
        "b8_stats": dict(b8_stats),
        "b8_neighbor_masked_presentations": b8_masked_used,
        "b8_neighbor_unmasked_presentations": b8_unmasked_used,
        "prior_real_replay_total": len(prior_rows),
        "prior_real_by_source": dict(prior_stats),
        "stage_a_epoch_total": 8421,
        "stage_b_epoch_total": sb_total_pos + sb_neg_target,
        "stage_b_synth_pos": sb_synth_pos,
        "stage_b_verified_blanks_5pct": sb_neg_target,
        "val_eval_total": len(val_rows),
        "real_blanks_available": len(real_blanks),
    }
    (manifests_dir / "l4_v16_prep_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
