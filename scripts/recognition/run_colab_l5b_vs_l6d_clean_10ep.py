#!/usr/bin/env python3
"""Head-to-head 10-epoch Colab training: L5B-HeavyHW50 vs L6D-ALiBi-SelKL-R2 (dropout=0.25).

Shared clean data rules:
  1. Exclude ALL 1,692 user-verified noise crops (real_dbnet_noise_denylist_20261217.json).
  2. Representation penalty: any real crop with L5B CER > 30% appears at most 1x (even if Rank 5 / Gold86).
  3. Virtual 1-2 char CTC slices: ONLY from Rank 5 real crops with L5B CER < 20%.
  4. Fresh multi-style Heavy-HW Dish & Fish synthetic crops (24k brand-new redraws with variable blending,
     continuous brush jitter, noise, blur, and distractors; seed=20261217).
  5. Both models train for 10 epochs (200k/ep), LR: Backbone=2.5e-4, Neck/Head=5.0e-4, KL=0.0, 5% blanks.
  6. L6D uses conformer_dropout=0.25 to curb memorization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs/recognition/training_runs/l5b_vs_l6d_clean_ctcslice_20261217"
JOB_ID = "l5b_vs_l6d_clean_ctcslice_20261217"
V04_DIR = ROOT / "outputs/recognition/training_runs/l6_v04_all_dbnet_frozen_bn_kl_20261214"
L5B_CKPT = ROOT / "outputs/recognition/training_runs/l5_v12_heavy_hw_50_50_20261214/epoch_01.pt"
L6D_CKPT = ROOT / "outputs/recognition/training_runs/l6d_alibi_selkl_r2_l5b_20261216/stage2_cooldown_nokl_2ep/epoch_02.pt"
DENYLIST_P = ROOT / "data/processed/recognition/real_dbnet_noise_denylist_20261217.json"
TERMS_P = OUT_DIR / "dish_fish_terms_20261217.txt"

REMOTE_SCRIPT = r'''"""Detached L5B vs L6D (drop=0.25) 10-epoch clean head-to-head trainer on Colab."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import unicodedata

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

JOB_DIR = Path("/content/job_clean").resolve()
OUT_DIR = Path("/content/clean_both_out").resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(JOB_DIR))

from src.recognition.checkpointing import resolve_checkpoint_state
from src.recognition.ctc_slicer import generate_ctc_slices_manifest
from src.recognition.model import ARCH_SPECS, MenuRecognizer
from src.recognition.render.heavy_appearance import HEAVY_MODES
from src.recognition.render.unified_renderer import RendererConfig, render_specs
from src.recognition.strategies import TrainConfig
from src.recognition.trainer_v2 import _build_recognizer, run_training

JOB_ID = "l5b_vs_l6d_clean_ctcslice_20261217"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def norm_cer(s: str) -> str:
    return "".join(unicodedata.normalize("NFKC", s or "").split())


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def cer_score(pred: str, gt: str) -> float:
    p, g = norm_cer(pred), norm_cer(gt)
    if not g:
        return 0.0 if not p else 1.0
    return edit_distance(p, g) / len(g)


class ScoreDataset(Dataset):
    def __init__(self, rows: list[dict], base_dir: Path):
        self.rows = rows
        self.base_dir = base_dir

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        p = self.base_dir / r["image_rel"]
        try:
            with Image.open(p) as im:
                im_rgb = im.convert("RGB")
                if im_rgb.height != 64:
                    nw = max(8, int(round(im_rgb.width * 64.0 / im_rgb.height)))
                    im_rgb = im_rgb.resize((nw, 64), Image.BILINEAR)
                arr = np.asarray(im_rgb, dtype=np.float32) / 255.0
        except Exception:
            return idx, None, 0, 0
        vw = min(int(r.get("valid_width") or arr.shape[1]), arr.shape[1])
        vs = arr[:, :vw, :]
        arr = (arr - vs.mean(axis=(0, 1), keepdims=True)) / np.maximum(vs.std(axis=(0, 1), keepdims=True), 0.05)
        if vw < arr.shape[1]:
            arr[:, vw:, :] = arr[:, vw - 1 : vw, :]
        ori = int(r.get("orientation_flag", 1 if (r.get("orientation") == "vertical" or r.get("is_vertical")) else 0))
        return idx, torch.from_numpy(arr.transpose(2, 0, 1)), ori, vw


def score_collate(batch):
    valid = [b for b in batch if b[1] is not None]
    if not valid:
        return [], None, None, None
    idxs, ts, oris, vws = zip(*valid)
    max_w = ((max(t.shape[2] for t in ts) + 15) // 16) * 16
    x = torch.zeros((len(ts), 3, 64, max_w), dtype=torch.float32)
    for j, t in enumerate(ts):
        x[j, :, :, : t.shape[2]] = t
    return list(idxs), x, torch.tensor(oris, dtype=torch.long), torch.tensor([max(1, (w + 3) // 4) for w in vws], dtype=torch.long)


def decode_batch(logits: torch.Tensor, fl: torch.Tensor, vocab: list[str]) -> list[str]:
    preds_idx = logits.transpose(0, 1).argmax(dim=-1).cpu().numpy()
    fl_np = fl.cpu().numpy()
    out = []
    nv = len(vocab)
    for row, L in zip(preds_idx, fl_np):
        prev = 0
        ch = []
        for idx in row[: int(L)]:
            i = int(idx)
            if i != 0 and i != prev and (i - 1) < nv:
                ch.append(vocab[i - 1])
            prev = i
        out.append("".join(ch))
    return out


def main() -> None:
    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    bf16_ok = bool(torch.cuda.is_bf16_supported())
    n_cpu = os.cpu_count() or 2
    dl_workers = min(6, max(2, n_cpu))
    render_workers = min(8, max(2, n_cpu))
    train_bs = 128 if vram_gb >= 32.0 else (64 if vram_gb >= 20.0 else 48)
    print(f"[ENV] GPU={gpu_name} ({vram_gb:.1f} GB) | bf16={bf16_ok} | cpus={n_cpu} | bs={train_bs} | torch={torch.__version__}", flush=True)

    vocab_p = JOB_DIR / "vocab.json"
    vocab = json.loads(vocab_p.read_text(encoding="utf-8"))["characters"]
    val_man = JOB_DIR / "manifests/val_3ch.jsonl"
    src_man = JOB_DIR / "manifests/s3b_all_dbnet.jsonl"
    init_l5b = JOB_DIR / "init_l5b.pt"
    init_l6d = JOB_DIR / "init_l6d.pt"
    deny_p = JOB_DIR / "real_dbnet_noise_denylist_20261217.json"
    terms_p = JOB_DIR / "dish_fish_terms_20261217.txt"

    deny = json.loads(deny_p.read_text(encoding="utf-8"))
    deny_rels = set(deny.get("dropped_image_rels", []))
    deny_shas = set(deny.get("dropped_image_sha256s", []))

    # 1. Load & denoise real crops + blanks
    seen_rel = set()
    real_unique, blk_rows = [], []
    n_dropped = 0
    for ln in src_man.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("is_negative"):
            blk_rows.append(r)
            continue
        st_l = str(r.get("stream", "")).lower()
        so_l = str(r.get("source", "")).lower()
        ir_l = str(r.get("image_rel", "")).lower()
        if "synth" in st_l or "synth" in so_l:
            continue
        if not any(k in st_l or k in so_l or k in ir_l for k in ("real", "gold", "dbnet", "retty", "hw2")):
            continue
        rel = str(r.get("image_rel") or "")
        sha = str(r.get("image_sha256") or "")
        if rel in deny_rels or (sha and sha in deny_shas):
            n_dropped += 1
            continue
        if rel and rel not in seen_rel:
            seen_rel.add(rel)
            real_unique.append(r)
    print(f"[DENOISE] Kept {len(real_unique)} unique real crops (removed {n_dropped} denylisted) | blanks={len(blk_rows)}", flush=True)

    # 2. Score ALL unique real crops with L5B-HeavyHW50 to enforce >30% penalty & R5 <20% slice filter
    cer_cache_p = OUT_DIR / "l5b_real_cer_map.json"
    if cer_cache_p.is_file():
        cer_map = json.loads(cer_cache_p.read_text(encoding="utf-8"))
        print(f"[SCORE] Loaded cached L5B CER map ({len(cer_map)} entries)", flush=True)
    else:
        print("[SCORE] Scoring unique real crops with L5B-HeavyHW50...", flush=True)
        real_sorted = sorted(real_unique, key=lambda r: int(r.get("physical_width") or r.get("valid_width") or 256))
        m5 = MenuRecognizer(len(vocab) + 1, pretrained=False, **ARCH_SPECS["l5_mnv4m_h4_conformer2"]).to(device).eval()
        sd5, _, _, _ = resolve_checkpoint_state(init_l5b, arm_key="ema")
        m5.load_state_dict({k: v for k, v in sd5.items() if not k.startswith("aux_spatial.") and k != "spatial_gate_alpha"}, strict=True)
        ds = ScoreDataset(real_sorted, JOB_DIR)
        dl = DataLoader(ds, batch_size=128 if vram_gb >= 20.0 else 64, shuffle=False, num_workers=dl_workers, pin_memory=True, collate_fn=score_collate)
        cer_map = {}
        amp_dt = torch.bfloat16 if bf16_ok else torch.float16
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dt):
            for idxs, x, ori_t, fl_t in dl:
                if not idxs:
                    continue
                preds = decode_batch(m5(x.to(device), ori_t.to(device), fl_t.to(device)), fl_t, vocab)
                for idx, pr in zip(idxs, preds):
                    r = real_sorted[idx]
                    gt = str(r.get("canonical_text") or r.get("text") or "")
                    cer_map[r["image_rel"]] = round(cer_score(pr, gt), 4)
        del m5
        torch.cuda.empty_cache()
        cer_cache_p.write_text(json.dumps(cer_map), encoding="utf-8")
        print(f"[SCORE] Scored {len(cer_map)} crops in {time.perf_counter()-t0:.1f}s", flush=True)

    # Apply representation penalty: L5B > 30% -> max 1x EVEN if Rank 5 / Gold86 / 1-2ch!
    real_weighted = []
    r5_lt20_for_slice = []
    n_penalized = 0
    for r in real_unique:
        c5 = float(cer_map.get(r["image_rel"], 0.0))
        st_l = str(r.get("stream", "")).lower()
        so_l = str(r.get("source", "")).lower()
        is_r5 = ("r5" in st_l) or ("gold" in so_l) or ("gold" in st_l) or ("hw2" in so_l)
        txt = str(r.get("canonical_text") or r.get("text") or "")
        if c5 > 0.30:
            n_penalized += 1
            reps = 1
        elif is_r5 or len(txt) in (1, 2):
            reps = 2
        else:
            reps = 1
        for _ in range(reps):
            real_weighted.append(r)
        if is_r5 and c5 < 0.20 and len(norm_cer(txt)) >= 3:
            r5_lt20_for_slice.append(r)

    print(f"[WEIGHTS] real_weighted={len(real_weighted)} (penalized_gt30={n_penalized} capped at 1x) | r5_lt20_slice_parents={len(r5_lt20_for_slice)}", flush=True)

    # 3. Generate Virtual Real 1-2ch CTC Slices ONLY from Rank 5 crops with L5B CER < 20%
    man_dir = OUT_DIR / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    r5_src_man = man_dir / "r5_lt20_parents.jsonl"
    slices_man = man_dir / "ctc_slices_r5_lt20_12char.jsonl"
    if not slices_man.is_file():
        r5_src_man.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in r5_lt20_for_slice) + "\n", encoding="utf-8")
        print(f"[SLICE] Generating virtual 1-2ch CTC slices from {len(r5_lt20_for_slice)} Rank-5 (L5B CER < 20%) crops...", flush=True)
        generate_ctc_slices_manifest(
            manifest_paths=[r5_src_man],
            base_dir=JOB_DIR,
            teacher_ckpt=init_l5b,
            teacher_arch="l5_mnv4m_h4_conformer2",
            vocab_path=vocab_p,
            out_jsonl=slices_man,
            min_parent_chars=4,
            max_slices_per_crop=4,
            lengths=(1, 2),
            bleed_min_px=2,
            bleed_max_px=6,
            batch_size=64,
            seed=20261217,
        )
    r_slices = [json.loads(ln) for ln in slices_man.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[SLICE] Ready: {len(r_slices)} clean Rank-5 (L5B<20%) 1-2ch virtual slices", flush=True)

    # 4. Render 24,000 FRESH Multi-Style Dish & Fish Heavy-HW Synthetic Crops (variable blending + continuous brush jitter)
    synth_dir = JOB_DIR / "fresh_synth_dish_fish_20261217"
    synth_man = man_dir / "fresh_synth_24k.jsonl"
    if not synth_man.is_file():
        terms = [t.strip() for t in terms_p.read_text(encoding="utf-8").splitlines() if t.strip()]
        rng_s = random.Random(20261217)
        heavy_modes = sorted(HEAVY_MODES)
        nb_pool = terms[:80]
        n_synth = 16000
        specs = []
        for i in range(n_synth):
            txt = terms[rng_s.randrange(len(terms))]
            ori = 0 if (rng_s.random() < 0.55) else 1
            is_hw = rng_s.random() < 0.75
            sp = {
                "record_id": f"fresh_df_{i:05d}",
                "original_text": txt,
                "orientation_flag": ori,
                "split": "train",
                "stream": "fresh_dish_fish_hw" if is_hw else "fresh_dish_fish_font",
                "appearance": heavy_modes[rng_s.randrange(len(heavy_modes))],
                "bg_tier": rng_s.choice(["plain", "light_texture", "moderate_texture"]),
                "apply_menu_distractors": rng_s.random() < 0.80,
                "render_seed": 20261217 + i * 53,
            }
            if is_hw:
                sp["calligraphic_mode"] = "approach_a" if (rng_s.random() < 0.50) else "approach_b"
                sp["brush_bucket"] = "auto"
                sp["provider"] = "calligraphic_brush_v1"
                if rng_s.random() < 0.45:
                    sp["neighbor_texts"] = [nb_pool[rng_s.randrange(len(nb_pool))]]
            specs.append(sp)
        print(f"[SYNTH] Rendering {n_synth} FRESH multi-style Dish & Fish Heavy-HW crops (variable blending + distractors)...", flush=True)
        t_syn = time.perf_counter()
        render_specs(
            specs,
            fonts_dir=JOB_DIR / "data/resources/fonts",
            out_images_dir=synth_dir,
            rel_prefix="fresh_synth_dish_fish_20261217",
            vocab_chars=vocab,
            config=RendererConfig(reuse_cached=False),
            workers=render_workers,
            manifest_out_path=synth_man,
        )
        print(f"[SYNTH] Rendered {n_synth} fresh crops in {time.perf_counter()-t_syn:.1f}s!", flush=True)
    r_synth = [json.loads(ln) for ln in synth_man.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[SYNTH] Fresh Dish/Fish synthetic pool: {len(r_synth)} crops", flush=True)

    # 5. Build IDENTICAL 200k epoch mix for both L5B and L6D
    mix_man = man_dir / "shared_clean_200k_mix.jsonl"
    if not mix_man.is_file():
        rng_m = random.Random(20261217)
        def pick(pool: list[dict], n: int, ptag: str, aug_prob: float) -> list[dict]:
            idxs = list(range(len(pool)))
            rng_m.shuffle(idxs)
            out = []
            for i in range(n):
                rec = dict(pool[idxs[i % len(idxs)]])
                rec["record_id"] = f"{ptag}_{i:06d}"
                rec["kl_mask"] = False
                if aug_prob > 0.0 and rng_m.random() < aug_prob:
                    rec["aug_mode"] = "heavy_real"
                else:
                    rec.pop("aug_mode", None)
                out.append(rec)
            return out

        rows = (
            pick(real_weighted, 110000, "real", aug_prob=0.50)
            + pick(r_slices, 50000, "r5sl", aug_prob=0.30)
            + pick(r_synth, 30000, "fsyn", aug_prob=0.0)
            + pick(blk_rows, 10000, "blk", aug_prob=0.0)
        )
        rng_m.shuffle(rows)
        mix_man.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        print(f"[MIX] Built shared 200k mix: 110k Real (55%) + 50k R5<20% Slices (25%) + 30k Fresh Multi-Style Synth (15%) + 10k Blanks (5%)", flush=True)

    # 6. Train BOTH models sequentially for 10 epochs (BB=2.5e-4, Neck/Head=5.0e-4, KL=0.0)
    mlrs = {"encoder": 2.5e-4, "projection": 5.0e-4, "condition": 5.0e-4, "recurrent": 5.0e-4, "classifier": 5.0e-4}
    runs = [
        ("l5b_clean_ctcslice_10ep", "l5_mnv4m_h4_conformer2", init_l5b, 0.10),
        ("l6d_clean_ctcslice_drop25_10ep", "l6_mnv4m_2d_conformer2_alibi", init_l6d, 0.25),
    ]
    summaries = {}
    for r_idx, (rname, arch, src_ckpt, drop) in enumerate(runs, 1):
        r_out = OUT_DIR / rname
        r_out.mkdir(parents=True, exist_ok=True)
        final_ep = r_out / "epoch_10.pt"
        if final_ep.is_file() and (r_out / "train_audit.json").is_file():
            continue
        eps_exist = sorted(r_out.glob("epoch_*.pt"))
        resume_p = eps_exist[-1] if eps_exist else None

        cfg = TrainConfig(
            stage_name=rname,
            base_dir=JOB_DIR,
            source_ckpt=src_ckpt,
            source_key="ema",
            teacher_ckpt=None,
            teacher_kl_weight=0.0,
            blank_nll_weight=1.25,
            out_dir=r_out,
            rendered_manifest=mix_man,
            val_manifest=val_man,
            vocab_path=vocab_p,
            resume_ckpt=resume_p,
            job_id=f"{JOB_ID}__{rname}",
            arch_name=arch,
            conformer_dropout=drop,
            aux_spatial_head=False,
            epochs=10,
            early_stop_patience=0,
            batch_size=train_bs,
            num_workers=dl_workers,
            use_bf16=bf16_ok,
            ema_decay=0.999,
            freeze_bn_buffers=True,
            freeze_bn_affine=False,
            row_policy="all",
            input_norm_mode="per_crop_std",
            input_norm_std_floor=0.05,
            input_norm_valid_only=True,
            module_lrs=mlrs,
            warmup_steps=200,
            weight_decay=1e-4,
            save_each_epoch=True,
            seed=20261217 + r_idx * 100,
        )
        print(f"\n=== [{r_idx}/2] Starting {rname} (arch={arch}, drop={drop}, ep=10, bs={train_bs}, LR=2.5e-4/5e-4) ===", flush=True)
        audit = run_training(cfg)
        summaries[rname] = {
            "best_val_cer": audit.get("best_val_cer"),
            "best_epoch": audit.get("best_epoch"),
            "final_ckpt": audit.get("final_ckpt_name"),
            "elapsed_seconds": audit.get("elapsed_seconds"),
        }

    (OUT_DIR / "stage_summaries.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    ck_map = {p.relative_to(OUT_DIR).as_posix(): sha256_file(p) for p in sorted(OUT_DIR.rglob("epoch_*.pt"))}
    (OUT_DIR / "checksums.json").write_text(json.dumps(ck_map, indent=2), encoding="utf-8")
    (OUT_DIR / "DONE.json").write_text(json.dumps({"job_id": JOB_ID, "summaries": summaries, "elapsed_seconds": round(time.perf_counter() - t0, 1)}, indent=2), encoding="utf-8")
    print(f"[DONE] Both L5B & L6D 10-ep runs finished in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
'''


def run_cli(cmd: list[str], *, check: bool = True, retries: int = 5, timeout: int = 300) -> subprocess.CompletedProcess:
    last_err = None
    for attempt in range(retries):
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            last_err = f"timeout>{timeout}s"
            time.sleep(3 * (attempt + 1))
            continue
        if res.returncode == 0 or not check:
            return res
        last_err = f"rc={res.returncode} stdout={res.stdout[-200:]} stderr={res.stderr[-200:]}"
        time.sleep(3 * (attempt + 1))
    if not check:
        return subprocess.CompletedProcess(cmd, returncode=124, stdout="", stderr=str(last_err))
    raise RuntimeError(f"Command failed: {' '.join(cmd)} | {last_err}")


def upload_chunked(sess: str, local_path: Path, remote_path: str, prefix: str, chunk_mb: int = 50) -> None:
    tmp_dir = OUT_DIR / f"_chunks_{prefix}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    parts: list[Path] = []
    with local_path.open("rb") as f:
        idx = 0
        while True:
            buf = f.read(chunk_mb * 1024 * 1024)
            if not buf:
                break
            p = tmp_dir / f"{prefix}_{idx:03d}.bin"
            p.write_bytes(buf)
            parts.append(p)
            idx += 1
    for p in parts:
        print(f"[UPLOAD] {p.name} ({p.stat().st_size / 1e6:.1f} MB) -> {sess}", flush=True)
        run_cli(["colab", "upload", "-s", sess, str(p), f"/content/{p.name}"], retries=8, timeout=300)
        p.unlink(missing_ok=True)
    try:
        tmp_dir.rmdir()
    except OSError:
        pass
    jp = OUT_DIR / f"_join_{prefix}.py"
    jp.write_text(
        f"import pathlib\n"
        f"parts = sorted(pathlib.Path('/content').glob('{prefix}_*.bin'))\n"
        f"out = pathlib.Path({remote_path!r})\n"
        f"out.parent.mkdir(parents=True, exist_ok=True)\n"
        f"with out.open('wb') as wf:\n"
        f"    for pt in parts:\n"
        f"        wf.write(pt.read_bytes())\n"
        f"        pt.unlink()\n"
        f"print('JOINED', out, out.stat().st_size)\n",
        encoding="utf-8",
    )
    r = run_cli(["colab", "exec", "-s", sess, "-f", str(jp)], retries=3, timeout=120)
    print(f"[JOIN] {r.stdout.strip()}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=str, required=True)
    ap.add_argument("--resume-warm", action="store_true", help="Skip bundle/checkpoint uploads on already-staged session")
    args = ap.parse_args()
    sess = args.session
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not args.resume_warm:
        # 1. Pack updated src/ + fonts/kanjivg into compact tarballs
        src_tar = OUT_DIR / "src_patch.tar.gz"
        with tarfile.open(src_tar, "w:gz") as tf:
            for p in (ROOT / "src/recognition").rglob("*.py"):
                tf.add(p, arcname=p.relative_to(ROOT).as_posix())
            if (ROOT / "src/__init__.py").is_file():
                tf.add(ROOT / "src/__init__.py", arcname="src/__init__.py")
        res_tar = OUT_DIR / "resources_patch.tar.gz"
        with tarfile.open(res_tar, "w:gz") as tf:
            for fp in (ROOT / "data/resources/fonts").rglob("*"):
                if fp.is_file() and fp.suffix.lower() in (".ttf", ".otf", ".ttc"):
                    tf.add(fp, arcname=fp.relative_to(ROOT).as_posix())
            kvg = ROOT / "data/resources/kanjivg/kanjivg.xml.gz"
            if kvg.is_file():
                tf.add(kvg, arcname=kvg.relative_to(ROOT).as_posix())
        print(f"[PACK] src_patch={src_tar.stat().st_size/1e3:.1f}KB | resources_patch={res_tar.stat().st_size/1e6:.1f}MB", flush=True)

        # 2. Upload base l6_v04_bundle.tar.gz (using pre-split 20MB parts if present, else chunked)
        v04_parts = sorted(V04_DIR.glob("l6_v04.part*"))
        if v04_parts:
            print(f"[UPLOAD] Uploading {len(v04_parts)} pre-split l6_v04 parts to {sess}...", flush=True)
            for i, p in enumerate(v04_parts):
                if i % 10 == 0 or i == len(v04_parts) - 1:
                    print(f"[UPLOAD] part {i+1}/{len(v04_parts)} ({p.name})", flush=True)
                run_cli(["colab", "upload", "-s", sess, str(p), f"/content/{p.name}"], retries=8, timeout=300)
            unpack_py = OUT_DIR / "_unpack_v04.py"
            unpack_py.write_text(
                "import pathlib, subprocess\n"
                "parts = sorted(pathlib.Path('/content').glob('l6_v04.part*'))\n"
                "tar_p = pathlib.Path('/content/l6_v04_bundle.tar.gz')\n"
                "with tar_p.open('wb') as wf:\n"
                "    for pt in parts:\n"
                "        wf.write(pt.read_bytes())\n"
                "        pt.unlink()\n"
                "dst = pathlib.Path('/content/job_clean')\n"
                "dst.mkdir(parents=True, exist_ok=True)\n"
                "subprocess.run(['tar', '-xzf', str(tar_p), '-C', str(dst)], check=True)\n"
                "tar_p.unlink()\n"
                "print('UNPACKED_V04_OK')\n",
                encoding="utf-8",
            )
            ru = run_cli(["colab", "exec", "-s", sess, "--timeout", "300", "-f", str(unpack_py)], retries=3, timeout=360)
            print(f"[UNPACK] {ru.stdout.strip()}", flush=True)
        else:
            upload_chunked(sess, V04_DIR / "l6_v04_bundle.tar.gz", "/content/l6_v04_bundle.tar.gz", "v04")

        # 3. Upload src_patch, resources_patch, denylist, terms, and BOTH checkpoints
        run_cli(["colab", "upload", "-s", sess, str(src_tar), "/content/src_patch.tar.gz"], retries=5, timeout=120)
        upload_chunked(sess, res_tar, "/content/resources_patch.tar.gz", "res")
        run_cli(["colab", "upload", "-s", sess, str(DENYLIST_P), "/content/job_clean/real_dbnet_noise_denylist_20261217.json"], retries=5, timeout=120)
        run_cli(["colab", "upload", "-s", sess, str(TERMS_P), "/content/job_clean/dish_fish_terms_20261217.txt"], retries=5, timeout=120)
        upload_chunked(sess, L5B_CKPT, "/content/job_clean/init_l5b.pt", "l5b")
        upload_chunked(sess, L6D_CKPT, "/content/job_clean/init_l6d.pt", "l6d")

        patch_py = OUT_DIR / "_apply_patches.py"
        patch_py.write_text(
            "import subprocess\n"
            "subprocess.run(['tar', '-xzf', '/content/src_patch.tar.gz', '-C', '/content/job_clean'], check=True)\n"
            "subprocess.run(['tar', '-xzf', '/content/resources_patch.tar.gz', '-C', '/content/job_clean'], check=True)\n"
            "subprocess.run(['pip', 'install', '-q', 'timm==1.0.31'], check=False)\n"
            "print('PATCHED_OK')\n",
            encoding="utf-8",
        )
        rp = run_cli(["colab", "exec", "-s", sess, "--timeout", "180", "-f", str(patch_py)], retries=3, timeout=240)
        print(f"[PATCH] {rp.stdout.strip()}", flush=True)

    # 4. Upload & launch detached remote runner
    entry_p = OUT_DIR / "run_clean_both_remote.py"
    entry_p.write_text(REMOTE_SCRIPT, encoding="utf-8")
    run_cli(["colab", "upload", "-s", sess, str(entry_p), "/content/run_clean_both_remote.py"], retries=5, timeout=90)

    launch_py = OUT_DIR / "_launch_both.py"
    launch_py.write_text(
        "import subprocess, pathlib\n"
        "logf = open('/content/clean_both.log', 'w')\n"
        "p = subprocess.Popen(['python3', '/content/run_clean_both_remote.py'], stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)\n"
        "pathlib.Path('/content/clean_both.pid').write_text(str(p.pid))\n"
        "print('LAUNCHED_BOTH_PID', p.pid)\n",
        encoding="utf-8",
    )
    rl = run_cli(["colab", "exec", "-s", sess, "-f", str(launch_py)], retries=3, timeout=90)
    print(f"[LAUNCH] session={sess} | {rl.stdout.strip()}", flush=True)

    # 5. Local daemon monitor + incremental checkpoint sync
    probe_py = OUT_DIR / "_probe_both.py"
    probe_py.write_text(
        "import json, os, pathlib\n"
        "pid = int(pathlib.Path('/content/clean_both.pid').read_text().strip()) if pathlib.Path('/content/clean_both.pid').exists() else -1\n"
        "alive = False\n"
        "if pid > 0:\n"
        "    try:\n"
        "        os.kill(pid, 0)\n"
        "        alive = ' Z ' not in pathlib.Path(f'/proc/{pid}/stat').read_text()\n"
        "    except Exception: alive = False\n"
        "out_dir = pathlib.Path('/content/clean_both_out')\n"
        "done_p = out_dir / 'DONE.json'\n"
        "done = json.loads(done_p.read_text()) if done_p.exists() else None\n"
        "ckpts = sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob('epoch_*.pt')) if out_dir.exists() else []\n"
        "audits = sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob('train_audit.json')) if out_dir.exists() else []\n"
        "log_p = pathlib.Path('/content/clean_both.log')\n"
        "tail = log_p.read_text(errors='replace').splitlines()[-6:] if log_p.exists() else []\n"
        "print(json.dumps({'alive': alive, 'done': done, 'ckpts': ckpts, 'audits': audits, 'tail': tail}))\n",
        encoding="utf-8",
    )

    synced: set[str] = set()
    probe_fails = 0
    while True:
        time.sleep(25)
        pr = run_cli(["colab", "exec", "-s", sess, "-f", str(probe_py)], check=False, retries=2, timeout=75)
        lines = [ln for ln in pr.stdout.splitlines() if ln.strip().startswith("{")]
        if not lines:
            probe_fails += 1
            print(f"[DAEMON {sess}] probe_miss={probe_fails}/10 rc={pr.returncode}", flush=True)
            if probe_fails > 10:
                raise RuntimeError(f"Colab session {sess} lost after 10 consecutive probe misses")
            continue
        probe_fails = 0
        info = json.loads(lines[-1])
        tail = info["tail"][-1] if info["tail"] else ""
        print(f"[DAEMON {sess}] alive={info['alive']} | {tail}", flush=True)
        for rel in (info.get("ckpts") or []) + (info.get("audits") or []):
            if rel not in synced:
                dst = OUT_DIR / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dl = run_cli(["colab", "download", "-s", sess, f"/content/clean_both_out/{rel}", str(dst)], check=False, retries=2, timeout=120)
                if dl.returncode == 0 and dst.is_file() and dst.stat().st_size > 100:
                    synced.add(rel)
                    print(f"[SYNC] Downloaded {rel}", flush=True)
        if info["done"] and info["done"].get("job_id") == JOB_ID:
            run_cli(["colab", "download", "-s", sess, "/content/clean_both.log", str(OUT_DIR / "train.log")], check=False, retries=2, timeout=90)
            for fn in ("checksums.json", "stage_summaries.json", "DONE.json"):
                run_cli(["colab", "download", "-s", sess, f"/content/clean_both_out/{fn}", str(OUT_DIR / fn)], check=False, retries=3, timeout=90)
            print(f"[DONE] L5B vs L6D 10-ep finished cleanly on {sess}! Keeping session {sess} ALIVE.", flush=True)
            return 0
        if not info["alive"]:
            run_cli(["colab", "download", "-s", sess, "/content/clean_both.log", str(OUT_DIR / "train_err.log")], check=False, retries=2, timeout=90)
            raise RuntimeError("REMOTE_CLEAN_BOTH_DIED:\n" + "\n".join(info["tail"]))


if __name__ == "__main__":
    raise SystemExit(main())
