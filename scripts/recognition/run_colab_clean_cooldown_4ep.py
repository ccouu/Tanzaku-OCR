#!/usr/bin/env python3
"""4-Epoch Low-LR Cool-Down on warm Colab L4 `e69a47` for BOTH L5B-Clean-e10 and L6D-Drop25-e10.

Refreshes 12,000 brand-new multi-style Dish & Fish Heavy-HW synthetic crops (seed=2026121799)
so zero static synthetic JPGs repeat from the 10-epoch run.
Mix (200k/ep x 4 ep): 75% Denoised Real (L5B>30% capped 1x, 25% heavy_real aug) + 10% R5<20% Slices + 10% Fresh Dish/Fish HW + 5% Blanks.
LR: Backbone=5e-5, Neck/Head=1e-4, cosine decay to 0.1x, freeze_bn_buffers=True, KL=0.0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs/recognition/training_runs/l5b_vs_l6d_clean_ctcslice_20261217/cooldown_4ep"
JOB_ID = "l5b_vs_l6d_clean_cooldown_4ep_20261217"

REMOTE_SCRIPT = r'''"""Detached 4-epoch low-LR cool-down for BOTH L5B-Clean-e10 and L6D-Drop25-e10 on warm Colab L4."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import torch

JOB_DIR = Path("/content/job_clean").resolve()
PREV_OUT = Path("/content/clean_both_out").resolve()
OUT_DIR = Path("/content/clean_cooldown_out").resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(JOB_DIR))

from src.recognition.render.heavy_appearance import HEAVY_MODES
from src.recognition.render.unified_renderer import RendererConfig, render_specs
from src.recognition.strategies import TrainConfig
from src.recognition.trainer_v2 import run_training

JOB_ID = "l5b_vs_l6d_clean_cooldown_4ep_20261217"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> None:
    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    bf16_ok = bool(torch.cuda.is_bf16_supported())
    n_cpu = os.cpu_count() or 4
    dl_workers = min(6, max(2, n_cpu))
    render_workers = min(8, max(2, n_cpu))
    train_bs = 128 if vram_gb >= 32.0 else (64 if vram_gb >= 20.0 else 48)
    print(f"[ENV] GPU={gpu_name} ({vram_gb:.1f} GB) | bf16={bf16_ok} | cpus={n_cpu} | bs={train_bs}", flush=True)

    vocab_p = JOB_DIR / "vocab.json"
    vocab = json.loads(vocab_p.read_text(encoding="utf-8"))["characters"]
    val_man = JOB_DIR / "manifests/val_3ch.jsonl"
    src_man = JOB_DIR / "manifests/s3b_all_dbnet.jsonl"
    deny_p = JOB_DIR / "real_dbnet_noise_denylist_20261217.json"
    terms_p = JOB_DIR / "dish_fish_terms_20261217.txt"
    cer_cache_p = PREV_OUT / "l5b_real_cer_map.json"
    slices_man = PREV_OUT / "manifests/ctc_slices_r5_lt20_12char.jsonl"
    init_l5b = PREV_OUT / "l5b_clean_ctcslice_10ep/epoch_10.pt"
    init_l6d = PREV_OUT / "l6d_clean_ctcslice_drop25_10ep/epoch_10.pt"

    for req in (cer_cache_p, slices_man, init_l5b, init_l6d, deny_p, terms_p):
        assert req.is_file(), f"Missing cached artifact: {req}"

    deny = json.loads(deny_p.read_text(encoding="utf-8"))
    deny_rels = set(deny.get("dropped_image_rels", []))
    deny_shas = set(deny.get("dropped_image_sha256s", []))
    cer_map = json.loads(cer_cache_p.read_text(encoding="utf-8"))

    # 1. Load denoised real crops + blanks with L5B>30% 1x cap
    seen_rel = set()
    real_weighted, blk_rows = [], []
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
        if rel in deny_rels or (sha and sha in deny_shas) or not rel or rel in seen_rel:
            continue
        seen_rel.add(rel)
        c5 = float(cer_map.get(rel, 0.0))
        is_r5 = ("r5" in st_l) or ("gold" in so_l) or ("gold" in st_l) or ("hw2" in so_l)
        txt = str(r.get("canonical_text") or r.get("text") or "")
        reps = 1 if c5 > 0.30 else (2 if (is_r5 or len(txt) in (1, 2)) else 1)
        for _ in range(reps):
            real_weighted.append(r)

    r_slices = [json.loads(ln) for ln in slices_man.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[POOLS] real_weighted={len(real_weighted)} | r5_slices={len(r_slices)} | blanks={len(blk_rows)}", flush=True)

    # 2. Refresh 12,000 BRAND-NEW Multi-Style Dish & Fish Heavy-HW Synthetic Crops (new seed 2026121799!)
    man_dir = OUT_DIR / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    synth_dir = JOB_DIR / "fresh_synth_cooldown_20261217"
    synth_man = man_dir / "fresh_synth_cooldown_12k.jsonl"
    if not synth_man.is_file():
        terms = [t.strip() for t in terms_p.read_text(encoding="utf-8").splitlines() if t.strip()]
        rng_s = random.Random(2026121799)
        heavy_modes = sorted(HEAVY_MODES)
        nb_pool = terms[:80]
        n_synth = 12000
        specs = []
        for i in range(n_synth):
            txt = terms[rng_s.randrange(len(terms))]
            ori = 0 if (rng_s.random() < 0.55) else 1
            is_hw = rng_s.random() < 0.75
            sp = {
                "record_id": f"cd_df_{i:05d}",
                "original_text": txt,
                "orientation_flag": ori,
                "split": "train",
                "stream": "cd_dish_fish_hw" if is_hw else "cd_dish_fish_font",
                "appearance": heavy_modes[rng_s.randrange(len(heavy_modes))],
                "bg_tier": rng_s.choice(["plain", "light_texture", "moderate_texture"]),
                "apply_menu_distractors": rng_s.random() < 0.80,
                "render_seed": 2026121799 + i * 61,
            }
            if is_hw:
                sp["calligraphic_mode"] = "approach_a" if (rng_s.random() < 0.50) else "approach_b"
                sp["brush_bucket"] = "auto"
                sp["provider"] = "calligraphic_brush_v1"
                if rng_s.random() < 0.45:
                    sp["neighbor_texts"] = [nb_pool[rng_s.randrange(len(nb_pool))]]
            specs.append(sp)
        print(f"[SYNTH] Refreshing {n_synth} brand-new multi-style Dish & Fish Heavy-HW crops...", flush=True)
        t_syn = time.perf_counter()
        render_specs(
            specs,
            fonts_dir=JOB_DIR / "data/resources/fonts",
            out_images_dir=synth_dir,
            rel_prefix="fresh_synth_cooldown_20261217",
            vocab_chars=vocab,
            config=RendererConfig(reuse_cached=False),
            workers=render_workers,
            manifest_out_path=synth_man,
        )
        print(f"[SYNTH] Rendered {n_synth} fresh cool-down crops in {time.perf_counter()-t_syn:.1f}s!", flush=True)
    r_synth = [json.loads(ln) for ln in synth_man.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # 3. Build 200k Cool-Down Mix (75% Real w/ 25% aug + 10% R5 Slices + 10% Fresh Synth + 5% Blanks)
    mix_man = man_dir / "cooldown_200k_mix.jsonl"
    if not mix_man.is_file():
        rng_m = random.Random(2026121799)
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
            pick(real_weighted, 150000, "cd_real", aug_prob=0.25)
            + pick(r_slices, 20000, "cd_r5sl", aug_prob=0.15)
            + pick(r_synth, 20000, "cd_fsyn", aug_prob=0.0)
            + pick(blk_rows, 10000, "cd_blk", aug_prob=0.0)
        )
        rng_m.shuffle(rows)
        mix_man.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        print("[MIX] Built 200k cool-down mix: 75% Real (25% heavy_real) + 10% R5 Slices + 10% Fresh Synth + 5% Blanks", flush=True)

    # 4. Run 4-epoch Low-LR Cool-Down for BOTH models (BB=5e-5, Neck/Head=1e-4)
    mlrs = {"encoder": 5.0e-5, "projection": 1.0e-4, "condition": 1.0e-4, "recurrent": 1.0e-4, "classifier": 1.0e-4}
    runs = [
        ("l5b_clean_cooldown_4ep", "l5_mnv4m_h4_conformer2", init_l5b, 0.10),
        ("l6d_clean_drop25_cooldown_4ep", "l6_mnv4m_2d_conformer2_alibi", init_l6d, 0.25),
    ]
    summaries = {}
    for r_idx, (rname, arch, src_ckpt, drop) in enumerate(runs, 1):
        r_out = OUT_DIR / rname
        r_out.mkdir(parents=True, exist_ok=True)
        final_ep = r_out / "epoch_04.pt"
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
            blank_nll_weight=1.35,
            out_dir=r_out,
            rendered_manifest=mix_man,
            val_manifest=val_man,
            vocab_path=vocab_p,
            resume_ckpt=resume_p,
            job_id=f"{JOB_ID}__{rname}",
            arch_name=arch,
            conformer_dropout=drop,
            aux_spatial_head=False,
            epochs=4,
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
            warmup_steps=100,
            weight_decay=1e-4,
            save_each_epoch=True,
            seed=2026121799 + r_idx * 100,
        )
        print(f"\n=== [{r_idx}/2] Starting {rname} (arch={arch}, drop={drop}, ep=4, LR=5e-5/1e-4, blank_w=1.35) ===", flush=True)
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
    print(f"[DONE] Both 4-ep cool-down runs finished in {time.perf_counter()-t0:.1f}s!", flush=True)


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=str, default="e69a47")
    args = ap.parse_args()
    sess = args.session
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    entry_p = OUT_DIR / "run_cooldown_remote.py"
    entry_p.write_text(REMOTE_SCRIPT, encoding="utf-8")
    run_cli(["colab", "upload", "-s", sess, str(entry_p), "/content/run_cooldown_remote.py"], retries=5, timeout=90)

    launch_py = OUT_DIR / "_launch_cd.py"
    launch_py.write_text(
        "import subprocess, pathlib\n"
        "logf = open('/content/clean_cooldown.log', 'w')\n"
        "p = subprocess.Popen(['python3', '/content/run_cooldown_remote.py'], stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)\n"
        "pathlib.Path('/content/clean_cooldown.pid').write_text(str(p.pid))\n"
        "print('LAUNCHED_COOLDOWN_PID', p.pid)\n",
        encoding="utf-8",
    )
    rl = run_cli(["colab", "exec", "-s", sess, "-f", str(launch_py)], retries=3, timeout=90)
    print(f"[LAUNCH] session={sess} | {rl.stdout.strip()}", flush=True)

    probe_py = OUT_DIR / "_probe_cd.py"
    probe_py.write_text(
        "import json, os, pathlib\n"
        "pid = int(pathlib.Path('/content/clean_cooldown.pid').read_text().strip()) if pathlib.Path('/content/clean_cooldown.pid').exists() else -1\n"
        "alive = False\n"
        "if pid > 0:\n"
        "    try:\n"
        "        os.kill(pid, 0)\n"
        "        alive = ' Z ' not in pathlib.Path(f'/proc/{pid}/stat').read_text()\n"
        "    except Exception: alive = False\n"
        "out_dir = pathlib.Path('/content/clean_cooldown_out')\n"
        "done_p = out_dir / 'DONE.json'\n"
        "done = json.loads(done_p.read_text()) if done_p.exists() else None\n"
        "ckpts = sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob('epoch_*.pt')) if out_dir.exists() else []\n"
        "audits = sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob('train_audit.json')) if out_dir.exists() else []\n"
        "log_p = pathlib.Path('/content/clean_cooldown.log')\n"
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
                dl = run_cli(["colab", "download", "-s", sess, f"/content/clean_cooldown_out/{rel}", str(dst)], check=False, retries=2, timeout=120)
                if dl.returncode == 0 and dst.is_file() and dst.stat().st_size > 100:
                    synced.add(rel)
                    print(f"[SYNC] Downloaded {rel}", flush=True)
        if info["done"] and info["done"].get("job_id") == JOB_ID:
            run_cli(["colab", "download", "-s", sess, "/content/clean_cooldown.log", str(OUT_DIR / "train.log")], check=False, retries=2, timeout=90)
            for fn in ("checksums.json", "stage_summaries.json", "DONE.json"):
                run_cli(["colab", "download", "-s", sess, f"/content/clean_cooldown_out/{fn}", str(OUT_DIR / fn)], check=False, retries=3, timeout=90)
            print(f"[DONE] 4-ep cool-down finished cleanly on {sess}! Keeping session {sess} ALIVE.", flush=True)
            return 0
        if not info["alive"]:
            run_cli(["colab", "download", "-s", sess, "/content/clean_cooldown.log", str(OUT_DIR / "train_err.log")], check=False, retries=2, timeout=90)
            raise RuntimeError("REMOTE_COOLDOWN_DIED:\n" + "\n".join(info["tail"]))


if __name__ == "__main__":
    raise SystemExit(main())
