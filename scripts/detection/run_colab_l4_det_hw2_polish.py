"""Phase 1 Colab L4 controller: MNv4-Med @960 DBNet (PHead + THead) Polish with HW2 Gold x5 + HW1 Gold x3 + Hard-Price Synth + R5 Replay.

Warm-starts from `db_mnv4_medium_960_hardprice_polish_20261209/best_val_f1.pt` (88.54% Gold Test F1),
trains 8 epochs on Colab L4, evaluates HW1 Gold Val/Test + HW2 Gold Val + Rank-5 Test,
downloads SHA-256 verified `best_val_f1.pt`, and stops the Colab session cleanly.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.detection.train_db_mobilenetv3_r5 import load_r5_dataset, merge_gold_annotations

OUT_DIR = ROOT / "outputs/detection/db_mnv4_medium_960_douter4_all169_x3_20261211"
INIT_CKPT = ROOT / "checkpoints/det_mnv4_med_hw2_all86/best_val_f1.pt"
FUSED_R5_JSON = ROOT / "outputs/detection/r5_3teacher_fused_20261208/r5_train_3teacher_fused.json"
HW1_GOLD_JSON = ROOT / "reviews/det_gold_hw100_clean.json"
HW2_GOLD_JSON = ROOT / "reviews/det_gold_hw2_retty_selected.json"
HW2_IMG_DIR = ROOT / "data/raw/retty_selected"
REM_GOLD_JSON = ROOT / "reviews/det_gold_remaining_r35.json"
REM_IMG_DIR = ROOT / "data/processed/recognition/remaining_real_r35_dbnet_20261211/oriented_pages"
HARD_SYNTH_JSON = ROOT / "outputs/detection/hard_price_synth_400_20261209/hard_price_synth_manifest.json"
JOB_ID = "det_mnv4_douter4_all169_x3_20261211"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


REMOTE_TRAIN_SCRIPT = r'''"""Detached Colab L4 trainer for Phase 1 MNv4-Med @960 HW2 Gold x5 + HW1 x3 + Replay Polish."""
from __future__ import annotations
import hashlib, json, os, sys, time
from pathlib import Path
import cv2, numpy as np, torch
from torch.utils.data import DataLoader

JOB_DIR = Path("/content/det_hw2_job")
sys.path.insert(0, str(JOB_DIR))
from src.detection.db_mobilenetv3 import DBMobileNetV4ConvMedium, TwoChannelDBLoss
from scripts.detection.train_db_mobilenetv3_r5 import Rank5DBDataset, evaluate_detection

OUT = JOB_DIR / "out"
OUT.mkdir(parents=True, exist_ok=True)
JOB_ID = "det_mnv4_douter4_all169_x3_20261211"

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()

def resolve_records(recs: list[dict]) -> list[dict]:
    return [{**r, "image_abs": str(JOB_DIR / r["rel_image"])} for r in recs]

def main() -> None:
    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA is not available!"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[ENV] GPU={gpu_name} | torch={torch.__version__} | bf16={torch.cuda.is_bf16_supported()}", flush=True)

    meta = json.loads((JOB_DIR / "manifests/dataset_bundle.json").read_text(encoding="utf-8"))
    train_p = resolve_records(meta["train"])
    val_p = resolve_records(meta["val"])
    test_p = resolve_records(meta["test"])
    gold_val_p = resolve_records(meta["gold_val"])
    gold_test_p = resolve_records(meta["gold_test"])
    hw2_val_p = resolve_records(meta["hw2_val"])
    print(f"[DATA] TRAIN={len(train_p)} | R5_VAL={len(val_p)} | R5_TEST={len(test_p)} | HW1_VAL={len(gold_val_p)} | HW1_TEST={len(gold_test_p)} | HW2_VAL={len(hw2_val_p)}", flush=True)

    model = DBMobileNetV4ConvMedium(pretrained=False, inner_ch=128, out_ch=2).to(device)
    init_obj = torch.load(str(JOB_DIR / "init_ckpt.pt"), map_location=device, weights_only=False)
    model.load_state_dict(init_obj["model_state_dict"], strict=True)
    print(f"[INIT] Warm-started from init_ckpt.pt (ep={init_obj.get('epoch')})", flush=True)

    lrs = 0.25
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": 2e-4 * lrs},
            {"params": list(model.neck.parameters()) + list(model.head.parameters()), "lr": 1e-3 * lrs},
        ],
        weight_decay=1e-4,
    )
    epochs = 8
    batch_size = 8
    grad_accum = 2
    train_loader = DataLoader(
        Rank5DBDataset(train_p, img_size=960, augment=True),
        batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True,
    )
    total_steps = (len(train_loader) // grad_accum) * epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=1e-5)
    criterion = TwoChannelDBLoss(neg_ratio=3.0, alpha=5.0, beta=10.0)

    b_val, _ = evaluate_detection(model, val_p, device, infer_size=960)
    b_gval, _ = evaluate_detection(model, gold_val_p, device, infer_size=960) if gold_val_p else ({}, {})
    b_hw2, _ = evaluate_detection(model, hw2_val_p, device, infer_size=960) if hw2_val_p else ({}, {})
    print(f"[EP 00 BASELINE] R5_VAL={b_val['f1_pct']:.2f}% | HW1_VAL={b_gval.get('f1_pct',0):.2f}% | HW2_VAL={b_hw2.get('f1_pct',0):.2f}%", flush=True)

    best_score = -1.0
    history = [{"epoch": 0, "r5_val": b_val, "gold_val": b_gval, "hw2_val": b_hw2}]
    checksums: dict[str, str] = {}
    opt_steps = 0

    for ep in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        loss_sum = 0.0
        n_b = 0
        optimizer.zero_grad(set_to_none=True)
        for step_i, (x, gt_prob, gt_mask, gt_thresh, thresh_mask) in enumerate(train_loader, 1):
            x = x.to(device, non_blocking=True)
            gt_prob = gt_prob.to(device, non_blocking=True)
            gt_mask = gt_mask.to(device, non_blocking=True)
            gt_thresh = gt_thresh.to(device, non_blocking=True)
            thresh_mask = thresh_mask.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
            out_fp32 = {k: v.float() for k, v in out.items()}
            losses = criterion(out_fp32, gt_prob, gt_mask, gt_thresh, thresh_mask)
            (losses["loss"] / grad_accum).backward()
            loss_sum += float(losses["loss"].item())
            n_b += 1
            if step_i % grad_accum == 0 or step_i == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                opt_steps += 1
                if opt_steps == 1:
                    print(f"[FIRST_OPT_STEP] step=1 loss={losses['loss'].item():.4f} lr_head={optimizer.param_groups[1]['lr']:.2e}", flush=True)

        val_m, _ = evaluate_detection(model, val_p, device, infer_size=960)
        gval_m, _ = evaluate_detection(model, gold_val_p, device, infer_size=960) if gold_val_p else ({}, {})
        hw2_m, _ = evaluate_detection(model, hw2_val_p, device, infer_size=960) if hw2_val_p else ({}, {})
        comb = (
            0.35 * val_m["f1_pct"] + 0.30 * gval_m.get("f1_pct", val_m["f1_pct"]) + 0.35 * hw2_m.get("f1_pct", val_m["f1_pct"])
            if hw2_val_p
            else 0.45 * val_m["f1_pct"] + 0.55 * gval_m.get("f1_pct", val_m["f1_pct"])
        )
        ep_dt = time.perf_counter() - ep_t0
        print(
            f"[EP {ep:02d}/{epochs}] loss={loss_sum/max(1,n_b):.4f} ({ep_dt:.1f}s) | "
            f"R5_VAL={val_m['f1_pct']:.2f}% | HW1_VAL={gval_m.get('f1_pct',0):.2f}% | HW2_VAL={hw2_m.get('f1_pct',0):.2f}% (P={hw2_m.get('precision_pct',0):.1f}% R={hw2_m.get('recall_pct',0):.1f}%) | comb={comb:.2f}%",
            flush=True,
        )
        history.append({"epoch": ep, "loss": round(loss_sum / max(1, n_b), 4), "r5_val": val_m, "gold_val": gval_m, "hw2_val": hw2_m, "comb": round(comb, 2)})

        ckpt_obj = {"epoch": ep, "model_state_dict": model.state_dict(), "r5_val": val_m, "gold_val": gval_m, "hw2_val": hw2_m}
        if comb > best_score:
            best_score = comb
            best_path = OUT / "best_val_f1.pt"
            torch.save(ckpt_obj, best_path)
            checksums[best_path.name] = sha256_file(best_path)
            (OUT / "checksums.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")

    best_obj = torch.load(str(OUT / "best_val_f1.pt"), map_location=device, weights_only=False)
    model.load_state_dict(best_obj["model_state_dict"])
    test_m, _ = evaluate_detection(model, test_p, device, infer_size=960)
    gtest_m, _ = evaluate_detection(model, gold_test_p, device, infer_size=960) if gold_test_p else ({}, {})
    summary = {
        "job_id": JOB_ID,
        "gpu": gpu_name,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "best_epoch": best_obj["epoch"],
        "r5_test": test_m,
        "gold_test": gtest_m,
        "hw2_val_best": best_obj["hw2_val"],
        "history": history,
    }
    sum_path = OUT / "train_eval_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    checksums[sum_path.name] = sha256_file(sum_path)
    (OUT / "checksums.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    (OUT / "DONE.json").write_text(json.dumps({"job_id": JOB_ID, "status": "ok", "best_epoch": best_obj["epoch"], "elapsed_sec": summary["elapsed_sec"]}, indent=2), encoding="utf-8")
    print(f"[DONE] best_ep={best_obj['epoch']} | R5_TEST={test_m['f1_pct']:.2f}% | HW1_TEST={gtest_m.get('f1_pct',0):.2f}% | HW2_VAL={best_obj['hw2_val'].get('f1_pct',0):.2f}%", flush=True)

if __name__ == "__main__":
    main()
'''


def run_cli(cmd: list[str], *, check: bool = True, retries: int = 3, timeout: int = 180) -> subprocess.CompletedProcess:
    last_err = None
    for attempt in range(retries):
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
            if res.returncode == 0 or not check:
                return res
            last_err = f"rc={res.returncode} stderr={res.stderr[-250:]}"
        except subprocess.TimeoutExpired:
            last_err = f"timeout>{timeout}s"
        if attempt < retries - 1:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Command failed: {' '.join(cmd)} | {last_err}")


def _load_hw2_records() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    hw2_pages = json.loads(HW2_GOLD_JSON.read_text(encoding="utf-8")).get("pages", {})
    by_stem: dict[str, Path] = {}
    for p in sorted(HW2_IMG_DIR.iterdir(), key=lambda x: (" (1)" in x.stem, x.name)):
        if p.is_file() and p.suffix.lower() in (".webp", ".jpg", ".jpeg", ".png") and p.stem not in by_stem:
            by_stem[p.stem] = p.resolve()

    recs: list[dict[str, Any]] = []
    for pid, obj in sorted(hw2_pages.items()):
        if obj.get("status") != "verified" or pid not in by_stem:
            continue
        polys = [
            {
                "points": b["points"],
                "orientation_flag": int(b.get("orientation_flag", 0)),
                "ignore": bool(b.get("ignore", False)),
            }
            for b in obj.get("boxes", [])
            if len(b.get("points", [])) >= 3
        ]
        if not polys:
            continue
        recs.append({
            "page_id": f"hw2_{pid}",
            "image_abs": str(by_stem[pid]),
            "hw": True,
            "gold": True,
            "polygons": polys,
        })

    rng = random.Random(20261210)
    rng.shuffle(recs)
    return recs[10:], recs[:10]  # 76 train, 10 val


def _load_remaining_r35_records() -> list[dict[str, Any]]:
    rem_pages = json.loads(REM_GOLD_JSON.read_text(encoding="utf-8")).get("pages", {})
    recs: list[dict[str, Any]] = []
    for pid, obj in sorted(rem_pages.items()):
        if obj.get("status") != "verified":
            continue
        img_p = (REM_IMG_DIR / f"{pid}.png").resolve()
        if not img_p.is_file():
            continue
        polys = [
            {
                "points": b["points"],
                "orientation_flag": int(b.get("orientation_flag", 0)),
                "ignore": bool(b.get("ignore", False)),
            }
            for b in obj.get("boxes", [])
            if len(b.get("points", [])) >= 3
        ]
        if not polys:
            continue
        recs.append({
            "page_id": f"rem83_{pid}",
            "image_abs": str(img_p),
            "hw": True,
            "gold": True,
            "polygons": polys,
        })
    return recs


def build_bundle() -> list[Path]:
    bundle_dir = OUT_DIR / "bundle_stage"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    (bundle_dir / "src/detection").mkdir(parents=True)
    (bundle_dir / "scripts/detection").mkdir(parents=True)
    (bundle_dir / "manifests").mkdir(parents=True)
    (bundle_dir / "images").mkdir(parents=True)

    (bundle_dir / "src/__init__.py").write_text("", encoding="utf-8")
    (bundle_dir / "src/detection/__init__.py").write_text("", encoding="utf-8")
    (bundle_dir / "scripts/__init__.py").write_text("", encoding="utf-8")
    (bundle_dir / "scripts/detection/__init__.py").write_text("", encoding="utf-8")
    shutil.copy2(ROOT / "src/detection/db_mobilenetv3.py", bundle_dir / "src/detection/db_mobilenetv3.py")
    shutil.copy2(ROOT / "scripts/detection/train_db_mobilenetv3_r5.py", bundle_dir / "scripts/detection/train_db_mobilenetv3_r5.py")
    shutil.copy2(INIT_CKPT, bundle_dir / "init_ckpt.pt")
    (bundle_dir / "remote_train_entry.py").write_text(REMOTE_TRAIN_SCRIPT, encoding="utf-8")

    tr, va, te = load_r5_dataset(allowed_ratings={"5"})
    tr, va, te, gva, gte = merge_gold_annotations(tr, va, te, HW1_GOLD_JSON, gold_oversample=3, gold_test_count=20, gold_val_count=6)
    fused_by_pid = {x["page_id"]: x for x in json.loads(FUSED_R5_JSON.read_text(encoding="utf-8"))}
    hw1_gold_tr = [r for r in tr if r.get("gold")]
    r5_non_gold = [fused_by_pid.get(r["page_id"], r) for r in tr if not r.get("gold")]
    rng = random.Random(20261210)
    rng.shuffle(r5_non_gold)
    r5_replay = r5_non_gold[:600]
    hs_list = json.loads(HARD_SYNTH_JSON.read_text(encoding="utf-8"))

    hw2_tr_base, hw2_val_orig = _load_hw2_records()
    hw2_all86 = hw2_tr_base + hw2_val_orig
    hw2_tr_3x = hw2_all86 * 3
    rem_all83 = _load_remaining_r35_records()
    rem_tr_3x = rem_all83 * 3
    hw2_val: list[dict[str, Any]] = []

    tr_all = hw2_tr_3x + rem_tr_3x + hw1_gold_tr + hs_list + r5_replay

    copied: dict[str, str] = {}
    def _pack_split(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in recs:
            src_p = str(Path(r["image_abs"]).resolve())
            if src_p not in copied:
                dst_name = f"img_{len(copied):05d}.jpg"
                dst_p = bundle_dir / "images" / dst_name
                sp = Path(src_p)
                if sp.suffix.lower() in (".jpg", ".jpeg") and sp.stat().st_size <= 280_000:
                    shutil.copy2(sp, dst_p)
                else:
                    with Image.open(sp) as im:
                        ImageOps.exif_transpose(im).convert("RGB").save(dst_p, format="JPEG", quality=88)
                copied[src_p] = f"images/{dst_name}"
            out.append({
                "page_id": r["page_id"],
                "rel_image": copied[src_p],
                "hw": bool(r.get("hw", False)),
                "gold": bool(r.get("gold", False)),
                "polygons": r["polygons"],
            })
        return out

    bundle_meta = {
        "train": _pack_split(tr_all),
        "val": _pack_split(va),
        "test": _pack_split(te),
        "gold_val": _pack_split(gva),
        "gold_test": _pack_split(gte),
        "hw2_val": _pack_split(hw2_val),
    }
    (bundle_dir / "manifests/dataset_bundle.json").write_text(json.dumps(bundle_meta, ensure_ascii=False), encoding="utf-8")
    print(
        f"[BUNDLE] Packed {len(copied)} unique images | train={len(tr_all)} "
        f"(HW2_all86x3={len(hw2_tr_3x)} + REM_all83x3={len(rem_tr_3x)} + HW1x3={len(hw1_gold_tr)} + HardSynth={len(hs_list)} + R5={len(r5_replay)}) | hw2_val={len(hw2_val)}",
        flush=True,
    )

    tar_path = OUT_DIR / "det_hw2_bundle.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(bundle_dir, arcname=".")
    print(f"[BUNDLE] Tarball size: {tar_path.stat().st_size / (1024*1024):.1f} MB", flush=True)

    chunk_bytes = 19 * 1024 * 1024
    parts: list[Path] = []
    with tar_path.open("rb") as f:
        idx = 0
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            pp = OUT_DIR / f"det_hw2_bundle.part{idx:02d}"
            pp.write_bytes(buf)
            parts.append(pp)
            idx += 1
    shutil.rmtree(bundle_dir)
    print(f"[BUNDLE] Split into {len(parts)} parts (<=19 MB each)", flush=True)
    return parts


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(OUT_DIR.glob("det_hw2_bundle.part*"))
    parts = existing if existing else build_bundle()

    print("[COLAB] Creating Colab L4 session for Phase 1 DBNet HW2 polish...", flush=True)
    res = run_cli(["colab", "new", "--gpu", "l4"], retries=3, timeout=180)
    print(res.stdout.strip(), flush=True)
    sess_res = run_cli(["colab", "sessions"], retries=3, timeout=60)
    sess_id = None
    for line in sess_res.stdout.splitlines():
        line = line.strip()
        if line.startswith("[") and "]" in line:
            sess_id = line[1:line.index("]")]
            break
    if not sess_id:
        raise RuntimeError(f"Could not parse session ID:\n{sess_res.stdout}")
    print(f"[COLAB] Active session: {sess_id}", flush=True)

    try:
        for pp in parts:
            print(f"[UPLOAD] {pp.name} ({pp.stat().st_size / (1024*1024):.1f} MB)...", flush=True)
            run_cli(["colab", "upload", "-s", sess_id, str(pp), f"/content/{pp.name}"], retries=3, timeout=120)

        launch_py = (
            "import subprocess, os, pathlib\n"
            "os.makedirs('/content/det_hw2_job', exist_ok=True)\n"
            "subprocess.check_call('cat /content/det_hw2_bundle.part* > /content/det_hw2_bundle.tar.gz', shell=True)\n"
            "subprocess.check_call('tar -xzf /content/det_hw2_bundle.tar.gz -C /content/det_hw2_job', shell=True)\n"
            "subprocess.check_call('pip -q install timm pyclipper shapely', shell=True)\n"
            "logf = open('/content/det_hw2_job/train.log', 'w')\n"
            "p = subprocess.Popen(['python3', '/content/det_hw2_job/remote_train_entry.py'], stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)\n"
            "pathlib.Path('/content/det_hw2_job/train.pid').write_text(str(p.pid))\n"
            "print('LAUNCHED_PID', p.pid)\n"
        )
        l_script = OUT_DIR / "_launch_remote.py"
        l_script.write_text(launch_py, encoding="utf-8")
        res = run_cli(["colab", "exec", "-s", sess_id, "-f", str(l_script)], retries=3, timeout=180)
        print(res.stdout.strip(), flush=True)

        probe_py = (
            "import json, os, pathlib\n"
            "d = pathlib.Path('/content/det_hw2_job')\n"
            "pid = int((d/'train.pid').read_text().strip()) if (d/'train.pid').exists() else -1\n"
            "alive = False\n"
            "if pid > 0:\n"
            "    try:\n"
            "        os.kill(pid, 0)\n"
            "        alive = ' Z ' not in pathlib.Path(f'/proc/{pid}/stat').read_text()\n"
            "    except Exception: alive = False\n"
            "done_p = d / 'out/DONE.json'\n"
            "done = json.loads(done_p.read_text()) if done_p.exists() else None\n"
            "log_p = d / 'train.log'\n"
            "log_sz = log_p.stat().st_size if log_p.exists() else 0\n"
            "tail = log_p.read_text(errors='replace').splitlines()[-6:] if log_p.exists() else []\n"
            "print(json.dumps({'alive': alive, 'done': done, 'log_sz': log_sz, 'tail': tail}))\n"
        )
        p_script = OUT_DIR / "_probe_remote.py"
        p_script.write_text(probe_py, encoding="utf-8")

        last_sz = -1
        last_growth = time.time()
        while True:
            time.sleep(35)
            pr = run_cli(["colab", "exec", "-s", sess_id, "-f", str(p_script)], check=False, retries=2, timeout=60)
            if pr.returncode != 0:
                print(f"[PROBE WARN] transient error: {pr.stderr[-100:]}", flush=True)
                continue
            lines = [ln for ln in pr.stdout.splitlines() if ln.strip().startswith("{")]
            if not lines:
                continue
            info = json.loads(lines[-1])
            if info["log_sz"] > last_sz:
                last_sz = info["log_sz"]
                last_growth = time.time()
            print(f"[PROBE] alive={info['alive']} log_sz={info['log_sz']} | {info['tail'][-1] if info['tail'] else ''}", flush=True)
            if info["done"] and info["done"].get("job_id") == JOB_ID:
                print("[PROBE] DONE.json confirmed!", flush=True)
                break
            if not info["alive"]:
                raise RuntimeError("REMOTE_PID_DIED:\n" + "\n".join(info["tail"]))
            if time.time() - last_growth > 600:
                raise RuntimeError("REMOTE_LOG_STALL:\n" + "\n".join(info["tail"]))

        for fname in ("checksums.json", "train_eval_summary.json", "best_val_f1.pt"):
            run_cli(["colab", "download", "-s", sess_id, f"/content/det_hw2_job/out/{fname}", str(OUT_DIR / fname)], retries=3, timeout=180)
        run_cli(["colab", "download", "-s", sess_id, "/content/det_hw2_job/train.log", str(OUT_DIR / "train.log")], retries=3, timeout=60)

        cs = json.loads((OUT_DIR / "checksums.json").read_text(encoding="utf-8"))
        for fname in ("best_val_f1.pt", "train_eval_summary.json"):
            got = sha256_file(OUT_DIR / fname)
            assert got == cs[fname], f"SHA mismatch for {fname}"
            print(f"[VERIFY] {fname} SHA-256 OK ({got[:16]}...)", flush=True)
    finally:
        print(f"[COLAB] Stopping session {sess_id}...", flush=True)
        run_cli(["colab", "stop", "-s", sess_id], check=False, retries=2, timeout=60)


if __name__ == "__main__":
    main()
