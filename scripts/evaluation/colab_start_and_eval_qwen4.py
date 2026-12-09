#!/usr/bin/env python3
"""Setup llama-server + Qwen4-35B-A3B (UD-Q4_K_XL + mmproj-BF16) on Colab A100 and run the 8-canvas benchmark.

Leaves llama-server running detached on 127.0.0.1:8000 after finishing so subsequent batches can reuse it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import urllib.request

LLAMA_DIR = Path("/content/llama_bin")
MODEL_DIR = Path("/content/models/qwen4_35b_a3b")
EVAL_DIR = Path("/content/qwen4_eval")
SERVER_LOG = Path("/content/llama_server.log")
SERVER_PID = Path("/content/llama_server.pid")


def ensure_llama_server() -> Path:
    existing = list(LLAMA_DIR.rglob("llama-server")) if LLAMA_DIR.exists() else []
    if existing:
        print(f"[LLAMA] Reusing existing {existing[0]}", flush=True)
        return existing[0]

    LLAMA_DIR.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
        headers={"User-Agent": "colab-setup"},
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        rels = json.loads(r.read().decode("utf-8"))

    target_rel = None
    bin_asset = None
    cudart_asset = None
    for rel in rels:
        assets = rel.get("assets", [])
        for a in assets:
            n = a["name"].lower()
            if n.startswith("llama-") and "ubuntu-cuda-12.8-x64" in n and n.endswith(".tar.gz"):
                bin_asset = a
                target_rel = rel["tag_name"]
                break
        if bin_asset:
            for a in assets:
                n = a["name"].lower()
                if n.startswith("cudart-") and "ubuntu-cuda-12.8-x64" in n and n.endswith(".tar.gz"):
                    cudart_asset = a
                    break
            break

    if not bin_asset:
        # Fallback: check any ubuntu-x64 cuda asset
        for rel in rels:
            for a in rel.get("assets", []):
                n = a["name"].lower()
                if n.startswith("llama-") and "ubuntu" in n and "cuda" in n and "x64" in n and n.endswith(".tar.gz"):
                    bin_asset = a
                    target_rel = rel["tag_name"]
                    break
            if bin_asset:
                break

    if not bin_asset:
        raise RuntimeError("Could not find prebuilt llama.cpp Ubuntu CUDA x64 binary in recent releases")

    print(f"[LLAMA] Downloading {target_rel}: {bin_asset['name']} ({bin_asset['size']/1e6:.1f} MB)", flush=True)
    for asset in [a for a in (bin_asset, cudart_asset) if a is not None]:
        dst = LLAMA_DIR / asset["name"]
        urllib.request.urlretrieve(asset["browser_download_url"], dst)
        with tarfile.open(dst, "r:gz") as tf:
            tf.extractall(LLAMA_DIR)
        dst.unlink()

    bins = list(LLAMA_DIR.rglob("llama-server"))
    if not bins:
        raise RuntimeError(f"llama-server not found after extracting into {LLAMA_DIR}")
    bins[0].chmod(0o755)
    print(f"[LLAMA] Ready: {bins[0]}", flush=True)
    return bins[0]


def ensure_model() -> tuple[Path, Path]:
    from huggingface_hub import hf_hub_download

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    repo = "unsloth/Qwen4-35B-A3B-GGUF"
    files = [
        "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
        "mmproj-BF16.gguf",
    ]
    local_paths: list[Path] = []
    for fn in files:
        t0 = time.perf_counter()
        print(f"[HF] Downloading {fn} ...", flush=True)
        p = Path(hf_hub_download(repo_id=repo, filename=fn, local_dir=str(MODEL_DIR)))
        print(f"[HF] Ready {fn} ({p.stat().st_size/1e9:.2f} GB) in {time.perf_counter()-t0:.1f}s", flush=True)
        local_paths.append(p)
    return local_paths[0], local_paths[2]


def check_health() -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def start_server(llama_bin: Path, model_path: Path, mmproj_path: Path) -> None:
    if check_health():
        print("[SERVER] Already healthy on 127.0.0.1:8000", flush=True)
        return

    env = os.environ.copy()
    lib_dir = str(llama_bin.parent)
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"

    # Try full GPU first (-ngl 99); if OOM on 40GB due to Engram/PLE tables, offload Engram to CPU RAM (89.6 GB free!)
    attempts = [
        ("full-gpu", ["-ngl", "99"]),
        ("engram-cpu", ["-ngl", "99", "-ot", ".*engram.*=CPU", "-ot", ".*ple.*=CPU", "-ot", ".*exps.*=CPU"]),
    ]
    for mode, extra_args in attempts:
        cmd = [
            str(llama_bin),
            "-m", str(model_path),
            "--mmproj", str(mmproj_path),
            "--host", "127.0.0.1",
            "--port", "8000",
            "--alias", "qwen4-35b-a3b",
            "-c", "16384",
            "--flash-attn", "on",
            "-np", "1",
            *extra_args,
        ]
        print(f"[SERVER] Starting llama-server ({mode}): {' '.join(cmd)}", flush=True)
        log_f = SERVER_LOG.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )
        SERVER_PID.write_text(str(proc.pid), encoding="utf-8")

        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 240:
            if proc.poll() is not None:
                tail = SERVER_LOG.read_text(encoding="utf-8", errors="replace")[-1500:]
                print(f"[SERVER] Exited early (rc={proc.returncode}) in mode={mode}:\n{tail}", flush=True)
                break
            if check_health():
                print(f"[SERVER] Healthy in {time.perf_counter()-t0:.1f}s (pid={proc.pid}, mode={mode})", flush=True)
                vram = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
                    text=True,
                ).strip()
                print(f"[SERVER] GPU VRAM: {vram}", flush=True)
                return
            time.sleep(2)
        if proc.poll() is None:
            proc.terminate()
            time.sleep(2)
    raise RuntimeError("Failed to start llama-server cleanly")


def main() -> int:
    llama_bin = ensure_llama_server()
    model_path, mmproj_path = ensure_model()
    start_server(llama_bin, model_path, mmproj_path)

    print("\n[EVAL] Running 8-canvas Qwen4-35B-A3B benchmark ...", flush=True)
    res = subprocess.run(
        [
            sys.executable,
            str(EVAL_DIR / "colab_qwen4_eval.py"),
            "--work-dir", str(EVAL_DIR),
            "--model", "qwen4-35b-a3b",
            "--out-json", str(EVAL_DIR / "qwen4_results.json"),
        ],
        check=False,
    )
    print(f"[EVAL] Finished with rc={res.returncode}", flush=True)
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
