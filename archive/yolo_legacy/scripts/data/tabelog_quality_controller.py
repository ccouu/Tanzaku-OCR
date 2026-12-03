"""Reusable parameterized local background controller for YOLO V5 quality-filtered Tabelog collection.

Spawns a single hidden detached worker (`scripts.data.tabelog_scraper --yolo-quality`),
writes immutable `run_config.json`, verifies worker PID + actual progress before sending launch ACK
to session-discovered `agent=agy` via `src.notifications.agy_herdr_notifier.AgyHerdrNotifier`,
and sends one terminal callback on completion, block, or failure. Zero LLM polling.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.yolo_legacy.src.data.tabelog_quality import DEFAULT_YOLO_WEIGHTS, EXPECTED_YOLO_SHA_PREFIX, sha256_file  # noqa: E402
from src.notifications.agy_herdr_notifier import AgyHerdrNotifier  # noqa: E402

DEFAULT_PYTHON = ROOT / ".venv-recognition/Scripts/python.exe"

# Balanced multi-region, multi-cuisine public English Tabelog seed routes (round-robin traversal).
DEFAULT_DIVERSE_SEED_URLS = [
    "https://tabelog.com/en/osaka/rstLst/izakaya/",
    "https://tabelog.com/en/kyoto/rstLst/washoku/",
    "https://tabelog.com/en/kanagawa/rstLst/izakaya/",
    "https://tabelog.com/en/aichi/rstLst/izakaya/",
    "https://tabelog.com/en/fukuoka/rstLst/izakaya/",
    "https://tabelog.com/en/hokkaido/rstLst/izakaya/",
    "https://tabelog.com/en/hyogo/rstLst/izakaya/",
    "https://tabelog.com/en/tokyo/rstLst/yakitori/",
    "https://tabelog.com/en/osaka/rstLst/washoku/",
    "https://tabelog.com/en/kyoto/rstLst/izakaya/",
    "https://tabelog.com/en/tokyo/rstLst/sushi/",
    "https://tabelog.com/en/tokyo/rstLst/ramen/",
    "https://tabelog.com/en/osaka/rstLst/yakitori/",
    "https://tabelog.com/en/aichi/rstLst/washoku/",
    "https://tabelog.com/en/fukuoka/rstLst/washoku/",
    "https://tabelog.com/en/kanagawa/rstLst/washoku/",
    "https://tabelog.com/en/hokkaido/rstLst/sushi/",
    "https://tabelog.com/en/hyogo/rstLst/washoku/",
    "https://tabelog.com/en/tokyo/rstLst/tempura/",
    "https://tabelog.com/en/tokyo/rstLst/tonkatsu/",
    "https://tabelog.com/en/tokyo/rstLst/soba/",
    "https://tabelog.com/en/osaka/rstLst/yakiniku/",
    "https://tabelog.com/en/tokyo/rstLst/yakiniku/",
    "https://tabelog.com/en/tokyo/rstLst/washoku/",
    "https://tabelog.com/en/tokyo/rstLst/izakaya/",
]


def build_worker_command(
    *,
    python_exe: Path,
    dataset_root: Path,
    status_path: Path,
    target: int,
    seed_urls: Sequence[str],
    exclude_manifests: Sequence[Path],
    delay: float = 2.0,
    max_pages: int = 600,
    max_restaurants: int = 5000,
    max_photos_per_restaurant: int = 8,
    yolo_conf: float = 0.35,
    yolo_weights: Path | None = None,
) -> list[str]:
    if not seed_urls:
        raise ValueError("At least one seed URL is required")
    if target < 1:
        raise ValueError("target must be >= 1")
    if delay < 2.0:
        raise ValueError("delay must be >= 2.0 seconds for polite public collection")

    cmd = [
        str(python_exe),
        "-u",
        "-m",
        "scripts.data.tabelog_scraper",
        "--photo-kind", "menu",
        "--output-dir", str(dataset_root),
        "--target", str(target),
        "--start-url", str(seed_urls[0]),
        "--delay", str(delay),
        "--max-pages", str(max_pages),
        "--max-restaurants", str(max_restaurants),
        "--max-photos-per-restaurant", str(max_photos_per_restaurant),
        "--yolo-quality",
        "--yolo-conf", str(yolo_conf),
        "--status-path", str(status_path),
    ]
    if yolo_weights is not None:
        cmd.extend(["--yolo-weights", str(yolo_weights)])
    for u in seed_urls[1:]:
        cmd.extend(["--extra-start-url", str(u)])
    for m in exclude_manifests:
        cmd.extend(["--exclude-manifest", str(m)])
    return cmd


def build_run_config(
    *,
    run_id: str,
    target: int,
    dataset_root: Path,
    exp_root: Path,
    seed_urls: Sequence[str],
    exclude_manifests: Sequence[Path],
    delay: float,
    max_pages: int,
    max_restaurants: int,
    max_photos_per_restaurant: int,
    yolo_conf: float,
    yolo_weights: Path,
    detector_sha256: str,
) -> dict[str, Any]:
    cfg = {
        "run_id": run_id,
        "stage_authorization": "collection_and_yolo_quality_review_only",
        "target_accepted_restaurants": target,
        "dataset_root": str(dataset_root),
        "exp_root": str(exp_root),
        "delay_seconds": delay,
        "max_pages": max_pages,
        "max_restaurants": max_restaurants,
        "max_photos_per_restaurant": max_photos_per_restaurant,
        "yolo_weights": str(yolo_weights),
        "detector_sha256": detector_sha256,
        "yolo_conf": yolo_conf,
        "thresholds": {
            "accepted_min_core_short_px": 24.0,
            "accepted_min_core_long_px": 24.0,
            "borderline_min_core_short_px": 16.0,
            "closeup_min_core_short_px": 32.0,
            "photo_rule": "accepted >= 3 OR closeup_32px >= 1",
        },
        "seed_urls": list(seed_urls),
        "exclude_manifests": [str(p) for p in exclude_manifests],
    }
    raw = json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")
    cfg["config_hash"] = hashlib.sha256(raw).hexdigest()
    return cfg


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--target", type=int, required=True)
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--exp-root", type=Path, required=True)
    ap.add_argument("--delay", type=float, default=2.0)
    ap.add_argument("--max-pages", type=int, default=600)
    ap.add_argument("--max-restaurants", type=int, default=5000)
    ap.add_argument("--max-photos-per-restaurant", type=int, default=8)
    ap.add_argument("--yolo-conf", type=float, default=0.35)
    ap.add_argument("--yolo-weights", type=Path, default=DEFAULT_YOLO_WEIGHTS)
    ap.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    ap.add_argument("--seed-url", action="append", default=[])
    ap.add_argument("--python-exe", type=Path, default=DEFAULT_PYTHON)
    ap.add_argument("--dry-run-config", action="store_true")
    args = ap.parse_args(argv)

    dataset_root = args.dataset_root.resolve()
    exp_root = args.exp_root.resolve()
    log_dir = exp_root / "logs"
    ctrl_log = log_dir / "controller.log"
    worker_out = log_dir / "worker_stdout.log"
    worker_err = log_dir / "worker_stderr.log"
    status_path = exp_root / "progress_status.json"
    lock_path = exp_root / "controller_lock.json"
    cfg_path = exp_root / "run_config.json"

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}"
        print(line, flush=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        with ctrl_log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    weights_p = args.yolo_weights.resolve()
    det_sha = sha256_file(weights_p)
    if not det_sha.startswith(EXPECTED_YOLO_SHA_PREFIX):
        raise ValueError(f"Unexpected YOLO weights SHA: {det_sha}")

    seed_urls = list(args.seed_url) if args.seed_url else list(DEFAULT_DIVERSE_SEED_URLS)
    exclude_manifests = [p.resolve() for p in args.exclude_manifest if p.is_file()]

    run_cfg = build_run_config(
        run_id=args.run_id,
        target=args.target,
        dataset_root=dataset_root,
        exp_root=exp_root,
        seed_urls=seed_urls,
        exclude_manifests=exclude_manifests,
        delay=args.delay,
        max_pages=args.max_pages,
        max_restaurants=args.max_restaurants,
        max_photos_per_restaurant=args.max_photos_per_restaurant,
        yolo_conf=args.yolo_conf,
        yolo_weights=weights_p,
        detector_sha256=det_sha,
    )
    cmd = build_worker_command(
        python_exe=args.python_exe,
        dataset_root=dataset_root,
        status_path=status_path,
        target=args.target,
        seed_urls=seed_urls,
        exclude_manifests=exclude_manifests,
        delay=args.delay,
        max_pages=args.max_pages,
        max_restaurants=args.max_restaurants,
        max_photos_per_restaurant=args.max_photos_per_restaurant,
        yolo_conf=args.yolo_conf,
        yolo_weights=weights_p,
    )

    exp_root.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(run_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.dry_run_config:
        print(json.dumps({"run_config": run_cfg, "cmd": cmd}, indent=2))
        return 0

    if lock_path.is_file():
        old = json.loads(lock_path.read_text(encoding="utf-8"))
        if _pid_alive(int(old.get("worker_pid", 0))):
            raise RuntimeError(f"Refusing duplicate launch: existing worker pid={old['worker_pid']} still alive")

    job_id = f"{args.run_id}_{int(time.time())}"
    notifier = AgyHerdrNotifier(workspace_root=ROOT, outbox_path=exp_root / "notifications/outbox.json", log_fn=log)

    log(f"Starting controller job_id={job_id} target={args.target} dataset={dataset_root}")
    log(f"Config hash={run_cfg['config_hash'][:16]} seeds={len(seed_urls)} exclude_manifests={len(exclude_manifests)}")

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    out_f = worker_out.open("a", encoding="utf-8")
    err_f = worker_err.open("a", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=out_f, stderr=err_f, creationflags=creationflags)
    lock_path.write_text(
        json.dumps(
            {
                "job_id": job_id,
                "run_id": args.run_id,
                "config_hash": run_cfg["config_hash"],
                "controller_pid": os.getpid(),
                "worker_pid": proc.pid,
                "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    log(f"Spawned hidden worker pid={proc.pid}")

    launch_acked = False
    while True:
        rc = proc.poll()
        st = None
        if status_path.is_file():
            try:
                st = json.loads(status_path.read_text(encoding="utf-8"))
            except Exception:
                st = None

        if not launch_acked and rc is None and st is not None:
            if int(st.get("pages_fetched", 0)) >= 1 and int(st.get("accepted_restaurants", 0)) >= 1:
                launch_acked = True
                res = notifier.notify(
                    job_id=job_id,
                    stage="collection",
                    event="launch_verified",
                    message=(
                        f"{args.run_id.upper()}_LAUNCH_VERIFIED: job_id={job_id}, pid={proc.pid}, "
                        f"pages_fetched={st.get('pages_fetched')}, attempted={st.get('attempted_restaurants')}, "
                        f"accepted={st.get('accepted_restaurants')}/{args.target}, dataset={dataset_root}, status={status_path}"
                    ),
                )
                log(f"Launch ACK notify: {res}")

        if rc is not None:
            break
        time.sleep(15)

    out_f.close()
    err_f.close()

    st = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
    mf_path = dataset_root / "manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8")) if mf_path.is_file() else {}
    status = st.get("status") or mf.get("status") or ("completed" if rc == 0 else "failed")
    acc = int(mf.get("unique_restaurants", st.get("accepted_restaurants", 0)))
    att = int(st.get("attempted_restaurants", mf.get("attempted_restaurants", 0)))
    blocked_err = st.get("blocked_error") or mf.get("blocked_error")
    ct = st.get("crop_totals") or mf.get("crop_totals") or {}

    if status == "completed" and acc >= args.target:
        tag = f"{args.run_id.upper()}_COMPLETED"
    elif status == "blocked" or blocked_err:
        tag = f"{args.run_id.upper()}_BLOCKED"
    else:
        tag = f"{args.run_id.upper()}_PARTIAL_OR_FAILED"

    msg = (
        f"{tag}: job_id={job_id}, rc={rc}, status={status}, accepted={acc}/{args.target}, attempted={att}, "
        f"accepted_crops={ct.get('accepted', 0)}, borderline_crops={ct.get('borderline', 0)}, "
        f"blocked_error={blocked_err}, dataset={dataset_root}, review={dataset_root / 'review/index.html'}"
    )
    res = notifier.notify(job_id=job_id, stage="collection", event=tag.lower(), message=msg)
    log(f"Terminal notify ({tag}): {res}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
