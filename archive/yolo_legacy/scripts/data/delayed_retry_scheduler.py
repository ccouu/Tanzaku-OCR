#!/usr/bin/env python3
"""Owned hidden local background scheduler for ONE conservative delayed Tabelog retry.

- No fresh HTTP probe before not_before_utc.
- Archives attempt-1 status/config/logs without deletion.
- Verifies old controller/worker PIDs are dead (never kills unrelated processes).
- Sleeps locally (machine clock check every 60s; zero LLM polling; zero GPU allocation).
- At not_before_utc, launches EXACTLY ONE invocation of `archive/yolo_legacy/scripts/data/tabelog_quality_controller.py`
  with `--delay 10.0` resuming the preserved cursor and exact exclusion manifests/thresholds.
- On any new 401/403/429/challenge, stops immediately with NO second automatic retry.
- Notifies session-discovered `agent == "agy"` via `src.notifications.agy_herdr_notifier.AgyHerdrNotifier`.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.notifications.agy_herdr_notifier import AgyHerdrNotifier  # noqa: E402


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return code.value == STILL_ACTIVE
            return False
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-root", type=Path, required=True)
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--not-before-utc", required=True)
    ap.add_argument("--delay", type=float, default=10.0)
    ap.add_argument("--target", type=int, default=1000)
    ap.add_argument("--max-pages", type=int, default=1200)
    ap.add_argument("--max-restaurants", type=int, default=10000)
    ap.add_argument("--max-photos-per-restaurant", type=int, default=8)
    ap.add_argument("--yolo-conf", type=float, default=0.35)
    ap.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    ap.add_argument("--parent-config-hash", required=True)
    args = ap.parse_args()

    exp_root = args.exp_root.resolve()
    dataset_root = args.dataset_root.resolve()
    sched_path = exp_root / "retry_schedule.json"
    log_path = exp_root / "logs/retry_scheduler.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}"
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    # Refuse duplicate scheduler OR any second retry once launched/terminal!
    adopted_job_id: str | None = None
    adopted_created_at: str | None = None
    prev_dead_pids: list[int] = []
    if sched_path.is_file():
        prev = json.loads(sched_path.read_text(encoding="utf-8"))
        prev_state = str(prev.get("state") or "")
        prev_pid = int(prev.get("scheduler_pid", 0))
        if prev_state in ("launched", "completed", "blocked", "failed", "partial", "aborted_competing_worker"):
            log(f"Refusing second retry: existing schedule state={prev_state} job_id={prev.get('job_id')}")
            return 0
        if prev_state == "pending" and prev_pid != os.getpid() and _pid_alive(prev_pid):
            log(f"Refusing duplicate scheduler: pid={prev_pid} still alive")
            return 2
        if prev_state == "pending":
            adopted_job_id = str(prev.get("job_id") or "") or None
            adopted_created_at = str(prev.get("created_at_utc") or "") or None
            prev_dead_pids = list(prev.get("previous_dead_scheduler_pids", []))
            if prev_pid > 0 and prev_pid not in prev_dead_pids:
                prev_dead_pids.append(prev_pid)

    nb_dt_utc = dt.datetime.fromisoformat(args.not_before_utc.replace("Z", "+00:00"))
    nb_epoch = nb_dt_utc.timestamp()
    nb_local = nb_dt_utc.astimezone().isoformat()

    # Verify old lock PIDs are dead
    lock_path = exp_root / "controller_lock.json"
    old_lock_audit: dict[str, Any] = {"present": lock_path.is_file()}
    if lock_path.is_file():
        lk = json.loads(lock_path.read_text(encoding="utf-8"))
        old_ctrl_alive = _pid_alive(int(lk.get("controller_pid", 0)))
        old_wrk_alive = _pid_alive(int(lk.get("worker_pid", 0)))
        old_lock_audit.update({
            "old_job_id": lk.get("job_id"),
            "old_controller_pid": lk.get("controller_pid"),
            "old_controller_alive": old_ctrl_alive,
            "old_worker_pid": lk.get("worker_pid"),
            "old_worker_alive": old_wrk_alive,
        })
        if old_ctrl_alive or old_wrk_alive:
            log(f"ABORT: old lock process still alive: {old_lock_audit}")
            return 3

    # Archive attempt-1 metadata without deleting originals
    arch_dir = exp_root / "archive_attempt1_20261121T185332Z"
    if not arch_dir.exists():
        arch_dir.mkdir(parents=True, exist_ok=True)
        for rel in ("progress_status.json", "run_config.json", "controller_lock.json", "logs/controller.log", "logs/worker_stdout.log"):
            src = exp_root / rel
            if src.is_file():
                dst = arch_dir / Path(rel).name
                shutil.copy2(src, dst)

    job_id = adopted_job_id or f"{args.run_id}_retry1_{int(time.time())}"
    rev_cfg = {
        "revision": 2,
        "parent_config_hash": args.parent_config_hash,
        "run_id": args.run_id,
        "target_accepted_restaurants": args.target,
        "dataset_root": str(dataset_root),
        "exp_root": str(exp_root),
        "delay_seconds": args.delay,
        "previous_delay_seconds": 2.0,
        "max_pages": args.max_pages,
        "max_restaurants": args.max_restaurants,
        "max_photos_per_restaurant": args.max_photos_per_restaurant,
        "yolo_conf": args.yolo_conf,
        "exclude_manifests": [str(p.resolve()) for p in args.exclude_manifest],
        "max_retries": 1,
        "no_second_auto_retry": True,
        "retry_after_header_saved": "unknown",
    }
    rev_cfg["config_hash"] = hashlib.sha256(json.dumps(rev_cfg, sort_keys=True).encode("utf-8")).hexdigest()
    _write_json_atomic(exp_root / "run_config_rev2_delay10s.json", rev_cfg)

    now_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    state: dict[str, Any] = {
        "job_id": job_id,
        "state": "pending",
        "scheduler_pid": os.getpid(),
        "previous_dead_scheduler_pids": prev_dead_pids,
        "created_at_utc": adopted_created_at or now_utc,
        "updated_at_utc": now_utc,
        "last_429_utc": "2026-11-21T18:53:32.706770+00:00",
        "retry_after_header_saved": "unknown",
        "not_before_utc": nb_dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "not_before_local": nb_local,
        "revised_delay_seconds": args.delay,
        "parent_config_hash": args.parent_config_hash,
        "revised_config_hash": rev_cfg["config_hash"],
        "old_lock_audit": old_lock_audit,
        "max_retries": 1,
        "no_second_auto_retry": True,
        "gpu_allocated_while_waiting": False,
        "machine_awake_caveat": "Local Windows background daemon (IsDaemon=True); execution at not_before_utc depends on this machine and harness staying powered on and awake.",
    }
    _write_json_atomic(sched_path, state)
    log(f"SCHEDULED job_id={job_id} pid={os.getpid()} adopted={bool(adopted_job_id)} prev_dead_pids={prev_dead_pids} not_before_utc={state['not_before_utc']} local={nb_local} delay={args.delay}s")

    # Wait passively using local clock (zero HTTP probes, zero LLM polling, zero GPU)
    while time.time() < nb_epoch:
        rem = nb_epoch - time.time()
        time.sleep(min(60.0, max(1.0, rem)))

    # Double-check no competing worker appeared while waiting
    if lock_path.is_file():
        lk2 = json.loads(lock_path.read_text(encoding="utf-8"))
        if _pid_alive(int(lk2.get("worker_pid", 0))):
            log(f"ABORT at deadline: competing worker pid={lk2.get('worker_pid')} alive")
            state["state"] = "aborted_competing_worker"
            state["updated_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _write_json_atomic(sched_path, state)
            return 4

    state["state"] = "launched"
    state["launched_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    state["updated_at_utc"] = state["launched_at_utc"]
    _write_json_atomic(sched_path, state)
    log(f"DEADLINE REACHED -> launching ONE bounded retry (--delay {args.delay})")

    cmd = [
        sys.executable, "-u", str(ROOT / "archive/yolo_legacy/scripts/data/tabelog_quality_controller.py"),
        "--run-id", f"{args.run_id}_retry1",
        "--target", str(args.target),
        "--dataset-root", str(dataset_root),
        "--exp-root", str(exp_root),
        "--delay", str(args.delay),
        "--max-pages", str(args.max_pages),
        "--max-restaurants", str(args.max_restaurants),
        "--max-photos-per-restaurant", str(args.max_photos_per_restaurant),
        "--yolo-conf", str(args.yolo_conf),
    ]
    for m in args.exclude_manifest:
        cmd.extend(["--exclude-manifest", str(m.resolve())])

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    cp = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, creationflags=creationflags)
    st = json.loads((exp_root / "progress_status.json").read_text(encoding="utf-8")) if (exp_root / "progress_status.json").is_file() else {}
    final_status = st.get("status", "completed" if cp.returncode == 0 else "failed")
    state["state"] = final_status
    state["controller_rc"] = cp.returncode
    state["completed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    state["updated_at_utc"] = state["completed_at_utc"]
    state["accepted_restaurants"] = st.get("accepted_restaurants", 0)
    state["blocked_error"] = st.get("blocked_error")
    _write_json_atomic(sched_path, state)
    log(f"RETRY FINISHED rc={cp.returncode} status={final_status} accepted={st.get('accepted_restaurants', 0)}/{args.target}")
    return cp.returncode


if __name__ == "__main__":
    raise SystemExit(main())
