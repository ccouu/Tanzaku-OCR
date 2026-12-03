"""Unit tests proving `archive/yolo_legacy/scripts/data/delayed_retry_scheduler.py` cannot trigger a second retry on restart."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCHED = ROOT / "archive/yolo_legacy/scripts/data/delayed_retry_scheduler.py"


@pytest.mark.parametrize("prior_state", ["launched", "blocked", "completed", "failed"])
def test_restart_refuses_second_retry_once_launched_or_terminal(tmp_path: Path, prior_state: str):
    exp_root = tmp_path / "exp"
    ds_root = tmp_path / "ds"
    exp_root.mkdir(parents=True)
    sched_file = exp_root / "retry_schedule.json"
    orig = {
        "job_id": "test_job_retry1",
        "state": prior_state,
        "scheduler_pid": 999999,
        "not_before_utc": "2020-01-01T00:00:00Z",  # already elapsed!
    }
    sched_file.write_text(json.dumps(orig), encoding="utf-8")

    cp = subprocess.run(
        [
            sys.executable, str(SCHED),
            "--exp-root", str(exp_root),
            "--dataset-root", str(ds_root),
            "--run-id", "test_job",
            "--not-before-utc", "2020-01-01T00:00:00Z",
            "--parent-config-hash", "abc123",
        ],
        capture_output=True, text=True, timeout=15,
    )
    assert cp.returncode == 0
    # Must NOT have mutated state or launched a second retry!
    after = json.loads(sched_file.read_text(encoding="utf-8"))
    assert after["state"] == prior_state
    assert after["job_id"] == "test_job_retry1"
    log_txt = (exp_root / "logs/retry_scheduler.log").read_text(encoding="utf-8")
    assert "Refusing second retry" in log_txt
