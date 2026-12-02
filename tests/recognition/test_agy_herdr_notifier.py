"""Mock-routing unit tests for session-scoped AGY-only Herdr controller notifications."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
MOD_DIR = ROOT / "outputs/recognition/experiments/l2_vocab1901_classifier4_full2_queued/code"
if str(MOD_DIR) not in sys.path:
    sys.path.insert(0, str(MOD_DIR))

from agy_herdr_notifier import AgyHerdrNotifier  # noqa: E402


def _cp(rc: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=rc, stdout=stdout, stderr=stderr)


SESS_TABLE = "name status directory socket\ndefault running C:\\herdr C:\\herdr\\herdr.sock\n"


def _agents_json(agents: list[dict]) -> str:
    return json.dumps({"result": {"agents": agents}})


def test_moved_pane_and_dedup(tmp_path: Path):
    calls = []
    panes_seq = ["w2:p3", "w2:p9"]
    idx = {"n": 0}

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if cmd[:3] == ["herdr", "session", "list"]:
            return _cp(0, SESS_TABLE)
        if "agent" in cmd and "list" in cmd:
            p = panes_seq[min(idx["n"], len(panes_seq) - 1)]
            return _cp(0, _agents_json([
                {"agent": "codex", "cwd": str(ROOT), "pane_id": "w2:p1"},
                {"agent": "agy", "cwd": str(ROOT), "pane_id": p},
            ]))
        if "prompt" in cmd:
            return _cp(0, '{"ok":true}')
        return _cp(1, "", "unexpected")

    notifier = AgyHerdrNotifier(ROOT, tmp_path / "outbox.json", runner=fake_run, sleep_fn=lambda _: None)
    r1 = notifier.notify(job_id="j1", stage="a1", event="launch", message="m1")
    assert r1["status"] == "delivered" and r1["pane_id"] == "w2:p3" and r1["session"] == "default"
    # Dedup same (job, stage, event)
    r1_dup = notifier.notify(job_id="j1", stage="a1", event="launch", message="m1")
    assert r1_dup["status"] == "dedup_skipped"
    # Pane moved to w2:p9 -> re-resolved before next send!
    idx["n"] = 1
    r2 = notifier.notify(job_id="j1", stage="a2", event="launch", message="m2")
    assert r2["status"] == "delivered" and r2["pane_id"] == "w2:p9"
    # Ensure NO --wait flag and NO codex pane ever prompted
    prompt_cmds = [c for c in calls if "prompt" in c]
    assert len(prompt_cmds) == 2
    assert all("--wait" not in c and "w2:p1" not in c for c in prompt_cmds)


def test_no_agy_or_unrelated_workspace_persists_to_outbox_never_codex(tmp_path: Path):
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if cmd[:3] == ["herdr", "session", "list"]:
            return _cp(0, SESS_TABLE)
        return _cp(0, _agents_json([
            {"agent": "codex", "cwd": str(ROOT), "pane_id": "w2:p1"},
            {"agent": "agy", "cwd": "D:\\other_unrelated_repo", "pane_id": "w9:p2"},
        ]))

    outbox = tmp_path / "outbox.json"
    notifier = AgyHerdrNotifier(ROOT, outbox, runner=fake_run, sleep_fn=lambda _: None)
    r = notifier.notify(job_id="j2", stage="a1", event="alert", message="err", max_retries=2)
    assert r["status"] == "pending_undelivered"
    assert r["error"] == "no_matching_agy_agent"
    assert not any("prompt" in c for c in calls)
    saved = json.loads(outbox.read_text(encoding="utf-8"))
    assert len(saved["pending"]) == 1 and saved["delivered_keys"] == {}


def test_multiple_matches_and_cli_failure_refused(tmp_path: Path):
    # Multiple AGY matches in same workspace -> ambiguous -> refused & persisted
    def fake_multi(cmd, **kw):
        if cmd[:3] == ["herdr", "session", "list"]:
            return _cp(0, SESS_TABLE)
        return _cp(0, _agents_json([
            {"agent": "agy", "cwd": str(ROOT), "pane_id": "w2:p3"},
            {"agent": "agy", "cwd": str(ROOT), "pane_id": "w2:p8"},
        ]))

    n1 = AgyHerdrNotifier(ROOT, tmp_path / "ob1.json", runner=fake_multi, sleep_fn=lambda _: None)
    r1 = n1.notify(job_id="j3", stage="a1", event="done", message="hi", max_retries=1)
    assert r1["status"] == "pending_undelivered" and "ambiguous_agy_matches" in r1["error"]

    # CLI failure -> persisted
    n2 = AgyHerdrNotifier(ROOT, tmp_path / "ob2.json", runner=lambda cmd, **kw: _cp(1, "", "boom"), sleep_fn=lambda _: None)
    r2 = n2.notify(job_id="j4", stage="a1", event="done", message="hi", max_retries=2)
    assert r2["status"] == "pending_undelivered" and "session_list_rc_1" in r2["error"]
