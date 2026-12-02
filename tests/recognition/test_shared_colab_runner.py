"""Local-only regression tests: no Colab runtime or network is created."""
import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from src.recognition import colab_runner as runner


def cp(stdout="", returncode=0, stderr=""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


def test_runtime_inventory_uses_sessions_and_exact_names(monkeypatch):
    calls = []

    def command(args, **kwargs):
        calls.append(args)
        return cp("[colab] Active runtimes\n[run-a100-longer]\n NVIDIA A100\n[run-b]\n")

    monkeypatch.setattr(runner, "_run_cmd", command)
    assert runner.list_colab_sessions() == {"run-a100-longer", "run-b"}
    assert "run-a100" not in runner.list_colab_sessions()
    assert all(args == ["colab", "sessions"] for args in calls)
    monkeypatch.setattr(runner, "_run_cmd", lambda *a, **k: cp(returncode=2, stderr="authentication unavailable"))
    with pytest.raises(RuntimeError, match="inventory failed"):
        runner.list_colab_sessions()


def test_upload_reassembly_supports_different_remote_basename(tmp_path, monkeypatch):
    source = tmp_path / "local-name.bin"
    source.write_bytes(b"abcdefghijk")
    remote = tmp_path / "remote"
    remote.mkdir()
    uploaded = []

    def command(args, **kwargs):
        assert args[:2] == ["colab", "upload"]
        data = Path(args[-2]).read_bytes()
        uploaded.append(data)
        destination = Path(args[-1].replace("/content", remote.as_posix(), 1))
        destination.write_bytes(data)
        return cp()

    def execute(session, code, work_dir, **kwargs):
        exec(code.replace("/content", remote.as_posix()), {})

    monkeypatch.setattr(runner, "_run_cmd", command)
    monkeypatch.setattr(runner, "colab_exec_file", execute)
    runner.upload_chunked("owned", source, "/content/remote-name.bin", tmp_path / "work", chunk_size=4)
    assert (remote / "remote-name.bin").read_bytes() == source.read_bytes()
    assert list(map(len, uploaded)) == [4, 4, 3]
    assert not list(remote.glob("*.part*"))


def test_bundle_rejects_credentials_and_conflicting_source(tmp_path):
    payload = tmp_path / "payload"
    payload.mkdir()
    source = tmp_path / "source.pt"
    source.write_bytes(b"source")
    secret = payload / ".env"
    secret.write_text("not-a-real-key", encoding="utf-8")
    with pytest.raises(ValueError, match="Credential"):
        runner.make_bundle_tar(tmp_path, source, tmp_path / "bundle.tar.gz", False, ("payload",))
    secret.unlink()
    (payload / "source_ckpt.pt").write_bytes(b"different checkpoint")
    with pytest.raises(ValueError, match="Conflicting bundle"):
        runner.make_bundle_tar(tmp_path, source, tmp_path / "bundle.tar.gz", False, ("payload",))


def test_exact_unpacked_bundle_imports_and_missing_dependency(tmp_path):
    app = tmp_path / "app"
    app.mkdir()
    (app / "__init__.py").write_text("", encoding="utf-8")
    entry = app / "entry.py"
    entry.write_text("import argparse\nargparse.ArgumentParser().parse_args()\n", encoding="utf-8")
    source = tmp_path / "source.pt"
    source.write_bytes(b"checkpoint")
    bundle = tmp_path / "bundle.tar.gz"
    inventory = runner.make_bundle_tar(tmp_path, source, bundle, False, ("app",))
    assert inventory["files"]["payload/source_ckpt.pt"]["sha256"] == hashlib.sha256(b"checkpoint").hexdigest()
    assert runner.validate_bundle_imports(bundle, "-m app.entry")["cli_import_passed"]
    entry.write_text("import unbundled_training_dependency_missing_20261122\n", encoding="utf-8")
    runner.make_bundle_tar(tmp_path, source, bundle, False, ("app",))
    with pytest.raises(RuntimeError, match="before GPU allocation"):
        runner.validate_bundle_imports(bundle, "-m app.entry")


def test_owner_claim_never_deletes_stale_markers(tmp_path):
    root = tmp_path / "job_root"
    root.mkdir()
    done = root / "DONE.json"
    done.write_text('{"job_id":"other_job"}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="unowned legacy"):
        exec(runner.prepare_remote_job_script(str(root), "new_job"), {})
    assert json.loads(done.read_text())["job_id"] == "other_job"
    clean = tmp_path / "clean"
    script = runner.prepare_remote_job_script(str(clean), "new_job")
    exec(script, {})
    with pytest.raises(RuntimeError, match="already owned"):
        exec(script, {})


def test_probe_smoke_is_not_optimizer_step_and_foreign_done_is_not_complete(tmp_path, capsys):
    (tmp_path / "remote.log").write_text("E2E_SMOKE_OK\n", encoding="utf-8")
    (tmp_path / "DONE.json").write_text('{"job_id":"foreign"}', encoding="utf-8")
    script = runner.build_probe_script(str(tmp_path), "ours", ["stage_a"])
    exec(script, {})
    report = json.loads(capsys.readouterr().out)
    assert not report["done"] and not report["optimizer_step_seen"]
    (tmp_path / "remote.log").write_text('[stage] {"step": 1, "loss": 0.5}\n', encoding="utf-8")
    exec(script, {})
    assert json.loads(capsys.readouterr().out)["optimizer_step_seen"]


def test_artifact_paths_cannot_escape_job_downloads(tmp_path):
    with pytest.raises(ValueError, match="escaped"):
        runner._download_destination(tmp_path, "../../model.pt")
    assert runner._download_destination(tmp_path, "stage_a/epoch_01.pt") == tmp_path / "downloads/stage_a/epoch_01.pt"


def test_notifier_uses_verified_agy_and_never_caller_pane(monkeypatch, tmp_path):
    calls = []

    class Notifier:
        def __init__(self, root, outbox, **kwargs):
            calls.append((root, outbox, kwargs))

        def resolve_agy_target(self):
            return "origin", "verified-agy", "ok"

        def notify(self, **kwargs):
            calls.append(kwargs)
            return {"status": "delivered"}

    monkeypatch.setattr(runner, "AgyHerdrNotifier", Notifier)
    monkeypatch.setenv("HERDR_PANE_ID", "wrong-codex")
    assert runner.discover_agy_panes() == ["verified-agy"]
    with pytest.raises(ValueError, match="not the verified AGY"):
        runner.notify_herdr("hello", ("wrong-codex",))
    assert runner.notify_herdr("hello", job_id="j", stage="a", event="done", outbox_path=tmp_path / "outbox.json")["status"] == "delivered"
    assert calls[-1]["job_id"] == "j"


def _mock_lifecycle(tmp_path, monkeypatch, *, missing=False):
    stage_dir = tmp_path / "run"
    stage_dir.mkdir()
    source = tmp_path / "source.pt"
    source.write_bytes(b"weights")
    cfg = runner.ColabJobConfig(
        stage="tiny", session="existing", stage_dir=stage_dir, source_ckpt=source,
        job_id="testjob",
        ckpt_subdirs=("stage_a",), expected_checkpoints=("stage_a/epoch_01.pt",),
        extra_downloads=("manifests/render_audit.json",), poll_interval_s=0,
    )
    calls, events, downloads = [], [], []
    states = iter([
        {"log_size": 10, "tail": ['{"step": 1}'], "alive": True, "pid": "42", "done": False,
         "optimizer_step_seen": True, "checksums": {}},
        {"log_size": 20, "tail": ["complete"], "alive": False, "pid": "42", "done": True,
         "optimizer_step_seen": True,
         "checksums": {"stage_a": {} if missing else {"epoch_01.pt": hashlib.sha256(b"weights").hexdigest()}}},
    ])

    def command(args, **kwargs):
        calls.append(args)
        if args[:2] == ["colab", "sessions"]:
            return cp("[existing]\nNVIDIA A100\n")
        if args[:2] == ["colab", "stop"]:
            assert any(p.name == "render_audit.json" for p in downloads)
        return cp()

    def execute(session, code, work_dir, **kwargs):
        if "get_device_name" in code:
            return json.dumps({"device": "NVIDIA A100", "torch": "test"})
        if "optimizer_step_seen" in code:
            return json.dumps(next(states))
        return ""

    def download(session, remote_path, local_path, **kwargs):
        local_path.parent.mkdir(parents=True, exist_ok=True)
        if local_path.name == "DONE.json":
            local_path.write_text(json.dumps({"job_id": cfg.job_id}), encoding="utf-8")
        else:
            local_path.write_bytes(b"weights")
        downloads.append(local_path)

    monkeypatch.setattr(runner, "_run_cmd", command)
    monkeypatch.setattr(runner, "make_bundle_tar", lambda *a, **k: {})
    monkeypatch.setattr(runner, "validate_bundle_imports", lambda *a, **k: {"cli_import_passed": True})
    monkeypatch.setattr(runner, "upload_chunked", lambda *a, **k: None)
    monkeypatch.setattr(runner, "colab_exec_file", execute)
    monkeypatch.setattr(runner, "colab_download_verified", download)
    monkeypatch.setattr(runner, "notify_herdr", lambda *a, **k: events.append(k))
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    return cfg, calls, events, downloads


def test_lifecycle_reuses_session_and_retrieves_inventory_before_stop(tmp_path, monkeypatch):
    cfg, calls, events, downloads = _mock_lifecycle(tmp_path, monkeypatch)
    result = runner.run_colab_job(cfg)
    assert "stage_a/epoch_01.pt" in result["downloaded"]
    assert not any(c[:2] in (["colab", "new"], ["colab", "ls"]) for c in calls)
    assert [e["event"] for e in events] == ["launch", "complete"]
    assert calls[-1] == ["colab", "stop", "-s", "existing"]


def test_missing_checkpoint_does_not_stop_or_claim_completion(tmp_path, monkeypatch):
    cfg, calls, events, downloads = _mock_lifecycle(tmp_path, monkeypatch, missing=True)
    with pytest.raises(RuntimeError, match="missing expected checkpoints"):
        runner.run_colab_job(cfg)
    assert not any(c[:2] == ["colab", "stop"] for c in calls)
    assert [e["event"] for e in events] == ["launch", "failure"]
    assert json.loads((cfg.stage_dir / "logs/runner_failure.json").read_text())["status"] == "failed"


def test_terminal_inventory_retrieves_and_verifies_every_listed_artifact(tmp_path, monkeypatch):
    contents = {"manifests/render.json": b'{"measured":true}', "qa/sheet.png": b"qa-image"}
    inventory = {rel: hashlib.sha256(data).hexdigest() for rel, data in contents.items()}
    received = []

    def download(session, remote_path, local_path, expected_sha=None):
        rel = remote_path.removeprefix("/content/job/")
        local_path.parent.mkdir(parents=True, exist_ok=True)
        if rel == "DONE.json":
            data = json.dumps({"job_id": "owned", "artifact_manifest": "artifact_checksums.json"}).encode()
        elif rel == "artifact_checksums.json":
            data = json.dumps(inventory).encode()
        else:
            data = contents[rel]
            assert expected_sha == hashlib.sha256(data).hexdigest()
        received.append(rel)
        local_path.write_bytes(data)

    monkeypatch.setattr(runner, "colab_download_verified", download)
    assert runner.retrieve_terminal_inventory("session", "/content/job", tmp_path, "owned") == inventory
    assert received == ["DONE.json", "artifact_checksums.json", *inventory]
    with pytest.raises(RuntimeError, match="another job"):
        runner.retrieve_terminal_inventory("session", "/content/job", tmp_path, "foreign")
    inventory["../../escape"] = "0" * 64
    with pytest.raises(ValueError, match="escaped"):
        runner.retrieve_terminal_inventory("session", "/content/job", tmp_path, "owned")


def test_configured_cli_preflight_never_contacts_colab(tmp_path, monkeypatch):
    config = tmp_path / "job.json"
    values = {
        "stage": "shared", "session": "shared-a100", "stage_dir": "run", "source_ckpt": "source.pt",
        "ckpt_subdirs": ["stage_a", "stage_b"], "remote_entrypoint": "-m src.recognition.pipeline",
        "remote_args": ["pipeline", "--config", "payload/recipe.json", "--base-dir", "."],
    }
    config.write_text(json.dumps(values), encoding="utf-8")
    cfg = runner.load_job_config(config)
    assert cfg.stage_dir == tmp_path / "run"
    assert cfg.source_ckpt == tmp_path / "source.pt"
    assert cfg.ckpt_subdirs == ("stage_a", "stage_b")
    monkeypatch.setattr(runner, "_run_cmd", lambda *a, **k: pytest.fail("Local preflight contacted Colab"))
    monkeypatch.setattr(runner, "run_colab_job", lambda *a, **k: pytest.fail("Local preflight launched training"))
    monkeypatch.setattr(runner, "make_bundle_tar", lambda *a, **k: {})
    monkeypatch.setattr(runner, "validate_bundle_imports", lambda *a, **k: {"cli_import_passed": True})
    assert runner.main(["--config", str(config), "--bundle-preflight-only"]) == 0
    values["ckpt_subdirs"] = "stage_a"
    config.write_text(json.dumps(values), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON array"):
        runner.load_job_config(config)


def test_delayed_503_allocation_retry_honors_retry_after_and_persists_state(tmp_path: Path, monkeypatch):
    cfg = runner.ColabJobConfig(
        stage="retry_test",
        session="sel_a100",
        stage_dir=tmp_path,
        source_ckpt=tmp_path / "src.pt",
        ckpt_subdirs=("short_recovery",),
        gpu="A100",
        allocation_retry_delays_s=(900, 1800),
    )
    sleeps: list[int] = []
    now = [1000.0]

    def fake_sleep(s: int):
        sleeps.append(s)
        now[0] += s

    calls = [0]

    def fake_run_cmd(cmd, check=True, timeout=300):
        calls[0] += 1
        if calls[0] == 1:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="503 Service Unavailable\nRetry-After: 2100")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="503 Service Unavailable")

    monkeypatch.setattr(runner, "list_colab_sessions", lambda: set())
    monkeypatch.setattr(runner, "_run_cmd", fake_run_cmd)

    with pytest.raises(RuntimeError, match="exhausted 2 delayed retry"):
        runner.allocate_colab_session_with_retries(cfg, "job_123", sleep_fn=fake_sleep, now_fn=lambda: now[0])

    assert sleeps == [900, 2100]  # honored Retry-After=2100 > planned 1800!
    st = json.loads((tmp_path / "allocation_retry_state.json").read_text(encoding="utf-8"))
    assert st["status"] == "exhausted_503"
    assert len(st["attempts"]) == 2


def test_delayed_allocation_reuses_ambiguous_existing_session_without_duplicate(tmp_path: Path, monkeypatch):
    cfg = runner.ColabJobConfig(
        stage="ambig_test",
        session="sel_a100",
        stage_dir=tmp_path,
        source_ckpt=tmp_path / "src.pt",
        ckpt_subdirs=("short_recovery",),
        gpu="A100",
        allocation_retry_delays_s=(900, 1800),
    )
    seq = [set(), {"sel_a100"}]
    monkeypatch.setattr(runner, "list_colab_sessions", lambda: seq.pop(0))
    monkeypatch.setattr(
        runner,
        "_run_cmd",
        lambda cmd, check=True, timeout=300: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="503 Service Unavailable"),
    )
    st = runner.allocate_colab_session_with_retries(cfg, "job_ambig", sleep_fn=lambda s: None, now_fn=lambda: 1000.0)
    assert st["status"] == "allocated_after_ambiguous_cli"
    assert len(st["attempts"]) == 1

