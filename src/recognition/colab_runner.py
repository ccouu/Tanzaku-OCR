"""Reusable Colab A100 remote lifecycle manager (zero-LLM-polling, chunked upload, job-id ownership, SHA-256 sync, herdr alerts)."""
from __future__ import annotations

from dataclasses import dataclass, field
import argparse
import json
import hashlib
import io
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid

from src.common.paths import resolve_path
from src.recognition.checkpointing import sha256_file
from src.notifications.agy_herdr_notifier import AgyHerdrNotifier


@dataclass
class ColabJobConfig:
    stage: str
    session: str
    stage_dir: Path
    source_ckpt: Path
    ckpt_subdirs: tuple[str, ...]
    remote_entrypoint: str = "-m src.recognition.trainer_v2"
    remote_args: list[str] = field(default_factory=list)
    gpu: str = "A100"
    poll_interval_s: int = 45
    stall_timeout_s: int = 600
    chunk_size_bytes: int = 20 * 1024 * 1024
    herdr_targets: tuple[str, ...] | None = None
    job_id: str | None = None
    bundle_dirs: tuple[str, ...] = ("code", "payload", "images")
    expected_checkpoints: tuple[str, ...] = ()
    extra_downloads: tuple[str, ...] = ()
    stop_on_done: bool = True
    notification_session: str | None = None
    verify_bundle_before_launch: bool = True
    allocation_retry_delays_s: tuple[int, ...] = ()
    reuse_existing_bundle: bool = False


def discover_agy_panes() -> list[str]:
    """Compatibility helper: one verified workspace AGY, never a caller-pane fallback."""
    root = Path(__file__).resolve().parents[2]
    notifier = AgyHerdrNotifier(root, root / "outputs/recognition/notifications/colab_outbox.json")
    _, pane, _ = notifier.resolve_agy_target()
    return [pane] if pane else []


def notify_herdr(
    msg: str, targets: tuple[str, ...] | None = None, *,
    job_id: str = "legacy_colab", stage: str = "colab", event: str | None = None,
    outbox_path: Path | None = None, session: str | None = None,
) -> dict:
    """Submit to session-discovered AGY with durable delivery status, not pane text."""
    root = Path(__file__).resolve().parents[2]
    notifier = AgyHerdrNotifier(
        root, outbox_path or root / "outputs/recognition/notifications/colab_outbox.json",
        preferred_session=session,
    )
    if targets is not None:
        _, pane, reason = notifier.resolve_agy_target()
        if pane is None or tuple(targets) != (pane,):
            raise ValueError(f"Explicit notification target is not the verified AGY: {reason}")
    return notifier.notify(
        job_id=job_id, stage=stage,
        event=event or hashlib.sha256(msg.encode("utf-8")).hexdigest()[:20], message=msg,
    )


def _run_cmd(cmd: list[str], check: bool = True, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


def colab_exec_file(session: str, inline_py: str, work_dir: Path, retries: int = 5, timeout: int = 120) -> str:
    work_dir.mkdir(parents=True, exist_ok=True)
    tmp_py = work_dir / f"_exec_{os.getpid()}_{uuid.uuid4().hex[:8]}.py"
    tmp_py.write_text(inline_py, encoding="utf-8", newline="\n")
    last_err = None
    for attempt in range(retries):
        try:
            cp = _run_cmd(
                ["colab", "exec", "-s", session, "-f", str(tmp_py), "--timeout", str(float(timeout))],
                check=True,
                timeout=timeout + 30,
            )
            return cp.stdout
        except Exception as exc:
            last_err = exc
            time.sleep(min(30, 5 * (attempt + 1)))
    raise RuntimeError(f"colab exec failed on {session} after {retries} attempts: {last_err}")


def upload_chunked(
    session: str,
    local_file: Path,
    remote_file: str,
    work_dir: Path,
    chunk_size: int = 20 * 1024 * 1024,
) -> None:
    local_file = Path(local_file).resolve()
    work_dir = Path(work_dir).resolve()
    if not local_file.is_file() or not remote_file.startswith("/content/") or ".." in Path(remote_file).parts:
        raise ValueError("Upload requires a regular local file and an owned /content destination")
    part_dir = (work_dir / f"{local_file.name}_parts_{uuid.uuid4().hex[:8]}").resolve()
    if not part_dir.is_relative_to(work_dir):
        raise ValueError("Upload scratch directory escaped work directory")
    if not 1 <= chunk_size <= 20 * 1024 * 1024:
        raise ValueError("Upload chunk size must be between 1 byte and 20 MiB")
    part_dir.mkdir(parents=True, exist_ok=True)
    part_names: list[str] = []
    with local_file.open("rb") as f:
        idx = 0
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            pname = f"{local_file.name}.part{idx:02d}"
            ppath = part_dir / pname
            ppath.write_bytes(buf)
            remote_part = f"{remote_file}.part{idx:02d}"
            part_names.append(remote_part)
            last_err = None
            for attempt in range(4):
                try:
                    _run_cmd(["colab", "upload", "-s", session, str(ppath), remote_part], check=True, timeout=300)
                    break
                except Exception as exc:
                    last_err = exc
                    time.sleep(5 * (attempt + 1))
            else:
                raise RuntimeError(f"Chunk upload failed for {remote_part}: {last_err}")
            idx += 1
    reasm_py = (
        "import hashlib, pathlib\n"
        f"dst = pathlib.Path({remote_file!r})\n"
        "dst.parent.mkdir(parents=True, exist_ok=True)\n"
        f"parts = {part_names!r}\n"
        "tmp = dst.with_name(dst.name + '.assembling')\n"
        "with tmp.open('wb') as out:\n"
        "    for pn in parts:\n"
        "        p = pathlib.Path(pn)\n"
        "        out.write(p.read_bytes())\n"
        f"assert hashlib.sha256(tmp.read_bytes()).hexdigest() == {sha256_file(local_file)!r}, 'Assembled upload SHA mismatch'\n"
        "tmp.replace(dst)\n"
        "for pn in parts: pathlib.Path(pn).unlink()\n"
    )
    colab_exec_file(session, reasm_py, work_dir, timeout=180)
    shutil.rmtree(part_dir, ignore_errors=True)


def colab_download_verified(
    session: str,
    remote_path: str,
    local_path: Path,
    expected_sha: str | None = None,
    retries: int = 4,
) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if local_path.exists() and expected_sha and sha256_file(local_path) == expected_sha:
        return
    tmp = local_path.with_suffix(local_path.suffix + ".part")
    last_err = None
    for attempt in range(retries):
        try:
            if tmp.exists():
                tmp.unlink()
            _run_cmd(["colab", "download", "-s", session, remote_path, str(tmp)], check=True, timeout=600)
            if expected_sha:
                got = sha256_file(tmp)
                if got != expected_sha:
                    raise RuntimeError(f"SHA mismatch for {remote_path}: expected {expected_sha}, got {got}")
            tmp.replace(local_path)
            return
        except Exception as exc:
            last_err = exc
            time.sleep(min(30, 5 * (attempt + 1)))
    raise RuntimeError(f"Failed downloading {remote_path} from {session}: {last_err}")


def make_bundle_tar(
    stage_dir: Path,
    source_ckpt: Path,
    bundle_path: Path,
    include_src_recognition: bool = True,
    bundle_dirs: tuple[str, ...] = ("code", "payload", "images"),
) -> dict:
    """Package shared source dependencies and a content-hashed inventory.

    No experiment history, environments, credentials, symlinks or implicit source
    overrides. `source_ckpt.pt` always refers to the explicitly supplied parent.
    """
    stage_dir = Path(stage_dir).resolve()
    source_ckpt = Path(source_ckpt).resolve()
    if not source_ckpt.is_file():
        raise FileNotFoundError(source_ckpt)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}

    def add_file(path: Path, arcname: str) -> None:
        if path.is_symlink():
            raise ValueError(f"Symlink cannot enter training bundle: {arcname}")
        parts = Path(arcname).parts
        if Path(arcname).is_absolute() or ".." in parts:
            raise ValueError(f"Unsafe bundle member: {arcname}")
        if arcname == "bundle_inventory.json":
            raise ValueError("bundle_inventory.json is reserved for the generated inventory")
        if any(x.startswith(".env") or x in {".aws", ".git", ".venv"} for x in parts):
            raise ValueError(f"Credential/environment path cannot enter bundle: {arcname}")
        if path.suffix.lower() in {".pem", ".key", ".p12", ".pfx"}:
            raise ValueError(f"Credential path cannot enter bundle: {arcname}")
        if arcname in files and sha256_file(files[arcname]) != sha256_file(path):
            raise ValueError(f"Conflicting bundle member: {arcname}")
        files[arcname] = path

    for sub in bundle_dirs:
        src = (stage_dir / sub).resolve()
        if not src.is_relative_to(stage_dir):
            raise ValueError(f"Bundle input escaped stage directory: {sub}")
        if not src.exists():
            continue
        for p in sorted(src.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix in {".pyc", ".nbc", ".nbi"}:
                continue
            add_file(p, (Path(sub) / p.relative_to(src)).as_posix())
    if include_src_recognition:
        # Shared rendering/training may import sibling src packages. Bundle the
        # actual Python dependency tree, not only recognition's former helpers.
        source_root = Path(__file__).resolve().parents[1]
        for p in sorted(source_root.rglob("*.py")):
            if "__pycache__" not in p.parts:
                add_file(p, (Path("src") / p.relative_to(source_root)).as_posix())
    add_file(source_ckpt, "payload/source_ckpt.pt")
    inventory = {n: {"sha256": sha256_file(p), "bytes": p.stat().st_size} for n, p in sorted(files.items())}
    inventory_bytes = json.dumps({"schema_version": 1, "files": inventory}, sort_keys=True).encode("utf-8")
    with tarfile.open(bundle_path, "w:gz") as tf:
        for name, path in sorted(files.items()):
            tf.add(path, arcname=name, recursive=False)
        info = tarfile.TarInfo("bundle_inventory.json")
        info.size = len(inventory_bytes)
        tf.addfile(info, io.BytesIO(inventory_bytes))
    return {"schema_version": 1, "files": inventory}


def validate_bundle_imports(bundle_path: Path, entrypoint: str = "-m src.recognition.trainer_v2") -> dict:
    """Run the exact unpacked CLI's --help without repository cwd/PYTHONPATH fallback."""
    with tempfile.TemporaryDirectory(prefix="recognition_bundle_", dir=Path(bundle_path).parent) as temp:
        root = Path(temp).resolve()
        with tarfile.open(bundle_path, "r:gz") as tf:
            tf.extractall(root, filter="data")
        inventory = json.loads((root / "bundle_inventory.json").read_text(encoding="utf-8"))
        for name, meta in inventory["files"].items():
            path = (root / name).resolve()
            if not path.is_relative_to(root) or not path.is_file() or sha256_file(path) != meta["sha256"]:
                raise ValueError(f"Unpacked bundle inventory mismatch: {name}")
        parts = shlex.split(entrypoint)
        if not parts:
            raise ValueError("Missing bundle entrypoint")
        module = parts[1] if parts[0] == "-m" and len(parts) == 2 else None
        if module is None and len(parts) != 1:
            raise ValueError("Entrypoint must be '-m module.name' or a relative script")
        if module is None and not (root / parts[0]).resolve().is_relative_to(root):
            raise ValueError("Entrypoint script escaped unpacked bundle")
        script = (
            "import pathlib, runpy, sys\n"
            f"root=pathlib.Path({str(root)!r})\n"
            "sys.path.insert(0,str(root))\n"
            "sys.argv=['bundle-smoke','--help']\n"
            "try:\n"
            + (f"    runpy.run_module({module!r},run_name='__main__')\n" if module else
               f"    runpy.run_path(str(root / {parts[0]!r}),run_name='__main__')\n")
            + "except SystemExit as exc:\n"
            "    if exc.code not in (None,0): raise\n"
            "for name,mod in tuple(sys.modules.items()):\n"
            "    if (name=='src' or name.startswith('src.')) and getattr(mod,'__file__',None):\n"
            "        assert pathlib.Path(mod.__file__).resolve().is_relative_to(root), 'Repository import leaked: '+name\n"
        )
        cp = subprocess.run([sys.executable, "-I", "-c", script], cwd=root, capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=90)
        if cp.returncode:
            raise RuntimeError(f"Exact-bundle CLI/import preflight failed before GPU allocation:\n{cp.stderr[-6000:]}")
        return {"files_verified": len(inventory["files"]), "entrypoint": entrypoint, "cli_import_passed": True}


def build_probe_script(remote_root: str, job_id: str, ckpt_subdirs: list[str]) -> str:
    """Build remote probe script that verifies job_id ownership on DONE.json and exact PID liveness."""
    return (
        "import json, os, pathlib, re\n"
        f"root = pathlib.Path({remote_root!r})\n"
        f"job_id = {job_id!r}\n"
        "log = root / 'remote.log'\n"
        "txt = log.read_text(encoding='utf-8', errors='replace') if log.exists() else ''\n"
        "pid_file = root / f'job_{job_id}.pid'\n"
        "pid = pid_file.read_text().strip() if pid_file.exists() else ''\n"
        "alive = False\n"
        "if pid.isdigit():\n"
        "    try:\n"
        "        os.kill(int(pid), 0)\n"
        "        st_p = pathlib.Path(f'/proc/{pid}/status')\n"
        "        if st_p.exists():\n"
        "            st_txt = st_p.read_text(encoding='utf-8', errors='replace')\n"
        "            is_zombie = any(l.startswith('State:') and 'Z' in l for l in st_txt.splitlines())\n"
        "            alive = not is_zombie\n"
        "        else:\n"
        "            alive = False\n"
        "    except OSError:\n"
        "        alive = False\n"
        "done_path = root / 'DONE.json'\n"
        "done_owned = False\n"
        "done_payload = None\n"
        "if done_path.exists():\n"
        "    try:\n"
        "        done_payload = json.loads(done_path.read_text(encoding='utf-8'))\n"
        "        done_owned = (done_payload.get('job_id') == job_id)\n"
        "    except Exception:\n"
        "        done_owned = False\n"
        "cksums = {}\n"
        f"for sub in {list(ckpt_subdirs)!r}:\n"
        "    p = root / 'checkpoints' / sub / 'checksums.json'\n"
        "    if p.exists():\n"
        "        try:\n"
        "            cksums[sub] = json.loads(p.read_text(encoding='utf-8'))\n"
        "        except Exception:\n"
        "            pass\n"
        "print(json.dumps({\n"
        "    'log_size': len(txt),\n"
        "    'tail': txt.splitlines()[-15:],\n"
        "    'alive': alive,\n"
        "    'pid': pid,\n"
        "    'done': done_owned,\n"
        "    'optimizer_step_seen': bool(re.search(r'\"step\"\\s*:\\s*1(?:\\D|$)|STEP1_LIVE', txt)),\n"
        "    'checksums': cksums,\n"
        "}))\n"
    )


def list_colab_sessions() -> set[str]:
    """Parse runtime inventory, never `colab ls` or substring-match session names."""
    cp = _run_cmd(["colab", "sessions"], check=False, timeout=30)
    output = (cp.stdout or "") + "\n" + (cp.stderr or "")
    if cp.returncode and "no active sessions" not in output.lower():
        raise RuntimeError(f"Colab session inventory failed: {output[-2000:]}")
    return {m.group(1) for m in re.finditer(r"^\s*\[([^\]\s]+)\]", output, re.MULTILINE) if m.group(1) != "colab"}


def prepare_remote_job_script(remote_root: str, job_id: str) -> str:
    """Claim a new job root; never delete another job's markers, log or process."""
    return (
        "import json, os, pathlib\n"
        f"root=pathlib.Path({remote_root!r})\n"
        "root.mkdir(parents=True,exist_ok=True)\n"
        "for other in root.parent.glob('*/RUN_OWNER.json'):\n"
        "    if other.parent==root: continue\n"
        "    try:\n"
        "        old=json.loads(other.read_text())\n"
        "        p=other.parent/('job_'+old['job_id']+'.pid')\n"
        "        pid=int(p.read_text()) if p.exists() else 0\n"
        "        if pid>0:\n"
        "            st=pathlib.Path('/proc')/str(pid)/'status'\n"
        "            if st.exists() and not any(l.startswith('State:') and 'Z' in l for l in st.read_text().splitlines()):\n"
        "                raise RuntimeError('Another owned training job is active in this session: '+old['job_id'])\n"
        "    except (ValueError,KeyError,OSError): pass\n"
        "owner=root/'RUN_OWNER.json'\n"
        "if owner.exists(): raise RuntimeError('Remote job root already owned; use a new job ID or explicit checkpoint resume')\n"
        "if (root/'DONE.json').exists() or list(root.glob('job_*.pid')):\n"
        "    raise RuntimeError('Remote root has unowned legacy job markers; refusing to overwrite')\n"
        "with owner.open('x',encoding='utf-8') as f:\n"
        f"    json.dump({{'job_id': {job_id!r}}},f)\n"
    )


def _download_destination(stage_dir: Path, relative_path: str) -> Path:
    root = (stage_dir / "downloads").resolve()
    target = (root / relative_path).resolve()
    if not relative_path or not target.is_relative_to(root) or target == root:
        raise ValueError(f"Artifact destination escaped download directory: {relative_path!r}")
    return target


def retrieve_terminal_inventory(session: str, remote_root: str, stage_dir: Path, job_id: str) -> dict[str, str]:
    """Retrieve every output named by the final, owned completion manifest.

    New pipelines publish the checksum inventory before DONE.json. Legacy jobs
    without artifact_manifest retain the explicit extra_downloads contract.
    """
    done_path = stage_dir / "logs" / "DONE.json"
    colab_download_verified(session, f"{remote_root}/DONE.json", done_path)
    done = json.loads(done_path.read_text(encoding="utf-8"))
    if done.get("job_id") != job_id:
        raise RuntimeError("Downloaded DONE.json belongs to another job")
    manifest_name = done.get("artifact_manifest")
    if not manifest_name:
        return {}
    local_manifest = _download_destination(stage_dir, manifest_name)
    colab_download_verified(session, f"{remote_root}/{manifest_name}", local_manifest)
    inventory = json.loads(local_manifest.read_text(encoding="utf-8"))
    if not isinstance(inventory, dict) or not inventory:
        raise ValueError("Terminal artifact checksum inventory must be a nonempty path-to-SHA map")
    retrieved = {}
    for rel, expected_sha in inventory.items():
        destination = _download_destination(stage_dir, rel)
        if not isinstance(expected_sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha):
            raise ValueError(f"Invalid terminal artifact SHA: {rel}")
        colab_download_verified(session, f"{remote_root}/{rel}", destination, expected_sha=expected_sha)
        retrieved[rel] = expected_sha
    return retrieved


def run_colab_job(cfg: ColabJobConfig) -> dict:
    """Run one owned job and persist failure notification without a pane fallback."""
    job_id = cfg.job_id or f"{cfg.stage}_{int(time.time())}_{uuid.uuid4().hex[:8]}"
    for value in (cfg.stage, job_id, cfg.session):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
            raise ValueError(f"Unsafe stage/job/session identifier: {value!r}")
    cfg.stage_dir = Path(cfg.stage_dir).resolve()
    cfg.source_ckpt = Path(cfg.source_ckpt).resolve()
    try:
        return _run_colab_job(cfg, job_id)
    except Exception as exc:
        failure = {"job_id": job_id, "stage": cfg.stage, "status": "failed", "error": str(exc)}
        failure_path = cfg.stage_dir / "logs" / "runner_failure.json"
        failure_path.parent.mkdir(parents=True, exist_ok=True)
        failure_path.write_text(json.dumps(failure, indent=2) + "\n", encoding="utf-8")
        try:
            notify_herdr(
                f"{cfg.stage.upper()}_ALERT: job_id={job_id}; {exc}", cfg.herdr_targets,
                job_id=job_id, stage=cfg.stage, event="failure",
                outbox_path=cfg.stage_dir / "notifications/outbox.json", session=cfg.notification_session,
            )
        except Exception as delivery_error:
            failure["notification_error"] = str(delivery_error)
            failure_path.write_text(json.dumps(failure, indent=2) + "\n", encoding="utf-8")
        raise


def _parse_retry_after_s(output: str) -> int | None:
    """Extract numeric Retry-After header seconds from CLI/HTTP output if present."""
    m = re.search(r"retry[-_]after\s*[:=]\s*(\d+)", output or "", re.IGNORECASE)
    return int(m.group(1)) if m else None


def _is_transient_503(output: str) -> bool:
    low = (output or "").lower()
    return ("503" in low) or ("service unavailable" in low)


def _write_retry_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def allocate_colab_session_with_retries(
    cfg: ColabJobConfig,
    job_id: str,
    *,
    sleep_fn=time.sleep,
    now_fn=time.time,
) -> dict:
    """Allocate a Colab session of the exact requested GPU class with bounded delayed 503 retries.

    Before every attempt, inspects `colab sessions` so ambiguous prior allocations never create
    duplicate runtimes. Persists deadlines/attempts atomically to `allocation_retry_state.json`.
    """
    from datetime import datetime, timezone

    state_path = cfg.stage_dir / "allocation_retry_state.json"
    delays = tuple(int(d) for d in cfg.allocation_retry_delays_s)
    # If delays=(900, 1800), wait 900s -> attempt 1; if 503 wait 1800s -> attempt 2; else exhaust.
    # If delays=(), attempt once immediately (backwards-compatible default).
    schedule = list(delays) if delays else [0]
    state: dict = {
        "job_id": job_id,
        "stage": cfg.stage,
        "session": cfg.session,
        "gpu": cfg.gpu,
        "runner_pid": os.getpid(),
        "planned_delays_s": list(schedule),
        "max_attempts": len(schedule),
        "status": "initialized",
        "next_attempt_at_utc": None,
        "attempts": [],
    }
    _write_retry_state(state_path, state)

    pending_extra_delay = 0
    for idx, base_delay in enumerate(schedule, start=1):
        wait_s = max(base_delay, pending_extra_delay)
        pending_extra_delay = 0
        if wait_s > 0:
            deadline_ts = now_fn() + wait_s
            state["status"] = "waiting"
            state["next_attempt_index"] = idx
            state["next_wait_s"] = wait_s
            state["next_attempt_at_utc"] = datetime.fromtimestamp(deadline_ts, tz=timezone.utc).isoformat()
            _write_retry_state(state_path, state)
            sleep_fn(wait_s)

        state["status"] = "checking_sessions"
        state["next_attempt_at_utc"] = None
        _write_retry_state(state_path, state)

        existing = list_colab_sessions()
        if cfg.session in existing:
            state["status"] = "reused_existing_session"
            state["attempts"].append(
                {
                    "attempt": idx,
                    "at_utc": datetime.fromtimestamp(now_fn(), tz=timezone.utc).isoformat(),
                    "action": "reuse_existing_session",
                    "sessions_seen": sorted(existing),
                }
            )
            _write_retry_state(state_path, state)
            return state

        state["status"] = "attempting_allocation"
        _write_retry_state(state_path, state)
        is_cpu = cfg.gpu.strip().upper() in ("", "CPU", "NONE")
        alloc_cmd = ["colab", "new", "-s", cfg.session] if is_cpu else ["colab", "new", "--gpu", cfg.gpu, "-s", cfg.session]
        cp = _run_cmd(alloc_cmd, check=False, timeout=300)
        combined = ((cp.stdout or "") + "\n" + (cp.stderr or "")).strip()
        attempt_rec = {
            "attempt": idx,
            "at_utc": datetime.fromtimestamp(now_fn(), tz=timezone.utc).isoformat(),
            "returncode": cp.returncode,
            "is_503": _is_transient_503(combined),
            "retry_after_s": _parse_retry_after_s(combined),
            "output_tail": combined[-1000:],
        }
        state["attempts"].append(attempt_rec)

        if cp.returncode == 0:
            state["status"] = "allocated"
            _write_retry_state(state_path, state)
            return state

        # Re-check colab sessions after nonzero exit in case allocation succeeded ambiguously!
        after_sessions = list_colab_sessions()
        if cfg.session in after_sessions:
            attempt_rec["ambiguous_allocation_detected"] = True
            state["status"] = "allocated_after_ambiguous_cli"
            _write_retry_state(state_path, state)
            return state

        if not attempt_rec["is_503"]:
            state["status"] = "failed_non_503"
            _write_retry_state(state_path, state)
            raise RuntimeError(f"colab new --gpu {cfg.gpu} -s {cfg.session} failed (rc={cp.returncode}): {combined[-600:]}")

        if idx < len(schedule):
            pending_extra_delay = attempt_rec["retry_after_s"] or 0
            continue

        state["status"] = "exhausted_503"
        _write_retry_state(state_path, state)
        raise RuntimeError(
            f"Colab {cfg.gpu} allocation exhausted {len(schedule)} delayed retry attempt(s) with HTTP 503 Service Unavailable "
            f"(state={state_path})."
        )
    return state


def _run_colab_job(cfg: ColabJobConfig, job_id: str) -> dict:
    """Reuse healthy runtimes with a fresh job root; resume via an explicit checkpoint."""
    remote_root = f"/content/{cfg.stage}_{job_id}_run"
    tmp_exec_dir = cfg.stage_dir / "chunks"
    bundle_path = cfg.stage_dir / "chunks" / f"{cfg.stage}_bundle.tar.gz"
    preflight_path = cfg.stage_dir / "bundle_preflight.json"
    if not (cfg.reuse_existing_bundle and bundle_path.is_file() and preflight_path.is_file()):
        make_bundle_tar(cfg.stage_dir, cfg.source_ckpt, bundle_path, bundle_dirs=cfg.bundle_dirs)
        if cfg.verify_bundle_before_launch:
            preflight = validate_bundle_imports(bundle_path, cfg.remote_entrypoint)
            preflight_path.write_text(json.dumps(preflight, indent=2) + "\n", encoding="utf-8")
    allocate_colab_session_with_retries(cfg, job_id)
    colab_exec_file(cfg.session, prepare_remote_job_script(remote_root, job_id), tmp_exec_dir)
    upload_chunked(cfg.session, bundle_path, f"{remote_root}/{cfg.stage}_bundle.tar.gz", tmp_exec_dir, cfg.chunk_size_bytes)
    colab_exec_file(
        cfg.session,
        f"import tarfile; tf=tarfile.open({remote_root + '/' + cfg.stage + '_bundle.tar.gz'!r}); tf.extractall({remote_root!r}, filter='data'); tf.close()",
        tmp_exec_dir,
    )
    is_cpu = cfg.gpu.strip().upper() in ("", "CPU", "NONE")
    if is_cpu:
        gpu_raw = colab_exec_file(
            cfg.session,
            "import json, os, platform, torch\n"
            "print(json.dumps({'device':'CPU','platform':platform.platform(),'cpu_count':os.cpu_count(),'torch':torch.__version__}))\n",
            tmp_exec_dir,
        )
        gpu_info = json.loads(gpu_raw.strip().splitlines()[-1])
    else:
        gpu_raw = colab_exec_file(
            cfg.session,
            "import json, torch\n"
            "assert torch.cuda.is_available(), 'Remote CUDA unavailable'\n"
            "print(json.dumps({'device':torch.cuda.get_device_name(0),'torch':torch.__version__}))\n",
            tmp_exec_dir,
        )
        gpu_info = json.loads(gpu_raw.strip().splitlines()[-1])
        if cfg.gpu.upper() not in str(gpu_info.get("device", "")).upper():
            raise RuntimeError(f"Requested GPU {cfg.gpu!r}, received {gpu_info}")
    (cfg.stage_dir / "remote_hardware.json").write_text(json.dumps(gpu_info, indent=2) + "\n", encoding="utf-8")

    if cfg.remote_entrypoint.startswith("-m "):
        ep_parts = shlex.split(cfg.remote_entrypoint)
    else:
        ep_parts = [f"{remote_root}/{cfg.remote_entrypoint}"]
    py_cmd = " ".join(
        shlex.quote(x) for x in ["python3", "-u", *ep_parts, *cfg.remote_args, "--job-id", job_id]
    )
    bash_cmd = (
        f"cd {shlex.quote(remote_root)} && "
        f"echo $$ > {shlex.quote(remote_root + f'/job_{job_id}.pid')} && "
        f"exec env PYTHONPATH={shlex.quote(remote_root)} {py_cmd}"
    )
    launch_py = (
        "import subprocess\n"
        f"cmd = {bash_cmd!r} + ' > ' + {remote_root + '/remote.log'!r} + ' 2>&1'\n"
        "subprocess.Popen(['nohup', 'bash', '-lc', cmd], start_new_session=True, stdin=subprocess.DEVNULL)\n"
    )
    colab_exec_file(cfg.session, launch_py, tmp_exec_dir)

    return _monitor_colab_job(cfg, job_id, remote_root, tmp_exec_dir, ack_sent=False)


def attach_colab_job(cfg: ColabJobConfig, job_id: str) -> dict:
    """Re-attach to an already-running owned Colab job without relaunching it."""
    remote_root = f"/content/{cfg.stage}_{job_id}_run"
    tmp_exec_dir = cfg.stage_dir / "chunks" / "_exec_tmp"
    try:
        return _monitor_colab_job(cfg, job_id, remote_root, tmp_exec_dir, ack_sent=True)
    except Exception as exc:
        notify_herdr(
            f"{cfg.stage.upper()}_ALERT: job_id={job_id}; {exc}",
            cfg.herdr_targets,
            job_id=job_id,
            stage=cfg.stage,
            event="failure",
            outbox_path=cfg.stage_dir / "notifications/outbox.json",
            session=cfg.notification_session,
        )
        raise


def _monitor_colab_job(
    cfg: ColabJobConfig,
    job_id: str,
    remote_root: str,
    tmp_exec_dir: Path,
    *,
    ack_sent: bool = False,
) -> dict:
    last_log_size = -1
    last_growth_ts = time.time()
    downloaded: dict[str, str] = {}
    probe_py = build_probe_script(remote_root, job_id, list(cfg.ckpt_subdirs))

    while True:
        time.sleep(cfg.poll_interval_s)
        raw = colab_exec_file(cfg.session, probe_py, tmp_exec_dir)
        state = json.loads(raw.strip().splitlines()[-1])
        (cfg.stage_dir / "logs").mkdir(parents=True, exist_ok=True)
        (cfg.stage_dir / "logs" / "remote_tail.log").write_text("\n".join(state["tail"]) + "\n", encoding="utf-8")

        if state["log_size"] > last_log_size:
            last_log_size = state["log_size"]
            last_growth_ts = time.time()

        tail_joined = "\n".join(state["tail"])
        if not ack_sent and (state.get("optimizer_step_seen") or (not cfg.ckpt_subdirs and state["log_size"] > 0)) and state["alive"]:
            pid_str = state["pid"] or "?"
            notify_herdr(
                f"{cfg.stage.upper()}_STAGE_ACK: {cfg.stage} (job_id={job_id}) running on {cfg.session}, PID={pid_str}.",
                cfg.herdr_targets, job_id=job_id, stage=cfg.stage, event="launch",
                outbox_path=cfg.stage_dir / "notifications/outbox.json", session=cfg.notification_session,
            )
            ack_sent = True

        for sub, files_map in state["checksums"].items():
            for fname, fsha in files_map.items():
                key = f"{sub}/{fname}"
                if downloaded.get(key) == fsha:
                    continue
                if not re.fullmatch(r"[0-9a-fA-F]{64}", fsha):
                    raise ValueError(f"Invalid artifact SHA for {key}")
                local_dst = _download_destination(cfg.stage_dir, key)
                if local_dst.is_file() and sha256_file(local_dst) == fsha:
                    downloaded[key] = fsha
                    continue
                try:
                    colab_download_verified(
                        cfg.session,
                        f"{remote_root}/checkpoints/{sub}/{fname}",
                        local_dst,
                        expected_sha=fsha,
                    )
                    downloaded[key] = fsha
                except RuntimeError as exc:
                    if not state["done"] and "SHA mismatch" in str(exc):
                        # Mutable alias (e.g. last.pt/best.pt) rotated mid-download while training is live;
                        # retry cleanly on next poll with the refreshed checksums.json.
                        continue
                    raise

        if state["done"]:
            if cfg.expected_checkpoints:
                missing = [k for k in cfg.expected_checkpoints if k not in downloaded]
                if missing:
                    raise RuntimeError(f"{cfg.stage} DONE.json found but missing expected checkpoints: {missing}")
            terminal_artifacts = retrieve_terminal_inventory(cfg.session, remote_root, cfg.stage_dir, job_id)
            colab_download_verified(cfg.session, f"{remote_root}/remote.log", cfg.stage_dir / "logs" / "remote.log")
            for sub in cfg.ckpt_subdirs:
                for meta in ("checksums.json", "train_audit.json"):
                    colab_download_verified(
                        cfg.session,
                        f"{remote_root}/checkpoints/{sub}/{meta}",
                        _download_destination(cfg.stage_dir, f"{sub}/{meta}"),
                    )
            for rel in cfg.extra_downloads:
                colab_download_verified(
                    cfg.session,
                    f"{remote_root}/{rel}",
                    _download_destination(cfg.stage_dir, rel),
                )
            break

        if not state["alive"] and not state["done"]:
            raise RuntimeError(f"{cfg.stage} (job_id={job_id}) died without owned DONE.json! Tail:\n{tail_joined}")
        if time.time() - last_growth_ts > cfg.stall_timeout_s:
            raise RuntimeError(f"{cfg.stage} (job_id={job_id}) stalled for >{cfg.stall_timeout_s}s! Tail:\n{tail_joined}")

    if cfg.stop_on_done:
        _run_cmd(["colab", "stop", "-s", cfg.session], check=True, timeout=120)
    notify_herdr(
        f"{cfg.stage.upper()}_COMPLETE: job_id={job_id}; verified {len(downloaded)} artifacts; stage_dir={cfg.stage_dir}",
        cfg.herdr_targets, job_id=job_id, stage=cfg.stage, event="complete",
        outbox_path=cfg.stage_dir / "notifications/outbox.json", session=cfg.notification_session,
    )
    return {"job_id": job_id, "downloaded": downloaded,
            "terminal_artifacts": terminal_artifacts, "session_stop_requested": cfg.stop_on_done}


def load_job_config(path: Path) -> ColabJobConfig:
    """Load a reusable launcher configuration; local paths are config-relative."""
    path = resolve_path(path).resolve()
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError("Colab job configuration must be a JSON object")
    for key in ("stage_dir", "source_ckpt"):
        value = Path(values[key])
        values[key] = resolve_path(value if value.is_absolute() else path.parent / value).resolve()
    for key in ("ckpt_subdirs", "bundle_dirs", "expected_checkpoints", "extra_downloads", "herdr_targets"):
        if key in values and values[key] is not None:
            if not isinstance(values[key], list) or not all(isinstance(v, str) for v in values[key]):
                raise ValueError(f"{key} must be a JSON array of strings")
            values[key] = tuple(values[key])
    if "remote_args" in values and (
        not isinstance(values["remote_args"], list)
        or not all(isinstance(v, str) for v in values["remote_args"])
    ):
        raise ValueError("remote_args must be a JSON array of strings")
    if "allocation_retry_delays_s" in values and values["allocation_retry_delays_s"] is not None:
        if not isinstance(values["allocation_retry_delays_s"], list) or not all(
            isinstance(v, int) and v >= 0 for v in values["allocation_retry_delays_s"]
        ):
            raise ValueError("allocation_retry_delays_s must be a JSON array of non-negative integers")
        values["allocation_retry_delays_s"] = tuple(values["allocation_retry_delays_s"])
    return ColabJobConfig(**values)


def main(argv: list[str] | None = None) -> int:
    """Launch configured shared jobs without writing another orchestrator script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="ColabJobConfig JSON; local paths are config-relative")
    parser.add_argument("--bundle-preflight-only", action="store_true", help="Build/import-check locally; never contact Colab")
    parser.add_argument("--attach-job-id", default=None, help="Re-attach to an already-running owned remote job ID")
    args = parser.parse_args(argv)
    cfg = load_job_config(args.config)
    if args.bundle_preflight_only:
        bundle = cfg.stage_dir / "chunks" / f"{cfg.stage}_bundle.tar.gz"
        make_bundle_tar(cfg.stage_dir, cfg.source_ckpt, bundle, bundle_dirs=cfg.bundle_dirs)
        result = validate_bundle_imports(bundle, cfg.remote_entrypoint)
    elif args.attach_job_id:
        result = attach_colab_job(cfg, args.attach_job_id)
    else:
        result = run_colab_job(cfg)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
