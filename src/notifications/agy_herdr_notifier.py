"""Session-scoped AGY-only Herdr notification helper with persistent outbox & deduplication.

Strictly follows `.agents/skills/colab-remote-training/SKILL.md` Section 2.5:
- Discovers running named Herdr sessions via `herdr session list`
- For each running session (or pinned originating session), runs
  `herdr --session <name> agent list` and parses `result.agents`
- Selects ONLY the single live entry where `agent == "agy"` and normalized `cwd`
  matches the experiment workspace (never hardcodes a pane, never falls back to
  Codex or unvalidated `HERDR_PANE_ID`, never broadcasts on ambiguous matches)
- Re-resolves AGY's current `pane_id` before EVERY send
- Sends with `herdr --session <name> agent prompt <pane_id> <msg>` (NO `--wait`)
- Deduplicates by `(job_id, stage, event)` and persists undelivered events to a
  local JSON outbox with bounded retries
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Callable


def _norm_path(p: str) -> str:
    try:
        return os.path.normcase(os.path.normpath(str(Path(p).resolve())))
    except Exception:
        return os.path.normcase(os.path.normpath(str(p)))


def parse_running_sessions(stdout: str) -> list[str]:
    """Parse running session names from `herdr session list` output (table or JSON)."""
    s = (stdout or "").strip()
    if not s:
        return []
    if s.startswith("{") or s.startswith("["):
        try:
            obj = json.loads(s)
            rows = obj.get("result", {}).get("sessions", []) if isinstance(obj, dict) else obj
            return [r["name"] for r in rows if isinstance(r, dict) and r.get("status") == "running" and r.get("name")]
        except Exception:
            pass
    running: list[str] = []
    for line in s.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].lower() != "name" and parts[1].lower() == "running":
            running.append(parts[0])
    return running


class AgyHerdrNotifier:
    def __init__(
        self,
        workspace_root: Path | str,
        outbox_path: Path | str,
        *,
        preferred_session: str | None = None,
        runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
        sleep_fn: Callable[[float], None] = time.sleep,
        log_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.workspace_norm = _norm_path(str(workspace_root))
        self.outbox_path = Path(outbox_path)
        self.preferred_session = preferred_session
        self._runner = runner
        self._sleep = sleep_fn
        self._log = log_fn or (lambda m: None)
        self._state = self._load_outbox()

    def _load_outbox(self) -> dict[str, Any]:
        if self.outbox_path.is_file():
            try:
                return json.loads(self.outbox_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"delivered_keys": {}, "pending": [], "history": []}

    def _save_outbox(self) -> None:
        self.outbox_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.outbox_path.with_suffix(self.outbox_path.suffix + ".tmp")
        tmp.write_text(json.dumps(self._state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.outbox_path)

    def resolve_agy_target(self) -> tuple[str | None, str | None, str]:
        """Re-resolve live (session_name, pane_id) for agent=='agy' matching workspace_norm."""
        try:
            cp = self._runner(["herdr", "session", "list"], check=False, capture_output=True, text=True, timeout=10)
        except Exception as exc:
            return None, None, f"session_list_exception:{exc}"
        if cp.returncode != 0:
            return None, None, f"session_list_rc_{cp.returncode}"

        sessions = parse_running_sessions(cp.stdout or "")
        if not sessions:
            return None, None, "no_running_herdr_sessions"
        if self.preferred_session and self.preferred_session in sessions:
            sessions = [self.preferred_session]

        matches: list[tuple[str, str]] = []
        for sess in sessions:
            try:
                cp_a = self._runner(
                    ["herdr", "--session", sess, "agent", "list"],
                    check=False, capture_output=True, text=True, timeout=10,
                )
            except Exception:
                continue
            if cp_a.returncode != 0 or not (cp_a.stdout or "").strip():
                continue
            try:
                agents = json.loads(cp_a.stdout).get("result", {}).get("agents", [])
            except Exception:
                continue
            for ag in agents:
                if ag.get("agent") != "agy":
                    continue
                pane_id = ag.get("pane_id")
                cwd = ag.get("cwd") or ""
                if not pane_id or not cwd:
                    continue
                if _norm_path(cwd) == self.workspace_norm:
                    matches.append((sess, str(pane_id)))

        if len(matches) == 0:
            return None, None, "no_matching_agy_agent"
        if len(matches) > 1:
            return None, None, f"ambiguous_agy_matches:{matches}"
        sess, pane = matches[0]
        if self.preferred_session is None:
            self.preferred_session = sess
        return sess, pane, "ok"

    def notify(
        self,
        *,
        job_id: str,
        stage: str,
        event: str,
        message: str,
        max_retries: int = 3,
        backoff_sec: float = 2.0,
    ) -> dict[str, Any]:
        dedup_key = f"{job_id}::{stage}::{event}"
        if dedup_key in self._state["delivered_keys"]:
            return {"status": "dedup_skipped", "key": dedup_key}

        last_err = ""
        for attempt in range(1, max_retries + 1):
            sess, pane, reason = self.resolve_agy_target()
            if sess and pane:
                try:
                    cp = self._runner(
                        ["herdr", "--session", sess, "agent", "prompt", pane, message],
                        check=False, capture_output=True, text=True, timeout=15,
                    )
                    if cp.returncode == 0:
                        rec = {
                            "key": dedup_key, "status": "delivered", "session": sess,
                            "pane_id": pane, "attempt": attempt,
                            "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        }
                        self._state["delivered_keys"][dedup_key] = rec
                        self._state["pending"] = [p for p in self._state["pending"] if p.get("key") != dedup_key]
                        self._state["history"].append(rec)
                        self._save_outbox()
                        self._log(f"AGY notify delivered: session={sess} pane={pane} key={dedup_key}")
                        return rec
                    last_err = f"prompt_rc_{cp.returncode}:{(cp.stderr or cp.stdout or '').strip()[:120]}"
                except Exception as exc:
                    last_err = f"prompt_exception:{exc}"
            else:
                last_err = reason
            if attempt < max_retries:
                self._sleep(backoff_sec * attempt)

        # Persist to outbox as undelivered (never silently mark delivered or send to Codex!)
        fail_rec = {
            "key": dedup_key, "status": "pending_undelivered", "error": last_err,
            "job_id": job_id, "stage": stage, "event": event, "message": message,
            "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        self._state["pending"] = [p for p in self._state["pending"] if p.get("key") != dedup_key] + [fail_rec]
        self._state["history"].append({k: v for k, v in fail_rec.items() if k != "message"})
        self._save_outbox()
        self._log(f"AGY notify FAILED (persisted to outbox): key={dedup_key} err={last_err}")
        return fail_rec
