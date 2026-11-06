"""Dispatch backends — where the brain process runs.

``local`` runs it as a child of this process and is the only backend so
far; PBS / Slurm submit the same launch as a job and are configuration on
top of it (AGENT_PLAN §8, §16.4). The seam is ``submit → stream → cancel``:
``execute`` streams every stdout line to a callback that may answer with a
stop reason, enforces the walltime, and terminates the child cleanly
(SIGTERM, a grace period, then SIGKILL)."""

from __future__ import annotations

import os
import queue
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from mdp_agent.brains import Launch

GRACE_S = 30.0


@dataclass
class ExecResult:
    returncode: int | None
    stopped_by: str | None  # None | "walltime" | a reason the callback returned
    elapsed_s: float


class LocalBackend:
    name = "local"

    def execute(
        self,
        launch: Launch,
        *,
        walltime_s: float,
        on_line: Callable[[str, float], str | None],
        stdout_path: Path,
        stderr_path: Path,
        grace_s: float = GRACE_S,
    ) -> ExecResult:
        start = time.monotonic()
        lines: queue.Queue = queue.Queue()
        with open(stdout_path, "a", buffering=1) as out, open(stderr_path, "a") as err:
            # its own session, so a cap kill reaches the training jobs the
            # brain backgrounded, not just the brain
            proc = subprocess.Popen(
                launch.argv, cwd=str(launch.cwd), env=launch.env,
                stdout=subprocess.PIPE, stderr=err, text=True,
                stdin=subprocess.DEVNULL, start_new_session=True,
            )

            def pump():
                assert proc.stdout is not None
                for line in proc.stdout:
                    lines.put(line)
                lines.put(None)

            threading.Thread(target=pump, daemon=True).start()
            stopped_by: str | None = None
            drain_until: float | None = None  # set once the brain has exited
            while True:
                now = time.monotonic()
                if stopped_by is None and now - start >= walltime_s:
                    stopped_by = "walltime"
                    _terminate(proc, grace_s)
                try:
                    item = lines.get(timeout=0.25)
                except queue.Empty:
                    if proc.poll() is None:
                        continue
                    # the brain is gone; a grandchild may still hold the pipe
                    # (a backgrounded train job), so do not wait for EOF —
                    # take what the pump still has, briefly, and stop
                    if drain_until is None:
                        drain_until = now + 2.0
                    elif now >= drain_until:
                        break
                    continue
                if item is None:
                    break
                out.write(item)
                reason = on_line(item, time.monotonic() - start)
                if reason and stopped_by is None:
                    stopped_by = reason
                    _terminate(proc, grace_s)
            proc.wait()
        return ExecResult(proc.returncode, stopped_by, time.monotonic() - start)


def _terminate(proc: subprocess.Popen, grace_s: float) -> None:
    """SIGTERM the brain's whole session, wait, then SIGKILL it."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


BACKENDS = {LocalBackend.name: LocalBackend}
