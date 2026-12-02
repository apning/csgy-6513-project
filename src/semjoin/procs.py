"""Helper programs started by methods (AutoFJ's worker, Java for AU-Join, Mono/containers for Auto-Join), tracked so
that stopping a run (Slurm time limit, scancel, Ctrl-C) also stops them instead of leaving orphans.

Methods start helpers with ``start(cmd, ...)`` (a Popen in its own session, registered) and ``finish(p)``. The runner
calls ``kill_all()`` when it is stopped.
"""
from __future__ import annotations

import os
import signal
import subprocess
import threading
from typing import Any, Callable

_LOCK = threading.RLock()  # re-entrant: kill_all may run in a signal handler while the main thread holds it
_PROCS: dict[int, tuple[subprocess.Popen, Callable[[], None] | None]] = {}
_STOPPED = threading.Event()


def stop() -> None:
    """From now on, helpers are killed as soon as they start (the run is stopping)."""
    _STOPPED.set()


def start(cmd: list[str], on_kill: Callable[[], None] | None = None, **kw: Any) -> subprocess.Popen:
    """Popen in its own session (so its whole process group can be killed), registered until ``finish``.
    on_kill: extra cleanup run when the process is killed (e.g. ``docker kill <container>``)."""
    p = subprocess.Popen(cmd, start_new_session=True, **kw)
    with _LOCK:
        _PROCS[p.pid] = (p, on_kill)
    if _STOPPED.is_set():
        kill(p, on_kill)
    return p


def finish(p: subprocess.Popen) -> None:
    with _LOCK:
        _PROCS.pop(p.pid, None)


def kill(p: subprocess.Popen, on_kill: Callable[[], None] | None = None) -> None:
    """Kill the process group (helpers and their own workers) first, then run on_kill; never raises."""
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    if on_kill is not None:
        try:
            on_kill()
        except Exception:
            pass


def communicate(p: subprocess.Popen, timeout: float | None = None,
                on_kill: Callable[[], None] | None = None) -> tuple[str, str]:
    """``p.communicate`` that kills the helper's group when interrupted by anything but a timeout (stop signal turned
    into an exception, Ctrl-C), then re-raises. TimeoutExpired is re-raised for the caller to handle."""
    try:
        return p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        raise
    except BaseException:
        kill(p, on_kill)
        raise
    finally:
        if p.poll() is not None:
            finish(p)


def kill_all() -> None:
    with _LOCK:
        items = list(_PROCS.values())
        _PROCS.clear()
    for p, on_kill in items:
        kill(p, on_kill)
