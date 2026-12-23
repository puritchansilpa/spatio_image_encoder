"""Sharing one output folder between worker processes on the same machine.

``run_campaign(..., workers=2)`` starts one process per GPU. They split the
work through the files in the output folder:

* every run (model, seed) is *claimed* before it starts, so it never runs
  twice; a claim whose process has died (crash, killed session) is free;
* appends to ``results.csv`` and other shared files happen under a lock;
* Optuna trials are counted under a lock, so two workers never overshoot a
  study's budget.

Locks use ``fcntl`` (Linux, macOS). Without it they do nothing, which is
fine for a single process.
"""

from __future__ import annotations

import contextlib
import os
import re
import socket
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

__all__ = ["Claims", "alive", "locked", "owner_id"]


def _start_time(pid: int) -> str:
    """The process start time from ``/proc`` (tells a reused PID from the original), or ``""``."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return ""


def owner_id(pid: int | None = None) -> str:
    """``host:pid:start`` naming a process; see ``alive``."""
    pid = os.getpid() if pid is None else pid
    return f"{socket.gethostname()}:{pid}:{_start_time(pid)}"


def alive(owner: str | None) -> bool:
    """Whether the process named by ``owner_id`` is still running on this machine."""
    try:
        host, pid, start = str(owner).rsplit(":", 2)
        pid = int(pid)
    except ValueError:
        return False
    if host != socket.gethostname():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return _start_time(pid) == start


@contextlib.contextmanager
def locked(path: str | Path):
    """Hold an exclusive lock on ``<path>.lock`` (blocks until free)."""
    lock = Path(f"{path}.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "a") as f:
        if fcntl is not None:
            fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(f, fcntl.LOCK_UN)


class Claims:
    """Claims on units of work, one file each in ``folder``."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)

    def _path(self, key: str) -> Path:
        return self.folder / (re.sub(r"[^A-Za-z0-9_.+=-]", "_", key) + ".claim")

    def _owner(self, key: str) -> str | None:
        try:
            return self._path(key).read_text().strip()
        except OSError:
            return None

    def claim(self, key: str) -> bool:
        """Take ``key`` unless a live other process holds it."""
        me = owner_id()
        self.folder.mkdir(parents=True, exist_ok=True)
        with locked(self.folder / "claims"):
            owner = self._owner(key)
            if owner is not None and owner != me and alive(owner):
                return False
            self._path(key).write_text(me)
        return True

    def release(self, key: str) -> None:
        with locked(self.folder / "claims"):
            if self._owner(key) == owner_id():
                self._path(key).unlink(missing_ok=True)

    def held_elsewhere(self, key: str) -> bool:
        owner = self._owner(key)
        return owner is not None and owner != owner_id() and alive(owner)
