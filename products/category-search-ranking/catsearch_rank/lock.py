"""A file lock so two runs never publish at once."""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path


class AlreadyRunning(RuntimeError):
    pass


@contextmanager
def run_lock(path: Path, stale_after_minutes: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    # A crashed run must not block publishing for ever. This is operational wall-clock
    # time (how old is the file), not business logic.
    if path.exists() and time.time() - path.stat().st_mtime > stale_after_minutes * 60:
        path.unlink(missing_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise AlreadyRunning(f"another run holds {path.name}") from None
    try:
        os.write(fd, str(os.getpid()).encode())
        yield
    finally:
        os.close(fd)
        path.unlink(missing_ok=True)
