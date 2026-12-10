"""Reentrant, crash-released operating-system locks for local Learn state."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

_registry_guard = threading.Lock()
_registry: dict[str, tuple[threading.RLock, threading.local]] = {}


class StateLock:
    def __init__(self, path: Path, *, timeout: float = 30.0) -> None:
        self.path = Path(path).resolve()
        self.timeout = timeout
        key = os.path.normcase(str(self.path))
        with _registry_guard:
            self._thread_lock, self._local = _registry.setdefault(key, (threading.RLock(), threading.local()))

    def __enter__(self):
        if not self._thread_lock.acquire(timeout=self.timeout):
            raise TimeoutError(f"Learn state is busy: {self.path}")
        try:
            depth = getattr(self._local, "depth", 0)
            if depth:
                self._local.depth = depth + 1
                return self
            self.path.parent.mkdir(parents=True, exist_ok=True)
            handle = self.path.open("a+b")
            if handle.seek(0, 2) == 0:
                handle.write(b"\0")
                handle.flush()
            deadline = time.monotonic() + self.timeout
            while True:
                try:
                    handle.seek(0)
                    if os.name == "nt":
                        import msvcrt

                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        handle.close()
                        raise TimeoutError(f"Learn state is busy: {self.path}") from None
                    time.sleep(0.02)
            self._local.handle = handle
            self._local.depth = 1
            return self
        except BaseException:
            self._thread_lock.release()
            raise

    def __exit__(self, *_args):
        try:
            self._local.depth -= 1
            if not self._local.depth:
                handle = self._local.handle
                try:
                    handle.seek(0)
                    if os.name == "nt":
                        import msvcrt

                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                finally:
                    handle.close()
        finally:
            self._thread_lock.release()
