"""Run untrusted-ish snippets in a forked child with a hard wall-clock timeout.

The benchmark solutions are benign, but mutants can loop forever or allocate
without bound, so every evaluation runs in its own fork with an address-space
cap and is killed if it overruns.
"""
from __future__ import annotations

import os
import pickle
import resource
import select
import signal
import time

MEM_LIMIT = 1_500 * 1024 * 1024  # 1.5 GB per child


class SoftTimeout(BaseException):  # BaseException so `except Exception:` can't swallow it
    pass


def _alarm(signum, frame):  # pragma: no cover - signal handler
    raise SoftTimeout()


def call_with_soft_timeout(fn, seconds: float):
    """Call fn() with a SIGALRM-based timeout (only valid inside a forked child)."""
    old = signal.signal(signal.SIGALRM, _alarm)
    # re-fire every 50ms in case code under test catches the first one with a bare except
    signal.setitimer(signal.ITIMER_REAL, seconds, 0.05)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def run_in_fork(fn, timeout: float):
    """Run fn() in a forked child. Returns (ok, value_or_error_str)."""
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:  # child
        os.close(r)
        try:
            resource.setrlimit(resource.RLIMIT_AS, (MEM_LIMIT, MEM_LIMIT))
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, 1)
            os.dup2(devnull, 2)
            try:
                payload = pickle.dumps((True, fn()))
            except BaseException as e:  # noqa: BLE001
                payload = pickle.dumps((False, f"{type(e).__name__}: {e}"[:300]))
            with os.fdopen(w, "wb") as f:
                f.write(payload)
        finally:
            os._exit(0)
    os.close(w)
    chunks, deadline = [], time.monotonic() + timeout
    with os.fdopen(r, "rb") as f:
        fd = f.fileno()
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            ready, _, _ = select.select([fd], [], [], left)
            if not ready:
                break
            data = os.read(fd, 1 << 20)
            if not data:
                break
            chunks.append(data)
        else:  # pragma: no cover
            pass
    finished = bool(chunks) or time.monotonic() < deadline
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    os.waitpid(pid, 0)
    if not chunks:
        return False, "HardTimeout" if not finished else "ChildDied"
    try:
        return pickle.loads(b"".join(chunks))
    except Exception as e:  # noqa: BLE001
        return False, f"BadPayload: {e}"
