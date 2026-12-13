"""Shared image-job lock, per-job pause switches and manual run requests."""

import fcntl
import os
from contextlib import contextmanager
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parents[2] / "logs"
LOCK_PATH = LOG_DIR / "mail-job.lock"
PAUSE_PATH = LOG_DIR / "mail-job.paused"
REQUESTS_DIR = LOG_DIR / "requests"
JOBS = ("mail-job", "labelling", "image-publish", "data-consistency")


@contextmanager
def exclusive_run(path=LOCK_PATH):
    """Yield True while holding the lock, or False if another run holds it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            handle.truncate(0)
            handle.write(str(os.getpid()))
            handle.flush()
            yield True
        finally:
            handle.truncate(0)
            fcntl.flock(handle, fcntl.LOCK_UN)


def running_pid(path=LOCK_PATH):
    """Return the PID of the run holding the lock, or None when idle."""
    path = Path(path)
    try:
        handle = path.open("r", encoding="utf-8")
    except FileNotFoundError:
        return None
    with handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            text = handle.read().strip()
            return int(text) if text.isdigit() else None
        fcntl.flock(handle, fcntl.LOCK_UN)
        return None


def is_paused(path=PAUSE_PATH):
    return Path(path).exists()


def set_paused(paused, path=PAUSE_PATH):
    path = Path(path)
    if paused:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    else:
        path.unlink(missing_ok=True)


def _job(job):
    if job not in JOBS:
        raise ValueError(f"Unknown job: {job!r}")
    return job


def pause_path(job, log_dir=LOG_DIR):
    return Path(log_dir) / f"{_job(job)}.paused"


def request_path(job, requests_dir=REQUESTS_DIR):
    return Path(requests_dir) / _job(job)


def request_run(job, requests_dir=REQUESTS_DIR):
    """Create the job's run request; return False if one is already pending."""
    path = request_path(job, requests_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.open("x").close()
    except FileExistsError:
        return False
    return True


def consume_request(job, requests_dir=REQUESTS_DIR):
    """Remove the job's run request; return True if one was pending."""
    try:
        request_path(job, requests_dir).unlink()
    except FileNotFoundError:
        return False
    return True
