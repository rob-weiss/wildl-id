"""Shared, local state-file helpers for background jobs."""

import calendar
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path


def two_month_cutoff(now=None):
    now = now or datetime.now(UTC)
    year, month = divmod(now.year * 12 + now.month - 3, 12)
    month += 1
    return now.replace(year=year, month=month, day=min(now.day, calendar.monthrange(year, month)[1]))


def archive_path(path):
    path = Path(path)
    return path.with_name(f"{path.stem}.archive.json")


def write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def migrate_legacy_state(legacy, target):
    legacy, target = Path(legacy), Path(target)
    if target.exists():
        return
    try:
        contents = legacy.read_bytes()
    except FileNotFoundError:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(contents)
        try:
            os.link(temporary, target)
        except FileExistsError:
            pass
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
