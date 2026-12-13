"""Refresh historical infrared lighting labels without rerunning animal detection."""

import argparse
import csv
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from src.background.job_control import exclusive_run
from src.labelling import label_data
from src.labelling.label_images import detect_lighting
from src.labelling.organize_images import image_paths


@dataclass
class RefreshReport:
    updated: int
    missing: int
    unreadable: int
    backup_dir: Path | None


def _read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        columns = reader.fieldnames or []
        if not {"location_id", "image_file", "lighting"}.issubset(columns):
            raise ValueError(f"{path} lacks image identity or lighting columns")
        rows = list(reader)
    if any(None in row or not row["location_id"] or not row["image_file"] for row in rows):
        raise ValueError(f"{path} contains an invalid image record")
    return rows, columns


def _is_dark(path):
    try:
        with Image.open(path) as image:
            return detect_lighting(image.convert("RGB"))[0] == "dark"
    except (OSError, ValueError) as error:
        return error


def refresh_lighting(repo_dir, dry_run=False):
    repo_dir = Path(repo_dir)
    labels_dir = repo_dir / "labels"
    metadata_path = labels_dir / "image_metadata.csv"
    rows, _ = _read_csv(metadata_path)
    keys = [label_data.image_key(row) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Image metadata contains duplicate image identities")
    paths = image_paths(repo_dir / "images")
    missing = sum(key not in paths for key in keys)
    candidates = [
        (label_data.image_key(row), paths[label_data.image_key(row)])
        for row in rows
        if row["lighting"].strip().casefold() == "bright"
        and label_data.image_key(row) in paths
    ]
    updates = set()
    unreadable = 0
    with ThreadPoolExecutor(max_workers=4) as executor:
        for (key, path), result in zip(candidates, executor.map(_is_dark, (p for _, p in candidates))):
            if isinstance(result, Exception):
                print(f"Could not inspect {path}: {result}")
                unreadable += 1
            elif result:
                updates.add(key)
    if dry_run or not updates:
        return RefreshReport(len(updates), missing, unreadable, None)

    with exclusive_run(repo_dir / "logs/mail-job.lock") as acquired:
        if not acquired:
            raise RuntimeError("The scheduled image job is running; retry the lighting refresh")
        files = [metadata_path, *sorted(labels_dir.glob("*/predictions.csv"))]
        outputs = []
        current_updates = set()
        for path in files:
            original = path.read_bytes()
            current, columns = _read_csv(path)
            if path.read_bytes() != original:
                raise RuntimeError(f"{path} changed while being read; retry")
            changed = 0
            for row in current:
                key = label_data.image_key(row)
                if key in updates and row["lighting"].strip().casefold() == "bright":
                    row["lighting"] = "dark"
                    changed += 1
                    if path == metadata_path:
                        current_updates.add(key)
            if changed:
                outputs.append((path, current, columns, original))
        if current_updates != updates:
            raise RuntimeError("Image metadata changed during refresh; retry without writing")
        backup_dir = Path(tempfile.mkdtemp(prefix="lighting-refresh-", dir=repo_dir / "logs"))
        for path, _, _, original in outputs:
            backup = backup_dir / path.relative_to(repo_dir)
            backup.parent.mkdir(parents=True, exist_ok=True)
            backup.write_bytes(original)
        written = []
        try:
            for path, current, columns, original in outputs:
                if path.read_bytes() != original:
                    raise RuntimeError(f"{path} changed during refresh; retry")
                label_data.write_records(
                    path, current, columns,
                    quoting=csv.QUOTE_ALL if path == metadata_path else csv.QUOTE_MINIMAL,
                )
                written.append((path, path.read_bytes()))
        except Exception:
            for path, output in written:
                if path.read_bytes() == output:
                    shutil.copy2(backup_dir / path.relative_to(repo_dir), path)
                else:
                    print(f"Could not roll back {path}: it changed after the refresh write")
            raise
    return RefreshReport(len(current_updates), missing, unreadable, backup_dir)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report changes without writing")
    args = parser.parse_args(argv)
    report = refresh_lighting(Path(__file__).resolve().parents[1], dry_run=args.dry_run)
    print(
        f"{'Would update' if args.dry_run else 'Updated'} {report.updated} images; "
        f"{report.missing} originals missing, {report.unreadable} unreadable."
    )
    if report.backup_dir:
        print(f"CSV backups: {report.backup_dir}")
    return 1 if report.unreadable else 0


if __name__ == "__main__":
    raise SystemExit(main())
