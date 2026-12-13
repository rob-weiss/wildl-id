"""Move camera images from data/<location>/ into images/<year>/<location>/.

Steps:
1. Delete videos and images that cannot be decoded from data/.
2. Sort remaining images by EXIF capture time and rename them to image_XXXXXXX.jpg.
   Numbering continues after the highest existing or deleted image number.
   Images without an EXIF timestamp stay in data/.
   Matching camera originals replace email copies under the existing image name;
   ambiguous matches stay in data/. Superseded files are backed up in logs/.
3. Update image_file in the detection CSV and rename the matching annotated images
   (<location>_<image_file>) so both stay consistent with the moved files.

A mapping of old to new paths is written to logs/ before anything is moved.

Usage:
    uv run src/labelling/organize_images.py [--dry-run] [--check-duplicates]
    uv run src/labelling/organize_images.py --build-hash-cache
"""

import argparse
import csv
import io
import os
import re
import shutil
import sys
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

import piexif  # type: ignore[import-untyped]
from PIL import Image, ImageChops, ImageStat
from tqdm import tqdm

try:
    from ..background.job_control import LOCK_PATH as MAIL_LOCK_PATH
    from ..background.job_control import exclusive_run
except ImportError:
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from background.job_control import LOCK_PATH as MAIL_LOCK_PATH
    from background.job_control import exclusive_run

try:
    from .label_data import DEFAULT_HUMAN_CSV, EXIF_TIMEZONE, backup_csv, read_records
    from .pixel_hash import HASH_VERSION, pixel_digest_path, read_pixel_hash_cache
except ImportError:
    from label_data import DEFAULT_HUMAN_CSV, EXIF_TIMEZONE, backup_csv, read_records
    from pixel_hash import HASH_VERSION, pixel_digest_path, read_pixel_hash_cache

REPO_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_DIR / "data"
IMAGES_DIR = REPO_DIR / "images"
LOG_DIR = REPO_DIR / "logs"
LABEL_DIR = REPO_DIR / "labels" / "labels_MegaDetectorV6_MDV6-yolov10-e_classified"
CSV_PATH = DEFAULT_HUMAN_CSV
ANNOTATED_DIR = LABEL_DIR / "images"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".flv",
    ".wmv",
    ".webm",
    ".m4v",
    ".3gp",
}
NAME_PATTERN = re.compile(r"^image_(\d{7})\.[^.]+$")
CAMERA_FILENAME_PATTERN = re.compile(
    r"^Aufnahme_(\d{2})(\d{2})(\d{2})_(\d{2})(\d{2})_[^.]+$",
    re.IGNORECASE,
)
CAMERA_TIMEZONE = ZoneInfo("Europe/Berlin")
STANDARD_TIMEZONE = EXIF_TIMEZONE
DUPLICATE_HASH_VERSION = HASH_VERSION
VERSION_TIME_TOLERANCE = timedelta(minutes=1)
DUPLICATE_CACHE_FIELDS = ["image_path", "size", "mtime_ns", "hash_version", "sha256"]


def nfc(text):
    # macOS stores names like "Madenhäule" decomposed; the CSV uses composed form.
    return unicodedata.normalize("NFC", text)


def parse_exif_time(raw):
    return datetime.strptime(str(raw).strip().rstrip("\x00"), "%Y:%m:%d %H:%M:%S")


def parse_camera_filename_time(path):
    if path.suffix.lower() not in {".jpg", ".jpeg"}:
        return None
    match = CAMERA_FILENAME_PATTERN.fullmatch(path.stem)
    if not match:
        return None
    year, month, day, hour, minute = map(int, match.groups())
    try:
        naive = datetime(2000 + year, month, day, hour, minute)
    except ValueError:
        return None
    local_time = naive.replace(tzinfo=CAMERA_TIMEZONE, fold=0)
    if local_time.utcoffset() != naive.replace(
        tzinfo=CAMERA_TIMEZONE, fold=1
    ).utcoffset():
        return None
    return local_time.astimezone(STANDARD_TIMEZONE).replace(tzinfo=None)


def capture_time_from_exif(exif):
    exif_ifd = exif.get_ifd(0x8769)
    if exif_ifd.get(0x9003):
        raw, offset = exif_ifd[0x9003], exif_ifd.get(0x9011)
    elif exif_ifd.get(0x9004):
        raw, offset = exif_ifd[0x9004], exif_ifd.get(0x9012)
    else:
        raw, offset = exif.get(0x0132), exif_ifd.get(0x9010)
    if not raw:
        return None
    timestamp = parse_exif_time(raw)
    if offset:
        offset = offset.decode("ascii") if isinstance(offset, bytes) else str(offset)
        timestamp = datetime.fromisoformat(timestamp.isoformat() + offset.strip("\x00 "))
    return timestamp


def standard_capture_time(timestamp):
    if timestamp.tzinfo is None:
        return timestamp
    return timestamp.astimezone(STANDARD_TIMEZONE).replace(tzinfo=None)


def write_exif_capture_time(path, timestamp):
    value = timestamp.strftime("%Y:%m:%d %H:%M:%S")
    exif = piexif.load(str(path))
    exif["0th"][piexif.ImageIFD.DateTime] = value
    exif["Exif"][piexif.ExifIFD.DateTimeOriginal] = value
    exif["Exif"][piexif.ExifIFD.DateTimeDigitized] = value
    for tag in (0x9010, 0x9011, 0x9012):
        exif["Exif"].pop(tag, None)
    exif_bytes = piexif.dump(exif)
    temporary = path.with_name(f".{path.name}.exif.tmp")
    try:
        piexif.insert(exif_bytes, str(path), str(temporary))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def inspect_image(path):
    """Return (path, timestamp or None, error or None) after fully decoding the image."""
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.load()
            exif = img.getexif()
        try:
            timestamp = capture_time_from_exif(exif)
        except ValueError as error:
            print(f"  Invalid EXIF timestamp, left in place: {path} ({error})")
            return path, None, None, False
        if timestamp is not None:
            return path, standard_capture_time(timestamp), None, False
        timestamp = parse_camera_filename_time(path)
        return path, timestamp, None, timestamp is not None
    except Exception as e:
        return path, None, str(e) or type(e).__name__, False


def natural_key(name):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


def next_free_number():
    numbers = [
        int(match.group(1))
        for path in IMAGES_DIR.rglob("image_*")
        if (match := NAME_PATTERN.match(path.name))
    ]
    numbers.extend(
        int(match.group(1))
        for row in read_records(REPO_DIR / "labels/deleted_images.csv")
        if (match := NAME_PATTERN.match(row["image_file"]))
    )
    return max(numbers, default=0) + 1


def image_paths(images_dir=IMAGES_DIR):
    """Map (location, image_file) to images/<year>/<location>/<file>."""
    return {
        (nfc(path.parent.name), path.name): path
        for path in images_dir.glob("*/*/*")
        if path.is_file() and not path.name.startswith(".")
    }


def collect_files():
    images, videos, others = [], [], []
    if not DATA_DIR.is_dir():
        return images, videos, others
    for location_dir in sorted(p for p in DATA_DIR.iterdir() if p.is_dir()):
        for path in sorted(location_dir.rglob("*")):
            if not path.is_file() or path.name.startswith("."):
                continue
            suffix = path.suffix.lower()
            if suffix in IMAGE_EXTENSIONS:
                images.append(path)
            elif suffix in VIDEO_EXTENSIONS:
                videos.append(path)
            else:
                others.append(path)
    return images, videos, others


def remove_empty_directories(root):
    if not root.is_dir() or root.is_symlink():
        return 0
    directories = sorted(
        (path for path in root.rglob("*") if path.is_dir() and not path.is_symlink()),
        key=lambda path: len(path.parts),
        reverse=True,
    )
    removed = 0
    for directory in directories:
        try:
            directory.rmdir()
        except OSError:
            continue
        removed += 1
    try:
        root.rmdir()
    except OSError:
        pass
    else:
        removed += 1
    return removed


def location_of(path):
    return nfc(path.relative_to(DATA_DIR).parts[0])


def rename_row(row, renames):
    location = nfc(row["location_id"])
    row["location_id"] = location
    row["image_file"] = renames.get((location, row["image_file"]), row["image_file"])
    return row


def annotated_name(location, image_file):
    return f"{location}_{image_file}"


def rewrite_csv(path, rows, fieldnames):
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, path)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def update_csv(renames, removed, dry_run):
    """Rewrite image_file for moved images and drop rows of deleted images."""
    if not CSV_PATH.exists():
        print(f"CSV not found, skipping: {CSV_PATH}")
        return

    fieldnames, rows = read_csv(CSV_PATH)
    kept, renamed, dropped = [], 0, 0
    for row in rows:
        key = (nfc(row["location_id"]), row["image_file"])
        if key in removed:
            dropped += 1
            continue
        renamed += key in renames
        kept.append(rename_row(row, renames))

    print(f"CSV: {renamed} rows renamed, {dropped} rows dropped (deleted images)")
    if dry_run or kept == rows:
        return
    backup = backup_csv(CSV_PATH, "organize")
    rewrite_csv(CSV_PATH, kept, fieldnames)
    print(
        f"CSV updated; backup: {backup.name if backup else 'existing identical snapshot'}"
    )


def rename_files(directory, renames, name_fn, dry_run, removed=()):
    """Rename files named name_fn(location, old) below directory; delete removed ones."""
    targets = {
        name_fn(location, old): name_fn(location, new)
        for (location, old), new in renames.items()
    }
    doomed = {name_fn(location, old) for location, old in removed}
    moved = deleted = 0
    for path in sorted(directory.rglob("*")):
        name = nfc(path.name)
        if not path.is_file():
            continue
        if name in targets:
            moved += 1
            if not dry_run:
                path.rename(path.with_name(targets[name]))
        elif name in doomed:
            deleted += 1
            if not dry_run:
                path.unlink()
    return moved, deleted


def rename_annotated(renames, removed, dry_run):
    """Keep annotated images (<location>_<image_file>) in sync with the CSV."""
    if not ANNOTATED_DIR.is_dir():
        return
    moved, deleted = rename_files(
        ANNOTATED_DIR, renames, annotated_name, dry_run, removed
    )
    print(f"Annotated images: {moved} renamed, {deleted} deleted")


def duplicate_image_digest(path):
    try:
        return pixel_digest_path(path)
    except (OSError, ValueError, ImportError, Image.DecompressionBombError):
        return None


def read_duplicate_hash_cache(path):
    return read_pixel_hash_cache(path)


def write_duplicate_hash_cache(path, entries):
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            newline="",
            encoding="utf-8",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=DUPLICATE_CACHE_FIELDS)
            writer.writeheader()
            for relative, (size, mtime_ns, digest) in entries.items():
                writer.writerow(
                    dict(
                        image_path=relative,
                        size=size,
                        mtime_ns=mtime_ns,
                        hash_version=DUPLICATE_HASH_VERSION,
                        sha256=digest.hex(),
                    )
                )
        os.replace(temporary, path)
    except OSError as error:
        print(f"Could not update duplicate hash cache: {error}")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def find_duplicate_images(workers=None, *, write_cache=True):
    groups = defaultdict(list)
    cache_path = LOG_DIR / "image_hashes.csv"
    old_cache = read_duplicate_hash_cache(cache_path)
    new_cache = {}
    unreadable = reused = computed = changed = 0
    with ThreadPoolExecutor(max_workers=workers or min(4, os.cpu_count() or 1)) as pool:
        for root in (IMAGES_DIR, DATA_DIR):
            if not root.is_dir() or root.is_symlink():
                continue
            locations = {}
            signatures = {}
            pending = []
            results = {}
            for path in root.rglob("*"):
                if (
                    path.is_symlink()
                    or not path.is_file()
                    or path.suffix.lower() not in IMAGE_EXTENSIONS
                ):
                    continue
                parts = path.relative_to(root).parts
                minimum = 3 if root == IMAGES_DIR else 2
                if len(parts) >= minimum:
                    try:
                        stat = path.stat()
                    except OSError:
                        unreadable += 1
                        continue
                    locations[path] = nfc(parts[1] if root == IMAGES_DIR else parts[0])
                    signatures[path] = stat.st_size, stat.st_mtime_ns
                    cached = old_cache.get(path.relative_to(REPO_DIR).as_posix())
                    if cached is not None and cached[:2] == signatures[path]:
                        results[path] = cached[2]
                        reused += 1
                    else:
                        pending.append(path)
            digests = tqdm(
                pool.map(duplicate_image_digest, pending),
                total=len(pending),
                desc=f"Hashing {root.name}",
                unit="image",
            )
            for path, digest in zip(pending, digests):
                computed += 1
                if digest is None:
                    unreadable += 1
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    changed += 1
                    continue
                if (stat.st_size, stat.st_mtime_ns) != signatures[path]:
                    changed += 1
                    continue
                results[path] = digest
            for path, digest in results.items():
                groups[(locations[path], digest)].append(path)
                new_cache[path.relative_to(REPO_DIR).as_posix()] = (
                    *signatures[path],
                    digest,
                )
    for key, paths in groups.items():
        stable = []
        for path in paths:
            relative = path.relative_to(REPO_DIR).as_posix()
            try:
                stat = path.stat()
                unchanged = (
                    not path.is_symlink()
                    and (stat.st_size, stat.st_mtime_ns) == new_cache[relative][:2]
                )
            except OSError:
                unchanged = False
            if unchanged:
                stable.append(path)
            else:
                changed += 1
                del new_cache[relative]
        groups[key] = stable
    print(f"Duplicate hash cache: {reused} reused, {computed} computed")
    if unreadable:
        print(f"Duplicate scan skipped {unreadable} unreadable images")
    if changed:
        print(f"Duplicate scan skipped {changed} images changed during hashing")
    if write_cache:
        write_duplicate_hash_cache(cache_path, new_cache)
    return [paths for paths in groups.values() if len(paths) > 1]


def remove_duplicate_images(groups, dry_run=False):
    rows_by_image = defaultdict(list)
    if CSV_PATH.exists():
        _, rows = read_csv(CSV_PATH)
        for row in rows:
            rows_by_image[(nfc(row["location_id"]), row["image_file"])].append(row)

    def key_for(path):
        if path.is_relative_to(IMAGES_DIR):
            return nfc(path.relative_to(IMAGES_DIR).parts[1]), path.name
        return location_of(path), path.name

    def manual_labels(path):
        return frozenset(
            label
            for row in rows_by_image[key_for(path)]
            if (label := (row.get("manual_label") or "").strip())
        )

    plan = []
    conflicts = 0
    for paths in groups:
        reviewed = {labels for path in paths if (labels := manual_labels(path))}
        if len(reviewed) > 1:
            conflicts += 1
            continue
        ordered = sorted(
            paths,
            key=lambda path: (
                not bool(manual_labels(path)),
                not path.is_relative_to(IMAGES_DIR),
                not bool(rows_by_image[key_for(path)]),
                str(path.relative_to(REPO_DIR)),
            ),
        )
        plan.extend((path, ordered[0]) for path in ordered[1:])

    print(
        f"{'Would remove' if dry_run else 'Removing'} {len(plan)} duplicate images; "
        f"{conflicts} groups skipped for conflicting human labels"
    )
    if not plan:
        return 0
    removed = {key_for(path) for path, _ in plan} - {
        key_for(keeper) for _, keeper in plan
    }
    if dry_run:
        update_csv({}, removed, True)
        return len(plan)

    backup = LOG_DIR / f"duplicate_images_{datetime.now():%Y%m%d-%H%M%S-%f}"
    backup.mkdir(parents=True)
    if CSV_PATH.exists():
        shutil.copy2(CSV_PATH, backup / "labels.before.csv")
    with (backup / "mapping.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["removed_path", "kept_path"])
        for path, keeper in plan:
            writer.writerow([path.relative_to(REPO_DIR), keeper.relative_to(REPO_DIR)])
    originals = [path for path, _ in plan]
    annotated_names = {annotated_name(*key) for key in removed}
    annotations = [
        path
        for path in ANNOTATED_DIR.rglob("*")
        if path.is_file()
        and not path.is_symlink()
        and nfc(path.name) in annotated_names
    ]
    for path in originals + annotations:
        target = backup / path.relative_to(REPO_DIR)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(path, target)
    update_csv({}, removed, False)
    print(f"Duplicate backups and mapping: {backup.relative_to(REPO_DIR)}")
    return len(plan)


def plan_image_versions(valid):
    """Match incoming versions conservatively, without changing any files."""
    if not valid:
        return valid, []
    incoming = {item[3]: item for item in valid}
    buckets = defaultdict(list)
    details = {}

    def add(path, timestamp, location):
        with Image.open(path) as image:
            details[path] = timestamp, image.size
        buckets[(location, timestamp.replace(second=0, microsecond=0))].append(path)

    for timestamp, location, _, path in valid:
        add(path, timestamp, location)
    wanted = {
        (location, minute + offset)
        for location, minute in buckets
        for offset in (-VERSION_TIME_TOLERANCE, timedelta(0), VERSION_TIME_TOLERANCE)
    }
    directories = {
        IMAGES_DIR / str(minute.year) / location for location, minute in wanted
    }
    for directory in sorted(directories):
        for path in sorted(directory.glob("*")):
            if path.is_symlink() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                with Image.open(path) as image:
                    timestamp = capture_time_from_exif(image.getexif())
                if timestamp is not None:
                    timestamp = standard_capture_time(timestamp)
                if (
                    timestamp is not None
                    and (
                        nfc(directory.name),
                        timestamp.replace(second=0, microsecond=0),
                    )
                    in wanted
                ):
                    add(path, timestamp, nfc(directory.name))
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                print(f"  Version check skipped {path.relative_to(REPO_DIR)}: {error}")

    thumbnails = {}

    def matches(first, second):
        first_time, (width, height) = details[first]
        second_time, (other_width, other_height) = details[second]
        # Email copies are named after the minute that follows the capture, so their
        # second-less timestamps lag the original by up to one minute.
        delta = abs(first_time - second_time)
        if first_time.second and second_time.second and delta:
            return False
        if delta > VERSION_TIME_TOLERANCE:
            return False
        if delta and (width, height) == (other_width, other_height):
            return False
        if abs(width * other_height / (height * other_width) - 1) > 0.01:
            return False
        for path in (first, second):
            if path not in thumbnails:
                with Image.open(path) as image:
                    # Camera exports and emails have different bottom text overlays.
                    thumbnails[path] = (
                        image.convert("RGB").resize((64, 48)).crop((0, 0, 64, 40))
                    )
        stats = ImageStat.Stat(
            ImageChops.difference(thumbnails[first], thumbnails[second])
        )
        return max(stats.mean) <= 3 and max(stats.rms) <= 6

    neighbors = defaultdict(set)
    blocked = set()
    for (location, minute), paths in buckets.items():
        following = buckets.get((location, minute + VERSION_TIME_TOLERANCE), [])
        for index, first in enumerate(paths):
            for second in paths[index + 1 :] + following:
                if first not in incoming and second not in incoming:
                    continue
                try:
                    if matches(first, second):
                        neighbors[first].add(second)
                        neighbors[second].add(first)
                except (OSError, ValueError, Image.DecompressionBombError) as error:
                    blocked.update({first, second} & incoming.keys())
                    print(f"  Version comparison failed; left in data/: {error}")

    labelled = set()
    if CSV_PATH.exists():
        _, rows = read_csv(CSV_PATH)
        labelled = {(nfc(row["location_id"]), row["image_file"]) for row in rows}
    handled, excluded, actions = set(), set(blocked), []
    for first in incoming:
        if first in handled or first not in neighbors:
            continue
        component, pending = set(), [first]
        while pending:
            path = pending.pop()
            if path not in component:
                component.add(path)
                pending.extend(neighbors[path] - component)
        handled.update(component)
        staged = component & incoming.keys()
        if (
            len(component) != 2
            or component & blocked
            or any((location_of(path), path.name) in labelled for path in staged)
        ):
            excluded.update(staged)
            for path in sorted(staged):
                print(
                    f"  Ambiguous or labelled version, left in data/: "
                    f"{path.relative_to(REPO_DIR)}"
                )
            continue
        existing = component - incoming.keys()
        if existing:
            target = next(iter(existing))
            source = next(iter(staged))
            excluded.add(source)
            source_size, target_size = details[source][1], details[target][1]
            action = (
                "replace"
                if source_size[0] * source_size[1] > target_size[0] * target_size[1]
                else "skip"
            )
            actions.append((action, source, target, details[source][0]))
        else:
            keeper, redundant = sorted(
                component,
                key=lambda path: (
                    -(details[path][1][0] * details[path][1][1]),
                    str(path),
                ),
            )
            excluded.add(redundant)
            actions.append(("skip", redundant, keeper, details[keeper][0]))
    return [item for item in valid if item[3] not in excluded], actions


def restore_invalidated_predictions(snapshots):
    for path, (_, changed) in snapshots.items():
        if path.read_bytes() != changed:
            raise RuntimeError(f"Cannot restore {path}: it changed during replacement")
    for path, (original, _) in snapshots.items():
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(original)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def invalidate_replaced_predictions(keys):
    """Remove obsolete predictions and boxes while preserving human species labels."""
    snapshots = {}

    def read_snapshot(path):
        original = path.read_bytes()
        reader = csv.DictReader(io.StringIO(original.decode("utf-8"), newline=""))
        return original, reader.fieldnames, list(reader)

    def save(path, original, rows, fields):
        backup_csv(path, "organize")
        if path.read_bytes() != original:
            raise RuntimeError(f"Cannot update {path}: it changed during replacement")
        rewrite_csv(path, rows, fields)
        snapshots[path] = (original, path.read_bytes())

    try:
        if CSV_PATH.exists():
            original, fields, rows = read_snapshot(CSV_PATH)
            changed = False
            for row in rows:
                key = (nfc(row["location_id"]), row["image_file"])
                if key in keys and row.get("box"):
                    row["box"] = ""
                    changed = True
            if changed:
                save(CSV_PATH, original, rows, fields)

        for path in sorted((REPO_DIR / "labels").glob("*/predictions.csv")):
            original, fields, rows = read_snapshot(path)
            kept = [
                row
                for row in rows
                if (nfc(row["location_id"]), row["image_file"]) not in keys
            ]
            if len(kept) != len(rows):
                save(path, original, kept, fields)
    except Exception:
        restore_invalidated_predictions(snapshots)
        raise
    return snapshots


def apply_image_versions(actions, dry_run):
    replacements = sum(action == "replace" for action, *_ in actions)
    print(
        f"Image versions: {'would replace' if dry_run else 'replacing'} "
        f"{replacements}; skipping {len(actions) - replacements} lower/equal versions"
    )
    for action, source, target, _ in actions:
        print(
            f"  {action}: {source.relative_to(REPO_DIR)} -> "
            f"{target.relative_to(REPO_DIR)}"
        )
    if dry_run or not actions:
        return
    backup = LOG_DIR / f"image_versions_{datetime.now():%Y%m%d-%H%M%S-%f}"
    backup.mkdir(parents=True)
    with (backup / "mapping.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["action", "source_path", "kept_path"])
        for action, source, target, _ in actions:
            writer.writerow(
                [action, source.relative_to(REPO_DIR), target.relative_to(REPO_DIR)]
            )
    timestamps = {}
    for action, source, target, timestamp in actions:
        superseded = target if action == "replace" else source
        saved = backup / superseded.relative_to(REPO_DIR)
        saved.parent.mkdir(parents=True, exist_ok=True)
        if action == "skip":
            shutil.move(source, saved)
            continue
        shutil.copy2(target, saved)
        temporary = None
        try:
            with NamedTemporaryFile(
                dir=target.parent, prefix=f".{target.name}.", delete=False
            ) as stream:
                temporary = Path(stream.name)
            shutil.copyfile(source, temporary)
            snapshots = invalidate_replaced_predictions(
                {(nfc(target.parent.name), target.name)}
            )
            try:
                os.replace(temporary, target)
            except Exception:
                restore_invalidated_predictions(snapshots)
                raise
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        source.unlink()
        timestamps[(nfc(target.parent.name), target.name)] = timestamp.isoformat()

    metadata_paths = [REPO_DIR / "labels/image_metadata.csv"]
    for path in metadata_paths:
        if not path.exists() or not timestamps:
            continue
        fields, rows = read_csv(path)
        if "timestamp_exif" not in fields:
            continue
        changed = False
        for row in rows:
            key = nfc(row["location_id"]), row["image_file"]
            if key in timestamps and row["timestamp_exif"] != timestamps[key]:
                row["timestamp_exif"] = timestamps[key]
                changed = True
        if changed:
            backup_csv(path, "organize")
            rewrite_csv(path, rows, fields)
    print(f"Image version backups and mapping: {backup.relative_to(REPO_DIR)}")


def organize_images(dry_run=False, workers=None, check_duplicates=False):
    if check_duplicates:
        remove_duplicate_images(
            find_duplicate_images(workers=workers, write_cache=not dry_run), dry_run
        )
    images, videos, others = collect_files()
    print(
        f"Found {len(images)} images, {len(videos)} videos, "
        f"{len(others)} other files in {DATA_DIR}"
    )
    for path in others:
        print(f"  Ignoring unknown file type: {path.relative_to(REPO_DIR)}")

    for path in videos:
        if not dry_run:
            path.unlink()
    print(f"{'Would delete' if dry_run else 'Deleted'} {len(videos)} videos")

    with ThreadPoolExecutor(max_workers=workers or os.cpu_count()) as pool:
        results = list(
            tqdm(
                pool.map(inspect_image, images),
                total=len(images),
                desc="Checking images",
            )
        )

    removed = set()
    valid, no_timestamp = [], []
    for path, timestamp, error, from_filename in results:
        key = (location_of(path), path.name)
        if error:
            print(f"  Corrupt: {path.relative_to(REPO_DIR)} ({error})")
            removed.add(key)
            if not dry_run:
                path.unlink()
            continue
        if timestamp is None:
            no_timestamp.append(path)
            continue
        if from_filename and not dry_run:
            try:
                write_exif_capture_time(path, timestamp)
            except Exception as e:
                print(
                    f"  Could not write filename timestamp; left in place: "
                    f"{path.relative_to(REPO_DIR)} ({e})"
                )
                continue
        valid.append((timestamp, key[0], natural_key(path.name), path))

    print(f"{'Would delete' if dry_run else 'Deleted'} {len(removed)} corrupt images")
    for path in no_timestamp:
        print(f"  No timestamp, left in place: {path.relative_to(REPO_DIR)}")

    valid.sort(key=lambda item: item[:3])
    valid, versions = plan_image_versions(valid)
    number = next_free_number()
    plan, renames = [], {}
    for timestamp, location, _, path in valid:
        new_name = f"image_{number:07d}{path.suffix.lower()}"
        target = IMAGES_DIR / str(timestamp.year) / location / new_name
        if target.exists():
            raise FileExistsError(target)
        plan.append((path, target))
        renames[(location, path.name)] = new_name
        number += 1

    destinations = dict(plan)
    versions = [
        (action, source, destinations.get(target, target), timestamp)
        for action, source, target, timestamp in versions
    ]
    apply_image_versions(versions, dry_run)

    if plan:
        print(
            f"{'Would move' if dry_run else 'Moving'} {len(plan)} images to "
            f"{IMAGES_DIR.relative_to(REPO_DIR)}/ "
            f"({plan[0][1].name} .. {plan[-1][1].name})"
        )

    if not dry_run and (plan or removed):
        LOG_DIR.mkdir(exist_ok=True)
        log_path = LOG_DIR / f"organize_images_{datetime.now():%Y%m%d-%H%M%S}.csv"
        with log_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["old_path", "new_path"])
            for source, target in plan:
                writer.writerow(
                    [source.relative_to(REPO_DIR), target.relative_to(REPO_DIR)]
                )
            for location, name in sorted(removed):
                writer.writerow([f"data/{location}/{name}", ""])
        print(f"Mapping written to {log_path.relative_to(REPO_DIR)}")

        for source, target in tqdm(plan, desc="Moving images"):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(source, target)

    if renames or removed:
        update_csv(renames, removed, dry_run)
        rename_annotated(renames, removed, dry_run)

    if not dry_run:
        removed_directories = remove_empty_directories(DATA_DIR)
        if removed_directories:
            print(f"Removed {removed_directories} empty directories from data/")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dry-run", action="store_true", help="report planned changes only"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="parallel image checks and duplicate hashes (default: up to 4)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-duplicates",
        action="store_true",
        help="scan data/ and images/ for identical pixels; back up and remove duplicates",
    )
    mode.add_argument(
        "--build-hash-cache",
        action="store_true",
        help="update image hash cache only; do not organize or delete images",
    )
    args = parser.parse_args()
    if args.build_hash_cache:
        if args.dry_run:
            parser.error("--build-hash-cache writes a cache; omit --dry-run")
        find_duplicate_images(workers=args.workers)
        return
    if args.dry_run:
        organize_images(True, args.workers, args.check_duplicates)
        return
    with exclusive_run(MAIL_LOCK_PATH) as acquired:
        if not acquired:
            parser.exit(1, "Mail or labelling job already running; try again later.\n")
        organize_images(False, args.workers, args.check_duplicates)


if __name__ == "__main__":
    main()
