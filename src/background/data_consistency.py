"""Read-only checks of wildlife records and image inventories."""

import csv
import hashlib
import json
import os
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

from ..labelling.label_data import LEGACY_HUMAN_COLUMNS, METADATA_COLUMNS, image_key
from ..labelling.organize_images import image_paths
from ..labelling.publish_images import DEFAULT_PROFILE, DEFAULT_REGION, DEFAULT_STACK_NAME
from ..labelling.remove_empty_images import irrelevant_image_keys
from .job_control import (
    LOCK_PATH, LOG_DIR, REQUESTS_DIR, consume_request, exclusive_run, is_paused, pause_path,
)
from .state_storage import write_json_atomic


def _records(path, required):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not reader.fieldnames or not set(required).issubset(reader.fieldnames):
            raise ValueError(f"{path.name}: missing required columns")
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"{path.name}: duplicate columns")
        rows = []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name}: malformed record at line {reader.line_num}")
            identity = (row["location_id"], row["image_file"])
            if any(
                not value.strip() or value in {".", ".."} or "/" in value or "\\" in value
                for value in identity
            ):
                raise ValueError(f"{path.name}: invalid identity at line {reader.line_num}")
            rows.append(row)
        return rows


def _finding(values):
    values = sorted(values)
    return {"count": len(values), "examples": values[:10]}


def check_local(root):
    root = Path(root)
    labels = root / "labels"
    human = _records(labels / "human_labels.csv", LEGACY_HUMAN_COLUMNS)
    # "sex" is optional so files written before it existed stay valid.
    metadata = _records(
        labels / "image_metadata.csv",
        [column for column in METADATA_COLUMNS if column != "sex"],
    )
    deleted = _records(labels / "deleted_images.csv", ("location_id", "image_file"))
    identities = image_paths(root / "images")
    annotations = Counter(tuple(sorted(row.items())) for row in human)
    duplicates = []
    for row, count in annotations.items():
        if count > 1:
            record = dict(row)
            duplicates.extend(["/".join(image_key(record))] * (count - 1))
    per_image = defaultdict(set)
    for row in human:
        per_image[image_key(row)].add(tuple(sorted(row.items())))
    differing = ["/".join(key) for key, records in per_image.items() if len(records) > 1]
    removed = {image_key(row) for row in deleted}
    referenced = {image_key(row) for row in human + metadata}
    missing = ["/".join(key) for key in referenced - set(identities) - removed]
    return {
        "duplicate_annotations": _finding(duplicates),
        "differing_annotations": _finding(differing),
        "missing_originals": _finding(missing),
    }


def local_paths(images):
    images = Path(images)
    if not images.is_dir():
        raise FileNotFoundError(f"Image directory is missing: {images}")
    paths = set()

    def fail(error):
        raise error

    for directory, subdirectories, files in os.walk(images, onerror=fail, followlinks=False):
        for name in subdirectories + files:
            path = Path(directory) / name
            if path.is_symlink():
                raise ValueError(f"Image inventory contains a symlink: {path}")
        for name in files:
            paths.add((Path(directory) / name).relative_to(images).as_posix())
    return paths


def cloud_paths():
    deadline = time.monotonic() + 120

    def aws(*args):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("cloud inventory timed out")
        result = subprocess.run(
            ["aws", *args, "--profile", DEFAULT_PROFILE, "--region", DEFAULT_REGION,
             "--no-cli-pager", "--output", "json"],
            check=True, capture_output=True, text=True, timeout=remaining,
        )
        return json.loads(result.stdout)

    stack = aws("cloudformation", "describe-stacks", "--stack-name", DEFAULT_STACK_NAME)
    outputs = {item["OutputKey"]: item["OutputValue"] for item in stack["Stacks"][0]["Outputs"]}
    keys = set()
    tokens = set()
    token = None
    while True:
        arguments = [
            "s3api", "list-objects-v2", "--bucket", outputs["ImagesBucketName"],
            "--prefix", "images/", "--no-paginate",
        ]
        if token:
            arguments.extend(["--continuation-token", token])
        listing = aws(*arguments)
        contents = listing.get("Contents", [])
        if (
            type(listing.get("IsTruncated")) is not bool
            or not isinstance(contents, list)
            or type(listing.get("KeyCount")) is not int
            or listing["KeyCount"] != len(contents)
        ):
            raise ValueError("Invalid S3 inventory response")
        for item in contents:
            key = item["Key"]
            if not isinstance(key, str) or not key.startswith("images/"):
                raise ValueError("Invalid S3 inventory")
            if key != "images/":
                keys.add(key.removeprefix("images/"))
        if listing["IsTruncated"] is False:
            return keys
        token = listing.get("NextContinuationToken")
        if not isinstance(token, str) or not token or token in tokens:
            raise ValueError("Invalid S3 continuation token")
        tokens.add(token)


def _expected_upload(relative, irrelevant):
    # Mirrors publish_images: Remove irrelevant candidates are never uploaded.
    parts = relative.split("/")
    return not (len(parts) == 3 and (parts[1], parts[2]) in irrelevant)


def compare_inventories(root):
    root = Path(root)
    local = local_paths(root / "images")
    cloud = cloud_paths()
    if cloud_paths() != cloud:
        raise ValueError("S3 inventory changed during the check")
    if local_paths(root / "images") != local:
        raise ValueError("Local image inventory changed during the check")
    irrelevant = irrelevant_image_keys(root / "labels" / "human_labels.csv")
    expected = {path for path in local if _expected_upload(path, irrelevant)}
    return {
        "local_only": _finding(expected - cloud),
        "cloud_only": _finding(cloud - local),
    }


def _file_snapshots(root):
    # Compare content, not metadata: writers may rewrite identical bytes, which
    # changes mtime/ctime without changing the data this check reads.
    snapshots = {}
    for name in ("human_labels.csv", "image_metadata.csv", "deleted_images.csv"):
        path = Path(root) / "labels" / name
        snapshots[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return snapshots


def run_check(root, state_path, lock_path):
    stage = "lock"
    try:
        with exclusive_run(lock_path) as acquired:
            if not acquired:
                raise RuntimeError("another image job holds the lock")
            stage = "local data"
            before = _file_snapshots(root)
            before_images = local_paths(Path(root) / "images")
            findings = check_local(root)
            stage = "cloud inventory"
            findings.update(compare_inventories(root))
            stage = "local data"
            if _file_snapshots(root) != before:
                raise RuntimeError("input changed during the check")
            if local_paths(Path(root) / "images") != before_images:
                raise RuntimeError("local image inventory changed during the check")
        result = {"checked": time.time(), "outcome": "complete", "findings": findings}
    except (OSError, ValueError, KeyError, IndexError, TypeError, csv.Error,
            RuntimeError, subprocess.SubprocessError) as error:
        detail = str(error) if isinstance(error, (RuntimeError, ValueError)) else type(error).__name__
        result = {"checked": time.time(), "outcome": "failed", "error": f"{stage}: {detail}"}
        try:
            previous = json.loads(Path(state_path).read_text(encoding="utf-8"))
            if previous.get("outcome") == "complete":
                result["last_complete"] = previous
            elif "last_complete" in previous:
                result["last_complete"] = previous["last_complete"]
        except FileNotFoundError:
            pass
        except (OSError, ValueError, AttributeError, TypeError):
            result["error"] += "; previous result unavailable"
    write_json_atomic(state_path, result)
    return 0 if result["outcome"] == "complete" else 1


def main(requests_dir=None, log_dir=None):
    requested = consume_request("data-consistency", requests_dir or REQUESTS_DIR)
    if is_paused(pause_path("data-consistency", log_dir or LOG_DIR)) and not requested:
        print("Automatic data-consistency runs are paused; skipping this run.")
        return 0
    root = Path(__file__).resolve().parents[2]
    return run_check(root, LOG_DIR / "state/data-consistency.json", LOCK_PATH)


if __name__ == "__main__":
    raise SystemExit(main())
