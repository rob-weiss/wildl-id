import argparse
import csv
import glob
import json
import subprocess
import sys
import time
from pathlib import Path

try:
    from .remove_empty_images import irrelevant_image_keys
except ImportError:
    from remove_empty_images import irrelevant_image_keys

DEFAULT_PROFILE = "wildl-id"
DEFAULT_REGION = "eu-central-1"
DEFAULT_STACK_NAME = "wildl-id-images"
IMAGES_DIRECTORY = Path(__file__).resolve().parents[2] / "images"


def build_sync_command(
    source: Path,
    bucket: str,
    direction: str,
    delete_extraneous: bool,
    dry_run: bool,
    progress: bool = False,
    exclude_paths: tuple[str, ...] = (),
) -> list[str]:
    # Determine source and destination based on direction
    local_path = f"{source}/"
    s3_path = f"s3://{bucket}/images/"

    if direction == "download":
        src, dst = s3_path, local_path
    else:
        src, dst = local_path, s3_path

    command = [
        "aws",
        "s3",
        "sync",
        src,
        dst,
    ]
    
    # AWS only supports --checksum-algorithm when the destination is an S3 URI
    if direction == "upload":
        command.extend(["--checksum-algorithm", "SHA256"])

    if delete_extraneous:
        command.append("--delete")
    if dry_run:
        command.append("--dryrun")
    if progress:
        command.append("--progress-multiline")
    for path in exclude_paths:
        command.extend(["--exclude", path])
    return command


def build_force_upload_command(
    source: Path, bucket: str, relative_path: str
) -> list[str]:
    source_root = source.resolve()
    relative = Path(relative_path)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError("force-upload path must stay beneath the images directory")

    image_path = source / relative
    if not image_path.resolve().is_relative_to(source_root):
        raise ValueError("force-upload path must stay beneath the images directory")
    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    return [
        "aws",
        "s3",
        "cp",
        str(image_path),
        f"s3://{bucket}/images/{relative.as_posix()}",
        "--checksum-algorithm",
        "SHA256",
    ]


def run_aws(
    command: list[str],
    profile: str,
    region: str,
    *,
    echo_output: bool = True,
    stream_output: bool = False,
) -> subprocess.CompletedProcess:
    command = [
        *command,
        "--profile",
        profile,
        "--region",
        region,
        "--no-cli-pager",
    ]
    try:
        if stream_output:
            return subprocess.run(command, check=True, text=True)
        result = subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as error:
        if error.stdout:
            sys.stdout.write(error.stdout)
        if error.stderr:
            sys.stderr.write(error.stderr)
        raise
    if echo_output:
        if result.stdout:
            sys.stdout.write(result.stdout)
        if result.stderr:
            sys.stderr.write(result.stderr)
    return result


def stack_outputs(stack_name: str, profile: str, region: str) -> dict[str, str]:
    result = run_aws(
        [
            "aws",
            "cloudformation",
            "describe-stacks",
            "--stack-name",
            stack_name,
            "--output",
            "json",
        ],
        profile,
        region,
        echo_output=False,
    )
    try:
        outputs = json.loads(result.stdout)["Stacks"][0]["Outputs"]
    except (IndexError, KeyError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"CloudFormation stack {stack_name} has no outputs"
        ) from error
    return {output["OutputKey"]: output["OutputValue"] for output in outputs}


def deleted_image_identities(path: Path) -> set[tuple[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, strict=True)
        if (
            not reader.fieldnames
            or not {"location_id", "image_file"}.issubset(reader.fieldnames)
            or len(set(reader.fieldnames)) != len(reader.fieldnames)
        ):
            raise ValueError(f"{path.name}: missing or duplicate identity columns")
        identities: set[tuple[str, str]] = set()
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name}: malformed record at line {reader.line_num}")
            identity = (row["location_id"], row["image_file"])
            if any(
                not value.strip()
                or value in {".", ".."}
                or "/" in value
                or "\\" in value
                for value in identity
            ):
                raise ValueError(
                    f"{path.name}: invalid image identity at line {reader.line_num}"
                )
            identities.add(identity)
        return identities


def list_s3_image_keys(bucket: str, profile: str, region: str) -> set[str]:
    keys: set[str] = set()
    tokens: set[str] = set()
    token = None
    while True:
        command = [
            "aws",
            "s3api",
            "list-objects-v2",
            "--bucket",
            bucket,
            "--prefix",
            "images/",
            "--no-paginate",
            "--output",
            "json",
        ]
        if token:
            command.extend(["--continuation-token", token])
        result = run_aws(command, profile, region, echo_output=False)
        try:
            listing = json.loads(result.stdout)
        except json.JSONDecodeError as error:
            raise RuntimeError("Invalid S3 image inventory response") from error
        if not isinstance(listing, dict):
            raise RuntimeError("Invalid S3 image inventory response")
        contents = listing.get("Contents", [])
        if (
            type(listing.get("IsTruncated")) is not bool
            or not isinstance(contents, list)
            or type(listing.get("KeyCount")) is not int
            or listing["KeyCount"] != len(contents)
        ):
            raise RuntimeError("Invalid S3 image inventory response")
        for item in contents:
            if not isinstance(item, dict):
                raise RuntimeError("Invalid S3 image inventory response")
            key = item.get("Key")
            if not isinstance(key, str) or not key.startswith("images/"):
                raise RuntimeError("Invalid S3 image inventory response")
            if key != "images/":
                keys.add(key)
        if listing["IsTruncated"] is False:
            return keys
        token = listing.get("NextContinuationToken")
        if not isinstance(token, str) or not token or token in tokens:
            raise RuntimeError("Invalid S3 continuation token")
        tokens.add(token)


def local_tombstone_paths(
    source: Path, identities: set[tuple[str, str]]
) -> list[Path]:
    if source.is_symlink():
        raise ValueError("image source must not be a symlink")
    paths: list[Path] = []
    for path in sorted(source.glob("*/*/*")):
        if (path.parent.name, path.name) not in identities:
            continue
        relative = path.relative_to(source)
        parent = source
        unsafe_parent = False
        for component in relative.parts[:-1]:
            parent /= component
            unsafe_parent = unsafe_parent or parent.is_symlink()
        if path.is_symlink() or unsafe_parent:
            raise ValueError(f"Tombstoned image path is unsafe: {path}")
        if path.is_file():
            paths.append(path)
    return paths


def remove_local_tombstones(paths: list[Path], dry_run: bool) -> None:
    for path in paths:
        if dry_run:
            print(f"(dryrun) delete local: {path}")
        else:
            path.unlink()


def delete_tombstoned_images(
    bucket: str,
    profile: str,
    region: str,
    identities: set[tuple[str, str]],
    dry_run: bool,
) -> bool:
    if not identities:
        return False
    keys = list_s3_image_keys(bucket, profile, region)
    matching_keys: list[str] = []
    for key in keys:
        parts = key.removeprefix("images/").split("/")
        if len(parts) == 3 and (parts[1], parts[2]) in identities:
            matching_keys.append(key)
    for key in sorted(matching_keys):
        command = ["aws", "s3", "rm", f"s3://{bucket}/{key}"]
        if dry_run:
            command.append("--dryrun")
        run_aws(command, profile, region)
    return bool(matching_keys)


def wait_for_invalidation(
    distribution_id: str, invalidation_id: str, profile: str, region: str
) -> None:
    command = [
        "aws",
        "cloudfront",
        "get-invalidation",
        "--distribution-id",
        distribution_id,
        "--id",
        invalidation_id,
        "--query",
        "Invalidation.Status",
        "--output",
        "text",
    ]
    for attempt in range(30):
        result = run_aws(command, profile, region, echo_output=False)
        status = result.stdout.strip()
        print(f"CloudFront invalidation: {status}", flush=True)
        if status == "Completed":
            return
        if status != "InProgress":
            raise RuntimeError(f"Unexpected CloudFront invalidation status: {status}")
        if attempt < 29:
            time.sleep(20)
    raise TimeoutError("CloudFront invalidation did not complete after 30 checks")


def publish_images(
    stack_name: str,
    profile: str,
    region: str,
    source: Path,
    direction: str,
    delete_extraneous: bool,
    dry_run: bool,
    force_upload: str | None,
    progress: bool = False,
) -> None:
    if direction == "download" and force_upload is not None:
        raise ValueError("--direction download and --force-upload cannot be used together")
    if dry_run and force_upload is not None:
        raise ValueError("--dry-run and --force-upload cannot be used together")

    outputs = stack_outputs(stack_name, profile, region)
    try:
        bucket = outputs["ImagesBucketName"]
        distribution_id = outputs["CloudFrontDistributionId"]
    except KeyError as error:
        raise RuntimeError(
            f"CloudFormation stack output {error.args[0]} is missing"
        ) from error

    deleted_identities = deleted_image_identities(
        source.parent / "labels" / "deleted_images.csv"
    )
    local_paths = local_tombstone_paths(source, deleted_identities)
    # Images the Remove irrelevant button will delete are not uploaded. Downloads
    # still fetch everything.
    irrelevant_paths = (
        local_tombstone_paths(
            source,
            irrelevant_image_keys(source.parent / "labels" / "human_labels.csv"),
        )
        if direction == "upload" and force_upload is None
        else []
    )
    force_upload_command = None
    if force_upload is not None:
        relative = Path(force_upload)
        if len(relative.parts) == 3 and (
            relative.parent.name,
            relative.name,
        ) in deleted_identities:
            raise ValueError("--force-upload cannot target a deleted image")
        force_upload_command = build_force_upload_command(
            source, bucket, force_upload
        )
    remove_local_tombstones(local_paths, dry_run)
    deleted_images_found = delete_tombstoned_images(
        bucket, profile, region, deleted_identities, dry_run
    )

    if force_upload_command is not None:
        transfer_command = force_upload_command
    else:
        excluded_paths = tuple(
            glob.escape(path.relative_to(source).as_posix())
            for path in (
                *(local_paths if dry_run else ()),
                *irrelevant_paths,
            )
        )
        transfer_command = build_sync_command(
            source,
            bucket,
            direction,
            delete_extraneous,
            dry_run,
            progress,
            excluded_paths,
        )
    
    run_aws(transfer_command, profile, region, stream_output=progress)

    if not dry_run and (direction == "upload" or deleted_images_found):
        result = run_aws(
            [
                "aws",
                "cloudfront",
                "create-invalidation",
                "--distribution-id",
                distribution_id,
                "--paths",
                "/*",
            ],
            profile,
            region,
            echo_output=not progress,
        )
        if progress:
            try:
                invalidation_id = json.loads(result.stdout)["Invalidation"]["Id"]
            except (KeyError, json.JSONDecodeError) as error:
                raise RuntimeError(
                    "CloudFront invalidation response has no ID"
                ) from error
            wait_for_invalidation(distribution_id, invalidation_id, profile, region)


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync images between local storage and S3.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--force-upload", metavar="RELATIVE_PATH")
    
    parser.add_argument(
        "--direction",
        choices=["upload", "download"],
        default="upload",
        help="Direction of the sync operation (default: upload)",
    )
    parser.add_argument(
        "--delete-extraneous",
        action="store_true",
        help="Delete target files that don't exist in the source location",
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        help="show transfer progress and wait for CloudFront invalidation",
    )
    parser.add_argument("--stack-name", default=DEFAULT_STACK_NAME)
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--region", default=DEFAULT_REGION)
    arguments = parser.parse_args()
    try:
        publish_images(
            arguments.stack_name,
            arguments.profile,
            arguments.region,
            IMAGES_DIRECTORY,
            arguments.direction,
            arguments.delete_extraneous,
            arguments.dry_run,
            arguments.force_upload,
            arguments.progress,
        )
    except (
        FileNotFoundError,
        RuntimeError,
        ValueError,
        csv.Error,
        subprocess.CalledProcessError,
    ) as error:
        parser.exit(1, f"sync-images: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
