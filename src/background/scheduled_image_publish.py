"""Publish images while excluding other image-processing jobs."""

import os
import subprocess
import sys
import time

from .job_control import (
    LOCK_PATH, LOG_DIR, REQUESTS_DIR, consume_request, exclusive_run, is_paused, pause_path,
    request_run,
)
from ..labelling.publish_images import main as publish_main


def main(requests_dir=None, log_dir=None, *, manual=None) -> int:
    requested = (
        consume_request("image-publish", requests_dir or REQUESTS_DIR)
        if manual is None else manual
    )
    if is_paused(pause_path("image-publish", log_dir or LOG_DIR)) and not requested:
        print("Automatic image-publish runs are paused; skipping this run.")
        return 0
    with exclusive_run(LOCK_PATH) as acquired:
        if not acquired:
            print("Another image job is running; retrying the publish later.", file=sys.stderr)
            return 1
        status = publish_main()
        if status == 0 and requested:
            # Re-check consistency now that the manual upload has landed in S3.
            request_run("data-consistency", requests_dir or REQUESTS_DIR)
        return status


def run_with_retries() -> int:
    requested = consume_request("image-publish", REQUESTS_DIR)
    environment = os.environ.copy()
    environment["WILDL_ID_PUBLISH_ATTEMPT"] = "manual" if requested else "scheduled"
    command = [sys.executable, "-m", "src.background.scheduled_image_publish"]
    for attempt in range(3):
        try:
            result = subprocess.run(command, env=environment, check=False)
            if result.returncode == 0:
                return 0
            print(f"Image publishing attempt {attempt + 1} failed (exit {result.returncode}).", file=sys.stderr)
        except OSError as error:
            print(f"Image publishing attempt {attempt + 1} could not start: {error}", file=sys.stderr)
        if attempt < 2:
            print("Retrying image publishing in 5 minutes.", file=sys.stderr)
            time.sleep(300)
    return 1


if __name__ == "__main__":
    attempt = os.environ.get("WILDL_ID_PUBLISH_ATTEMPT")
    if attempt is None:
        raise SystemExit(run_with_retries())
    if attempt not in ("manual", "scheduled"):
        raise SystemExit("Invalid image publishing attempt mode")
    raise SystemExit(main(manual=attempt == "manual"))
