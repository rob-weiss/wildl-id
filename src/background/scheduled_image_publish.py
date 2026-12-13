"""Publish images while excluding other image-processing jobs."""

import sys

from .job_control import (
    LOCK_PATH, LOG_DIR, REQUESTS_DIR, consume_request, exclusive_run, is_paused, pause_path,
)
from ..labelling.publish_images import main as publish_main


def main(requests_dir=None, log_dir=None) -> int:
    requested = consume_request("image-publish", requests_dir or REQUESTS_DIR)
    if is_paused(pause_path("image-publish", log_dir or LOG_DIR)) and not requested:
        print("Automatic image-publish runs are paused; skipping this run.")
        return 0
    with exclusive_run(LOCK_PATH) as acquired:
        if not acquired:
            print("Another image job is running; retrying the publish later.", file=sys.stderr)
            return 1
        return publish_main()


if __name__ == "__main__":
    raise SystemExit(main())
