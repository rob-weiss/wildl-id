"""Publish images while excluding other image-processing jobs."""

import sys

from .job_control import LOCK_PATH, exclusive_run
from ..labelling.publish_images import main as publish_main


def main() -> int:
    with exclusive_run(LOCK_PATH) as acquired:
        if not acquired:
            print("Another image job is running; retrying the publish later.", file=sys.stderr)
            return 1
        return publish_main()


if __name__ == "__main__":
    raise SystemExit(main())
