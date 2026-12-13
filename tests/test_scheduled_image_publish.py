import contextlib
import importlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.background.job_control import exclusive_run, request_path, request_run


class ScheduledImagePublishTests(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module("src.background.scheduled_image_publish")
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.lock_path = Path(self.directory.name) / "mail-job.lock"
        self.requests_dir = Path(self.directory.name) / "requests"
        self.pause = Path(self.directory.name) / "image-publish.paused"
        for name, value in (
            ("REQUESTS_DIR", self.requests_dir), ("LOG_DIR", Path(self.directory.name)),
        ):
            patcher = patch.object(self.module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_publisher_runs_while_image_job_lock_is_held(self):
        def publish():
            with exclusive_run(self.lock_path) as acquired:
                self.assertFalse(acquired)
            return 0

        with (
            patch.object(self.module, "LOCK_PATH", self.lock_path),
            patch.object(self.module, "publish_main", side_effect=publish),
        ):
            self.assertEqual(self.module.main(), 0)

    def test_busy_image_job_fails_without_publishing(self):
        stderr = io.StringIO()
        with (
            exclusive_run(self.lock_path) as acquired,
            patch.object(self.module, "LOCK_PATH", self.lock_path),
            patch.object(self.module, "publish_main") as publish,
            contextlib.redirect_stderr(stderr),
        ):
            self.assertTrue(acquired)
            self.assertNotEqual(self.module.main(), 0)
        publish.assert_not_called()
        self.assertIn("image job", stderr.getvalue())

    def test_publisher_failure_is_propagated(self):
        with (
            patch.object(self.module, "LOCK_PATH", self.lock_path),
            patch.object(self.module, "publish_main", return_value=1),
        ):
            self.assertEqual(self.module.main(), 1)

    def test_paused_scheduled_publish_skips(self):
        self.pause.touch()
        with (
            patch.object(self.module, "LOCK_PATH", self.lock_path),
            patch.object(self.module, "publish_main") as publish,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(self.module.main(), 0)
        publish.assert_not_called()
        self.assertIn("paused", output.getvalue())

    def test_requested_publish_runs_while_paused(self):
        self.pause.touch()
        request_run("image-publish", self.requests_dir)
        with (
            patch.object(self.module, "LOCK_PATH", self.lock_path),
            patch.object(self.module, "publish_main", return_value=0) as publish,
        ):
            self.assertEqual(self.module.main(), 0)
        publish.assert_called_once_with()
        self.assertFalse(request_path("image-publish", self.requests_dir).exists())


if __name__ == "__main__":
    unittest.main()
