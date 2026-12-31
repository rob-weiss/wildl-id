import contextlib
import importlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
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

    def test_manual_publish_requests_consistency_check_after_success(self):
        request_run("image-publish", self.requests_dir)
        with (
            patch.object(self.module, "LOCK_PATH", self.lock_path),
            patch.object(self.module, "publish_main", return_value=0),
        ):
            self.assertEqual(self.module.main(manual=True), 0)
        self.assertTrue(request_path("data-consistency", self.requests_dir).exists())

    def test_scheduled_publish_does_not_request_consistency_check(self):
        with (
            patch.object(self.module, "LOCK_PATH", self.lock_path),
            patch.object(self.module, "publish_main", return_value=0),
        ):
            self.assertEqual(self.module.main(manual=False), 0)
        self.assertFalse(request_path("data-consistency", self.requests_dir).exists())

    def test_failed_manual_publish_does_not_request_consistency_check(self):
        with (
            patch.object(self.module, "LOCK_PATH", self.lock_path),
            patch.object(self.module, "publish_main", return_value=1),
        ):
            self.assertEqual(self.module.main(manual=True), 1)
        self.assertFalse(request_path("data-consistency", self.requests_dir).exists())

    def test_attempt_does_not_consume_a_new_request(self):
        self.pause.touch()
        request_run("image-publish", self.requests_dir)
        with (
            patch.object(self.module, "LOCK_PATH", self.lock_path),
            patch.object(self.module, "publish_main", return_value=0) as publish,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(self.module.main(manual=False), 0)
            publish.assert_not_called()
            self.assertEqual(self.module.main(manual=True), 0)
            publish.assert_called_once_with()
        self.assertTrue(request_path("image-publish", self.requests_dir).exists())

    def test_manual_request_remains_manual_across_retries(self):
        self.pause.touch()
        request_run("image-publish", self.requests_dir)
        with (
            patch("subprocess.run", side_effect=[
                SimpleNamespace(returncode=1),
                SimpleNamespace(returncode=1),
                SimpleNamespace(returncode=0),
            ]) as run,
            patch("time.sleep") as sleep,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(self.module.run_with_retries(), 0)
        self.assertEqual(run.call_count, 3)
        self.assertTrue(all(
            call.kwargs["env"]["WILDL_ID_PUBLISH_ATTEMPT"] == "manual"
            for call in run.call_args_list
        ))
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [300, 300])
        self.assertFalse(request_path("image-publish", self.requests_dir).exists())

    def test_retry_limit_reports_failure_after_three_attempts(self):
        with (
            patch("subprocess.run", return_value=SimpleNamespace(returncode=1)) as run,
            patch("time.sleep") as sleep,
            contextlib.redirect_stderr(io.StringIO()) as stderr,
        ):
            self.assertNotEqual(self.module.run_with_retries(), 0)
        self.assertEqual(run.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertIn("failed", stderr.getvalue().lower())


if __name__ == "__main__":
    unittest.main()
