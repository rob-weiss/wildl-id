import plistlib
import json
import time
import tempfile
import unittest
from importlib import import_module
from datetime import UTC
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from web import background

job_control = import_module("src.background.job_control")
installer = import_module("macos.launchd.install")

STDERR = (
    "Processing images:   7%|▋         | 7/100 [00:14<03:10,  2.05s/it]\r"
    "Processing images:  24%|██▍       | 24/100 [00:47<02:26,  1.93s/it]\r"
)
STDOUT = """
======================================================================
🦌  WILDLIFE CAMERA IMAGE ANALYSIS SYSTEM  🦌
======================================================================
Downloaded 1 images; skipped 0 duplicates
Sent 0 push alerts

======================================================================
🦌  WILDLIFE CAMERA IMAGE ANALYSIS SYSTEM  🦌
======================================================================
Downloaded 2 images; skipped 1 duplicates
Moving 2 images to images/ (image_0030251.jpg .. image_0030252.jpg)
Automatically labelling 100 of 17360 pending images (newest first) into x.csv
Found 100 total images in 5 locations, processing 100 images
"""


class BackgroundStatusTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.lock = self.root / "mail-job.lock"
        self.pause = self.root / "mail-job.paused"
        self.stdout = self.root / "stdout.log"
        self.stderr = self.root / "stderr.log"
        self.stdout.write_text(STDOUT, encoding="utf-8")
        self.stderr.write_text(STDERR, encoding="utf-8")
        self.plist = self.root / "agent.plist"
        self.plist.write_bytes(
            plistlib.dumps(
                {
                    "ProgramArguments": [
                        "/env/python",
                        "/repo/wildl_id.py",
                        "--download",
                    ],
                    "WorkingDirectory": str(self.root),
                    "StandardOutPath": str(self.stdout),
                    "StandardErrorPath": str(self.stderr),
                }
            )
        )

    def status(self):
        return background.mail_job_status(
            lock_path=self.lock,
            pause_path=self.pause,
            plist_path=self.plist,
        )

    def test_idle_status_lists_latest_run_events_without_progress(self):
        status = self.status()

        self.assertIsNone(status.running_pid)
        self.assertFalse(status.paused)
        self.assertIsNone(status.progress)
        self.assertEqual(
            status.events,
            [
                "Downloaded 2 images; skipped 1 duplicates",
                "Moving 2 images to images/ (image_0030251.jpg .. image_0030252.jpg)",
                "Automatically labelling 100 of 17360 pending images (newest first)",
            ],
        )
        self.assertIsNotNone(status.last_activity)
        self.assertEqual(status.last_activity.tzinfo, UTC)

    def test_running_status_reports_labelling_progress(self):
        job_control.set_paused(True, self.pause)
        with job_control.exclusive_run(self.lock):
            status = self.status()

        self.assertIsNotNone(status.running_pid)
        self.assertTrue(status.paused)
        self.assertEqual(status.progress, (24, 100, "02:26"))

    def test_previous_runs_finished_bar_is_not_shown_while_loading(self):
        self.stderr.write_text(
            STDERR + "Processing images: 100%|███| 100/100 [03:10<00:00,  1.9s/it]\n",
            encoding="utf-8",
        )
        with job_control.exclusive_run(self.lock):
            self.assertIsNone(self.status().progress)

    def test_run_now_starts_installed_command_as_manual_run(self):
        calls = []

        def popen(arguments, **kwargs):
            calls.append((arguments, kwargs))
            return SimpleNamespace(poll=lambda: None)

        message = background.run_now(self.plist, self.lock, popen=popen)

        self.assertEqual(message, "Mail job started")
        arguments, kwargs = calls[0]
        self.assertEqual(
            arguments, ["/env/python", "/repo/wildl_id.py", "--download", "--manual"]
        )
        self.assertEqual(kwargs["cwd"], str(self.root))
        self.assertTrue(kwargs["start_new_session"])

    def test_run_now_refuses_while_job_runs(self):
        def popen(*args, **kwargs):
            raise AssertionError("must not start a second run")

        with job_control.exclusive_run(self.lock):
            message = background.run_now(self.plist, self.lock, popen=popen)

        self.assertEqual(message, "Mail job is already running")

    def test_manual_relabelling_starts_label_command_without_download(self):
        calls = []

        def popen(arguments, **kwargs):
            calls.append((arguments, kwargs))

        message = background.run_labelling_now(self.plist, self.lock, popen=popen)

        self.assertEqual(message, "Labelling started")
        self.assertEqual(calls[0][0], ["/env/python", "/repo/wildl_id.py", "--label"])
        self.assertTrue(calls[0][1]["start_new_session"])

    def test_manual_relabelling_refuses_while_mail_job_runs(self):
        with job_control.exclusive_run(self.lock):
            message = background.run_labelling_now(self.plist, self.lock)
        self.assertIn("already running", message)

    def test_agent_status_reads_launchd_state(self):
        output = "gui/501/x = {\n\tstate = running\n\truns = 3\n\tpid = 4242\n}\n"

        def runner(arguments, **kwargs):
            return SimpleNamespace(returncode=0, stdout=output)

        self.assertEqual(
            background.agent_status("x", runner=runner), "running (pid 4242)"
        )
        self.assertEqual(
            background.agent_status(
                "x", runner=lambda *a, **k: SimpleNamespace(returncode=113, stdout="")
            ),
            "not installed",
        )

        def missing(*args, **kwargs):
            raise FileNotFoundError("launchctl")

        self.assertEqual(background.agent_status("x", runner=missing), "unavailable")

    def test_agent_labels_match_installer(self):
        self.assertEqual(background.MAIL_AGENT, installer.LABEL)
        self.assertEqual(background.WEB_AGENT, installer.WEB_LABEL)

    def test_container_reports_host_scheduler_and_its_own_web_process(self):
        snapshot = self.root / "services.json"
        snapshot.write_text(json.dumps({
            "checked": time.time(),
            "scheduler": "active (waiting)",
            "mail_job": "idle; last result: success (exit 0)",
        }))
        with patch.dict("os.environ", {"WILDL_ID_HOST_STATUS": str(snapshot)}):
            self.assertEqual(background.agent_status(background.MAIL_AGENT), "active (waiting)")
            self.assertEqual(background.agent_status(background.WEB_AGENT), "running")

    def test_container_does_not_report_old_or_missing_snapshot_as_active(self):
        snapshot = self.root / "services.json"
        with patch.dict("os.environ", {"WILDL_ID_HOST_STATUS": str(snapshot)}):
            self.assertIn("missing", background.agent_status(background.MAIL_AGENT))
            snapshot.write_text(json.dumps({"checked": time.time() - 120, "scheduler": "active"}))
            self.assertIn("stale", background.agent_status(background.MAIL_AGENT))
            snapshot.write_text("{")
            self.assertIn("invalid", background.agent_status(background.MAIL_AGENT))

    def test_container_reads_linux_mail_logs_and_last_service_result(self):
        snapshot = self.root / "services.json"
        snapshot.write_text(json.dumps({
            "checked": time.time(),
            "scheduler": "active (waiting)",
            "mail_job": "failed; last result: exit-code (exit 1)",
        }))
        with patch.dict("os.environ", {
            "WILDL_ID_HOST_STATUS": str(snapshot),
            "WILDL_ID_MAIL_LOG_DIR": str(self.root),
        }):
            status = self.status()
        self.assertIn("Downloaded 2 images; skipped 1 duplicates", status.events)
        self.assertEqual(status.service_state, "failed; last result: exit-code (exit 1)")

    def test_host_snapshot_reports_running_and_failed_jobs(self):
        publisher = import_module("src.background.service_status")
        output = (
            "Id=wildl-id-mail-downloader.timer\nActiveState=active\nSubState=waiting\n\n"
            "Id=wildl-id-mail-downloader.service\nActiveState=activating\n"
            "MainPID=123\nResult=success\nExecMainStatus=0\n"
        )
        with patch.object(publisher.subprocess, "run", return_value=SimpleNamespace(stdout=output)):
            status = publisher.collect_status()
        self.assertEqual(status["scheduler"], "active (waiting)")
        self.assertEqual(status["mail_job"], "running (pid 123)")
        output = output.replace("ActiveState=activating", "ActiveState=failed").replace(
            "MainPID=123\nResult=success\nExecMainStatus=0",
            "MainPID=0\nResult=exit-code\nExecMainStatus=1",
        )
        with patch.object(publisher.subprocess, "run", return_value=SimpleNamespace(stdout=output)):
            self.assertEqual(publisher.collect_status()["mail_job"], "failed; last result: exit-code (exit 1)")


if __name__ == "__main__":
    unittest.main()
