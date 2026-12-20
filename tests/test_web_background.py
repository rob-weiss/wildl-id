import io
import json
import plistlib
import subprocess
import time
import tempfile
import unittest
from importlib import import_module
from datetime import UTC
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.background import job_control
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
        requested_patch = patch.dict(background._requested_at, clear=True)
        requested_patch.start()
        self.addCleanup(requested_patch.stop)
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

    def test_tunnel_status_distinguishes_connector_and_live_connections(self):
        publisher = import_module("src.background.service_status")
        for state, http_status, body, expected_connector, expected_connection in (
            ("running", 200, b'{"readyConnections":4}', "running", "connected (4 connections)"),
            ("running", 503, b'{"readyConnections":0}', "running", "not connected"),
            ("exited", None, b"", "not running (exited)", "not connected"),
        ):
            response = SimpleNamespace(status=http_status, read=lambda _size: body)
            connection = unittest.mock.MagicMock()
            connection.getresponse.return_value = response
            with (
                self.subTest(state=state, http_status=http_status),
                patch.object(publisher.subprocess, "run", side_effect=[
                    SimpleNamespace(stdout="container-id\n"),
                    SimpleNamespace(stdout=f"{state} 172.19.0.3\n"),
                ]),
                patch.object(publisher.http.client, "HTTPConnection", return_value=connection),
            ):
                result = publisher.collect_tunnel_status()
            self.assertEqual(result["tunnel_connector"], expected_connector)
            self.assertEqual(result["tunnel_connection"], expected_connection)

    def test_tunnel_status_reports_unavailable_and_invalid_probes(self):
        publisher = import_module("src.background.service_status")
        for body in (b"{}", b'{"readyConnections":true}', b'{"readyConnections":0}'):
            response = SimpleNamespace(status=200, read=lambda _size: body)
            connection = unittest.mock.MagicMock()
            connection.getresponse.return_value = response
            with (
                self.subTest(body=body),
                patch.object(publisher.subprocess, "run", side_effect=[
                    SimpleNamespace(stdout="container-id"),
                    SimpleNamespace(stdout="running 172.19.0.3"),
                ]),
                patch.object(publisher.http.client, "HTTPConnection", return_value=connection),
            ):
                self.assertIn("unavailable", publisher.collect_tunnel_status()["tunnel_connection"])
        with patch.object(publisher.subprocess, "run", side_effect=OSError("docker unavailable")):
            self.assertIn("unavailable", publisher.collect_tunnel_status()["tunnel_connector"])
        with patch.object(publisher.subprocess, "run", return_value=SimpleNamespace(stdout="")):
            result = publisher.collect_tunnel_status()
            self.assertEqual(result["tunnel_connector"], "not installed")
            self.assertEqual(result["tunnel_connection"], "not connected")

    def test_tunnel_credential_readiness_does_not_read_secrets(self):
        publisher = import_module("src.background.service_status")
        with patch.object(publisher, "_credential_present", return_value=True) as search:
            self.assertEqual(publisher.tunnel_credential_readiness("unlocked"), "ready")
            self.assertIn("locked", publisher.tunnel_credential_readiness("locked"))
            self.assertEqual(search.call_count, 1)
        with patch.object(publisher, "_credential_present", return_value=False):
            self.assertIn("missing", publisher.tunnel_credential_readiness("unlocked"))
        with patch.object(publisher, "_credential_present", side_effect=OSError()):
            self.assertIn("unavailable", publisher.tunnel_credential_readiness("unlocked"))

    def test_host_snapshot_includes_tunnel_status_and_helper_failure(self):
        publisher = import_module("src.background.service_status")
        output = (
            "Id=wildl-id-mail-downloader.timer\nActiveState=active\nSubState=waiting\n\n"
            "Id=wildl-id-mail-downloader.service\nActiveState=inactive\nMainPID=0\n\n"
            "Id=wildl-id-image-publish.timer\nActiveState=active\nSubState=waiting\n\n"
            "Id=wildl-id-image-publish.service\nActiveState=inactive\nMainPID=0\n\n"
            "Id=wildl-id-cloudflared.service\nLoadState=loaded\nActiveState=failed\nSubState=failed\n"
        )
        with (
            patch.object(publisher.subprocess, "run", return_value=SimpleNamespace(stdout=output)),
            patch.object(publisher, "collect_mail_readiness", return_value={"keyring": "locked"}),
            patch.object(publisher, "collect_tunnel_status", return_value={
                "tunnel_connector": "running", "tunnel_connection": "connected (4 connections)",
            }),
        ):
            status = publisher.collect_status()
        self.assertEqual(status["tunnel_helper"], "failed (failed)")
        self.assertIn("keyring locked", status["tunnel_credential"])
        self.assertEqual(status["tunnel_connector"], "running")
        self.assertEqual(status["tunnel_connection"], "connected (4 connections)")

    def test_consistency_result_shows_findings_and_stale_failures(self):
        state = self.root / "data-consistency.json"
        host = self.root / "service-status.json"
        findings = {
            "duplicate_annotations": {"count": 1, "examples": ["Forest/image.jpg"]},
            "differing_annotations": {"count": 0, "examples": []},
            "missing_originals": {"count": 0, "examples": []},
            "local_only": {"count": 0, "examples": []},
            "cloud_only": {"count": 0, "examples": []},
        }
        with patch.dict("os.environ", {"WILDL_ID_HOST_STATUS": str(host)}):
            self.assertIn("missing", background.consistency_result()["status"])
            state.write_text(json.dumps({"checked": time.time(), "outcome": "complete", "findings": findings}))
            result = background.consistency_result()
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["findings"]["duplicate_annotations"]["count"], 1)
            state.write_text(json.dumps({"checked": time.time() - 3 * 86400, "outcome": "complete", "findings": findings}))
            self.assertIn("stale", background.consistency_result()["status"])
            state.write_text(json.dumps({"checked": time.time(), "outcome": "failed", "error": "cloud unavailable"}))
            self.assertIn("failed", background.consistency_result()["status"])
            state.write_text(json.dumps({
                "checked": time.time(), "outcome": "failed", "error": "cloud unavailable",
                "last_complete": {"checked": time.time() - 86400, "outcome": "complete", "findings": findings},
            }))
            result = background.consistency_result()
            self.assertIn("failed", result["status"])
            self.assertEqual(result["findings"]["duplicate_annotations"]["count"], 1)
            self.assertIn("previous", result["findings_status"])
            state.write_text('{"outcome": "complete"}')
            self.assertIn("invalid", background.consistency_result()["status"])

    def test_host_snapshot_includes_consistency_timer_and_failed_job(self):
        publisher = import_module("src.background.service_status")
        output = (
            "Id=wildl-id-mail-downloader.timer\nActiveState=active\nSubState=waiting\n\n"
            "Id=wildl-id-mail-downloader.service\nActiveState=inactive\nMainPID=0\n\n"
            "Id=wildl-id-image-publish.timer\nActiveState=active\nSubState=waiting\n\n"
            "Id=wildl-id-image-publish.service\nActiveState=inactive\nMainPID=0\n\n"
            "Id=wildl-id-data-consistency.timer\nLoadState=loaded\nActiveState=active\n"
            "SubState=waiting\nNextElapseUSecRealtime=tomorrow\n\n"
            "Id=wildl-id-data-consistency.service\nLoadState=loaded\nActiveState=failed\n"
            "MainPID=0\nResult=exit-code\nExecMainStatus=1\n"
        )
        with (
            patch.object(publisher, "collect_mail_readiness", return_value={}),
            patch.object(publisher, "timer_schedule", return_value={
                "wildl-id-data-consistency.timer": "🕒 15. Dec 26 05:00",
            }),
            patch.object(publisher.subprocess, "run", return_value=SimpleNamespace(stdout=output)),
        ):
            status = publisher.collect_status()
        self.assertEqual(status["consistency_scheduler"], "active (waiting)")
        self.assertEqual(status["consistency_next"], "🕒 15. Dec 26 05:00")
        self.assertIn("failed", status["consistency_job"])

    def test_host_snapshot_formats_systemd_dates_in_berlin_time(self):
        publisher = import_module("src.background.service_status")
        output = (
            "Id=wildl-id-mail-downloader.timer\nActiveState=active\nSubState=waiting\n\n"
            "Id=wildl-id-mail-downloader.service\nActiveState=inactive\nMainPID=0\n\n"
            "Id=wildl-id-image-publish.timer\nLoadState=loaded\nActiveState=active\n"
            "SubState=waiting\nNextElapseUSecRealtime=scheduled\n\n"
            "Id=wildl-id-image-publish.service\nLoadState=loaded\nActiveState=inactive\n"
            "MainPID=0\nResult=success\nExecMainStatus=0\n"
            "ExecMainExitTimestamp=@1797243645\n\n"
            "Id=wildl-id-data-consistency.timer\nLoadState=loaded\nActiveState=active\n"
            "SubState=waiting\nNextElapseUSecRealtime=scheduled\n\n"
            "Id=wildl-id-data-consistency.service\nLoadState=loaded\nActiveState=inactive\n"
            "MainPID=0\nResult=success\nExecMainExitTimestamp=@1782907200\n"
        )
        timers = json.dumps([
            {"unit": "wildl-id-image-publish.timer", "next": 1797300000000000},
            {"unit": "wildl-id-data-consistency.timer", "next": 1782900000000000},
        ])
        def systemctl(command, **_kwargs):
            if command[2] == "show":
                self.assertIn("--timestamp=unix", command)
                return SimpleNamespace(stdout=output)
            self.assertEqual(command[2], "list-timers")
            return SimpleNamespace(stdout=timers)

        with (
            patch.object(publisher, "collect_mail_readiness", return_value={}),
            patch.object(publisher.subprocess, "run", side_effect=systemctl),
        ):
            status = publisher.collect_status()
        self.assertEqual(status["image_next"], "🕒 15. Dec 26 03:00")
        self.assertEqual(status["image_job"], "last result: success (exit 0); finished 🕒 14. Dec 26 11:20")
        self.assertEqual(status["consistency_next"], "🕒 1. Jul 26 12:00")
        self.assertEqual(status["consistency_job"], "finished 🕒 1. Jul 26 14:00")

    def test_invalid_timer_data_is_unavailable_not_a_date(self):
        publisher = import_module("src.background.service_status")
        for output in (
            '[{"unit":"wildl-id-image-publish.timer","next":"invalid"}]',
            '[{"unit":"wildl-id-image-publish.timer"}]',
            "not json",
        ):
            with (
                self.subTest(output=output),
                patch.object(publisher.subprocess, "run", return_value=SimpleNamespace(stdout=output)),
            ):
                result = publisher.timer_schedule(["wildl-id-image-publish.timer"])
            self.assertIn("unavailable", result["wildl-id-image-publish.timer"])

    def test_invalid_completion_time_is_reported_as_unavailable(self):
        publisher = import_module("src.background.service_status")
        self.assertIn("unavailable", publisher.completion_time("invalid"))

    def test_host_snapshot_reports_chat_model_and_bridge_health(self):
        publisher = import_module("src.background.service_status")
        base = (
            "Id=wildl-id-mail-downloader.timer\nActiveState=active\nSubState=waiting\n\n"
            "Id=wildl-id-mail-downloader.service\nActiveState=inactive\nMainPID=0\n\n"
            "Id=wildl-id-image-publish.timer\nActiveState=active\nSubState=waiting\n\n"
            "Id=wildl-id-image-publish.service\nActiveState=inactive\nMainPID=0\n\n"
            "Id=wildl-id-model.service\nLoadState=loaded\nActiveState=active\nSubState=running\n\n"
            "Id=wildl-id-sightings-bridge.service\nLoadState=loaded\n"
            "ActiveState=failed\nSubState=failed\n"
        )
        with (
            patch.object(publisher, "collect_mail_readiness", return_value={}),
            patch.object(publisher.subprocess, "run", return_value=SimpleNamespace(stdout=base)) as run,
            patch("urllib.request.urlopen", return_value=io.BytesIO(
                b'{"models":[{"name":"qwen2.5-coder:1.5b"}]}'
            )),
        ):
            status = publisher.collect_status()
        self.assertIn("wildl-id-model.service", run.call_args.args[0])
        self.assertIn("wildl-id-sightings-bridge.service", run.call_args.args[0])
        self.assertEqual(status["chat_model"], "ready (qwen2.5-coder:1.5b)")
        self.assertEqual(status["chat_bridge"], "failed (failed)")

    def test_chat_model_status_reports_missing_model_and_unreachable_server(self):
        publisher = import_module("src.background.service_status")
        output = (
            "Id=wildl-id-mail-downloader.timer\nActiveState=active\nSubState=waiting\n\n"
            "Id=wildl-id-mail-downloader.service\nActiveState=inactive\nMainPID=0\n\n"
            "Id=wildl-id-image-publish.timer\nActiveState=active\nSubState=waiting\n\n"
            "Id=wildl-id-image-publish.service\nActiveState=inactive\nMainPID=0\n\n"
            "Id=wildl-id-model.service\nLoadState=loaded\nActiveState=active\nSubState=running\n"
        )
        with (
            patch.object(publisher, "collect_mail_readiness", return_value={}),
            patch.object(publisher.subprocess, "run", return_value=SimpleNamespace(stdout=output)),
            patch("urllib.request.urlopen") as request,
        ):
            request.return_value = io.BytesIO(b'{"models":[]}')
            status = publisher.collect_status()
            self.assertEqual(status["chat_model"], "not ready (qwen2.5-coder:1.5b not installed)")
            self.assertEqual(status["chat_bridge"], "not installed")
            request.side_effect = OSError("connection refused")
            self.assertEqual(publisher.collect_status()["chat_model"], "unavailable (model server unreachable or invalid response)")
            request.side_effect = None
            request.return_value = io.BytesIO(b'{"models":null}')
            self.assertEqual(publisher.collect_status()["chat_model"], "unavailable (model server unreachable or invalid response)")
            request.reset_mock()
            stopped = output.replace("ActiveState=active\nSubState=running", "ActiveState=inactive\nSubState=dead")
            publisher.subprocess.run.return_value = SimpleNamespace(stdout=stopped)
            self.assertEqual(publisher.collect_status()["chat_model"], "not ready (model service inactive)")
            request.assert_not_called()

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

    def test_linux_run_now_writes_mail_request(self):
        requests = self.root / "requests"
        with (
            patch.dict("os.environ", {"WILDL_ID_HOST_STATUS": str(self.root / "host.json")}),
            patch.object(job_control, "REQUESTS_DIR", requests),
        ):
            self.assertEqual(background.run_now(self.plist, self.lock), "Mail job requested")
            self.assertEqual(background.run_labelling_now(self.plist, self.lock), "Labelling requested")
        self.assertTrue((requests / "mail-job").exists())
        self.assertTrue((requests / "labelling").exists())

    def test_second_request_reports_already_requested(self):
        requests = self.root / "requests"
        self.assertEqual(background.request_job("image-publish", requests), "Image publishing requested")
        self.assertEqual(
            background.request_job("image-publish", requests), "Image publishing is already requested"
        )
        self.assertEqual(background.job_state("image-publish", requests), "requested")

    def test_consumed_request_counts_as_running_until_snapshot_catches_up(self):
        requests = self.root / "requests"
        host = self.root / "host.json"
        host.write_text(json.dumps({"checked": time.time(), "image_job": "inactive"}))
        with (
            patch.dict("os.environ", {"WILDL_ID_HOST_STATUS": str(host)}),
            patch.object(background.time, "time", return_value=1000.0),
        ):
            background.request_job("image-publish", requests)
        (requests / "image-publish").unlink()
        with patch.dict("os.environ", {"WILDL_ID_HOST_STATUS": str(host)}):
            with patch.object(background.time, "time", return_value=1010.0):
                self.assertEqual(background.job_state("image-publish", requests), "running")
                self.assertEqual(
                    background.request_job("image-publish", requests),
                    "Image publishing is already running",
                )
            with patch.object(background.time, "time", return_value=1030.0):
                self.assertEqual(background.job_state("image-publish", requests), "idle")

    def test_running_job_is_not_requested(self):
        requests = self.root / "requests"
        host = self.root / "host.json"
        host.write_text(json.dumps({"checked": time.time(), "image_job": "running (pid 5)"}))
        with patch.dict("os.environ", {"WILDL_ID_HOST_STATUS": str(host)}):
            self.assertEqual(background.job_state("image-publish", requests), "running")
            self.assertEqual(
                background.request_job("image-publish", requests),
                "Image publishing is already running",
            )
        self.assertFalse((requests / "image-publish").exists())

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
            "MainPID=123\nResult=success\nExecMainStatus=0\n\n"
            "Id=wildl-id-image-publish.timer\nLoadState=loaded\nActiveState=active\n"
            "SubState=waiting\nNextElapseUSecRealtime=Mon 2026-12-14 03:00:00 CET\n\n"
            "Id=wildl-id-image-publish.service\nLoadState=loaded\nActiveState=inactive\n"
            "MainPID=0\nResult=success\nExecMainStatus=0\n"
            "ExecMainExitTimestamp=@1797243645\n"
        )
        with (
            patch.object(publisher, "collect_mail_readiness", return_value={}),
            patch.object(publisher, "timer_schedule", return_value={
                "wildl-id-image-publish.timer": "🕒 14. Dec 26 03:00",
            }),
            patch.object(publisher.subprocess, "run", return_value=SimpleNamespace(stdout=output)),
        ):
            status = publisher.collect_status()
        self.assertEqual(status["scheduler"], "active (waiting)")
        self.assertEqual(status["mail_job"], "running (pid 123)")
        self.assertEqual(status["image_scheduler"], "active (waiting)")
        self.assertEqual(status["image_next"], "🕒 14. Dec 26 03:00")
        self.assertIn("success", status["image_job"])
        output = output.replace("ActiveState=activating", "ActiveState=failed").replace(
            "MainPID=123\nResult=success\nExecMainStatus=0",
            "MainPID=0\nResult=exit-code\nExecMainStatus=1",
        )
        with (
            patch.object(publisher, "collect_mail_readiness", return_value={}),
            patch.object(publisher, "timer_schedule", return_value={}),
            patch.object(publisher.subprocess, "run", return_value=SimpleNamespace(stdout=output)),
        ):
            self.assertEqual(publisher.collect_status()["mail_job"], "failed; last result: exit-code (exit 1)")

    def test_host_snapshot_reports_labelling_job(self):
        publisher = import_module("src.background.service_status")
        output = (
            "Id=wildl-id-mail-downloader.timer\nActiveState=active\nSubState=waiting\n\n"
            "Id=wildl-id-mail-downloader.service\nActiveState=inactive\nMainPID=0\n\n"
            "Id=wildl-id-image-publish.timer\nActiveState=active\nSubState=waiting\n\n"
            "Id=wildl-id-image-publish.service\nActiveState=inactive\nMainPID=0\n\n"
            "Id=wildl-id-labelling.service\nLoadState=loaded\nActiveState=active\n"
            "MainPID=77\n"
        )
        with (
            patch.object(publisher, "collect_mail_readiness", return_value={}),
            patch.object(publisher.subprocess, "run", return_value=SimpleNamespace(stdout=output)),
        ):
            status = publisher.collect_status()
        self.assertEqual(status["labelling_job"], "running (pid 77)")

    def test_missing_image_publisher_is_not_reported_as_success(self):
        publisher = import_module("src.background.service_status")
        output = (
            "Id=wildl-id-mail-downloader.timer\nActiveState=active\nSubState=waiting\n\n"
            "Id=wildl-id-mail-downloader.service\nActiveState=inactive\nMainPID=0\n"
            "Result=success\nExecMainStatus=0\n\n"
            "Id=wildl-id-image-publish.timer\nLoadState=not-found\nActiveState=inactive\n"
            "SubState=dead\n\n"
            "Id=wildl-id-image-publish.service\nLoadState=not-found\nActiveState=inactive\n"
            "MainPID=0\nResult=success\nExecMainStatus=0\n"
        )
        with (
            patch.object(publisher, "collect_mail_readiness", return_value={}),
            patch.object(publisher.subprocess, "run", return_value=SimpleNamespace(stdout=output)),
        ):
            status = publisher.collect_status()
        self.assertEqual(status["image_scheduler"], "not installed")
        self.assertEqual(status["image_job"], "not installed")

    def test_publisher_reports_failed_and_never_run_states(self):
        publisher = import_module("src.background.service_status")
        base = (
            "Id=wildl-id-mail-downloader.timer\nActiveState=active\nSubState=waiting\n\n"
            "Id=wildl-id-mail-downloader.service\nActiveState=inactive\nMainPID=0\n"
            "Result=success\nExecMainStatus=0\n\n"
            "Id=wildl-id-image-publish.timer\nLoadState=loaded\nActiveState=active\n"
            "SubState=waiting\nNextElapseUSecRealtime=\n\n"
            "Id=wildl-id-image-publish.service\nLoadState=loaded\nActiveState=inactive\n"
            "MainPID=0\nResult={result}\nExecMainStatus={exit_code}\n"
            "ExecMainExitTimestamp={finished}\n"
        )
        for result, exit_code, finished, expected in (
            ("success", "0", "", "not run yet"),
            ("exit-code", "1", "Sun 2026-12-13 12:48:01 CET", "failed; last result: exit-code (exit 1)"),
        ):
            with (
                self.subTest(result=result),
                patch.object(publisher, "collect_mail_readiness", return_value={}),
                patch.object(publisher.subprocess, "run", return_value=SimpleNamespace(
                    stdout=base.format(result=result, exit_code=exit_code, finished=finished),
                )),
            ):
                status = publisher.collect_status()
            self.assertEqual(status["image_job"], expected)
            self.assertEqual(status["image_next"], "not scheduled")

    def test_publisher_status_reports_stale_snapshot(self):
        snapshot = self.root / "services.json"
        snapshot.write_text(json.dumps({
            "checked": time.time() - 120,
            "image_scheduler": "active (waiting)",
            "image_next": "tomorrow",
            "image_job": "success",
        }))
        with patch.dict("os.environ", {"WILDL_ID_HOST_STATUS": str(snapshot)}):
            self.assertTrue(all("stale" in value for value in background.image_publish_status()))

    def test_publish_lock_is_not_reported_as_running_mail(self):
        snapshot = self.root / "services.json"
        with job_control.exclusive_run(self.lock):
            pid = job_control.running_pid(self.lock)
            snapshot.write_text(json.dumps({
                "checked": time.time(),
                "mail_job": "idle; last result: success (exit 0)",
                "image_pid": str(pid),
            }))
            with patch.dict("os.environ", {"WILDL_ID_HOST_STATUS": str(snapshot)}):
                status = self.status()
        self.assertIsNone(status.running_pid)
        self.assertIsNone(status.progress)

    def test_readiness_checks_metadata_without_reading_secrets(self):
        publisher = import_module("src.background.service_status")
        config = self.root / "mail.json"
        config.write_text('{"username":"private-account"}')
        alerts_config = self.root / "push.json"
        alerts_config.write_text('{"enabled":false}')
        calls = []

        def run(command, **kwargs):
            calls.append(command)
            if "get-property" in command:
                return SimpleNamespace(stdout='{"type":"b","data":false}')
            return SimpleNamespace(stdout=json.dumps({
                "type": "aoao",
                "data": [["/private/item"], []],
            }))

        with patch.object(publisher.subprocess, "run", side_effect=run):
            result = publisher.collect_mail_readiness(config, alerts_config)
        self.assertEqual(result["keyring"], "unlocked")
        self.assertEqual(result["mail_readiness"], "ready (required credentials present)")
        self.assertNotIn("private", json.dumps(result))
        self.assertTrue(all("GetSecret" not in command for command in calls))
        self.assertFalse(any("wildl-id-ntfy" in command for command in calls))

    def test_service_status_imports_with_system_python(self):
        result = subprocess.run(
            ["python3", "-c", "import src.background.service_status"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_locked_keyring_does_not_search_or_prompt(self):
        publisher = import_module("src.background.service_status")
        with patch.object(publisher.subprocess, "run", return_value=SimpleNamespace(
            stdout='{"type":"b","data":true}',
        )) as run:
            result = publisher.collect_mail_readiness(self.root / "missing.json")
        self.assertEqual(result["keyring"], "locked")
        self.assertIn("not ready", result["mail_readiness"])
        self.assertEqual(run.call_count, 1)

    def test_missing_credentials_and_unavailable_keyring_are_not_ready(self):
        publisher = import_module("src.background.service_status")
        config = self.root / "mail.json"
        config.write_text('{"username":"private-account"}')
        alerts_config = self.root / "push.json"
        alerts_config.write_text("{}")
        topic = self.root / "missing-topic"
        with patch.object(publisher.subprocess, "run", side_effect=[
            SimpleNamespace(stdout='{"type":"b","data":false}'),
            SimpleNamespace(stdout='{"type":"aoao","data":[[],[]]}'),
        ]), patch(
            "src.alerting.topic_settings.TOPIC_PATHS",
            {language: topic for language in ("en-GB", "de", "swabian")},
        ):
            result = publisher.collect_mail_readiness(config, alerts_config)
        self.assertIn("mailbox password missing", result["mail_readiness"])
        self.assertIn("ntfy topic missing", result["mail_readiness"])
        with patch.object(publisher.subprocess, "run", side_effect=FileNotFoundError()):
            result = publisher.collect_mail_readiness(config)
        self.assertIn("unavailable", result["keyring"])
        self.assertIn("not ready", result["mail_readiness"])

    def test_disabled_notifications_do_not_require_topic(self):
        publisher = import_module("src.background.service_status")
        config = self.root / "mail.json"
        config.write_text('{"username":"private-account"}')
        alerts_config = self.root / "push.json"
        alerts_config.write_text('{"enabled":false}')
        with patch.object(publisher.subprocess, "run", side_effect=[
            SimpleNamespace(stdout='{"type":"b","data":false}'),
            SimpleNamespace(stdout='{"type":"aoao","data":[["/item"],[]]}'),
        ]):
            result = publisher.collect_mail_readiness(config, alerts_config)
        self.assertEqual(result["mail_readiness"], "ready (required credentials present)")

    def test_enabled_notifications_require_all_private_language_topics(self):
        publisher = import_module("src.background.service_status")
        config = self.root / "mail.json"
        config.write_text('{"username":"private-account"}')
        alerts_config = self.root / "push.json"
        alerts_config.write_text('{"enabled":true}')
        paths = {language: self.root / f"topic-{language}" for language in (
            "en-GB", "de", "swabian", "ravensberg"
        )}
        for language in ("en-GB", "swabian", "ravensberg"):
            paths[language].write_text(f"fake-{language}")
            paths[language].chmod(0o600)
        responses = [
            SimpleNamespace(stdout='{"type":"b","data":false}'),
            SimpleNamespace(stdout='{"type":"aoao","data":[["/item"],[]]}'),
        ]
        with (
            patch.object(publisher.subprocess, "run", side_effect=responses),
            patch("src.alerting.topic_settings.TOPIC_PATHS", paths),
        ):
            result = publisher.collect_mail_readiness(config, alerts_config)
        self.assertIn("ntfy topic missing", result["mail_readiness"])

    def test_invalid_config_and_metadata_do_not_report_ready(self):
        publisher = import_module("src.background.service_status")
        config = self.root / "mail.json"
        config.write_text("{}")
        with patch.object(publisher.subprocess, "run", return_value=SimpleNamespace(
            stdout='{"type":"b","data":false}',
        )):
            result = publisher.collect_mail_readiness(config)
        self.assertIn("configuration", result["mail_readiness"])
        with patch.object(publisher.subprocess, "run", return_value=SimpleNamespace(
            stdout='{"type":"b","data":"false"}',
        )):
            result = publisher.collect_mail_readiness(config)
        self.assertIn("unavailable", result["keyring"])

    def test_keyring_timeouts_and_malformed_metadata_report_unavailable(self):
        publisher = import_module("src.background.service_status")
        for output in ("[]", "null", '{"type":"b"}', "not json"):
            with self.subTest(output=output), patch.object(
                publisher.subprocess, "run", return_value=SimpleNamespace(stdout=output),
            ):
                self.assertIn("unavailable", publisher.collect_mail_readiness()["keyring"])
        with patch.object(
            publisher.subprocess, "run", side_effect=subprocess.TimeoutExpired("busctl", 3),
        ):
            self.assertIn("not ready", publisher.collect_mail_readiness()["mail_readiness"])

    def test_readiness_snapshot_propagates_and_expires(self):
        snapshot = self.root / "services.json"
        snapshot.write_text(json.dumps({
            "checked": time.time(),
            "mail_readiness": "ready (required credentials present)",
            "keyring": "unlocked",
        }))
        with patch.dict("os.environ", {"WILDL_ID_HOST_STATUS": str(snapshot)}):
            self.assertEqual(background.mail_readiness(), "ready (required credentials present)")
            snapshot.write_text(json.dumps({
                "checked": time.time() - 120, "mail_readiness": "ready",
            }))
            self.assertIn("stale", background.mail_readiness())


if __name__ == "__main__":
    unittest.main()
