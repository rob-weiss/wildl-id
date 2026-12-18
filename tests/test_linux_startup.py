import importlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch


REQUEST_JOBS = {
    "mail-job": "wildl-id-mail-downloader.service",
    "labelling": "wildl-id-labelling.service",
    "image-publish": "wildl-id-image-publish.service",
    "data-consistency": "wildl-id-data-consistency.service",
}


class LinuxStartupTests(unittest.TestCase):
    def setUp(self):
        self.startup = importlib.import_module("linux.start")
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "checkout with spaces"
        self.units = Path(self.temporary.name) / "units"

    def test_unit_paths_are_quoted_for_nonstandard_checkout(self):
        source = (
            "[Service]\n"
            "WorkingDirectory=%h/repos/wildl-id\n"
            "ExecStart=%h/repos/wildl-id/.venv/bin/python -m example\n"
            "StandardOutput=append:%h/repos/wildl-id/logs/output.log\n"
        )
        rendered = self.startup.render_unit(source, self.root)
        self.assertIn(f'WorkingDirectory={self.root}', rendered)
        self.assertIn(f'ExecStart="{self.root}/.venv/bin/python" -m example', rendered)
        self.assertIn(f'StandardOutput=append:{self.root}/logs/output.log', rendered)

    def test_custom_unit_is_preserved_if_replacement_declined(self):
        template = Path(self.temporary.name) / "template.service"
        template.write_text("[Service]\nExecStart=/bin/true\n")
        target = self.units / "test.service"
        target.parent.mkdir()
        target.write_text("[Service]\nExecStart=/bin/false\n")
        with self.assertRaisesRegex(RuntimeError, "custom"):
            self.startup.install_unit(template, target, self.root, confirm=lambda _: False)
        self.assertEqual(target.read_text(), "[Service]\nExecStart=/bin/false\n")

    def test_existing_repository_unit_is_updated_without_prompt(self):
        template = Path(self.temporary.name) / "template.service"
        template.write_text("[Service]\nWorkingDirectory=%h/repos/wildl-id\n")
        target = self.units / "test.service"
        target.parent.mkdir()
        target.write_text(template.read_text())
        changed = self.startup.install_unit(
            template, target, self.root,
            confirm=lambda _: self.fail("unmodified unit should not prompt"),
        )
        self.assertTrue(changed)
        self.assertIn(f'WorkingDirectory={self.root}', target.read_text())
        self.assertFalse(self.startup.install_unit(template, target, self.root, lambda _: False))

    def test_locked_keyring_rejects_unencrypted_unlock_without_prompt(self):
        helper = importlib.import_module("linux.unlock_keyring")
        service = SimpleNamespace(get_session_algorithms=lambda: "plain")
        bus = SimpleNamespace(call_sync=lambda *args: SimpleNamespace(unpack=lambda: (True,)))
        variant = Mock()
        glib = SimpleNamespace(Variant=variant, Error=Exception)
        gio = SimpleNamespace(DBusCallFlags=SimpleNamespace(NONE=0))
        prompt = Mock()
        with self.assertRaisesRegex(RuntimeError, "unencrypted"):
            helper.unlock(service, bus, None, gio, glib, prompt)
        prompt.assert_not_called()

    def test_unlock_reports_wrong_password(self):
        helper = importlib.import_module("linux.unlock_keyring")
        service = SimpleNamespace(
            get_session_algorithms=lambda: "dh-ietf1024-sha256-aes128-cbc-pkcs7",
            encode_dbus_secret=lambda value: value,
        )
        bus = SimpleNamespace(call_sync=lambda *args: SimpleNamespace(unpack=lambda: (True,)))
        variant = Mock()
        variant.new_tuple.return_value = object()
        glib = SimpleNamespace(Variant=variant)
        gio = SimpleNamespace(DBusCallFlags=SimpleNamespace(NONE=0))
        secret = SimpleNamespace(Value=SimpleNamespace(new=lambda *args: object()))
        with self.assertRaisesRegex(RuntimeError, "remains locked"):
            helper.unlock(service, bus, secret, gio, glib, lambda _: "test password")

    def test_missing_secret_service_typelib_has_install_guidance(self):
        helper = importlib.import_module("linux.unlock_keyring")
        gi = SimpleNamespace(require_version=Mock(side_effect=ValueError("Secret unavailable")))
        errors = io.StringIO()
        with patch.dict(sys.modules, {"gi": gi}), redirect_stderr(errors):
            self.assertEqual(helper.main(), 1)
        self.assertIn("gir1.2-secret-1", errors.getvalue())

    def test_status_module_loads_with_system_python(self):
        project = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            ["python3", "-c", "from src.background.service_status import collect_mail_readiness"],
            cwd=project, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_stopped_tunnel_requires_access_confirmation_before_start(self):
        run = Mock(return_value=SimpleNamespace(stdout=""))
        with patch.object(self.startup.subprocess, "run", run):
            with self.assertRaisesRegex(RuntimeError, "Cloudflare Access"):
                self.startup.start_containers(self.root, {}, lambda _: False)
        self.assertFalse(any("up" in call.args[0] for call in run.call_args_list))

    def test_running_tunnel_is_not_recreated_or_reconfirmed(self):
        output = '{"Service":"tunnel","State":"running"}\n'
        run = Mock(return_value=SimpleNamespace(stdout=output))
        with patch.object(self.startup.subprocess, "run", run):
            self.startup.start_containers(
                self.root, {}, lambda _: self.fail("running tunnel should not prompt"),
            )
        commands = [call.args[0] for call in run.call_args_list]
        self.assertTrue(any("web" in cmd and "visitor" in cmd and "up" in cmd for cmd in commands))
        self.assertFalse(any("tunnel" in cmd[cmd.index("up") + 1:] for cmd in commands if "up" in cmd))

    def test_app_containers_are_rebuilt_and_recreated(self):
        output = '{"Service":"tunnel","State":"running"}\n'
        run = Mock(return_value=SimpleNamespace(stdout=output))
        with patch.object(self.startup.subprocess, "run", run):
            self.startup.start_containers(self.root, {}, lambda _: False)
        up = next(call.args[0] for call in run.call_args_list if "up" in call.args[0])
        self.assertIn("--build", up)
        self.assertIn("--force-recreate", up)
        self.assertEqual(up[-2:], ["web", "visitor"])

    def test_tunnel_restarts_if_it_still_mounts_the_old_token_file(self):
        token = self.root / "runtime-token"
        environment = {"CLOUDFLARED_TOKEN_FILE": str(token)}
        results = [
            SimpleNamespace(stdout="container-id\n"),
            SimpleNamespace(stdout="/old/token\n"),
            SimpleNamespace(stdout=""),
            SimpleNamespace(stdout="new-container-id\n"),
            SimpleNamespace(stdout=f"{token}\n"),
        ]
        with patch.object(self.startup.subprocess, "run", side_effect=results) as run:
            self.startup.ensure_tunnel_runtime_mount(self.root, environment)
        self.assertIn(
            unittest.mock.call(["systemctl", "--user", "restart", "wildl-id-cloudflared.service"], check=True),
            run.call_args_list,
        )

    def test_code_and_changed_long_running_units_are_restarted(self):
        with patch.object(self.startup.subprocess, "run") as run:
            self.startup.restart_changed_units({
                "wildl-id-mail-downloader.service", "wildl-id-mail-downloader.timer",
            })
        run.assert_called_once_with([
            "systemctl", "--user", "restart",
            "wildl-id-mail-downloader.timer", "wildl-id-sightings-bridge.service",
        ], check=True)

        with patch.object(self.startup.subprocess, "run") as run:
            self.startup.restart_changed_units({"wildl-id-model.service"})
        run.assert_called_once_with([
            "systemctl", "--user", "restart",
            "wildl-id-model.service", "wildl-id-sightings-bridge.service",
        ], check=True)

    def test_app_health_requires_both_endpoints(self):
        def urlopen(url, timeout):
            if "8081" in url:
                raise OSError("connection refused")
            response = Mock()
            response.__enter__ = Mock(return_value=response)
            response.__exit__ = Mock(return_value=False)
            response.status = 200
            return response

        with (
            patch.object(self.startup.urllib.request, "urlopen", side_effect=urlopen),
            patch.object(self.startup, "_wait_for", side_effect=lambda check, seconds: check()),
        ):
            with self.assertRaisesRegex(RuntimeError, "8081"):
                self.startup.check_app_health()

    def test_status_summary_flags_problems(self):
        status = self.root / "logs/state/service-status.json"
        status.parent.mkdir(parents=True)
        status.write_text(json.dumps({
            "checked": 1, "chat_model": "ready (qwen)", "keyring": "unlocked",
            "image_job": "failed; last result: exit-code (exit 1)",
            "mail_readiness": "not ready (password missing)", "image_pid": "0",
            "tunnel_connection": "not connected", "tunnel_connector": "not running (exited)",
        }))
        output = io.StringIO()
        with patch("sys.stdout", output):
            problems = self.startup.report_status(self.root)
        self.assertEqual(problems, [
            "image_job", "mail_readiness", "tunnel_connection", "tunnel_connector",
        ])
        self.assertIn("! image_job: failed", output.getvalue())
        self.assertIn("  chat_model: ready", output.getvalue())

    def test_install_starts_timers_and_model_services(self):
        names = {
            "systemd": [
                "wildl-id-mail-downloader.service", "wildl-id-mail-downloader.timer",
                "wildl-id-service-status.service", "wildl-id-service-status.timer",
                "wildl-id-image-publish.service", "wildl-id-image-publish.timer",
                "wildl-id-data-consistency.service", "wildl-id-data-consistency.timer",
                "wildl-id-labelling.service",
                *(f"wildl-id-{job}-request.path" for job in REQUEST_JOBS),
            ],
            "systemd-user": [
                "wildl-id-model.service", "wildl-id-sightings-bridge.service",
                "wildl-id-cloudflared.service",
            ],
        }
        for directory, files in names.items():
            path = self.root / "linux" / directory
            path.mkdir(parents=True)
            for name in files:
                (path / name).write_text("[Unit]\nDescription=Test\n")
        with patch.object(self.startup.subprocess, "run") as run:
            self.startup.start_user_services(self.root, self.units, lambda _: False)
        commands = [call.args[0] for call in run.call_args_list]
        enable = next(command for command in commands if "enable" in command)
        self.assertIn("wildl-id-image-publish.timer", enable)
        self.assertIn("wildl-id-mail-downloader.timer", enable)
        self.assertIn("wildl-id-service-status.timer", enable)
        self.assertIn("wildl-id-data-consistency.timer", enable)
        self.assertIn("wildl-id-model.service", enable)
        self.assertIn("wildl-id-sightings-bridge.service", enable)
        self.assertTrue(any(
            command == ["systemctl", "--user", "enable", "wildl-id-cloudflared.service"]
            for command in commands
        ))
        for job in REQUEST_JOBS:
            self.assertIn(f"wildl-id-{job}-request.path", enable)
        checks = [command for command in commands if "is-active" in command]
        self.assertEqual(len(checks), 10)
        restart = next(command for command in commands if "restart" in command)
        self.assertGreater(commands.index(restart), commands.index(enable))
        self.assertIn("wildl-id-model.service", restart)
        self.assertNotIn("wildl-id-mail-downloader.service", restart)
        self.assertEqual(len(list(self.units.iterdir())), 16)
        self.assertTrue((self.root / "logs" / "requests").is_dir())

    def test_retry_failed_jobs_retries_only_failed_inactive_services(self):
        states = {
            "wildl-id-mail-downloader.service": "ActiveState=failed\nResult=exit-code\n",
            "wildl-id-labelling.service": "ActiveState=inactive\nResult=success\n",
            "wildl-id-image-publish.service": "ActiveState=active\nResult=success\n",
            "wildl-id-data-consistency.service": "ActiveState=failed\nResult=exit-code\n",
        }
        events = []
        start_commands = []

        def run(command, **kwargs):
            if command[2] == "show":
                return SimpleNamespace(stdout=states[command[3]])
            if command[2] == "reset-failed":
                events.append(("reset", command[3]))
            return SimpleNamespace(stdout="", stderr="", returncode=0)

        def popen(command, **kwargs):
            events.append(("start", command[-1]))
            start_commands.append(command)
            process = Mock()
            process.poll.return_value = 0
            process.communicate.return_value = ("", "")
            process.returncode = 0
            return process

        with (
            patch.object(self.startup.subprocess, "run", side_effect=run),
            patch.object(self.startup.subprocess, "Popen", side_effect=popen),
            patch("src.background.job_control.running_pid", return_value=None),
        ):
            problems = self.startup.retry_failed_jobs(self.root)

        self.assertEqual(problems, [])
        self.assertEqual(events, [
            ("reset", "wildl-id-mail-downloader.service"),
            ("start", "wildl-id-mail-downloader.service"),
            ("reset", "wildl-id-data-consistency.service"),
            ("start", "wildl-id-data-consistency.service"),
        ])
        self.assertEqual(start_commands, [
            ["systemctl", "--user", "--wait", "start", "wildl-id-mail-downloader.service"],
            ["systemctl", "--user", "--wait", "start", "wildl-id-data-consistency.service"],
        ])

    def test_retry_failed_jobs_waits_for_lock_and_reports_progress(self):
        states = {
            "wildl-id-mail-downloader.service": "ActiveState=failed\nResult=exit-code\n",
            "wildl-id-labelling.service": "ActiveState=inactive\nResult=success\n",
            "wildl-id-image-publish.service": "ActiveState=inactive\nResult=success\n",
            "wildl-id-data-consistency.service": "ActiveState=inactive\nResult=success\n",
        }
        output = io.StringIO()
        process = Mock()
        process.poll.side_effect = [None, 0]
        process.communicate.return_value = ("", "")
        process.returncode = 0

        def run(command, **kwargs):
            if command[2] == "show":
                return SimpleNamespace(stdout=states[command[3]])
            return SimpleNamespace(stdout="", stderr="", returncode=0)

        with (
            patch.object(self.startup.subprocess, "run", side_effect=run),
            patch.object(self.startup.subprocess, "Popen", return_value=process),
            patch("src.background.job_control.running_pid", side_effect=[2589064, 2589064, None]),
            patch.object(self.startup, "RETRY_PROGRESS_INTERVAL", 0, create=True),
            patch.object(self.startup.time, "monotonic", return_value=0),
            patch.object(self.startup.time, "sleep"),
            patch("sys.stdout", output),
        ):
            self.startup.retry_failed_jobs(self.root)

        self.assertIn("2589064", output.getvalue())
        self.assertIn("lock", output.getvalue().lower())
        self.assertIn("still running", output.getvalue().lower())
        self.assertRegex(output.getvalue(), r"\b0s\b")

    def test_retry_failed_jobs_reports_failure_and_continues(self):
        states = {
            "wildl-id-mail-downloader.service": "ActiveState=failed\nResult=exit-code\n",
            "wildl-id-labelling.service": "ActiveState=inactive\nResult=success\n",
            "wildl-id-image-publish.service": "ActiveState=failed\nResult=exit-code\n",
            "wildl-id-data-consistency.service": "ActiveState=inactive\nResult=success\n",
        }
        started = []
        results = [(1, "mail failed"), (0, "")]

        def run(command, **kwargs):
            if command[2] == "show":
                return SimpleNamespace(stdout=states[command[3]])
            return SimpleNamespace(stdout="", stderr="", returncode=0)

        def popen(command, **kwargs):
            started.append(command[-1])
            returncode, stderr = results.pop(0)
            process = Mock()
            process.poll.return_value = returncode
            process.communicate.return_value = ("", stderr)
            process.returncode = returncode
            return process

        with (
            patch.object(self.startup.subprocess, "run", side_effect=run),
            patch.object(self.startup.subprocess, "Popen", side_effect=popen),
            patch("src.background.job_control.running_pid", return_value=None),
            patch("sys.stderr", io.StringIO()),
        ):
            problems = self.startup.retry_failed_jobs(self.root)

        self.assertEqual(problems, ["mail_job"])
        self.assertEqual(started, [
            "wildl-id-mail-downloader.service",
            "wildl-id-image-publish.service",
        ])

    def test_setup_retries_jobs_before_refreshing_and_reporting_status(self):
        events = []

        def mark(name):
            return lambda *args, **kwargs: events.append(name)

        def run(command, **kwargs):
            if command == ["systemctl", "--user", "start", "wildl-id-service-status.service"]:
                events.append("refresh")
            return SimpleNamespace(stdout="", stderr="", returncode=0)

        with (
            patch.object(self.startup, "check_prerequisites", side_effect=mark("prerequisites")),
            patch("linux.cloudflared_token.materialize_token", return_value=self.root / "token"),
            patch.object(self.startup, "prepare_compose", side_effect=mark("compose")),
            patch.object(self.startup, "start_user_services", side_effect=mark("services")),
            patch.object(self.startup, "require_model", side_effect=mark("model")),
            patch.object(self.startup, "retry_failed_jobs", create=True,
                         side_effect=lambda root: events.append("retry") or ["mail_job"]),
            patch.object(self.startup.subprocess, "run", side_effect=run),
            patch.object(self.startup, "start_containers", side_effect=mark("containers")),
            patch.object(self.startup, "ensure_tunnel_runtime_mount", side_effect=mark("mount")),
            patch.object(self.startup, "check_running_containers", side_effect=mark("containers healthy")),
            patch.object(self.startup, "check_app_health", side_effect=mark("app healthy")),
            patch.object(self.startup, "report_status",
                         side_effect=lambda root: events.append("report") or ["image_job"]),
        ):
            problems = self.startup.run_setup(self.root, self.units.parent, {}, lambda _: False)

        self.assertLess(events.index("app healthy"), events.index("retry"))
        last_refresh = max(index for index, event in enumerate(events) if event == "refresh")
        self.assertLess(events.index("retry"), last_refresh)
        self.assertLess(last_refresh, events.index("report"))
        self.assertCountEqual(problems, ["mail_job", "image_job"])

    def test_path_units_trigger_matching_services(self):
        units = Path(__file__).resolve().parents[1] / "linux/systemd"
        for job, service in REQUEST_JOBS.items():
            text = (units / f"wildl-id-{job}-request.path").read_text()
            fields = dict(
                line.split("=", 1) for line in text.splitlines() if "=" in line
            )
            self.assertTrue(fields["PathExists"].endswith(f"logs/requests/{job}"))
            self.assertEqual(fields["Unit"], service)
            self.assertTrue((units / service).exists())

    def test_rendered_request_path_keeps_spaced_checkout_literal(self):
        template = (
            Path(__file__).resolve().parents[1]
            / "linux/systemd/wildl-id-image-publish-request.path"
        )
        rendered = self.startup.render_unit(template.read_text(), self.root)
        self.assertIn(
            f"PathExists={self.root.resolve()}/logs/requests/image-publish\n", rendered
        )

    def test_missing_prerequisite_is_rechecked_after_prompt(self):
        check = Mock(side_effect=[False, True])
        prompt = Mock(return_value="")
        self.startup.require_prerequisite("Docker", check, "Install Docker", prompt)
        self.assertEqual(check.call_count, 2)
        self.assertIn("Install Docker", prompt.call_args.args[0])

    def test_missing_prerequisite_can_abort_without_success(self):
        with self.assertRaisesRegex(RuntimeError, "Docker"):
            self.startup.require_prerequisite(
                "Docker", lambda: False, "Install Docker", lambda _: "q",
            )

    def test_incomplete_host_reports_missing_requirements(self):
        publisher = importlib.import_module("src.background.service_status")
        original_require = self.startup.require_prerequisite

        def stop_on_missing(name, check, guidance):
            original_require(name, check, guidance, lambda _: "q")

        for missing in ("aws", "Classifier model", "Image data", "Private Hailo configuration", "Mail credentials"):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as directory:
                root = Path(directory) / "checkout"
                home = Path(directory) / "home"
                weights = root / "models/deepfaune_finetuned_test/weights.pt"
                weights.parent.mkdir(parents=True)
                if missing != "Classifier model":
                    weights.touch()
                (root / "images").mkdir()
                (root / "labels").mkdir()
                if missing != "Image data":
                    (root / "labels/image_metadata.csv").touch()
                config = home / ".config/hailo-ollama/hailo-ollama.json"
                config.parent.mkdir(parents=True)
                config.write_text('{"server":{"host":"%s","port":8000}}' % (
                    "0.0.0.0" if missing == "Private Hailo configuration" else "127.0.0.1",
                ))
                alerts = root / "config/push-alerts.json"
                alerts.parent.mkdir(parents=True)
                alerts.write_text("{}")
                result = SimpleNamespace(returncode=0, stdout="yes\n")
                readiness = {"mail_readiness": "missing password" if missing == "Mail credentials" else "ready for mail"}
                with (
                    patch.object(self.startup, "require_prerequisite", side_effect=stop_on_missing),
                    patch.object(self.startup.os, "geteuid", return_value=1000),
                    patch.object(self.startup.os, "access", return_value=True),
                    patch.object(self.startup.shutil, "which", side_effect=lambda name, **_: None if name == missing else "/bin/tool"),
                    patch.object(self.startup, "_command_ready", return_value=True),
                    patch.object(self.startup.subprocess, "run", return_value=result),
                    patch.object(publisher, "collect_mail_readiness", return_value=readiness),
                    patch.object(sys, "path", sys.path.copy()),
                ):
                    with self.assertRaisesRegex(RuntimeError, missing):
                        self.startup.check_prerequisites(root, home, {"PATH": "/bin"}, lambda _: False)

    def test_inaccessible_image_bucket_blocks_compose_preparation(self):
        config = {
            "services": {"web": {"environment": {}}},
            "secrets": {"tunnel_token": {"file": str(self.root / "token")}},
        }
        original_require = self.startup.require_prerequisite
        with (
            patch.object(self.startup.subprocess, "run", return_value=SimpleNamespace(stdout=json.dumps(config))),
            patch.object(self.startup, "image_stack", return_value=("bucket", "https://example.invalid")),
            patch.object(self.startup, "_command_ready", return_value=False),
            patch.object(self.startup, "require_prerequisite",
                         side_effect=lambda name, check, guidance: original_require(name, check, guidance, lambda _: "q")),
        ):
            with self.assertRaisesRegex(RuntimeError, "AWS image bucket"):
                self.startup.prepare_compose(self.root, self.units.parent, {})

    def test_container_health_requires_all_app_services(self):
        states = {
            "web": {"State": "running", "Health": "healthy"},
            "visitor": {"State": "running", "Health": "unhealthy"},
            "tunnel": {"State": "running", "Health": ""},
        }
        with self.assertRaisesRegex(RuntimeError, "visitor"):
            self.startup.verify_containers(states)
        states["visitor"]["Health"] = "healthy"
        self.startup.verify_containers(states)
        del states["tunnel"]
        with self.assertRaisesRegex(RuntimeError, "tunnel"):
            self.startup.verify_containers(states)

    def test_model_server_requires_private_loopback_configuration(self):
        config = Path(self.temporary.name) / "hailo.json"
        config.write_text('{"server":{"host":"0.0.0.0","port":8000}}')
        self.assertFalse(self.startup.private_model_config(config))
        config.write_text('{"server":{"host":"127.0.0.1","port":8000}}')
        self.assertTrue(self.startup.private_model_config(config))
        config.write_text("{")
        self.assertFalse(self.startup.private_model_config(config))

    def test_missing_status_settings_are_supplied_without_overwriting_custom_values(self):
        env = {"WILDL_ID_MAIL_LOG_DIR": "/custom/logs"}
        effective = {"WILDL_ID_HOST_STATUS": "", "WILDL_ID_MAIL_LOG_DIR": "/custom/logs"}
        self.startup.configure_status_environment(env, effective)
        self.assertEqual(env["WILDL_ID_HOST_STATUS"], "/app/logs/state/service-status.json")
        self.assertEqual(env["WILDL_ID_MAIL_LOG_DIR"], "/custom/logs")

    def test_confirmed_stopped_tunnel_is_started(self):
        run = Mock(return_value=SimpleNamespace(stdout=""))
        with patch.object(self.startup.subprocess, "run", run):
            self.startup.start_containers(self.root, {}, lambda _: True)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertTrue(any("up" in cmd and cmd[-1] == "tunnel" for cmd in commands))

    def test_model_readiness_requires_the_expected_model(self):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = b'{"models":[{"name":"other"}]}'
        with patch.object(self.startup.urllib.request, "urlopen", return_value=response):
            self.assertFalse(self.startup.model_ready())
        response.read.return_value = b'{"models":[{"name":"qwen2.5-coder:1.5b"}]}'
        with patch.object(self.startup.urllib.request, "urlopen", return_value=response):
            self.assertTrue(self.startup.model_ready())

    @unittest.skipUnless(shutil.which("systemd-analyze"), "systemd is required")
    def test_rendered_unit_with_spaces_is_accepted_by_systemd(self):
        executable = self.root / ".venv/bin/python"
        executable.parent.mkdir(parents=True)
        executable.write_text("#!/bin/sh\nexit 0\n")
        executable.chmod(0o755)
        template = Path(__file__).resolve().parents[1] / "linux/systemd/wildl-id-image-publish.service"
        rendered = self.startup.render_unit(template.read_text(), self.root)
        unit = Path(self.temporary.name) / "wildl-id-image-publish.service"
        unit.write_text(rendered)
        result = subprocess.run(
            ["systemd-analyze", "--user", "verify", str(unit)],
            text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")

    def test_setup_stops_before_starting_services_if_prerequisites_fail(self):
        with (
            patch.object(self.startup, "check_prerequisites", side_effect=RuntimeError("missing Docker")),
            patch.object(self.startup, "start_user_services") as start,
        ):
            with self.assertRaisesRegex(RuntimeError, "missing Docker"):
                self.startup.run_setup(self.root, self.units.parent, {}, lambda _: False)
        start.assert_not_called()

    def test_setup_verifies_model_and_containers_before_success(self):
        with (
            patch.object(self.startup, "check_prerequisites"),
            patch("linux.cloudflared_token.materialize_token", return_value=self.root / "token"),
            patch.object(self.startup, "prepare_compose"),
            patch.object(self.startup, "start_user_services"),
            patch.object(self.startup, "require_model"),
            patch.object(self.startup.subprocess, "run") as run,
            patch.object(self.startup, "start_containers"),
            patch.object(self.startup, "ensure_tunnel_runtime_mount"),
            patch.object(self.startup, "check_running_containers", side_effect=RuntimeError("unhealthy visitor")),
        ):
            with self.assertRaisesRegex(RuntimeError, "unhealthy visitor"):
                self.startup.run_setup(self.root, self.units.parent, {}, lambda _: False)
        self.assertIn(
            unittest.mock.call(["systemctl", "--user", "start", "wildl-id-service-status.service"], check=True),
            run.call_args_list,
        )

    def test_image_stack_requires_bucket_and_cloudfront_url(self):
        response = {"Stacks": [{"Outputs": [
            {"OutputKey": "ImagesBucketName", "OutputValue": "bucket"},
            {"OutputKey": "CloudFrontImageBaseUrl", "OutputValue": "https://example.invalid/images"},
        ]}]}
        with patch.object(self.startup.subprocess, "run", return_value=SimpleNamespace(stdout=json.dumps(response))):
            self.assertEqual(self.startup.image_stack({}), ("bucket", "https://example.invalid/images"))
        response["Stacks"][0]["Outputs"].pop()
        with patch.object(self.startup.subprocess, "run", return_value=SimpleNamespace(stdout=json.dumps(response))):
            with self.assertRaisesRegex(RuntimeError, "image stack"):
                self.startup.image_stack({})


if __name__ == "__main__":
    unittest.main()
