#!/usr/bin/env python3
"""Set up and start the Linux application services."""

import os
import json
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


REQUEST_PATH_UNITS = tuple(
    f"wildl-id-{job}-request.path"
    for job in ("mail-job", "labelling", "image-publish", "data-consistency")
)
MODEL_UNIT = "wildl-id-model.service"
BRIDGE_UNIT = "wildl-id-sightings-bridge.service"
APP_HEALTH_URLS = ("http://127.0.0.1:8080/health", "http://127.0.0.1:8081/health")
STATUS_PROBLEM = re.compile(
    r"\b(failed|not ready|not installed|not connected|not running|unavailable|locked|inactive)\b"
)
RETRYABLE_JOB_SERVICES = (
    ("mail_job", "Mail download and labelling", "wildl-id-mail-downloader.service"),
    ("labelling_job", "Labelling", "wildl-id-labelling.service"),
    ("image_job", "Image publishing", "wildl-id-image-publish.service"),
    ("consistency_job", "Data consistency", "wildl-id-data-consistency.service"),
)
RETRY_PROGRESS_INTERVAL = 30


def _unit_quote(value):
    if any(character in value for character in "\r\n\0"):
        raise ValueError("checkout path cannot contain a newline or NUL")
    return '"' + value.replace("%", "%%").replace("\\", "\\\\").replace('"', '\\"') + '"'


def render_unit(source, root):
    prefix = "%h/repos/wildl-id"
    root = str(Path(root).resolve())
    lines = []
    for line in source.splitlines(keepends=True):
        if prefix not in line:
            lines.append(line)
            continue
        key, value = line.rstrip("\n").split("=", 1)
        if key in {"WorkingDirectory", "StandardOutput", "StandardError", "PathExists"}:
            if any(character in root for character in "\r\n\0"):
                raise ValueError("checkout path cannot contain a newline or NUL")
            value = value.replace(prefix, root.replace("%", "%%"))
        else:
            value = re.sub(
                re.escape(prefix) + r"[^\s]*",
                lambda match: _unit_quote(root + match.group()[len(prefix):]),
                value,
            )
        lines.append(f"{key}={value}\n")
    return "".join(lines)


def install_unit(template, target, root, confirm):
    source = template.read_text(encoding="utf-8")
    rendered = render_unit(source, root)
    if target.exists():
        existing = target.read_text(encoding="utf-8")
        if Path(root).resolve() == (Path.home() / "repos/wildl-id").resolve() and existing == source:
            return False
        if existing == rendered:
            return False
        if existing != source and not confirm(f"Replace custom unit {target}?"):
            raise RuntimeError(f"custom unit preserved: {target}")
    elif target.is_symlink() and not confirm(f"Replace broken unit link {target}?"):
        raise RuntimeError(f"custom unit preserved: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=target.parent, delete=False,
    )
    try:
        with temporary:
            temporary.write(rendered)
            temporary.flush()
            os.fchmod(temporary.fileno(), 0o644)
        os.replace(temporary.name, target)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
    return True


def _compose_states(output):
    if not output.strip():
        return {}
    if output.lstrip().startswith("["):
        entries = json.loads(output)
    else:
        entries = [json.loads(line) for line in output.splitlines() if line.strip()]
    return {entry["Service"]: entry for entry in entries}


def require_prerequisite(name, check, guidance, prompt=input):
    while not check():
        answer = prompt(f"{name} is not ready. {guidance}\nPress Enter to retry, or q to stop: ")
        if answer.strip().lower() == "q":
            raise RuntimeError(f"{name} is not ready")


def verify_containers(states):
    for service in ("web", "visitor", "tunnel"):
        state = states.get(service, {})
        if state.get("State") != "running":
            raise RuntimeError(f"{service} container is not running")
        if service != "tunnel" and state.get("Health") != "healthy":
            raise RuntimeError(f"{service} container is not healthy")


def private_model_config(path):
    try:
        server = json.loads(path.read_text(encoding="utf-8"))["server"]
        return server["host"] == "127.0.0.1" and server["port"] == 8000
    except (OSError, ValueError, TypeError, KeyError):
        return False


def configure_status_environment(environment, effective):
    defaults = {
        "WILDL_ID_HOST_STATUS": "/app/logs/state/service-status.json",
        "WILDL_ID_MAIL_LOG_DIR": "/app/logs/mail-job",
    }
    for key, value in defaults.items():
        if not effective.get(key):
            environment[key] = value


def model_ready():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/api/tags", timeout=3) as response:
            data = json.load(response)
        return any(model.get("name") == "qwen2.5-coder:1.5b" for model in data["models"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def start_containers(root, environment, confirm):
    compose = ["docker", "compose", "--profile", "tunnel"]
    result = subprocess.run(
        [*compose, "ps", "--all", "--format", "json"],
        cwd=root, env=environment, check=True, capture_output=True, text=True,
    )
    tunnel = _compose_states(result.stdout).get("tunnel", {})
    running = tunnel.get("State") == "running"
    if not running and not confirm(
        "Cloudflare Access must protect the visitor route and have been tested. "
        "Start the visitor tunnel?"
    ):
        raise RuntimeError("Cloudflare Access confirmation required to start the tunnel")
    subprocess.run(
        [*compose, "up", "-d", "--build", "--force-recreate",
         "--wait", "--wait-timeout", "180", "web", "visitor"],
        cwd=root, env=environment, check=True,
    )
    if not running:
        subprocess.run(
            [*compose, "up", "-d", "tunnel"],
            cwd=root, env=environment, check=True,
        )


def start_user_services(root, units_dir, confirm):
    templates = {
        "systemd": (
            "wildl-id-mail-downloader.service", "wildl-id-mail-downloader.timer",
            "wildl-id-service-status.service", "wildl-id-service-status.timer",
            "wildl-id-image-publish.service", "wildl-id-image-publish.timer",
            "wildl-id-data-consistency.service", "wildl-id-data-consistency.timer",
            "wildl-id-labelling.service",
            *REQUEST_PATH_UNITS,
        ),
        "systemd-user": (
            "wildl-id-model.service", "wildl-id-sightings-bridge.service",
            "wildl-id-cloudflared.service",
        ),
    }
    changed = set()
    for directory, names in templates.items():
        for name in names:
            if install_unit(root / "linux" / directory / name, units_dir / name, root, confirm):
                changed.add(name)
    (root / "logs" / "mail-job").mkdir(parents=True, exist_ok=True)
    (root / "logs" / "image-publish").mkdir(parents=True, exist_ok=True)
    (root / "logs" / "requests").mkdir(parents=True, exist_ok=True)
    units = [
        "wildl-id-mail-downloader.timer",
        "wildl-id-service-status.timer",
        "wildl-id-image-publish.timer",
        "wildl-id-data-consistency.timer",
        "wildl-id-model.service",
        "wildl-id-sightings-bridge.service",
        *REQUEST_PATH_UNITS,
    ]
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "--user", "enable", "--now", *units], check=True)
    subprocess.run(["systemctl", "--user", "enable", "wildl-id-cloudflared.service"], check=True)
    restart_changed_units(changed)
    for unit in units:
        subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit], check=True)


def restart_changed_units(changed):
    """Apply unit and code changes to units that keep running.

    The bridge runs code from this checkout, so it always restarts. Timers,
    path units and the model server restart only when their unit changed.
    Oneshot job services are never restarted, so a running job is not killed;
    their next run uses the new unit and code.
    """
    units = sorted(
        name for name in changed
        if name.endswith((".timer", ".path")) or name == MODEL_UNIT
    )
    subprocess.run(["systemctl", "--user", "restart", *units, BRIDGE_UNIT], check=True)


def _command_ready(command, environment, cwd=None):
    try:
        result = subprocess.run(
            command, cwd=cwd, env=environment, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, timeout=30, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"Check failed for {command[0]}: {error}", file=sys.stderr)
        return False
    if result.returncode:
        print(f"Check failed for {command[0]} (exit {result.returncode}).", file=sys.stderr)
    return result.returncode == 0


def _confirm(message):
    return input(f"{message} [y/N] ").strip().lower() in {"y", "yes"}


def check_prerequisites(root, home, environment, confirm):
    if sys.platform != "linux" or os.geteuid() == 0:
        raise RuntimeError("Run this command as the normal Linux user, not root.")
    instructions = {
        "systemctl": "Install systemd and use a systemd user session.",
        "loginctl": "Install systemd and enable the user manager.",
        "docker": "Install Docker and Docker Compose; give this user Docker access.",
        "aws": "Install AWS CLI v2; see docs/image-storage.md.",
        "secret-tool": "Install libsecret-tools; see the Linux setup in README.md.",
    }
    for executable, guidance in instructions.items():
        require_prerequisite(
            executable,
            lambda executable=executable: shutil.which(executable, path=environment["PATH"]) is not None,
            guidance,
        )
    require_prerequisite(
        "Hailo model server", lambda: os.access("/usr/bin/hailo-ollama", os.X_OK),
        "Install the Hailo runtime and model server using the Pi setup documentation.",
    )
    require_prerequisite(
        "Python environment", lambda: os.access(root / ".venv/bin/python", os.X_OK),
        f"Install uv and run `uv sync --locked` in {root}.",
    )
    require_prerequisite(
        "Classifier model", lambda: any((root / "models").glob("deepfaune_finetuned_*/weights.pt")),
        "Restore a trained DeepFaune model under models/.",
    )
    require_prerequisite(
        "Image data", lambda: (root / "images").is_dir() and (root / "labels/image_metadata.csv").is_file(),
        "Restore the images/ directory and labels/image_metadata.csv for this installation.",
    )
    require_prerequisite(
        "Private Hailo configuration",
        lambda: private_model_config(home / ".config/hailo-ollama/hailo-ollama.json"),
        "Configure the Hailo server to listen on 127.0.0.1:8000; see web/README.md.",
    )
    require_prerequisite(
        "systemd user session",
        lambda: _command_ready(["systemctl", "--user", "show-environment"], environment),
        "Start a systemd user session and ensure its D-Bus is available.",
    )
    require_prerequisite(
        "Docker Compose",
        lambda: _command_ready(["docker", "compose", "version"], environment)
        and _command_ready(["docker", "info"], environment),
        "Start Docker and give this user access to it.",
    )
    linger_command = ["loginctl", "show-user", str(os.getuid()), "-p", "Linger", "--value"]
    linger = subprocess.run(linger_command, env=environment, check=True, capture_output=True, text=True)
    if linger.stdout.strip() != "yes":
        if not confirm("Enable user lingering so services start after reboot?"):
            raise RuntimeError("User lingering is required for startup after reboot.")
        subprocess.run(["loginctl", "enable-linger", str(os.getuid())], env=environment, check=True)
        linger = subprocess.run(linger_command, env=environment, check=True, capture_output=True, text=True)
        if linger.stdout.strip() != "yes":
            raise RuntimeError("Could not enable user lingering.")
    require_prerequisite(
        "Login keyring",
        lambda: subprocess.run(
            ["/usr/bin/python3", str(root / "linux/unlock_keyring.py")],
            env=environment, check=False,
        ).returncode == 0,
        "Set up Secret Service and the login keyring; see README.md.",
    )
    sys.path.insert(0, str(root))
    from src.background.service_status import collect_mail_readiness

    def mail_ready():
        result = collect_mail_readiness(alerts_config_path=root / "config/push-alerts.json")
        if not result["mail_readiness"].startswith("ready "):
            print(f"Mail readiness: {result['mail_readiness']}", file=sys.stderr)
            return False
        return True

    require_prerequisite(
        "Push alerts configuration",
        lambda: (root / "config/push-alerts.json").is_file(),
        "Configure push alerts and the ntfy topic as described in README.md.",
    )
    require_prerequisite(
        "Mail credentials", mail_ready,
        "Configure the mailbox and Secret Service entries as described in README.md.",
    )
    require_prerequisite(
        "AWS credentials",
        lambda: _command_ready(
            ["aws", "sts", "get-caller-identity", "--profile", "wildl-id",
             "--region", "eu-central-1", "--no-cli-pager"], environment,
        ),
        "Configure the wildl-id AWS profile and keyring items; see docs/image-storage.md.",
    )


def image_stack(environment):
    result = subprocess.run(
        ["aws", "cloudformation", "describe-stacks", "--stack-name", "wildl-id-images",
         "--profile", "wildl-id", "--region", "eu-central-1", "--no-cli-pager", "--output", "json"],
        env=environment, check=True, capture_output=True, text=True, timeout=30,
    )
    try:
        outputs = {
            entry["OutputKey"]: entry["OutputValue"]
            for entry in json.loads(result.stdout)["Stacks"][0]["Outputs"]
        }
        bucket = outputs["ImagesBucketName"]
        image_url = outputs["CloudFrontImageBaseUrl"]
        if not isinstance(bucket, str) or not bucket or not isinstance(image_url, str) or not image_url:
            raise ValueError("empty image stack output")
    except (ValueError, KeyError, TypeError, IndexError) as error:
        raise RuntimeError("AWS image stack outputs are missing or invalid.") from error
    return bucket, image_url


def prepare_compose(root, home, environment):
    command = ["docker", "compose", "--profile", "tunnel", "config", "--format", "json"]
    result = subprocess.run(
        command, cwd=root, env=environment, check=True, capture_output=True, text=True,
    )
    configuration = json.loads(result.stdout)
    effective = configuration["services"]["web"]["environment"]
    configure_status_environment(environment, effective)
    stack = []

    def stack_ready():
        try:
            stack[:] = image_stack(environment)
            return True
        except (RuntimeError, subprocess.SubprocessError, OSError) as error:
            print(f"AWS image stack check failed: {error}", file=sys.stderr)
            return False

    require_prerequisite(
        "AWS image stack", stack_ready,
        "Verify the wildl-id-images stack and profile permissions; see docs/image-storage.md.",
    )
    bucket, image_url = stack
    require_prerequisite(
        "AWS image bucket",
        lambda: _command_ready(
            ["aws", "s3api", "list-objects-v2", "--bucket", bucket, "--prefix", "images/",
             "--max-items", "1", "--profile", "wildl-id", "--region", "eu-central-1",
             "--no-cli-pager"], environment,
        ),
        "Verify access to the configured image bucket; see docs/image-storage.md.",
    )
    if not effective.get("WILDL_ID_IMAGE_BASE_URL"):
        environment["WILDL_ID_IMAGE_BASE_URL"] = image_url
    token = Path(configuration["secrets"]["tunnel_token"]["file"]).expanduser()

    def token_ready():
        try:
            info = token.stat()
            return stat.S_ISREG(info.st_mode) and not info.st_mode & 0o077 and os.access(token, os.R_OK)
        except OSError:
            return False

    require_prerequisite(
        "Cloudflare tunnel token", token_ready,
        f"Place the configured token in {token}, readable only by this user; see web/README.md.",
    )


def _wait_for(check, seconds):
    deadline = time.monotonic() + seconds
    while True:
        if check():
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(1)


def require_model(root):
    require_prerequisite(
        "Hailo model",
        lambda: _wait_for(model_ready, 30),
        "Install qwen2.5-coder:1.5b and check the Hailo service; see web/README.md.",
    )

    def bridge_ready():
        try:
            return stat.S_ISSOCK((root / "labels/.sightings-bridge.sock").stat().st_mode)
        except OSError:
            return False

    require_prerequisite(
        "Sightings bridge", lambda: _wait_for(bridge_ready, 10),
        "Check `systemctl --user status wildl-id-sightings-bridge.service`.",
    )


def check_running_containers(root, environment):
    command = ["docker", "compose", "--profile", "tunnel", "ps", "--all", "--format", "json"]
    result = subprocess.run(command, cwd=root, env=environment, check=True, capture_output=True, text=True)
    verify_containers(_compose_states(result.stdout))


def ensure_tunnel_runtime_mount(root, environment):
    def mounted_source():
        container = subprocess.run(
            ["docker", "compose", "--profile", "tunnel", "ps", "-q", "tunnel"],
            cwd=root, env=environment, check=True, capture_output=True, text=True,
        ).stdout.strip()
        if not container:
            raise RuntimeError("Tunnel container is missing")
        return subprocess.run(
            [
                "docker", "inspect", "--format",
                '{{range .Mounts}}{{if eq .Destination "/run/secrets/tunnel_token"}}{{.Source}}{{end}}{{end}}',
                container,
            ],
            check=True, capture_output=True, text=True,
        ).stdout.strip()

    expected = str(Path(environment["CLOUDFLARED_TOKEN_FILE"]).resolve())
    if mounted_source() != expected:
        subprocess.run(["systemctl", "--user", "restart", "wildl-id-cloudflared.service"], check=True)
        if mounted_source() != expected:
            raise RuntimeError("Tunnel does not use the runtime token file")


def check_app_health():
    def healthy(url):
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                return response.status == 200
        except OSError:
            return False

    for url in APP_HEALTH_URLS:
        if not _wait_for(lambda url=url: healthy(url), 30):
            raise RuntimeError(f"health check failed for {url}")


def report_status(root):
    """Print the host status snapshot and return the keys that need attention."""
    path = root / "logs/state/service-status.json"
    try:
        status = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        print(f"Status snapshot unavailable: {error}", file=sys.stderr)
        return ["status"]
    problems = []
    print("Service status:")
    for key, value in sorted(status.items()):
        if key in {"checked", "image_pid"}:
            continue
        problem = isinstance(value, str) and STATUS_PROBLEM.search(value) is not None
        if problem:
            problems.append(key)
        print(f"{'!' if problem else ' '} {key}: {value}")
    return problems


def _systemd_job_state(unit):
    result = subprocess.run(
        ["systemctl", "--user", "show", unit, "--property=ActiveState,Result"],
        check=True, capture_output=True, text=True, timeout=5,
    )
    fields = dict(
        line.split("=", 1) for line in result.stdout.splitlines() if "=" in line
    )
    if "ActiveState" not in fields or "Result" not in fields:
        raise RuntimeError(f"Could not read systemd state for {unit}.")
    return fields["ActiveState"], fields["Result"]


def _wait_for_job_lock(root, description, running_pid):
    lock_path = root / "logs/mail-job.lock"
    started = time.monotonic()
    last_progress = started
    owner = running_pid(lock_path)
    if owner is None:
        return
    print(
        f"Waiting to retry {description}: shared job lock held by PID {owner}.",
        flush=True,
    )
    while owner is not None:
        time.sleep(1)
        owner = running_pid(lock_path)
        now = time.monotonic()
        if owner is not None and now - last_progress >= RETRY_PROGRESS_INTERVAL:
            elapsed = int(now - started)
            print(
                f"Still waiting to retry {description} ({elapsed}s elapsed; "
                f"lock held by PID {owner}).",
                flush=True,
            )
            last_progress = now


def _wait_for_retry(process, description):
    started = time.monotonic()
    last_progress = started
    returncode = process.poll()
    while returncode is None:
        time.sleep(1)
        now = time.monotonic()
        if now - last_progress >= RETRY_PROGRESS_INTERVAL:
            elapsed = int(now - started)
            print(
                f"{description} retry still running ({elapsed}s elapsed).",
                flush=True,
            )
            last_progress = now
        returncode = process.poll()
    _, stderr = process.communicate()
    return returncode, stderr


def retry_failed_jobs(root: Path) -> list[str]:
    """Retry failed one-shot jobs after startup checks, reporting current outcomes."""
    from src.background.job_control import running_pid

    retry_problems = []
    found_failed = False
    active_states = {"active", "activating", "deactivating", "reloading"}
    for status_key, description, unit in RETRYABLE_JOB_SERVICES:
        try:
            active_state, result = _systemd_job_state(unit)
        except (OSError, subprocess.SubprocessError, RuntimeError) as error:
            print(f"Could not inspect {description}: {error}", file=sys.stderr, flush=True)
            retry_problems.append(status_key)
            continue
        if active_state in active_states:
            print(f"Not retrying {description}: already running.", flush=True)
            continue
        if active_state != "failed" and result in ("", "success"):
            continue

        found_failed = True
        print(f"Previous failure found for {description} ({result}).", flush=True)
        try:
            _wait_for_job_lock(root, description, running_pid)
            active_state, result = _systemd_job_state(unit)
        except (OSError, subprocess.SubprocessError, RuntimeError) as error:
            print(f"Could not prepare retry for {description}: {error}", file=sys.stderr, flush=True)
            retry_problems.append(status_key)
            continue
        if active_state in active_states:
            print(f"Not retrying {description}: it started while waiting.", flush=True)
            continue
        if active_state != "failed" and result in ("", "success"):
            print(f"No retry needed for {description}: it recovered while waiting.", flush=True)
            continue

        try:
            reset = subprocess.run(
                ["systemctl", "--user", "reset-failed", unit],
                capture_output=True, text=True, timeout=5,
            )
        except (OSError, subprocess.SubprocessError) as error:
            print(f"Could not reset {description} before retry: {error}", file=sys.stderr, flush=True)
            retry_problems.append(status_key)
            continue
        if reset.returncode:
            detail = reset.stderr.strip() or f"exit {reset.returncode}"
            print(f"Could not reset {description} before retry: {detail}", file=sys.stderr, flush=True)
            retry_problems.append(status_key)
            continue

        print(f"Retrying {description}; waiting for completion.", flush=True)
        try:
            process = subprocess.Popen(
                ["systemctl", "--user", "--wait", "start", unit],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
            )
        except (OSError, subprocess.SubprocessError) as error:
            print(f"Could not start retry for {description}: {error}", file=sys.stderr, flush=True)
            retry_problems.append(status_key)
            continue
        returncode, stderr = _wait_for_retry(process, description)
        if returncode:
            detail = stderr.strip() or f"systemctl exit {returncode}"
            print(f"Retry failed for {description}: {detail}", file=sys.stderr, flush=True)
            retry_problems.append(status_key)
        else:
            print(f"Retry succeeded for {description}.", flush=True)

    if not found_failed and not retry_problems:
        print("No failed background jobs need retry.", flush=True)
    return retry_problems


def run_setup(root, home, environment, confirm):
    environment["HOST_UID"] = str(os.getuid())
    environment["HOST_GID"] = str(os.getgid())
    environment["PATH"] = str(home / ".local/bin") + os.pathsep + environment.get("PATH", os.defpath)
    check_prerequisites(root, home, environment, confirm)
    from linux.cloudflared_token import materialize_token

    runtime = environment.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    environment["CLOUDFLARED_TOKEN_FILE"] = str(materialize_token(runtime))
    prepare_compose(root, home, environment)
    start_user_services(root, home / ".config/systemd/user", confirm)
    require_model(root)
    subprocess.run(["systemctl", "--user", "start", "wildl-id-service-status.service"], check=True)
    start_containers(root, environment, confirm)
    subprocess.run(["systemctl", "--user", "start", "wildl-id-cloudflared.service"], check=True)
    subprocess.run(["systemctl", "--user", "is-active", "--quiet", "wildl-id-cloudflared.service"], check=True)
    ensure_tunnel_runtime_mount(root, environment)
    check_running_containers(root, environment)
    check_app_health()
    retry_problems = retry_failed_jobs(root)
    subprocess.run(["systemctl", "--user", "start", "wildl-id-service-status.service"], check=True)
    problems = report_status(root)
    for key in retry_problems:
        if key not in problems:
            print(f"! {key}: retry could not complete successfully", file=sys.stderr)
            problems.append(key)
    return problems


def main():
    root = Path(__file__).resolve().parents[1]
    try:
        problems = run_setup(root, Path.home(), os.environ.copy(), _confirm)
    except (RuntimeError, ValueError, OSError, KeyError, subprocess.SubprocessError, EOFError) as error:
        print(f"Startup failed: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStartup cancelled.", file=sys.stderr)
        return 1
    if problems:
        print(
            f"App services are running, but {len(problems)} status item(s) need attention: "
            f"{', '.join(problems)}. Open http://localhost:8080/status for details.",
            file=sys.stderr,
        )
        return 2
    print("App services are running. Open http://localhost:8080/status for details.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
