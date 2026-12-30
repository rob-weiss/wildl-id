"""Status and control of the background mail, labelling, and web jobs."""

import os
import json
import plistlib
import re
import subprocess
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from src.background import job_control

MAIL_AGENT = "com.robinweiss.wildl-id-mail-downloader"
WEB_AGENT = "com.robinweiss.wildl-id-web"
LAUNCH_AGENTS_DIR = Path.home() / "Library/LaunchAgents"
DEFAULT_LOG_DIR = Path.home() / "Library/Logs/wildl-id"
LOG_TAIL_BYTES = 65536
RUN_HEADER = "WILDLIFE CAMERA IMAGE ANALYSIS SYSTEM"
EVENT_PREFIXES = (
    "Downloaded ",
    "Moving ",
    "Automatically labelling ",
    "Current model backfill completed",
    "Automatic labelling failed",
    "✗ Labelling failed",
    "✓ Labelling completed",
    "No new images require",
    "Sent ",
    "✗",
    "Automatic mail job is paused",
    "Mail job already running",
)
PROGRESS = re.compile(r"(\d+)/(\d+) \[[^<\]]*<([^,\]]+)")


@dataclass
class MailJobStatus:
    running_pid: int | None
    paused: bool
    progress: tuple[int, int, str] | None
    events: list[str] = field(default_factory=list)
    last_activity: datetime | None = None
    service_state: str | None = None
    shared_job_pid: int | None = None


def _plist(plist_path):
    try:
        return plistlib.loads(Path(plist_path).read_bytes())
    except (FileNotFoundError, plistlib.InvalidFileException):
        return None


def _tail(path):
    try:
        with Path(path).open("rb") as source:
            source.seek(0, os.SEEK_END)
            source.seek(max(0, source.tell() - LOG_TAIL_BYTES))
            return source.read().decode("utf-8", errors="replace")
    except FileNotFoundError:
        return ""


def _log_paths(plist):
    if directory := os.environ.get("WILDL_ID_MAIL_LOG_DIR"):
        return Path(directory) / "stdout.log", Path(directory) / "stderr.log"
    plist = plist or {}
    return (
        Path(plist.get("StandardOutPath", DEFAULT_LOG_DIR / "stdout.log")),
        Path(plist.get("StandardErrorPath", DEFAULT_LOG_DIR / "stderr.log")),
    )


def mail_job_status(
    lock_path=job_control.LOCK_PATH,
    pause_path=job_control.PAUSE_PATH,
    plist_path=LAUNCH_AGENTS_DIR / f"{MAIL_AGENT}.plist",
):
    stdout_path, stderr_path = _log_paths(_plist(plist_path))
    latest_run = _tail(stdout_path).rsplit(RUN_HEADER, 1)[-1]
    events = [
        line.strip().split(" into ", 1)[0]
        for line in latest_run.splitlines()
        if line.strip().startswith(EVENT_PREFIXES)
    ]
    running_pid = job_control.running_pid(lock_path)
    service_state = _host_status("mail_job") if os.environ.get("WILDL_ID_HOST_STATUS") else None
    shared_job_pid = None
    if running_pid is not None and service_state is not None:
        if service_state != f"running (pid {running_pid})":
            shared_job_pid = running_pid
            running_pid = None
    progress = None
    if running_pid is not None:
        matches = PROGRESS.findall(_tail(stderr_path).replace("\r", "\n"))
        if matches:
            done, total, remaining = matches[-1]
            if done != total:
                progress = (int(done), int(total), remaining.strip())
    modified = [
        path.stat().st_mtime for path in (stdout_path, stderr_path) if path.exists()
    ]
    return MailJobStatus(
        running_pid=running_pid,
        paused=job_control.is_paused(pause_path),
        progress=progress,
        events=events,
        last_activity=datetime.fromtimestamp(max(modified), UTC) if modified else None,
        service_state=service_state,
        shared_job_pid=shared_job_pid,
    )


def _host_status(key):
    path = Path(os.environ["WILDL_ID_HOST_STATUS"])
    try:
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        checked = snapshot["checked"]
        if not isinstance(checked, int | float) or not isinstance(snapshot[key], str):
            raise ValueError("invalid status fields")
        age = time.time() - checked
        if age < -5 or age > 150:
            return "unavailable (host status stale)"
        return snapshot[key]
    except FileNotFoundError:
        return "unavailable (host status missing)"
    except (ValueError, KeyError, TypeError, OSError) as error:
        return f"unavailable (host status invalid: {error})"


def mail_readiness():
    if os.environ.get("WILDL_ID_HOST_STATUS"):
        return _host_status("mail_readiness")
    return "unavailable (host readiness not configured)"


def keyring_status():
    if os.environ.get("WILDL_ID_HOST_STATUS"):
        return _host_status("keyring")
    return "unavailable (host readiness not configured)"


def chat_service_status():
    if not os.environ.get("WILDL_ID_HOST_STATUS"):
        return None
    return _host_status("chat_model"), _host_status("chat_bridge")


def tunnel_status():
    if not os.environ.get("WILDL_ID_HOST_STATUS"):
        return None
    return tuple(_host_status(key) for key in (
        "tunnel_helper", "tunnel_credential", "tunnel_connector", "tunnel_connection",
    ))


def image_publish_status():
    if not os.environ.get("WILDL_ID_HOST_STATUS"):
        return None
    return (
        _host_status("image_scheduler"),
        _host_status("image_next"),
        _host_status("image_job"),
    )


def consistency_result():
    if not os.environ.get("WILDL_ID_HOST_STATUS"):
        return {"status": "unavailable (host status not configured)"}
    path = Path(os.environ["WILDL_ID_HOST_STATUS"]).with_name("data-consistency.json")
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        checked = result["checked"]
        if not isinstance(checked, (int, float)) or not (-5 <= time.time() - checked):
            raise ValueError("invalid check timestamp")
        if result["outcome"] == "failed":
            if not isinstance(result["error"], str):
                raise ValueError("invalid failure")
            response = {"status": f"failed: {result['error']}", "checked": checked}
            if "last_complete" not in result:
                return response
            result = result["last_complete"]
            previous_checked = result["checked"]
            if (
                not isinstance(previous_checked, (int, float))
                or not (-5 <= time.time() - previous_checked)
            ):
                raise ValueError("invalid previous timestamp")
            response["findings_status"] = (
                "previous complete check"
                + (" (stale)" if time.time() - previous_checked > 48 * 3600 else "")
            )
            response["findings_checked"] = previous_checked
        else:
            response = {
                "status": "stale" if time.time() - checked > 48 * 3600 else "complete",
                "checked": checked,
            }
        if result["outcome"] != "complete":
            raise ValueError("invalid outcome")
        findings = result["findings"]
        for key in ("duplicate_annotations", "differing_annotations", "missing_originals",
                    "local_only", "cloud_only"):
            finding = findings[key]
            if (
                not isinstance(finding["count"], int) or finding["count"] < 0
                or not isinstance(finding["examples"], list)
                or not all(isinstance(item, str) for item in finding["examples"])
            ):
                raise ValueError("invalid findings")
        response["findings"] = findings
        return response
    except FileNotFoundError:
        return {"status": "unavailable (result missing)"}
    except (OSError, ValueError, TypeError, KeyError) as error:
        return {"status": f"unavailable (invalid result: {error})"}


def consistency_schedule():
    if not os.environ.get("WILDL_ID_HOST_STATUS"):
        return None
    return tuple(_host_status(key) for key in (
        "consistency_scheduler", "consistency_next", "consistency_job",
    ))


def agent_status(label, runner=subprocess.run):
    if os.environ.get("WILDL_ID_HOST_STATUS"):
        if label == WEB_AGENT:
            return "running"
        if label == MAIL_AGENT:
            return _host_status("scheduler")
    try:
        result = runner(
            ["/bin/launchctl", "print", f"gui/{os.getuid()}/{label}"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return "unavailable"
    if result.returncode != 0:
        return "not installed"
    fields = dict(re.findall(r"^\t(state|pid) = (.+)$", result.stdout, re.MULTILINE))
    state = fields.get("state", "unknown")
    return f"{state} (pid {fields['pid']})" if "pid" in fields else state


JOB_TITLES = {
    "mail-job": "Mail job",
    "labelling": "Labelling",
    "image-publish": "Image publishing",
    "data-consistency": "Consistency check",
}
JOB_HOST_KEYS = {
    "mail-job": "mail_job",
    "labelling": "labelling_job",
    "image-publish": "image_job",
    "data-consistency": "consistency_job",
}


def job_service_status(job: str) -> str | None:
    """Return a job's last service result when host monitoring is configured."""
    if os.environ.get("WILDL_ID_HOST_STATUS"):
        return _host_status(JOB_HOST_KEYS[job])
    return None


# The host snapshot refreshes every 15 seconds, so a consumed request may not
# show as running yet.
REQUEST_GRACE_SECONDS = 20
_requested_at = {}


def job_state(job, requests_dir=None, lock_path=None):
    """Return "requested", "running", or "idle" for one host job."""
    requests_dir = job_control.REQUESTS_DIR if requests_dir is None else requests_dir
    if job_control.request_path(job, requests_dir).exists():
        return "requested"
    if time.time() - _requested_at.get(job, float("-inf")) < REQUEST_GRACE_SECONDS:
        return "running"
    if os.environ.get("WILDL_ID_HOST_STATUS"):
        if _host_status(JOB_HOST_KEYS[job]).startswith("running"):
            return "running"
    elif job in ("mail-job", "labelling"):
        lock_path = job_control.LOCK_PATH if lock_path is None else lock_path
        if job_control.running_pid(lock_path) is not None:
            return "running"
    return "idle"


def request_job(job, requests_dir=None):
    """Ask the host to start one manual run of a job."""
    requests_dir = job_control.REQUESTS_DIR if requests_dir is None else requests_dir
    title = JOB_TITLES[job]
    state = job_state(job, requests_dir)
    if state == "running":
        return f"{title} is already running"
    if state == "requested" or not job_control.request_run(job, requests_dir):
        return f"{title} is already requested"
    _requested_at[job] = time.time()
    return f"{title} requested"


def run_now(
    plist_path=LAUNCH_AGENTS_DIR / f"{MAIL_AGENT}.plist",
    lock_path=job_control.LOCK_PATH,
    popen=subprocess.Popen,
):
    """Start one manual mail run with the installed agent's command and logs."""
    if job_control.running_pid(lock_path) is not None:
        return "Mail job is already running"
    if os.environ.get("WILDL_ID_HOST_STATUS"):
        return request_job("mail-job")
    plist = _plist(plist_path)
    if plist is None:
        return "Mail job is not installed on this machine"
    stdout_path, stderr_path = _log_paths(plist)
    with stdout_path.open("a") as stdout, stderr_path.open("a") as stderr:
        popen(
            [*plist["ProgramArguments"], "--manual"],
            cwd=plist.get("WorkingDirectory"),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
    return "Mail job started"


def run_labelling_now(
    plist_path=LAUNCH_AGENTS_DIR / f"{MAIL_AGENT}.plist",
    lock_path=job_control.LOCK_PATH,
    popen=subprocess.Popen,
):
    """Start an all-pending manual labelling run using the mail job environment."""
    if job_control.running_pid(lock_path) is not None:
        return "Mail job is already running"
    if os.environ.get("WILDL_ID_HOST_STATUS"):
        return request_job("labelling")
    plist = _plist(plist_path)
    if plist is None:
        return "Mail job is not installed on this machine"
    stdout_path, stderr_path = _log_paths(plist)
    with stdout_path.open("a") as stdout, stderr_path.open("a") as stderr:
        popen(
            [*plist["ProgramArguments"][:2], "--label"],
            cwd=plist.get("WorkingDirectory"),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
    return "Labelling started"
