"""Publish host systemd status for the web container without exposing host control."""

import http.client
import ipaddress
import json
import os
from datetime import UTC, datetime
from pathlib import Path
import subprocess
import time
import urllib.request

from .job_control import LOG_DIR
from .state_storage import write_json_atomic
from src.alerting import topic_settings
from src.labelling.label_data import REPO_DIR, format_datetime
from web.hailo_bridge import MODEL

MAIL_UNIT = "wildl-id-mail-downloader"
IMAGE_UNIT = "wildl-id-image-publish"
CONSISTENCY_UNIT = "wildl-id-data-consistency"
LABELLING_UNIT = "wildl-id-labelling"
MODEL_UNIT = "wildl-id-model"
BRIDGE_UNIT = "wildl-id-sightings-bridge"
TUNNEL_UNIT = "wildl-id-cloudflared"
ALERTS_CONFIG_PATH = REPO_DIR / "config/push-alerts.json"


def _secret_metadata(*arguments):
    result = subprocess.run(
        ["busctl", "--user", "--json=short", *arguments],
        check=True, capture_output=True, text=True, timeout=3,
    )
    metadata = json.loads(result.stdout)
    if not isinstance(metadata, dict):
        raise ValueError("invalid Secret Service metadata")
    return metadata


def _credential_present(service, account):
    result = _secret_metadata(
        "call", "org.freedesktop.secrets", "/org/freedesktop/secrets",
        "org.freedesktop.Secret.Service", "SearchItems", "a{ss}", "2",
        "service", service, "account", account,
    )
    data = result["data"]
    if (
        result.get("type") != "aoao" or not isinstance(data, list) or len(data) != 2
        or any(not isinstance(items, list) for items in data)
        or any(not isinstance(item, str) for items in data for item in items)
    ):
        raise ValueError("invalid credential metadata")
    return bool(data[0])


def collect_mail_readiness(config_path=None, alerts_config_path=None):
    """Check keyring and item metadata without retrieving secrets or prompting."""
    try:
        result = _secret_metadata(
            "get-property", "org.freedesktop.secrets",
            "/org/freedesktop/secrets/collection/login",
            "org.freedesktop.Secret.Collection", "Locked",
        )
        if result.get("type") != "b" or not isinstance(result["data"], bool):
            raise ValueError("invalid keyring metadata")
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return {
            "keyring": "unavailable",
            "mail_readiness": "not ready (keyring unavailable)",
        }
    if result["data"]:
        return {"keyring": "locked", "mail_readiness": "not ready (keyring locked)"}
    try:
        path = Path(config_path or Path.home() / ".config/wildl-id/mail-downloader.json")
        config = json.loads(path.read_text(encoding="utf-8"))
        username = config["username"]
        if not isinstance(username, str) or not username.strip():
            raise ValueError("invalid mailbox username")
    except (OSError, ValueError, KeyError, TypeError):
        return {
            "keyring": "unlocked",
            "mail_readiness": "not ready (mail configuration missing or invalid)",
        }
    try:
        missing = []
        if not _credential_present("wildl-id-mail-downloader", username):
            missing.append("mailbox password missing")
        alerts_path = Path(alerts_config_path or ALERTS_CONFIG_PATH)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return {
            "keyring": "unlocked",
            "mail_readiness": "not ready (credential metadata unavailable)",
        }
    if alerts_path.exists():
        try:
            alerts_config = json.loads(alerts_path.read_text(encoding="utf-8"))
            enabled = topic_settings.notifications_enabled(alerts_config)
        except (OSError, UnicodeError, ValueError, TypeError):
            missing.append("notification configuration invalid")
        else:
            if enabled:
                try:
                    topic_settings.read_topic(topic_settings.TOPIC_PATH)
                except (RuntimeError, UnicodeError, ValueError):
                    missing.append("ntfy topic missing or invalid")
    return {
        "keyring": "unlocked",
        "mail_readiness": (
            f"not ready ({'; '.join(missing)})" if missing
            else "ready (required credentials present)"
        ),
    }


def tunnel_credential_readiness(keyring):
    if keyring != "unlocked":
        return f"not ready (keyring {keyring})"
    try:
        if _credential_present("wildl-id-cloudflare", "tunnel-token"):
            return "ready"
        return "not ready (tunnel token missing)"
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return "unavailable (credential metadata unavailable)"


def collect_tunnel_status():
    result = {
        "tunnel_connector": "unavailable (connector status unavailable)",
        "tunnel_connection": "unavailable (connector status unavailable)",
    }
    environment = os.environ.copy()
    environment["HOST_UID"] = str(os.getuid())
    environment["HOST_GID"] = str(os.getgid())
    try:
        container = subprocess.run(
            ["docker", "compose", "--profile", "tunnel", "ps", "--all", "--quiet", "tunnel"],
            cwd=REPO_DIR, env=environment, check=True, capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        if not container:
            return {"tunnel_connector": "not installed", "tunnel_connection": "not connected"}
        if len(container.splitlines()) != 1:
            return result
        fields = subprocess.run(
            ["docker", "inspect", "--format",
             "{{.State.Status}} {{range .NetworkSettings.Networks}}{{.IPAddress}} {{end}}",
             container],
            check=True, capture_output=True, text=True, timeout=5,
        ).stdout.split()
        if not fields:
            return result
        state = fields[0]
        if state != "running":
            return {"tunnel_connector": f"not running ({state})", "tunnel_connection": "not connected"}
        result = {
            "tunnel_connector": "running",
            "tunnel_connection": "unavailable (connection probe failed)",
        }
        if len(fields) != 2 or not ipaddress.ip_address(fields[1]).is_private:
            return result
        connection = http.client.HTTPConnection(fields[1], 20241, timeout=3)
        try:
            connection.request("GET", "/ready")
            response = connection.getresponse()
            body = response.read(4097)
            if response.status == 503:
                result["tunnel_connection"] = "not connected"
            elif response.status == 200 and len(body) <= 4096:
                count = json.loads(body)["readyConnections"]
                if type(count) is int and count > 0:
                    result["tunnel_connection"] = f"connected ({count} connections)"
        finally:
            connection.close()
        return result
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError,
            http.client.HTTPException):
        return result


def chat_model_readiness(unit):
    if not unit or unit.get("LoadState") == "not-found":
        return "not ready (model service not installed)"
    state = unit.get("ActiveState", "unknown")
    if state != "active":
        return f"not ready (model service {state})"
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/api/tags", timeout=3) as response:
            data = json.load(response)
        models = data["models"]
        if not isinstance(models, list) or any(not isinstance(model, dict) for model in models):
            raise ValueError("invalid model list")
        if any(model.get("name") == MODEL for model in models):
            return f"ready ({MODEL})"
        return f"not ready ({MODEL} not installed)"
    except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError):
        return "unavailable (model server unreachable or invalid response)"


def timer_schedule(names):
    try:
        result = subprocess.run(
            ["systemctl", "--user", "list-timers", *names, "--all", "--output=json", "--no-pager"],
            check=True, capture_output=True, text=True, timeout=5,
        )
        timers = json.loads(result.stdout)
        if not isinstance(timers, list):
            raise ValueError("invalid timer list")
        schedules = {}
        for timer in timers:
            if not isinstance(timer, dict) or timer.get("unit") not in names or "next" not in timer:
                raise ValueError("invalid timer")
            unit = timer["unit"]
            stamp = timer.get("next")
            if unit in schedules or (stamp is not None and (type(stamp) is not int or stamp < 0)):
                raise ValueError("invalid timer timestamp")
            schedules[unit] = (
                format_datetime(datetime.fromtimestamp(stamp / 1_000_000, UTC))
                if stamp else "not scheduled"
            )
        return {name: schedules.get(name, "unavailable (timer not listed)") for name in names}
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, OverflowError):
        return {name: "unavailable (timer schedule invalid or inaccessible)" for name in names}


def completion_time(value):
    try:
        if not value.startswith("@"):
            raise ValueError("invalid systemd timestamp")
        return format_datetime(datetime.fromtimestamp(int(value[1:]), UTC))
    except (OSError, ValueError, OverflowError):
        return "unavailable (invalid completion timestamp)"


def collect_status():
    result = subprocess.run(
        [
            "systemctl", "--user", "show", "--timestamp=unix",
            f"{MAIL_UNIT}.timer", f"{MAIL_UNIT}.service",
            f"{IMAGE_UNIT}.timer", f"{IMAGE_UNIT}.service",
            f"{CONSISTENCY_UNIT}.timer", f"{CONSISTENCY_UNIT}.service",
            f"{LABELLING_UNIT}.service",
            f"{MODEL_UNIT}.service", f"{BRIDGE_UNIT}.service", f"{TUNNEL_UNIT}.service",
            "--property=Id,LoadState,ActiveState,SubState,MainPID,Result,ExecMainStatus,"
            "ExecMainExitTimestamp,NextElapseUSecRealtime",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    )
    units = {}
    for block in result.stdout.strip().split("\n\n"):
        fields = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
        units[fields["Id"]] = fields
    timer = units[f"{MAIL_UNIT}.timer"]
    service = units[f"{MAIL_UNIT}.service"]
    scheduler = f"{timer['ActiveState']} ({timer['SubState']})"
    if timer.get("LoadState") == "not-found":
        scheduler = "not installed"
    pid = int(service.get("MainPID", "0"))
    if pid:
        mail_job = f"running (pid {pid})"
    else:
        state = "idle" if service["ActiveState"] == "inactive" else service["ActiveState"]
        mail_job = (
            f"{state}; last result: {service.get('Result', 'unknown')} "
            f"(exit {service.get('ExecMainStatus', 'unknown')})"
        )
    image_timer = units[f"{IMAGE_UNIT}.timer"]
    image_service = units[f"{IMAGE_UNIT}.service"]
    image_scheduler = f"{image_timer['ActiveState']} ({image_timer['SubState']})"
    if image_timer.get("LoadState") == "not-found":
        image_scheduler = "not installed"
    consistency_timer = units.get(f"{CONSISTENCY_UNIT}.timer", {})
    scheduled_timers = [
        unit for unit, fields in (
            (f"{IMAGE_UNIT}.timer", image_timer),
            (f"{CONSISTENCY_UNIT}.timer", consistency_timer),
        ) if fields.get("NextElapseUSecRealtime")
    ]
    schedules = timer_schedule(scheduled_timers) if scheduled_timers else {}
    image_next = schedules.get(f"{IMAGE_UNIT}.timer", "not scheduled")
    image_pid = image_service.get("MainPID", "0")
    if image_service.get("LoadState") == "not-found":
        image_job = "not installed"
    elif int(image_pid):
        image_job = f"running (pid {image_pid})"
    elif image_service.get("Result") not in (None, "", "success"):
        image_job = (
            f"failed; last result: {image_service['Result']} "
            f"(exit {image_service.get('ExecMainStatus', 'unknown')})"
        )
    elif not image_service.get("ExecMainExitTimestamp"):
        image_job = "not run yet"
    else:
        image_job = (
            f"last result: {image_service.get('Result', 'unknown')} "
            f"(exit {image_service.get('ExecMainStatus', 'unknown')}); "
            f"finished {completion_time(image_service['ExecMainExitTimestamp'])}"
        )
    consistency_service = units.get(f"{CONSISTENCY_UNIT}.service", {})
    if not consistency_timer or consistency_timer.get("LoadState") == "not-found":
        consistency_scheduler = "not installed"
    else:
        consistency_scheduler = (
            f"{consistency_timer.get('ActiveState', 'unknown')} "
            f"({consistency_timer.get('SubState', 'unknown')})"
        )
    if not consistency_service or consistency_service.get("LoadState") == "not-found":
        consistency_job = "not installed"
    elif int(consistency_service.get("MainPID", "0")):
        consistency_job = f"running (pid {consistency_service['MainPID']})"
    elif consistency_service.get("Result") not in (None, "", "success"):
        consistency_job = (
            f"failed; last result: {consistency_service['Result']} "
            f"(exit {consistency_service.get('ExecMainStatus', 'unknown')})"
        )
    elif not consistency_service.get("ExecMainExitTimestamp"):
        consistency_job = "not run yet"
    else:
        consistency_job = f"finished {completion_time(consistency_service['ExecMainExitTimestamp'])}"
    labelling_service = units.get(f"{LABELLING_UNIT}.service", {})
    if not labelling_service or labelling_service.get("LoadState") == "not-found":
        labelling_job = "not installed"
    elif int(labelling_service.get("MainPID", "0")):
        labelling_job = f"running (pid {labelling_service['MainPID']})"
    elif labelling_service.get("Result") not in (None, "", "success"):
        labelling_job = f"failed; last result: {labelling_service['Result']}"
    else:
        labelling_job = "idle"
    bridge = units.get(f"{BRIDGE_UNIT}.service", {})
    if not bridge or bridge.get("LoadState") == "not-found":
        bridge_status = "not installed"
    else:
        bridge_status = (
            f"{bridge.get('ActiveState', 'unknown')} "
            f"({bridge.get('SubState', 'unknown')})"
        )
    tunnel = units.get(f"{TUNNEL_UNIT}.service")
    if not tunnel:
        tunnel_helper = "unavailable (service not listed)"
        tunnel_status = {
            "tunnel_connector": "unavailable (service not listed)",
            "tunnel_connection": "unavailable (service not listed)",
        }
    else:
        tunnel_helper = (
            "not installed" if tunnel.get("LoadState") == "not-found"
            else f"{tunnel.get('ActiveState', 'unknown')} ({tunnel.get('SubState', 'unknown')})"
        )
        tunnel_status = collect_tunnel_status()
    readiness = collect_mail_readiness()
    return {
        "checked": time.time(), "scheduler": scheduler, "mail_job": mail_job,
        "labelling_job": labelling_job,
        "image_scheduler": image_scheduler, "image_next": image_next,
        "image_job": image_job, "image_pid": image_pid,
        "consistency_scheduler": consistency_scheduler,
        "consistency_next": schedules.get(f"{CONSISTENCY_UNIT}.timer", "not scheduled"),
        "consistency_job": consistency_job,
        "chat_model": chat_model_readiness(units.get(f"{MODEL_UNIT}.service", {})),
        "chat_bridge": bridge_status,
        "tunnel_helper": tunnel_helper,
        "tunnel_credential": tunnel_credential_readiness(readiness.get("keyring", "unavailable")),
        **tunnel_status,
        **readiness,
    }


if __name__ == "__main__":
    write_json_atomic(LOG_DIR / "state/service-status.json", collect_status())
