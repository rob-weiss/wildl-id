"""Publish host systemd status for the web container without exposing host control."""

import subprocess
import time

from .job_control import LOG_DIR
from .state_storage import write_json_atomic

MAIL_UNIT = "wildl-id-mail-downloader"


def collect_status():
    result = subprocess.run(
        [
            "systemctl", "--user", "show",
            f"{MAIL_UNIT}.timer", f"{MAIL_UNIT}.service",
            "--property=Id,LoadState,ActiveState,SubState,MainPID,Result,ExecMainStatus",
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
    return {"checked": time.time(), "scheduler": scheduler, "mail_job": mail_job}


if __name__ == "__main__":
    write_json_atomic(LOG_DIR / "state/service-status.json", collect_status())
