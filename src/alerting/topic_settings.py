"""Private ntfy topic and delivery settings shared with host startup."""

import re
from pathlib import Path

TOPIC_PATH = Path(__file__).resolve().parents[2] / "config/ntfy-topic"


def notifications_enabled(config):
    if not isinstance(config, dict):
        raise ValueError("push alert configuration must be a JSON object")
    enabled = config.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("push alert enabled must be true or false")
    return enabled


def read_topic(path):
    try:
        topic = Path(path).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as error:
        raise RuntimeError("ntfy topic file is missing or unreadable") from error
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", topic):
        raise ValueError("ntfy topic file is invalid")
    return topic
