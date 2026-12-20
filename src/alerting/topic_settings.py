"""Private ntfy topic and delivery settings shared with host startup."""

import re
import stat
from pathlib import Path

TOPIC_PATH = Path(__file__).resolve().parents[2] / "config/ntfy-topic"
TOPIC_PATHS = {
    "en-GB": TOPIC_PATH.with_name("ntfy-topic-en-gb"),
    "de": TOPIC_PATH.with_name("ntfy-topic-de"),
    "swabian": TOPIC_PATH.with_name("ntfy-topic-swabian"),
    "ravensberg": TOPIC_PATH.with_name("ntfy-topic-ravensberg"),
}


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


def read_topics(paths=None):
    paths = TOPIC_PATHS if paths is None else paths
    if set(paths) != set(TOPIC_PATHS):
        raise ValueError("ntfy topic languages are incomplete or invalid")
    topics = {}
    for language, filename in paths.items():
        path = Path(filename)
        try:
            metadata = path.lstat()
        except OSError as error:
            raise RuntimeError("ntfy topic file is missing or unreadable") from error
        if not stat.S_ISREG(metadata.st_mode) or stat.S_IMODE(metadata.st_mode) != 0o600:
            raise ValueError("ntfy topic file must be a private regular file (mode 0600)")
        topics[language] = read_topic(path)
    if len(set(topics.values())) != len(topics):
        raise ValueError("ntfy topics must be distinct")
    return topics
