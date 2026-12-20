"""Send ntfy push alerts for selected species in newly organised images."""

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

from PIL import Image
from src import i18n

try:
    from ..background import state_storage
    from ..labelling import label_data
    from ..labelling.label_data import format_datetime
    from ..labelling.organize_images import IMAGES_DIR, capture_time_from_exif, image_paths
    from ..labelling.species import (
        RECENT_SPECIES,
        pluralize_species,
        species_emoji,
        species_name,
    )
    from . import notification_log, topic_settings
except ImportError:
    from alerting import notification_log
    from alerting import topic_settings
    from background import state_storage
    from labelling import label_data
    from labelling.label_data import format_datetime
    from labelling.organize_images import IMAGES_DIR, capture_time_from_exif, image_paths
    from labelling.species import (
        RECENT_SPECIES,
        pluralize_species,
        species_emoji,
        species_name,
    )

CONFIG_PATH = label_data.REPO_DIR / "config/push-alerts.json"
LEGACY_STATE_PATH = Path.home() / "Library/Application Support/wildl-id/push-alerts/state.json"
LEGACY_SUMMARY_STATE_PATH = LEGACY_STATE_PATH.with_name("daily-summary.json")
STATE_PATH = Path(__file__).resolve().parents[2] / "logs/state/push-alerts/state.json"
SUMMARY_STATE_PATH = STATE_PATH.with_name("daily-summary.json")
DEFAULTS = {
    "enabled": True,
    "server": "https://ntfy.sh",
    "species": ["wild boar", "raccoon"],
    "summary_species": sorted(RECENT_SPECIES),
    "min_confidence": 0.5,
    "cooldown_minutes": 30,
    "max_age_minutes": 180,
    "attach_image": True,
    "daily_summary": False,
}
DETECTION_THRESHOLD = 0.6
# Organised EXIF times are timezone-free fixed CET.
CAMERA_TIME = label_data.EXIF_TIMEZONE
LOCAL_TIME = ZoneInfo("Europe/Berlin")
PUBLISH_TIMEOUT_SECONDS = 30
TAGS = {"wild boar": "boar", "raccoon": "raccoon"}


@dataclass(frozen=True)
class Alert:
    location: str
    species: str
    count: int
    captured: datetime
    image_path: Path | None
    language: str = "en-GB"


@dataclass(frozen=True)
class AlertResult:
    enabled: bool
    sent: int
    failures: tuple[str, ...]


def _read_ntfy_topics() -> dict[str, str]:
    return topic_settings.read_topics()


def _read_config(path):
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("push alert configuration must be a JSON object")
    config = {**DEFAULTS, **loaded}
    topic_settings.notifications_enabled(config)
    server = config["server"]
    if not isinstance(server, str) or urlsplit(server).scheme != "https":
        raise ValueError("push alert server must be an https URL")
    for key in ("species", "summary_species"):
        species = config[key]
        if (
            not isinstance(species, list)
            or not species
            or not all(isinstance(name, str) and name.strip() for name in species)
        ):
            raise ValueError(f"push alert {key} must be a non-empty list of names")
        config[key] = {name.strip() for name in species}
    for key in ("min_confidence", "cooldown_minutes", "max_age_minutes"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
            raise ValueError(f"push alert {key} must be a non-negative number")
    if not 0 <= config["min_confidence"] <= 1:
        raise ValueError("push alert min_confidence must be between 0 and 1")
    if not isinstance(config["attach_image"], bool):
        raise ValueError("push alert attach_image must be true or false")
    if not isinstance(config["daily_summary"], bool):
        raise ValueError("push alert daily_summary must be true or false")
    return {
        **config,
        "server": server.rstrip("/"),
    }


def _load_state(path):
    if not path.exists():
        return None
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict):
        raise ValueError("push alert state must be a JSON object")
    seen = state.get("seen", {})
    last_alerts = state.get("last_alerts", {})
    pending = state.get("pending", {})
    if not all(isinstance(value, dict) for value in (seen, last_alerts, pending)):
        raise ValueError("push alert state has an invalid structure")
    archive_path = state_storage.archive_path(path)
    archive = json.loads(archive_path.read_text(encoding="utf-8")) if archive_path.exists() else {}
    if not isinstance(archive, dict):
        raise ValueError("push alert archive must be a JSON object")
    return {
        "seen": {location: set(names) for location, names in seen.items()},
        "archive": {location: set(names) for location, names in archive.items()},
        "last_alerts": last_alerts,
        "pending": pending,
    }


def _write_state(path, state):
    serialisable = {
        "seen": {location: sorted(names) for location, names in state["seen"].items()},
        "last_alerts": state["last_alerts"],
        "pending": state.get("pending", {}),
    }
    state_storage.write_json_atomic(
        state_storage.archive_path(path),
        {location: sorted(names) for location, names in state.get("archive", {}).items()},
    )
    state_storage.write_json_atomic(path, serialisable)


def _archive_old_seen(state, images, now):
    cutoff = state_storage.two_month_cutoff(now)
    archive = state.setdefault("archive", {})
    changed = False
    for location, names in state["seen"].items():
        for name in names.copy():
            path = images.get((location, name))
            if path is None:
                continue
            captured = _capture_time(path)
            if captured is not None and captured < cutoff:
                archive.setdefault(location, set()).add(name)
                names.remove(name)
                changed = True
    return changed


def _prune_old_cooldowns(state, now, config):
    cutoff = min(
        state_storage.two_month_cutoff(now),
        now - timedelta(minutes=config["max_age_minutes"] + config["cooldown_minutes"]),
    )
    changed = False
    for key, value in list(state["last_alerts"].items()):
        try:
            captured = datetime.fromisoformat(value)
        except (TypeError, ValueError):
            continue
        if captured.tzinfo is not None and captured < cutoff:
            del state["last_alerts"][key]
            changed = True
    return changed


def _capture_time(path):
    try:
        with Image.open(path) as image:
            exif = image.getexif()
        captured = capture_time_from_exif(exif)
    except OSError, ValueError:
        return None
    if captured is None or captured.tzinfo is not None:
        return captured
    return captured.replace(tzinfo=CAMERA_TIME)


def _load_analyser(min_confidence):
    """Return analyse(path) -> species names using the labelling models."""
    import numpy as np
    import torch

    try:
        from ..labelling import label_images
    except ImportError:
        from labelling import label_images

    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    if torch.backends.mps.is_available():
        device = "mps"
    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        detector = label_images.pw_detection.MegaDetectorV6(
            device=device, pretrained=True, version=label_images.model_name
        )
    classifier = label_images.load_species_classifier(device)

    def analyse(path):
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            result = detector.single_image_detection(
                str(path), det_conf_thres=DETECTION_THRESHOLD
            )
        detections = (result or {}).get("detections")
        species = []
        if detections is None or not hasattr(detections, "confidence"):
            return species
        with Image.open(path) as image:
            width, height = image.size
            for xyxy, class_id in zip(detections.xyxy, detections.class_id):
                kind = label_images.MEGADETECTOR_CLASS_NAMES.get(int(class_id))
                if kind != "animal":
                    continue
                x_min, y_min, x_max, y_max = (float(value) for value in xyxy)
                bbox = [
                    x_min / width,
                    y_min / height,
                    (x_max - x_min) / width,
                    (y_max - y_min) / height,
                ]
                crop = label_images.crop_detection(image, bbox)
                if crop is None:
                    continue
                with crop:
                    prediction = classifier.single_image_classification(
                        np.array(crop), img_id=path.name
                    )
                if prediction["confidence"] >= min_confidence:
                    species.append(prediction["prediction"])
        return species

    return analyse


def _translated_species(species, count, language):
    catalogue = i18n.default_catalogue()
    key = f"notification.species.{species.casefold()}"
    if key in catalogue:
        return catalogue.plural(language, key, count)
    if language == "en-GB":
        return pluralize_species(species, count)
    return species_name(species, language)


def alert_text(alert):
    local_time = alert.captured.astimezone(LOCAL_TIME)
    catalogue = i18n.default_catalogue()
    language = i18n.language_or_default(alert.language)
    species = _translated_species(alert.species, alert.count, language)
    emoji = species_emoji(alert.species)
    title = catalogue.translate(
        language, "notification.sighting_title",
        emoji=emoji, species=species.capitalize(), location=alert.location,
    )
    message = format_datetime(local_time, language)
    return title, message


def ntfy_request(server, topic, alert):
    title, message = alert_text(alert)
    params = {"title": title, "priority": "high"}
    if alert.image_path is None:
        body = message.encode("utf-8")
    else:
        params["message"] = message
        params["filename"] = alert.image_path.name
        body = alert.image_path.read_bytes()
    url = f"{server}/{quote(topic, safe='')}?{urlencode(params)}"
    return Request(url, data=body, method="PUT")


def _publish(server, topic, alert):
    with urlopen(ntfy_request(server, topic, alert), timeout=PUBLISH_TIMEOUT_SECONDS):
        pass


def _event_id(location, name, species):
    identity = json.dumps([location, name, species], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _pending_alert(event):
    if not isinstance(event, dict):
        raise ValueError("pending alert has an invalid structure")
    location, name, species = (event.get(key) for key in ("location", "name", "species"))
    count, image_path = event.get("count"), event.get("image_path")
    deliveries, recorded = event.get("deliveries"), event.get("recorded")
    if (
        not all(isinstance(value, str) and value for value in (location, name, species))
        or isinstance(count, bool) or not isinstance(count, int) or count < 1
        or image_path is not None and not isinstance(image_path, str)
        or not isinstance(deliveries, dict)
        or not set(deliveries) <= set(i18n.LANGUAGES)
        or not all(
            isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value)
            for value in deliveries.values()
        )
        or not isinstance(recorded, bool)
    ):
        raise ValueError("pending alert has an invalid structure")
    captured = datetime.fromisoformat(event["captured"])
    sent = datetime.fromisoformat(event["sent"]) if event["sent"] is not None else None
    if (
        captured.tzinfo is None
        or sent is not None and sent.tzinfo is None
        or sent is None and (deliveries or recorded)
    ):
        raise ValueError("pending alert timestamps must be timezone-aware")
    return Alert(location, species, count, captured, Path(image_path) if image_path else None), sent


def _safe_failure(message, topics):
    for topic in sorted(topics.values(), key=len, reverse=True):
        message = message.replace(topic, "[redacted]")
    return message


def _deliver_pending(state_path, state, event_id, topics, publish, server, now):
    event = state["pending"][event_id]
    alert, sent_at = _pending_alert(event)
    failures = []
    for language, topic in topics.items():
        fingerprint = hashlib.sha256(topic.encode("utf-8")).hexdigest()
        if event["deliveries"].get(language) == fingerprint:
            continue
        try:
            publish(server, topic, replace(alert, language=language))
        except (OSError, ValueError) as error:
            failures.append(_safe_failure(
                f"{alert.location}/{event['name']} ({language}): "
                f"{type(error).__name__}: {error}", topics,
            ))
            continue
        if sent_at is None:
            sent_at = now
            event["sent"] = now.isoformat()
        event["deliveries"][language] = fingerprint
        key = f"{alert.location}|{alert.species}"
        previous = state["last_alerts"].get(key)
        if not previous or alert.captured > datetime.fromisoformat(previous):
            state["last_alerts"][key] = alert.captured.isoformat()
        _write_state(state_path, state)

    if event["deliveries"] and not event["recorded"]:
        translations = {}
        for language in i18n.LANGUAGES:
            title, message = alert_text(replace(alert, language=language))
            translations[language] = {"title": title, "message": message}
        try:
            english = translations["en-GB"]
            notification_log.record_notification(
                english["title"], english["message"], sent_at, image_path=alert.image_path,
                event_id=event_id, translations=translations,
            )
        except OSError as error:
            failures.append(_safe_failure(
                f"{alert.location}/{event['name']} history: {type(error).__name__}: {error}",
                topics,
            ))
        else:
            event["recorded"] = True
            _write_state(state_path, state)
    complete = event["recorded"] and all(
        event["deliveries"].get(language) == hashlib.sha256(topic.encode("utf-8")).hexdigest()
        for language, topic in topics.items()
    )
    if complete:
        del state["pending"][event_id]
        _write_state(state_path, state)
    return complete, failures


def _send_species_alerts(
    config_path: Path | None = None,
    state_path: Path | None = None,
    images_dir: Path | None = None,
    *,
    analyser_factory: Callable[[float], Callable] | None = None,
    publisher: Callable[[str, str, Alert], None] | None = None,
    now: datetime | None = None,
) -> AlertResult:
    config_path = Path(config_path or CONFIG_PATH).expanduser()
    use_default_state = state_path is None
    state_path = Path(state_path or STATE_PATH).expanduser()
    if not config_path.exists():
        return AlertResult(False, 0, ())
    try:
        config = _read_config(config_path)
        if not config["enabled"]:
            return AlertResult(False, 0, ())
        topics = _read_ntfy_topics()
        images = image_paths(Path(images_dir or IMAGES_DIR))
        if use_default_state:
            state_storage.migrate_legacy_state(LEGACY_STATE_PATH, state_path)
        state = _load_state(state_path)
        if state is None:
            # First run: existing images are history, not news.
            state = {"seen": {}, "last_alerts": {}, "pending": {}}
            for location, name in images:
                state["seen"].setdefault(location, set()).add(name)
            _archive_old_seen(state, images, now or datetime.now(UTC))
            _write_state(state_path, state)
            return AlertResult(True, 0, ())
    except Exception as error:
        return AlertResult(True, 0, (f"{type(error).__name__}: {error}",))

    now = now or datetime.now(UTC)
    archived = _archive_old_seen(state, images, now)
    archived |= _prune_old_cooldowns(state, now, config)
    oldest = now - timedelta(minutes=config["max_age_minutes"])
    cutoff = state_storage.two_month_cutoff(now)
    cooldown = timedelta(minutes=config["cooldown_minutes"])
    publish = publisher or _publish
    analyse = None
    sent = 0
    failures = []

    for event_id in list(state["pending"]):
        try:
            complete, event_failures = _deliver_pending(
                state_path, state, event_id, topics, publish, config["server"], now
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            failures.append(_safe_failure(
                f"Pending alert: {type(error).__name__}: {error}", topics
            ))
            return AlertResult(True, sent, tuple(failures))
        sent += int(complete)
        failures.extend(event_failures)

    pending = []
    skipped = False
    for (location, name), path in images.items():
        if name in state["seen"].get(location, ()) or name in state["archive"].get(location, ()):
            continue
        captured = None
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            captured = _capture_time(path)
        if captured is None or captured < oldest:
            destination = state["archive"] if captured is not None and captured < cutoff else state["seen"]
            destination.setdefault(location, set()).add(name)
            skipped = True
            continue
        pending.append((captured, location, name, path))

    for captured, location, name, path in sorted(pending):
        try:
            if analyse is None:
                analyse = (analyser_factory or _load_analyser)(config["min_confidence"])
            species = analyse(path)
            new_events = []
            for kind in sorted(set(species) & config["species"]):
                event_id = _event_id(location, name, kind)
                if event_id in state["pending"]:
                    continue
                key = f"{location}|{kind}"
                previous = state["last_alerts"].get(key)
                if previous and captured - datetime.fromisoformat(previous) < cooldown:
                    continue
                state["pending"][event_id] = {
                    "location": location,
                    "name": name,
                    "species": kind,
                    "count": species.count(kind),
                    "captured": captured.isoformat(),
                    "sent": None,
                    "image_path": str(path) if config["attach_image"] else None,
                    "deliveries": {},
                    "recorded": False,
                }
                new_events.append(event_id)
            state["seen"].setdefault(location, set()).add(name)
            _write_state(state_path, state)
            for event_id in new_events:
                complete, event_failures = _deliver_pending(
                    state_path, state, event_id, topics, publish, config["server"], now
                )
                sent += int(complete)
                failures.extend(event_failures)
        except Exception as error:
            failures.append(_safe_failure(
                f"{location}/{name}: {type(error).__name__}: {error}", topics
            ))
        finally:
            _write_state(state_path, state)

    if (skipped or archived) and not pending:
        _write_state(state_path, state)
    return AlertResult(True, sent, tuple(failures))


def _summary_translations(counts, start, scheduled):
    catalogue = i18n.default_catalogue()
    totals = Counter()
    for location_counts in counts.values():
        totals.update(location_counts)
    total = sum(totals.values())
    local_start = start.astimezone(LOCAL_TIME)
    translations = {}
    for language in i18n.LANGUAGES:
        lines = [
            f"{format_datetime(local_start, language)} {local_start:%Z} – "
            f"{format_datetime(scheduled, language).removeprefix('🕒 ')} {scheduled:%Z}",
            catalogue.plural(language, "notification.summary_total", total),
        ]
        for label, species_counts in [
            (catalogue.translate(language, "notification.summary_by_species"), totals),
            *sorted(counts.items()),
        ]:
            if not species_counts:
                continue
            details = ", ".join(
                f"{count} {_translated_species(species, count, language)} {species_emoji(species)}"
                for species, count in sorted(
                    species_counts.items(), key=lambda item: (-item[1], item[0])
                )
            )
            lines.append(f"{label}: {details}")
        if not total:
            lines.append(catalogue.translate(language, "notification.summary_none"))
        translations[language] = {
            "title": catalogue.translate(language, "notification.summary_title"),
            "message": "\n".join(lines),
        }
    return translations


def _deliver_summary(state_path, state, topics, server, publisher, now):
    event = state["pending"]
    if not isinstance(event, dict):
        raise ValueError("pending summary has an invalid structure")
    day, translations = event.get("day"), event.get("translations")
    deliveries, recorded = event.get("deliveries"), event.get("recorded")
    if (
        isinstance(translations, dict)
        and "ravensberg" in i18n.LANGUAGES
        and set(translations) == set(i18n.LANGUAGES) - {"ravensberg"}
    ):
        translations = {**translations, "ravensberg": translations["de"]}
        event["translations"] = translations
    if (
        not isinstance(day, str)
        or not isinstance(translations, dict)
        or set(translations) != set(i18n.LANGUAGES)
        or any(
            not isinstance(value, dict) or set(value) != {"title", "message"}
            or not all(isinstance(item, str) for item in value.values())
            for value in translations.values()
        )
        or not isinstance(deliveries, dict)
        or not set(deliveries) <= set(i18n.LANGUAGES)
        or not all(
            isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value)
            for value in deliveries.values()
        )
        or not isinstance(recorded, bool)
    ):
        raise ValueError("pending summary has an invalid structure")
    datetime.fromisoformat(day)
    sent_at = datetime.fromisoformat(event["sent"]) if event["sent"] is not None else None
    if sent_at is not None and sent_at.tzinfo is None or sent_at is None and (deliveries or recorded):
        raise ValueError("pending summary timestamp must be timezone-aware")
    failures = []
    for language, topic in topics.items():
        fingerprint = hashlib.sha256(topic.encode("utf-8")).hexdigest()
        if deliveries.get(language) == fingerprint:
            continue
        translated = translations[language]
        params = urlencode({"title": translated["title"], "priority": "default"})
        request = Request(
            f"{server}/{quote(topic, safe='')}?{params}",
            data=translated["message"].encode("utf-8"),
            method="PUT",
        )
        try:
            if publisher is not None:
                publisher(request)
            else:
                with urlopen(request, timeout=PUBLISH_TIMEOUT_SECONDS):
                    pass
        except (OSError, ValueError) as error:
            failures.append(_safe_failure(
                f"Daily summary ({language}): {type(error).__name__}: {error}", topics
            ))
            continue
        if sent_at is None:
            sent_at = now
            event["sent"] = now.isoformat()
        deliveries[language] = fingerprint
        state_storage.write_json_atomic(state_path, state)
    if deliveries and not recorded:
        english = translations["en-GB"]
        try:
            notification_log.record_notification(
                english["title"], english["message"], sent_at,
                event_id=f"summary:{day}", translations=translations,
            )
        except OSError as error:
            failures.append(_safe_failure(
                f"Daily summary history: {type(error).__name__}: {error}", topics
            ))
        else:
            event["recorded"] = True
            state_storage.write_json_atomic(state_path, state)
    complete = event["recorded"] and all(
        deliveries.get(language) == hashlib.sha256(topic.encode("utf-8")).hexdigest()
        for language, topic in topics.items()
    )
    if complete:
        state["last_sent"] = day
        del state["pending"]
        state_storage.write_json_atomic(state_path, state)
    return AlertResult(True, int(complete), tuple(failures))


def send_daily_summary(
    config_path=None,
    state_path=None,
    csv_path=None,
    *,
    publisher=None,
    now=None,
):
    config_path = Path(config_path or CONFIG_PATH).expanduser()
    if not config_path.exists():
        return AlertResult(False, 0, ())
    topics = {}
    try:
        config = _read_config(config_path)
        if not config["enabled"] or not config["daily_summary"]:
            return AlertResult(False, 0, ())
        local_now = (now or datetime.now(UTC)).astimezone(LOCAL_TIME)
        scheduled = local_now.replace(hour=7, minute=0, second=0, microsecond=0)
        day = scheduled.date().isoformat()
        use_default_state = state_path is None
        state_path = Path(state_path or SUMMARY_STATE_PATH).expanduser()
        if use_default_state:
            state_storage.migrate_legacy_state(LEGACY_SUMMARY_STATE_PATH, state_path)
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
        if not isinstance(state, dict):
            raise ValueError("daily summary state has an invalid structure")
        if "pending" in state:
            topics = _read_ntfy_topics()
            return _deliver_summary(
                state_path, state, topics, config["server"], publisher, local_now
            )
        if local_now < scheduled or state.get("last_sent", "") >= day:
            return AlertResult(True, 0, ())
        topics = _read_ntfy_topics()
        end = scheduled.astimezone(UTC)
        start = end - timedelta(hours=24)
        if csv_path is None:
            try:
                from ..labelling.review_labels import DEFAULT_CSV
            except ImportError:
                from labelling.review_labels import DEFAULT_CSV

            csv_path = DEFAULT_CSV
        counts = defaultdict(Counter)
        seen = set()
        if not Path(csv_path).is_file():
            raise FileNotFoundError(f"labels CSV not found: {csv_path}")
        rows = label_data.load_rows(csv_path)
        if rows and not {"location_id", "image_file", "class"}.issubset(rows[0]):
            raise ValueError(
                "summary CSV needs location_id, image_file, and class columns"
            )
        for row in rows:
            stamp = (row.get("timestamp_exif") or "").strip()
            if not stamp:
                continue
            try:
                captured = datetime.fromisoformat(stamp)
            except ValueError:
                continue
            if captured.tzinfo is None:
                captured = captured.replace(tzinfo=CAMERA_TIME)
            if not start <= captured.astimezone(UTC) < end:
                continue
            key = (row["location_id"], row["image_file"])
            if key in seen:
                continue
            seen.add(key)
            manual = (row.get("manual_label") or "").strip()
            species = (manual or row["class"] or "").strip().casefold()
            if species in config["summary_species"]:
                counts[row["location_id"]][species] += 1
        state["pending"] = {
            "day": day,
            "sent": None,
            "translations": _summary_translations(counts, start, scheduled),
            "deliveries": {},
            "recorded": False,
        }
        state_storage.write_json_atomic(state_path, state)
        return _deliver_summary(
            state_path, state, topics, config["server"], publisher, local_now
        )
    except Exception as error:
        return AlertResult(
            True, 0, (_safe_failure(
                f"Daily summary: {type(error).__name__}: {error}", topics
            ),)
        )


def send_push_alerts(
    config_path: Path | None = None,
    state_path: Path | None = None,
    images_dir: Path | None = None,
    *,
    analyser_factory: Callable[[float], Callable] | None = None,
    publisher: Callable[[str, str, Alert], None] | None = None,
    now: datetime | None = None,
) -> AlertResult:
    checked = now or datetime.now(UTC)
    summary = send_daily_summary(
        config_path, now=checked
    )
    alerts = _send_species_alerts(
        config_path,
        state_path,
        images_dir,
        analyser_factory=analyser_factory,
        publisher=publisher,
        now=checked,
    )
    result = AlertResult(
        summary.enabled or alerts.enabled,
        summary.sent + alerts.sent,
        summary.failures + alerts.failures,
    )
    notification_log.record_status(
        result.enabled, result.sent, result.failures, checked
    )
    return result
