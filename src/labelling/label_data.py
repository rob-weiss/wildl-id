"""Human annotations, image metadata, and model-specific predictions."""

import csv
import hashlib
import io
import os
import re
import shutil
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unicodedata import normalize
from zoneinfo import ZoneInfo

# Scripts run by path start with only their own directory on the import path.
if not __package__:
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src import i18n

REPO_DIR = Path(__file__).resolve().parents[2]
EXIF_TIMEZONE = timezone(timedelta(hours=1))
DISPLAY_TIMEZONE = ZoneInfo("Europe/Berlin")
LEGACY_HUMAN_COLUMNS = ("location_id", "image_file", "box", "manual_label")
REVIEWED_MODEL_COLUMN = "reviewed_model"
HUMAN_COLUMNS = (*LEGACY_HUMAN_COLUMNS, "manual_sex")
REVIEWED_HUMAN_COLUMNS = (*LEGACY_HUMAN_COLUMNS, REVIEWED_MODEL_COLUMN)
HUMAN_SCHEMAS = (
    list(HUMAN_COLUMNS),
    list(LEGACY_HUMAN_COLUMNS),
    list(REVIEWED_HUMAN_COLUMNS),
)
SEXES = ("male", "female", "unknown")
SEXED_SPECIES = "roe deer"


def format_date(value: date, language: str = "en-GB") -> str:
    month = i18n.default_catalogue().translate(language, f"month.{value.month}")
    return f"{value.day}. {month} {value:%y}"


def format_datetime(value: datetime, language: str = "en-GB") -> str:
    if value.tzinfo is not None and value.utcoffset() is not None:
        value = value.astimezone(DISPLAY_TIMEZONE)
    return f"🕒 {format_date(value, language)} {value:%H:%M}"


METADATA_COLUMNS = (
    "location_id",
    "image_file",
    "timestamp_exif",
    "lighting",
    "temperature_celsius",
    "sex",
)
PREDICTION_COLUMNS = (
    "location_id",
    "image_file",
    "class",
    "box",
    "additional_boxes",
    "confidence",
    "classification_confidence",
    "classifier_model",
    "timestamp_exif",
    "lighting",
    "temperature_celsius",
    "reviewed",
)
LEGACY_RELATIVE_PATH = (
    "labels/labels_MegaDetectorV6_MDV6-yolov10-e_classified/"
    "detection_results_MegaDetectorV6_MDV6-yolov10-e_classified.csv"
)
DEFAULT_HUMAN_CSV = REPO_DIR / "labels/human_labels.csv"


def exif_datetime(row):
    value = str(row.get("timestamp_exif") or "").strip()
    if not value:
        return None
    try:
        taken = datetime.fromisoformat(
            value.removesuffix("Z") + ("+00:00" if value.endswith("Z") else "")
        )
    except ValueError:
        return None
    return taken if taken.tzinfo is not None else taken.replace(tzinfo=EXIF_TIMEZONE)


def _csv_backups(csv_path):
    csv_path = Path(csv_path)
    pattern = re.compile(
        re.escape(csv_path.name)
        + r"\.before-(?:organize|relabel|review|remove-empty|manual-label-trim)-"
        + r"(?P<stamp>\d{8}-\d{6}(?:-\d{6})?)\.bak"
    )
    candidates = []
    if not csv_path.parent.exists():
        return []
    for path in csv_path.parent.glob("*.bak"):
        if path.is_symlink() or not path.is_file():
            continue
        match = pattern.fullmatch(path.name)
        if match:
            stamp = match["stamp"]
            try:
                created = datetime.strptime(
                    stamp, "%Y%m%d-%H%M%S-%f" if len(stamp) > 15 else "%Y%m%d-%H%M%S"
                ).timestamp()
            except ValueError:
                continue
        elif path.name == f"{csv_path.name}.before-review.bak":
            created = path.stat().st_mtime
        else:
            continue
        candidates.append((created, path.name, path))
    return [path for _, _, path in sorted(candidates, reverse=True)]


def prune_csv_backups(csv_path, keep=5, dry_run=False):
    if keep < 1:
        raise ValueError("Keep at least one distinct CSV backup")
    retained = set()
    removed = []
    for path in _csv_backups(csv_path):
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest in retained or len(retained) >= keep:
            removed.append(path)
            if not dry_run:
                path.unlink()
        else:
            retained.add(digest)
    return removed


def backup_csv(csv_path, reason):
    if reason not in {"organize", "relabel", "review", "remove-empty"}:
        raise ValueError(f"Unknown CSV backup operation: {reason}")
    csv_path = Path(csv_path)
    backups = _csv_backups(csv_path)
    if backups and csv_path.read_bytes() == backups[0].read_bytes():
        prune_csv_backups(csv_path)
        return None
    backup = csv_path.with_name(
        f"{csv_path.name}.before-{reason}-{datetime.now():%Y%m%d-%H%M%S-%f}.bak"
    )
    initial_review = csv_path.with_suffix(csv_path.suffix + ".before-review.bak")
    if (
        reason == "review"
        and not backups
        and not initial_review.exists()
        and not initial_review.is_symlink()
    ):
        backup = initial_review
    shutil.copy2(csv_path, backup)
    prune_csv_backups(csv_path)
    return backup


def image_key(row):
    return normalize("NFC", row["location_id"]), row["image_file"]


def needs_model_review(row, validation=None):
    if str(row.get("reviewed") or "").strip().casefold() == "true":
        return False
    manual = str(row.get("manual_label") or "").strip().casefold()
    predicted = str(row.get("class") or "").strip().casefold()
    if manual not in {"", "unknown"} and predicted not in {"", "unknown"}:
        return manual != predicted
    validation = validation or {}
    current = (
        manual
        if manual not in {"", "unknown"}
        else str(validation.get("true_label") or "").strip().casefold()
    )
    validated = str(validation.get("predicted_label") or "").strip().casefold()
    if validation.get("status") == "incorrect" and not validated:
        return True
    return bool(
        validation.get("status") == "incorrect"
        and current
        and validated
        and current != validated
    )


def latest_weights(models_dir):
    candidates = [
        path
        for path in Path(models_dir).glob("deepfaune_finetuned_*/weights.pt")
        if path.is_file()
        and re.fullmatch(r"deepfaune_finetuned_\d{8}-\d{6}_.+", path.parent.name)
    ]
    return max(candidates, key=lambda path: path.parent.name, default=None)


def model_labels_dir(repo_dir, run_name):
    return Path(repo_dir) / "labels" / f"labels_{run_name}"


def validation_predictions_dir(repo_dir, run_name):
    return model_labels_dir(repo_dir, run_name) / "validation_predictions"


def predictions_path(repo_dir=REPO_DIR, run_name=None):
    repo_dir = Path(repo_dir)
    if run_name is None:
        weights = latest_weights(repo_dir / "models")
        run_name = weights.parent.name if weights else "deepfaune_pretrained"
    return model_labels_dir(repo_dir, run_name) / "predictions.csv"


def read_records(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def write_records(path, rows, columns, quoting=csv.QUOTE_MINIMAL):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8", dir=path.parent, delete=False
        ) as target:
            temporary_path = Path(target.name)
            writer = csv.DictWriter(
                target,
                fieldnames=columns,
                extrasaction="ignore",
                lineterminator="\n",
                quoting=quoting,
            )
            writer.writeheader()
            writer.writerows(rows)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def sexed_species(row):
    species = str(row.get("manual_label") or "").strip() or str(row.get("class") or "")
    return species.strip().casefold().replace("_", " ") == SEXED_SPECIES


def effective_sex(row):
    manual = str(row.get("manual_sex") or "").strip().casefold()
    if manual in SEXES:
        return manual
    automatic = str(row.get("sex") or "").strip().casefold()
    return automatic if automatic in SEXES and sexed_species(row) else "unknown"


def needs_sex_review(row):
    return (
        not str(row.get("manual_sex") or "").strip()
        and effective_sex(row) != "unknown"
    )


def sex_label(sex, language="en-GB"):
    symbol = {"male": "♂ ", "female": "♀ "}.get(sex, "")
    return symbol + i18n.default_catalogue().translate(language, f"sex.{sex}")


def set_manual_label(csv_path, location_id, image_file, label):
    """Set manual_label for one image in human_labels.csv, keeping all other rows."""
    label = label.strip()
    if not label:
        raise ValueError("Label must not be empty")
    _set_human_value(csv_path, location_id, image_file, "manual_label", label)


def set_manual_sex(csv_path, location_id, image_file, sex):
    """Set manual_sex for one image in human_labels.csv, keeping all other rows."""
    if sex not in SEXES:
        raise ValueError(f"Unknown sex: {sex}")
    _set_human_value(csv_path, location_id, image_file, "manual_sex", sex)


def _set_human_value(csv_path, location_id, image_file, column, value):
    csv_path = Path(csv_path)
    with csv_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        columns = list(reader.fieldnames or [])
        rows = list(reader)
    if "manual_label" not in columns:
        raise ValueError(f"{csv_path.name} has no manual_label column")
    if column not in columns:
        columns.append(column)
    key = image_key({"location_id": location_id, "image_file": image_file})
    matches = [row for row in rows if image_key(row) == key]
    if matches:
        for row in matches:
            row[column] = value
    else:
        rows.append(
            {"location_id": location_id, "image_file": image_file, column: value}
        )
    backup_csv(csv_path, "review")
    write_records(csv_path, rows, columns)


def save_image_metadata(repo_dir, rows):
    path = Path(repo_dir) / "labels/image_metadata.csv"
    indexed = {image_key(row): row for row in read_records(path)}
    for row in rows:
        key = image_key(row)
        previous = indexed.get(key, {})
        indexed[key] = {
            column: row.get(column, "")
            if row.get(column, "") not in ("", None)
            else previous.get(column, "")
            for column in METADATA_COLUMNS
        }
    write_records(path, indexed.values(), METADATA_COLUMNS, quoting=csv.QUOTE_ALL)


def save_prediction_reviews(path, statuses):
    path = Path(path)
    rows = read_records(path)
    if path.exists():
        with path.open(newline="", encoding="utf-8") as source:
            columns = csv.DictReader(source).fieldnames or list(PREDICTION_COLUMNS)
    else:
        columns = list(PREDICTION_COLUMNS)
    if "reviewed" not in columns:
        columns.append("reviewed")
    seen = set()
    changed = False
    for row in rows:
        key = image_key(row)
        seen.add(key)
        if key in statuses:
            value = "true" if statuses[key] else ""
            changed |= row.get("reviewed", "") != value
            row["reviewed"] = value
    for key, reviewed in statuses.items():
        if key not in seen and reviewed:
            location, name = key
            rows.append(
                {"location_id": location, "image_file": name, "reviewed": "true"}
            )
            changed = True
    if changed:
        if path.exists():
            backup_csv(path, "review")
        write_records(path, rows, columns)


def migrate_review_status(repo_dir=REPO_DIR):
    repo_dir = Path(repo_dir)
    human_path = repo_dir / "labels/human_labels.csv"
    if not human_path.exists():
        return
    original = human_path.read_bytes()
    reader = csv.DictReader(io.StringIO(original.decode("utf-8")))
    if reader.fieldnames != list(REVIEWED_HUMAN_COLUMNS):
        return
    humans = list(reader)
    by_run = {}
    for row in humans:
        run_name = row.get(REVIEWED_MODEL_COLUMN, "").strip()
        if not run_name:
            continue
        if Path(run_name).name != run_name or run_name in {".", ".."}:
            raise ValueError(f"Invalid reviewed model name: {run_name}")
        by_run.setdefault(run_name, {})[image_key(row)] = True
    backup_csv(human_path, "review")
    for run_name, statuses in by_run.items():
        save_prediction_reviews(predictions_path(repo_dir, run_name), statuses)
    if human_path.read_bytes() != original:
        raise RuntimeError("Human labels changed during review-state migration; retry")
    write_records(human_path, humans, HUMAN_COLUMNS)


def migrate_human_labels(repo_dir=REPO_DIR):
    repo_dir = Path(repo_dir)
    human_path = repo_dir / "labels/human_labels.csv"
    displaced = []
    displaced_bytes = None
    if human_path.exists():
        with human_path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames in HUMAN_SCHEMAS:
                migrate_review_status(repo_dir)
                return human_path
            if not {*LEGACY_HUMAN_COLUMNS, "class", "classifier_model"}.issubset(
                reader.fieldnames or []
            ):
                raise ValueError("Existing human-label CSV has an unexpected schema")
            displaced = list(reader)
        if any(row.get("manual_label", "").strip() for row in displaced):
            raise ValueError(
                "Mixed human-label file has manual annotations; resolve them before migration"
            )
        displaced_bytes = human_path.read_bytes()
        backup = human_path.with_name(
            f"{human_path.name}.before-separation-{datetime.now():%Y%m%d-%H%M%S-%f}.bak"
        )
        shutil.copy2(human_path, backup)
    legacy = repo_dir / LEGACY_RELATIVE_PATH
    if not legacy.exists():
        raise FileNotFoundError(f"Original human-labelled dataset not found: {legacy}")
    original = legacy.read_bytes()
    reader = csv.DictReader(io.StringIO(original.decode("utf-8")))
    if not set(LEGACY_HUMAN_COLUMNS).issubset(reader.fieldnames or []):
        raise ValueError("Original dataset is missing human annotation columns")
    rows = list(reader)
    save_image_metadata(repo_dir, [*displaced, *rows])
    prediction_path = predictions_path(repo_dir)
    verified = {image_key(row): row for row in read_records(prediction_path)}
    run_name = prediction_path.parent.name.removeprefix("labels_")
    for row in [*displaced, *rows]:
        if row.get("classifier_model") == run_name and row.get("class", "").strip():
            verified.setdefault(image_key(row), row)
    write_records(prediction_path, verified.values(), PREDICTION_COLUMNS)
    if legacy.read_bytes() != original:
        raise RuntimeError(
            "Original dataset changed during migration; retry after stopping its writer"
        )
    if displaced_bytes is not None and human_path.read_bytes() != displaced_bytes:
        raise RuntimeError(
            "Automatic output changed during migration; stop its writer and retry"
        )
    write_records(human_path, rows, HUMAN_COLUMNS)
    return human_path


def load_rows(csv_path):
    csv_path = Path(csv_path)
    if csv_path.name != "human_labels.csv":
        return read_records(csv_path)
    with csv_path.open(newline="", encoding="utf-8") as source:
        fieldnames = csv.DictReader(source).fieldnames
        if fieldnames not in HUMAN_SCHEMAS:
            raise ValueError("Human-label CSV must use the current or legacy schema")
    repo_dir = csv_path.parent.parent
    humans = read_records(csv_path)
    metadata = {
        image_key(row): row
        for row in read_records(repo_dir / "labels/image_metadata.csv")
    }
    predictions = {
        image_key(row): row for row in read_records(predictions_path(repo_dir))
    }
    deleted = {
        image_key(row) for row in read_records(repo_dir / "labels/deleted_images.csv")
    }
    rows = []
    seen = set()
    for human in humans:
        key = image_key(human)
        prediction = predictions.get(key, {})
        row = dict.fromkeys(
            (*PREDICTION_COLUMNS, "manual_label", "manual_sex", "sex"), ""
        )
        row.update(metadata.get(key, {}))
        row.update(
            {column: value for column, value in prediction.items() if value != ""}
        )
        row.update(
            {
                column: human.get(column, "")
                for column in HUMAN_COLUMNS
                if column != "box"
            }
        )
        if human.get("box", ""):
            row["box"] = human["box"]
        rows.append(row)
        seen.add(key)
    for key, prediction in predictions.items():
        if key not in seen and key not in deleted:
            rows.append(
                {
                    **metadata.get(key, {}),
                    **prediction,
                    "manual_label": "",
                    "manual_sex": "",
                }
            )
    return rows
