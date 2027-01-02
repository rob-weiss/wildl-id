"""Review machine labels in a local browser app and save choices to manual_label."""

import argparse
import ast
import csv
import math
import os
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, TextBox
from PIL import Image

try:
    from . import label_data
    from .colours import GOLD, GREEN, RED
    from .organize_images import image_paths, nfc
    from .species import normalize_species
except ImportError:
    import label_data
    from colours import GOLD, GREEN, RED
    from organize_images import image_paths, nfc
    from species import normalize_species

DEFAULT_CSV = label_data.DEFAULT_HUMAN_CSV
# Backups copy the whole CSV, so write one per session start and then per batch.
BACKUP_EVERY_SAVES = 50
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
MODE_OPTIONS = (
    "Unseen",
    "Latest model incorrect",
    "Unseen + errors",
    "Seen",
    "All",
    "Roe deer without sex",
)
SHORTCUTS = {
    "r": "roe deer",
    "w": "wild boar",
    "g": "bird",
    "p": "pigeon",
    "b": "badger",
    "m": "marten",
    "d": "dog",
    "f": "fox",
    "h": "hare",
    "s": "squirrel",
    "o": "raccoon",
    "c": "crow",
    "a": "human",
    "n": "none",
    "u": "unknown",
    "t": "cat",
    "v": "vehicle",
}


def shortcuts_for_labels(labels):
    shortcuts = dict(SHORTCUTS)
    available_keys = [
        key
        for key in "abcdefghijklmnopqrstuvwxyz0123456789"
        if key != "z" and key not in shortcuts
    ]
    assigned_labels = set(shortcuts.values())
    for label in labels:
        label = normalize_species(label or "")
        if not label or label in assigned_labels:
            continue
        preferred_key = label.casefold()[0]
        if preferred_key in available_keys:
            key = preferred_key
            available_keys.remove(key)
        elif available_keys:
            key = available_keys.pop(0)
        else:
            raise ValueError(
                f"No keyboard shortcut available for review label: {label}"
            )
        shortcuts[key] = label
        assigned_labels.add(label)
    return shortcuts


def bounding_box_color(predicted_label, manual_label="", row=None):
    """Colour for the species decision, overridden by an open or rejected sex."""
    if row and label_data.sexed_species(row):
        predicted_sex = str(row.get("sex") or "").strip().casefold()
        manual_sex = str(row.get("manual_sex") or "").strip().casefold()
        if predicted_sex in ("female", "male"):
            if manual_sex and manual_sex != predicted_sex:
                return RED
            if not manual_sex:
                # A wrong species stays red even while the sex is still open.
                species_color = bounding_box_color(predicted_label, manual_label)
                return RED if species_color == RED else GOLD
    manual = str(manual_label or "").strip().casefold().replace("_", " ")
    predicted = str(predicted_label or "").strip().casefold().replace("_", " ")
    if not manual:
        return GOLD
    if not predicted:
        return "#1565c0"
    return GREEN if manual == predicted else RED


def training_validation_rows(run_dir):
    """Validation results from a run's training table, or None if not recorded."""
    path = Path(run_dir) / "training_data" / "labels.csv"
    if not path.is_file():
        return None
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if "predicted_label" not in (reader.fieldnames or []):
            return None
        return [
            {
                "location_id": row["location_id"],
                "image_file": row["image_file"],
                "true_label": row["manual_label"],
                "predicted_label": row["predicted_label"],
                "status": "correct"
                if row["manual_label"] == row["predicted_label"]
                else "incorrect",
            }
            for row in reader
            if row["split"] == "val"
        ]


def latest_incorrect_predictions(models_dir=None):
    models_dir = Path(models_dir or MODELS_DIR)
    run_dirs = sorted(
        (path for path in models_dir.glob("deepfaune_finetuned_*") if path.is_dir()),
        key=lambda path: path.name,
        reverse=True,
    )
    for run_dir in run_dirs:
        rows = training_validation_rows(run_dir)
        if rows is not None:
            return run_dir.name, {
                f"{row['location_id']}_{row['image_file']}"
                for row in rows
                if row["status"] == "incorrect"
            }
        validation_dir = label_data.validation_predictions_dir(
            models_dir.parent, run_dir.name
        )
        if not validation_dir.is_dir():
            continue
        manifest = validation_dir / "predictions.csv"
        if manifest.is_file():
            with manifest.open(newline="", encoding="utf-8") as source:
                filenames = {
                    f"{row['location_id']}_{row['image_file']}"
                    for row in csv.DictReader(source)
                    if row.get("status") == "incorrect"
                }
            return run_dir.name, filenames
        incorrect_dir = validation_dir / "incorrect"
        if incorrect_dir.is_dir():
            return run_dir.name, {
                path.name for path in incorrect_dir.iterdir() if path.is_file()
            }
        return run_dir.name, set()
    return None, set()


def load_validation_predictions(run_name, models_dir=None):
    if not run_name:
        return {}
    models_dir = Path(models_dir or MODELS_DIR)
    rows = training_validation_rows(models_dir / run_name)
    if rows is None:
        predictions_path = (
            label_data.validation_predictions_dir(models_dir.parent, run_name)
            / "predictions.csv"
        )
        if not predictions_path.is_file():
            incorrect_dir = predictions_path.parent / "incorrect"
            return {
                path.name: {"status": "incorrect"}
                for path in incorrect_dir.glob("*")
                if path.is_file()
            }
        with predictions_path.open(newline="", encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
    return {f"{row['location_id']}_{row['image_file']}": row for row in rows}


def capture_order(rows):
    """Map row index to its position by capture time, oldest first, undated last."""

    def key(item):
        index, row = item
        taken = label_data.exif_datetime(row)
        if taken is None:
            return (1, datetime.min, "", index)
        return (0, taken.astimezone(UTC).replace(tzinfo=None), row["image_file"], index)

    ordered = sorted(enumerate(rows), key=key)
    return {index: rank for rank, (index, _) in enumerate(ordered)}


def box_from_drag(start, end, image_size):
    image_width, image_height = image_size
    if image_width <= 0 or image_height <= 0:
        return None
    coordinates = (*start, *end)
    if not all(math.isfinite(value) for value in coordinates):
        return None
    x_start, y_start, x_end, y_end = coordinates
    left, right = sorted(
        (max(0, min(image_width, x_start)), max(0, min(image_width, x_end)))
    )
    top, bottom = sorted(
        (max(0, min(image_height, y_start)), max(0, min(image_height, y_end)))
    )
    box_width = right - left
    box_height = bottom - top
    if box_width < 4 or box_height < 4:
        return None
    return (
        (left + right) / (2 * image_width),
        (top + bottom) / (2 * image_height),
        box_width / image_width,
        box_height / image_height,
    )


class LabelReview:
    def __init__(self, csv_path, images_dir=None):
        self.csv_path = Path(csv_path)
        self._saves_since_backup = None
        self.human_only = self.csv_path.name == "human_labels.csv"
        repo_dir = (
            self.csv_path.parent.parent
            if self.human_only
            else self.csv_path.resolve().parents[2]
        )
        self.images_dir = (
            Path(images_dir)
            if images_dir
            else (repo_dir / label_data.LEGACY_RELATIVE_PATH).parent / "images"
            if self.human_only
            else self.csv_path.parent / "images"
        )
        if self.human_only:
            label_data.migrate_review_status(repo_dir)
            self._human_rows = label_data.read_records(self.csv_path)
            self.rows = label_data.load_rows(self.csv_path)
            self.columns = [
                *label_data.PREDICTION_COLUMNS,
                "manual_label",
                "sex",
                "manual_sex",
            ]
        else:
            with self.csv_path.open(newline="", encoding="utf-8") as source:
                reader = csv.DictReader(source)
                self.columns = list(reader.fieldnames or [])
                if not {"location_id", "image_file", "class"}.issubset(self.columns):
                    raise ValueError(
                        "CSV needs location_id, image_file, and class columns"
                    )
                self.rows = list(reader)
        if "manual_label" not in self.columns:
            self.columns.append("manual_label")
        for row in self.rows:
            row.setdefault("manual_label", "")
        self.shortcuts = shortcuts_for_labels(
            [
                *SHORTCUTS.values(),
                *(row.get("class", "") for row in self.rows),
                *(row.get("manual_label", "") for row in self.rows),
            ]
        )
        self._image_paths = image_paths(repo_dir / "images")
        existing_images = {
            (nfc(row["location_id"]), row["image_file"]) for row in self.rows
        }
        if self.human_only:
            existing_images.update(
                label_data.image_key(row)
                for row in label_data.read_records(
                    repo_dir / "labels/deleted_images.csv"
                )
            )
        for location_id, image_file in sorted(self._image_paths):
            if (nfc(location_id), image_file) in existing_images:
                continue
            row = dict.fromkeys(self.columns, "")
            row.update(location_id=location_id, image_file=image_file)
            self.rows.append(row)
        if self.human_only:
            self.latest_model_name = label_data.predictions_path(
                repo_dir
            ).parent.name.removeprefix("labels_")
            self.latest_predictions = load_validation_predictions(
                self.latest_model_name, repo_dir / "models"
            )
            self.latest_incorrect_filenames = {
                name
                for name, row in self.latest_predictions.items()
                if row.get("status") == "incorrect"
            }
        else:
            self.latest_model_name, self.latest_incorrect_filenames = (
                latest_incorrect_predictions()
            )
            self.latest_predictions = load_validation_predictions(
                self.latest_model_name
            )
        self.capture_rank = capture_order(self.rows)
        self.review_predictions_path = (
            label_data.predictions_path(repo_dir, self.latest_model_name)
            if self.human_only and self.latest_model_name
            else None
        )
        self.original_prediction_bytes = (
            self.review_predictions_path.read_bytes()
            if self.review_predictions_path and self.review_predictions_path.exists()
            else None
        )
        self.resolved_incorrect = {
            f"{row['location_id']}_{row['image_file']}"
            for row in (
                label_data.read_records(self.review_predictions_path)
                if self.review_predictions_path
                else []
            )
            if row.get("reviewed", "").strip().lower() == "true"
        }
        self._saved_resolved = self.resolved_incorrect.copy()
        self.mode = "Unseen"
        self.excluded_true_labels = set()
        self.pending = self.filtered_indices()
        self.position = 0
        self.history = []
        self._initial_boxes = [row.get("box", "") for row in self.rows]
        self.original_bytes = self.csv_path.read_bytes()

    def original_path(self, row):
        """Return the original photo under images/<year>/<location>/, if present."""
        if self._image_paths is None:
            self._image_paths = image_paths()
        return self._image_paths.get((nfc(row["location_id"]), row["image_file"]))

    def true_label_for_row(self, row):
        manual = str(row.get("manual_label") or "").strip()
        image_name = f"{row['location_id']}_{row['image_file']}"
        validation = self.latest_predictions.get(image_name, {})
        return normalize_species(manual or validation.get("true_label") or "")

    @property
    def true_labels(self):
        return sorted(
            {
                label
                for index in self.filtered_indices(
                    mode="Latest model incorrect", apply_exclusions=False
                )
                if (label := self.true_label_for_row(self.rows[index]))
            }
        )

    def set_excluded_true_labels(self, labels):
        self.excluded_true_labels = {
            normalize_species(label) for label in labels or [] if str(label).strip()
        }
        self.set_mode(self.mode)

    def filtered_indices(self, *, mode=None, apply_exclusions=True):
        mode = self.mode if mode is None else mode
        indices = []
        seen_latest_errors = set()
        for index, row in enumerate(self.rows):
            manual_label = str(row.get("manual_label") or "").strip()
            image_name = f"{row['location_id']}_{row['image_file']}"
            is_unseen = not manual_label
            validation = self.latest_predictions.get(image_name, {})
            is_latest_error = (
                image_name not in self.resolved_incorrect
                and label_data.needs_model_review(row, validation)
            )
            is_unseen_or_unsexed = is_unseen or label_data.needs_sex_review(row)
            if mode == "Latest model incorrect":
                if (
                    apply_exclusions
                    and self.true_label_for_row(row) in self.excluded_true_labels
                ):
                    continue
                if is_latest_error and image_name not in seen_latest_errors:
                    indices.append(index)
                    seen_latest_errors.add(image_name)
                continue
            if (
                mode == "Unseen"
                and is_unseen_or_unsexed
                or mode == "Latest model incorrect"
                and is_latest_error
                or mode == "Unseen + errors"
                and (is_unseen_or_unsexed or is_latest_error)
                or mode == "Seen"
                and not is_unseen
                or mode == "All"
                or mode == "Roe deer without sex"
                and label_data.sexed_species(row)
                and not str(row.get("manual_sex") or "").strip()
            ):
                indices.append(index)
        return sorted(indices, key=self.capture_rank.__getitem__)

    def set_mode(self, mode):
        if mode not in MODE_OPTIONS:
            raise ValueError(f"Unknown review mode: {mode}")
        current_index = (
            self.pending[self.position] if self.position < len(self.pending) else None
        )
        self.mode = mode
        self.pending = self.filtered_indices()
        if current_index is None:
            self.position = 0
        elif current_index in self.pending:
            self.position = self.pending.index(current_index)
        else:
            self.position = next(
                (
                    position
                    for position, index in enumerate(self.pending)
                    if self.capture_rank[index] > self.capture_rank[current_index]
                ),
                0,
            )

    def _backup_before_save(self):
        if (
            self._saves_since_backup is None
            or self._saves_since_backup >= BACKUP_EVERY_SAVES
        ):
            label_data.backup_csv(self.csv_path, "review")
            self._saves_since_backup = 0
        self._saves_since_backup += 1

    def save(self):
        if self.csv_path.read_bytes() != self.original_bytes:
            raise RuntimeError(
                "CSV changed outside this reviewer. Close and reopen it before saving."
            )
        if self.human_only:
            annotations = []
            for index, row in enumerate(self.rows):
                previous = (
                    self._human_rows[index] if index < len(self._human_rows) else None
                )
                changed_box = row.get("box", "") != self._initial_boxes[index]
                if (
                    previous is None
                    and not row.get("manual_label", "").strip()
                    and not row.get("manual_sex", "").strip()
                    and not changed_box
                ):
                    continue
                annotation = dict(row)
                if not changed_box:
                    annotation["box"] = previous.get("box", "") if previous else ""
                annotations.append(annotation)
            projected = [
                {column: row.get(column, "") for column in label_data.HUMAN_COLUMNS}
                for row in annotations
            ]
            existing = [
                {column: row.get(column, "") for column in label_data.HUMAN_COLUMNS}
                for row in label_data.read_records(self.csv_path)
            ]
            human_changed = projected != existing
            reviews_changed = self.resolved_incorrect != self._saved_resolved
            if not human_changed and not reviews_changed:
                return
            if reviews_changed and self.review_predictions_path:
                current = (
                    self.review_predictions_path.read_bytes()
                    if self.review_predictions_path.exists()
                    else None
                )
                if current != self.original_prediction_bytes:
                    raise RuntimeError(
                        "Predictions changed outside this reviewer. "
                        "Close and reopen it before saving."
                    )
            if human_changed:
                self._backup_before_save()
                label_data.write_records(
                    self.csv_path, annotations, label_data.HUMAN_COLUMNS
                )
            try:
                if reviews_changed and self.review_predictions_path:
                    changed = self.resolved_incorrect ^ self._saved_resolved
                    statuses = {
                        label_data.image_key(row): (
                            f"{row['location_id']}_{row['image_file']}"
                            in self.resolved_incorrect
                        )
                        for row in self.rows
                        if f"{row['location_id']}_{row['image_file']}" in changed
                    }
                    label_data.save_prediction_reviews(
                        self.review_predictions_path, statuses
                    )
                    self.original_prediction_bytes = (
                        self.review_predictions_path.read_bytes()
                    )
            except Exception:
                if human_changed:
                    temporary_path = None
                    try:
                        with tempfile.NamedTemporaryFile(
                            mode="wb", dir=self.csv_path.parent, delete=False
                        ) as target:
                            temporary_path = Path(target.name)
                            target.write(self.original_bytes)
                            target.flush()
                            os.fsync(target.fileno())
                        os.replace(temporary_path, self.csv_path)
                    finally:
                        if temporary_path is not None:
                            temporary_path.unlink(missing_ok=True)
                raise
            self.original_bytes = self.csv_path.read_bytes()
            self._saved_resolved = self.resolved_incorrect.copy()
            return
        if self.rows == label_data.read_records(self.csv_path):
            return
        self._backup_before_save()
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                newline="",
                encoding="utf-8",
                dir=self.csv_path.parent,
                delete=False,
            ) as target:
                temporary_path = Path(target.name)
                writer = csv.DictWriter(target, fieldnames=self.columns)
                writer.writeheader()
                writer.writerows(self.rows)
                target.flush()
                os.fsync(target.fileno())
            os.replace(temporary_path, self.csv_path)
            self.original_bytes = self.csv_path.read_bytes()
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def choose(self, label):
        label = label.strip()
        if label:
            self._annotate(label=label)

    def choose_sex(self, sex):
        if sex not in label_data.SEXES:
            raise ValueError(f"Unknown sex: {sex}")
        self._annotate(sex=sex)

    def _annotate(self, label=None, sex=None):
        if self.position >= len(self.pending):
            return
        index = self.pending[self.position]
        old_position = self.position
        row = self.rows[index]
        previous = row["manual_label"]
        previous_sex = row.get("manual_sex", "")
        image_name = f"{row['location_id']}_{row['image_file']}"
        was_resolved = image_name in self.resolved_incorrect
        reviewing_error = label is not None and (
            self.mode == "Latest model incorrect"
            or self.mode == "Unseen + errors"
            and label_data.needs_model_review(
                row, self.latest_predictions.get(image_name)
            )
        )
        if label is not None:
            row["manual_label"] = label
            # Labelling the species also confirms the sex shown with it.
            if label_data.needs_sex_review(row):
                sex = label_data.effective_sex(row)
        if sex is not None:
            if "manual_sex" not in self.columns:
                self.columns.append("manual_sex")
                for other in self.rows:
                    other.setdefault("manual_sex", "")
            row["manual_sex"] = sex
        if reviewing_error:
            self.resolved_incorrect.add(image_name)
        try:
            self.save()
        except Exception:
            row["manual_label"] = previous
            if sex is not None:
                row["manual_sex"] = previous_sex
            if was_resolved:
                self.resolved_incorrect.add(image_name)
            else:
                self.resolved_incorrect.discard(image_name)
            raise
        self.history.append((index, previous, was_resolved, previous_sex))
        self.pending = self.filtered_indices()
        if index in self.pending:
            self.position = self.pending.index(index) + (label is not None)
        else:
            self.position = next(
                (
                    position
                    for position, pending_index in enumerate(self.pending)
                    if self.capture_rank[pending_index] > self.capture_rank[index]
                ),
                min(old_position, len(self.pending)),
            )

    def undo(self):
        if not self.history:
            return
        entry = self.history[-1]
        index, previous = entry[:2]
        was_resolved = entry[2] if len(entry) > 2 else None
        row = self.rows[index]
        image_name = f"{row['location_id']}_{row['image_file']}"
        current = row["manual_label"]
        current_sex = row.get("manual_sex", "")
        resolved_before_undo = image_name in self.resolved_incorrect
        row["manual_label"] = previous
        if len(entry) > 3 and "manual_sex" in row:
            row["manual_sex"] = entry[3]
        if was_resolved is not None:
            if was_resolved:
                self.resolved_incorrect.add(image_name)
            else:
                self.resolved_incorrect.discard(image_name)
        try:
            self.save()
        except Exception:
            row["manual_label"] = current
            if "manual_sex" in row:
                row["manual_sex"] = current_sex
            if resolved_before_undo:
                self.resolved_incorrect.add(image_name)
            else:
                self.resolved_incorrect.discard(image_name)
            raise
        self.history.pop()
        self.pending = self.filtered_indices()
        if index not in self.pending:
            if (
                self.mode == "Latest model incorrect"
                and self.true_label_for_row(row) in self.excluded_true_labels
            ):
                self.position = min(self.position, max(0, len(self.pending) - 1))
                return
            self.pending.append(index)
            self.pending.sort(key=self.capture_rank.__getitem__)
        self.position = self.pending.index(index)

    def show(self):
        for setting in plt.rcParams:
            if setting.startswith("keymap."):
                plt.rcParams[setting] = []
        self.figure = plt.figure(figsize=(14, 9))
        self.figure.canvas.manager.set_window_title("Wildlife label review")
        self.image_axes = self.figure.add_axes((0.02, 0.14, 0.72, 0.78))
        self.buttons = []
        self.add_button((0.02, 0.035, 0.19, 0.055), "Correct [Space]", self.accept)
        self.add_button((0.23, 0.035, 0.19, 0.055), "Other label [Enter]", self.edit)
        self.add_button((0.44, 0.035, 0.12, 0.055), "Undo", self.back)
        self.add_button(
            (0.58, 0.035, 0.12, 0.055), "Close", lambda: plt.close(self.figure)
        )
        latest_run = (
            self.latest_model_name.removeprefix("deepfaune_finetuned_").split("_")[0]
            if self.latest_model_name
            else "none found"
        )
        self.mode_axes = self.figure.add_axes((0.76, 0.86, 0.22, 0.07))
        self.mode_axes.set_title(f"Latest run: {latest_run}", fontsize=9)
        self.mode_button = Button(self.mode_axes, f"Mode: {self.mode} v")
        self.mode_button.on_clicked(lambda event: self.toggle_mode_menu())
        self.mode_menu_axes = []
        self.mode_menu_buttons = []
        self.mode_menu_open = False
        labels = list(self.shortcuts.values())
        keys = {label: key for key, label in self.shortcuts.items()}
        height = min(0.055, 0.55 / ((len(labels) + 1) // 2))
        for index, label in enumerate(labels):
            caption = f"{label} [{keys[label]}]" if label in keys else label
            self.add_button(
                (
                    0.76 + (index % 2) * 0.115,
                    0.73 - (index // 2) * height,
                    0.11,
                    height * 0.85,
                ),
                caption,
                lambda label=label: self.record(label),
            )
        self.figure.canvas.mpl_connect("key_press_event", self.on_key)
        self.textbox = TextBox(self.figure.add_axes((0.79, 0.10, 0.18, 0.05)), "Label ")
        self.textbox.on_submit(self.submit)
        self.draw()
        plt.show()

    def add_button(self, bounds, caption, callback):
        button = Button(self.figure.add_axes(bounds), caption)
        button.on_clicked(lambda event: callback())
        self.buttons.append(button)

    def toggle_mode_menu(self):
        if not self.mode_menu_axes:
            for index, mode in enumerate(MODE_OPTIONS):
                axes = self.figure.add_axes(
                    (0.76, 0.80 - index * 0.05, 0.22, 0.045), zorder=10
                )
                button = Button(axes, mode)
                button.on_clicked(lambda event, mode=mode: self.select_mode(mode))
                self.mode_menu_axes.append(axes)
                self.mode_menu_buttons.append(button)
        self.mode_menu_open = not self.mode_menu_open
        for axes in self.mode_menu_axes:
            axes.set_visible(self.mode_menu_open)
        self.figure.canvas.draw_idle()

    def select_mode(self, mode):
        self.set_mode(mode)
        self.mode_button.label.set_text(f"Mode: {mode} v")
        self.mode_menu_open = False
        for axes in self.mode_menu_axes:
            axes.set_visible(False)
        self.draw()

    def draw(self):
        self.image_axes.clear()
        self.image_axes.axis("off")
        if not self.pending:
            self.image_axes.set_title("No images match selected filters")
        elif self.position >= len(self.pending):
            self.image_axes.set_title("All labels checked")
        else:
            row = self.rows[self.pending[self.position]]
            image_path = self.images_dir / f"{row['location_id']}_{row['image_file']}"
            original_path = self.original_path(row)
            use_original = original_path is not None
            if use_original:
                image_path = original_path
            try:
                with Image.open(image_path) as image:
                    self.image_axes.imshow(image.convert("RGB"))
                    if use_original:
                        self.draw_box_label(row, image.size)
            except (OSError, ValueError) as error:
                self.image_axes.text(
                    0.5, 0.5, f"Cannot open image:\n{error}", ha="center", wrap=True
                )
            title = (
                f"{self.position + 1}/{len(self.pending)} selected images | "
                f"{row['location_id']} / {row['image_file']}\n"
                f"Machine label: {row['class']}"
            )
            manual_label = str(row.get("manual_label") or "").strip()
            if manual_label:
                title += f"\nManual label: {manual_label}"
            self.image_axes.set_title(title, fontsize=12)
        self.figure.canvas.draw_idle()

    def draw_box_label(self, row, image_size):
        try:
            box = ast.literal_eval(row.get("box", ""))
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                return
            if not all(
                isinstance(value, (int, float)) and math.isfinite(value)
                for value in box
            ):
                return
            x_center, y_center, width, height = box
            if not all(0 <= value <= 1 for value in box) or width == 0 or height == 0:
                return
        except (ValueError, SyntaxError, TypeError):
            return
        image_width, image_height = image_size
        left = max(0, (x_center - width / 2) * image_width)
        top = max(0, (y_center - height / 2) * image_height)
        manual_label = str(row.get("manual_label") or "").strip()
        predicted_label = str(row.get("class") or "").strip()
        color = bounding_box_color(predicted_label, manual_label, row)
        self.image_axes.add_patch(
            Rectangle(
                (left, top),
                width * image_width,
                height * image_height,
                linewidth=2,
                edgecolor=color,
                facecolor="none",
            )
        )
        if manual_label and predicted_label:
            label = f"True: {manual_label} | Predicted: {predicted_label}"
        elif manual_label:
            label = f"True: {manual_label}"
        elif predicted_label:
            label = f"Predicted: {predicted_label}"
        else:
            return
        self.image_axes.annotate(
            label,
            (left, top),
            xytext=(0, -3 if top < 30 else 3),
            textcoords="offset points",
            ha="left",
            va="top" if top < 30 else "bottom",
            color="#1f2937" if color in (GOLD, GREEN) else "white",
            fontsize=12,
            fontweight="bold",
            bbox={"facecolor": color, "edgecolor": "none", "pad": 3},
        )

    def record(self, label):
        try:
            self.choose(label)
        except (OSError, RuntimeError) as error:
            self.image_axes.set_title(f"Not saved: {error}", color="red", wrap=True)
            self.figure.canvas.draw_idle()
            return
        self.draw()

    def accept(self):
        if self.position < len(self.pending):
            label = self.rows[self.pending[self.position]]["class"]
            if label.strip():
                self.record(label)

    def edit(self):
        if self.position < len(self.pending):
            self.textbox.begin_typing()
            self.figure.canvas.draw_idle()

    def submit(self, text):
        if not text.strip():
            return
        self.textbox.eventson = False
        self.textbox.stop_typing()
        self.textbox.set_val("")
        self.textbox.eventson = True
        self.record(text)

    def back(self):
        try:
            self.undo()
        except (OSError, RuntimeError) as error:
            self.image_axes.set_title(f"Not saved: {error}", color="red", wrap=True)
            self.figure.canvas.draw_idle()
            return
        self.draw()

    def on_key(self, event):
        if self.textbox.capturekeystrokes:
            return
        if event.key == " ":
            self.accept()
        elif event.key in self.shortcuts:
            self.record(self.shortcuts[event.key])
        elif event.key == "enter":
            self.edit()
        elif event.key == "backspace":
            self.back()
        elif event.key == "escape":
            plt.close(self.figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument(
        "--images", type=Path, help="Annotated images directory (default: beside CSV)"
    )
    arguments = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.labelling.review_app import run_review_app

    run_review_app(arguments.csv, arguments.images)
