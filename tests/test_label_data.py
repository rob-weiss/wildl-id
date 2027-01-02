import csv
import sys
import tempfile
import unittest
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.labelling import label_data


class LabelDataTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.human = self.root / "labels/human_labels.csv"
        self.legacy = self.root / label_data.LEGACY_RELATIVE_PATH
        self.model = self.root / "models/deepfaune_finetuned_20261029-221530_test"
        self.model.mkdir(parents=True)
        (self.model / "weights.pt").touch()

    def test_set_manual_label_changes_one_image_and_keeps_other_rows(self):
        self.write(
            self.human,
            [
                {"location_id": "camera1", "image_file": "a.jpg", "box": "", "manual_label": "fox"},
                {"location_id": "camera1", "image_file": "b.jpg", "box": "", "manual_label": "fox"},
            ],
        )
        label_data.set_manual_label(self.human, "camera1", "a.jpg", "  marten ")
        rows = label_data.read_records(self.human)
        self.assertEqual(
            [(row["image_file"], row["manual_label"]) for row in rows],
            [("a.jpg", "marten"), ("b.jpg", "fox")],
        )
        self.assertTrue(any("before-review" in path.name for path in self.human.parent.iterdir()))
        with self.assertRaises(ValueError):
            label_data.set_manual_label(self.human, "camera1", "a.jpg", "   ")

    def write(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_date_month_names_change_without_changing_layout(self):
        english = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
        german = "Jan Feb Mär Apr Mai Jun Jul Aug Sep Okt Nov Dez".split()
        for month, (en, de) in enumerate(zip(english, german), start=1):
            with self.subTest(month=month):
                value = date(2026, month, 20)
                self.assertEqual(label_data.format_date(value), f"20. {en} 26")
                self.assertEqual(label_data.format_date(value, "de"), f"20. {de} 26")
                self.assertEqual(label_data.format_date(value, "swabian"), f"20. {de} 26")
                self.assertEqual(label_data.format_date(value, "ravensberg"), f"20. {de} 26")

    def test_localised_datetime_keeps_berlin_timezone_and_time_format(self):
        value = datetime(2026, 12, 20, 9, 10, tzinfo=UTC)
        self.assertEqual(label_data.format_datetime(value), "🕒 20. Dec 26 10:10")
        self.assertEqual(
            label_data.format_datetime(value, "de"), "🕒 20. Dez 26 10:10"
        )

    def test_metadata_and_prediction_schemas_omit_legacy_timestamp(self):
        self.assertNotIn("timestamp", label_data.METADATA_COLUMNS)
        self.assertNotIn("timestamp", label_data.PREDICTION_COLUMNS)

        metadata_path = label_data.REPO_DIR / "labels/image_metadata.csv"
        with metadata_path.open(newline="", encoding="utf-8") as source:
            self.assertEqual(next(csv.reader(source)), list(label_data.METADATA_COLUMNS))
        prediction_paths = sorted(
            (label_data.REPO_DIR / "labels").glob("labels_*/predictions.csv")
        )
        self.assertTrue(prediction_paths)
        for prediction_path in prediction_paths:
            with prediction_path.open(newline="", encoding="utf-8") as source:
                self.assertNotIn("timestamp", next(csv.reader(source)))

    def test_pending_model_errors_merge_inference_and_validation_and_skip_reviewed(
        self,
    ):
        cases = [
            ({"manual_label": "fox", "class": "hare"}, None, True),
            ({"manual_label": "fox", "class": "fox"}, None, False),
            ({"manual_label": "fox", "class": "unknown"}, None, False),
            ({"manual_label": "", "class": "hare"}, None, False),
            ({"manual_label": "fox", "class": "hare", "reviewed": "true"}, None, False),
            ({"manual_label": "fox", "class": "fox"}, {"status": "incorrect"}, False),
            (
                {"manual_label": "fox", "class": "fox"},
                {"true_label": "fox", "predicted_label": "hare", "status": "incorrect"},
                False,
            ),
            (
                {"manual_label": "fox", "class": "fox"},
                {"true_label": "fox", "predicted_label": "raccoon", "status": "incorrect"},
                False,
            ),
            (
                {"manual_label": "fox", "class": "unknown"},
                {"true_label": "fox", "predicted_label": "hare", "status": "incorrect"},
                True,
            ),
            ({"manual_label": "unknown", "class": "roe deer"}, None, False),
            (
                {"manual_label": "fox", "class": "fox", "reviewed": "true"},
                {"true_label": "fox", "predicted_label": "hare", "status": "incorrect"},
                False,
            ),
            (
                {"manual_label": "fox", "class": "fox"},
                {"true_label": "hare", "predicted_label": "fox", "status": "incorrect"},
                False,
            ),
        ]
        for row, validation, expected in cases:
            with self.subTest(row=row, validation=validation):
                self.assertEqual(
                    label_data.needs_model_review(row, validation), expected
                )

    def test_backup_retention_keeps_five_newest_distinct_states(self):
        self.write(
            self.human,
            [
                {
                    "location_id": "camera",
                    "image_file": "photo.jpg",
                    "box": "",
                    "manual_label": "fox",
                }
            ],
        )
        original = self.human.read_bytes()
        backups = []
        for index in range(8):
            path = self.human.with_name(
                f"{self.human.name}.before-organize-202610{index + 1:02d}-120000.bak"
            )
            path.write_bytes(f"state-{index}".encode())
            backups.append(path)
        duplicate = self.human.with_name(
            f"{self.human.name}.before-relabel-20261101-120000-000000.bak"
        )
        duplicate.write_bytes(backups[-1].read_bytes())
        migration = self.human.with_name(
            f"{self.human.name}.before-separation-20260101-120000.bak"
        )
        migration.write_bytes(b"migration")
        unknown = self.human.with_name(f"{self.human.name}.custom.bak")
        unknown.write_bytes(b"custom")
        linked = self.human.with_name(
            f"{self.human.name}.before-relabel-20261102-120000.bak"
        )
        linked.symlink_to(self.human)

        removed = label_data.prune_csv_backups(self.human)

        self.assertEqual(len(removed), 4)
        retained = [path for path in [*backups, duplicate] if path.exists()]
        self.assertEqual(len(retained), 5)
        self.assertEqual(
            {path.read_bytes() for path in retained},
            {f"state-{index}".encode() for index in range(3, 8)},
        )
        self.assertTrue(duplicate.exists())
        self.assertTrue(migration.exists())
        self.assertTrue(unknown.exists())
        self.assertTrue(linked.is_symlink())
        self.assertEqual(self.human.read_bytes(), original)

    def test_unchanged_csv_does_not_create_duplicate_backups(self):
        self.write(
            self.human,
            [
                {
                    "location_id": "camera",
                    "image_file": "photo.jpg",
                    "box": "",
                    "manual_label": "fox",
                }
            ],
        )

        first = label_data.backup_csv(self.human, "relabel")
        second = label_data.backup_csv(self.human, "organize")

        self.assertTrue(first.is_file())
        self.assertIsNone(second)
        self.assertEqual(len(list(self.human.parent.glob("*.bak"))), 1)

    def test_backup_cleanup_dry_run_does_not_delete_anything(self):
        self.human.parent.mkdir(parents=True)
        for index in range(7):
            path = self.human.with_name(
                f"{self.human.name}.before-relabel-202610{index + 1:02d}-120000.bak"
            )
            path.write_bytes(str(index).encode())

        removed = label_data.prune_csv_backups(self.human, dry_run=True)

        self.assertEqual(len(removed), 2)
        self.assertEqual(len(list(self.human.parent.glob("*.bak"))), 7)
        with self.assertRaises(ValueError):
            label_data.prune_csv_backups(self.human, keep=0)

    def test_organizing_without_changes_does_not_backup_or_rewrite_csv(self):
        from src.labelling import organize_images

        self.write(
            self.human,
            [
                {
                    "location_id": "camera",
                    "image_file": "photo.jpg",
                    "box": "",
                    "manual_label": "fox",
                }
            ],
        )
        original = self.human.read_bytes()
        with patch.object(organize_images, "CSV_PATH", self.human):
            organize_images.update_csv({}, set(), False)

        self.assertEqual(self.human.read_bytes(), original)
        self.assertEqual(list(self.human.parent.glob("*.bak")), [])

    def test_write_records_uses_minimal_csv_quoting(self):
        path = self.root / "labels" / "annotations.csv"
        rows = [
            {
                "location_id": "camera",
                "image_file": "photo.jpg",
                "box": "[0.5, 0.5, 0.2, 0.2]",
                "manual_label": "fox ",
            }
        ]

        label_data.write_records(path, rows, label_data.HUMAN_COLUMNS)

        self.assertEqual(
            path.read_text(encoding="utf-8"),
            "location_id,image_file,box,manual_label,manual_sex\n"
            'camera,photo.jpg,"[0.5, 0.5, 0.2, 0.2]",fox ,\n',
        )
        self.assertEqual(label_data.read_records(path)[0]["manual_label"], "fox ")

    def test_effective_sex_prefers_human_and_limits_automatic_to_roe_deer(self):
        cases = (
            ({"class": "roe deer", "sex": "male"}, "male"),
            ({"class": "roe deer", "sex": "male", "manual_sex": "female"}, "female"),
            ({"class": "roe deer", "sex": "male", "manual_sex": "unknown"}, "unknown"),
            ({"class": "roe deer", "manual_label": "fox", "sex": "male"}, "unknown"),
            ({"class": "fox", "manual_label": "roe deer", "sex": "female"}, "female"),
            ({"class": "roe deer"}, "unknown"),
        )
        for row, expected in cases:
            with self.subTest(row=row):
                self.assertEqual(label_data.effective_sex(row), expected)

    def test_set_manual_sex_adds_column_and_keeps_labels(self):
        self.human.parent.mkdir(parents=True, exist_ok=True)
        self.human.write_text(
            "location_id,image_file,box,manual_label\ncamera,photo.jpg,,roe deer\n",
            encoding="utf-8",
        )

        label_data.set_manual_sex(self.human, "camera", "photo.jpg", "female")
        label_data.set_manual_label(self.human, "camera", "photo.jpg", "roe deer")

        row = label_data.load_rows(self.human)[0]
        self.assertEqual((row["manual_label"], row["manual_sex"]), ("roe deer", "female"))
        with self.assertRaises(ValueError):
            label_data.set_manual_sex(self.human, "camera", "photo.jpg", "stag")

    def test_load_rows_accepts_legacy_human_csv_without_review_status(self):
        self.write(
            self.human,
            [
                {
                    "location_id": "camera",
                    "image_file": "photo.jpg",
                    "box": "",
                    "manual_label": "fox",
                }
            ],
        )

        rows = label_data.load_rows(self.human)

        self.assertEqual(rows[0]["manual_label"], "fox")
        self.assertNotIn("reviewed_model", rows[0])
        self.assertEqual(rows[0]["reviewed"], "")

    def test_review_status_migration_preserves_annotations_and_model_fields(self):
        humans = [
            {
                "location_id": "camera",
                "image_file": "photo.jpg",
                "box": "manual box",
                "manual_label": label,
                "reviewed_model": self.model.name,
            }
            for label in ("fox ", "hare")
        ]
        self.write(self.human, humans)
        prediction = label_data.predictions_path(self.root)
        self.write(
            prediction,
            [
                {
                    "location_id": "camera",
                    "image_file": "photo.jpg",
                    "class": "cat",
                    "box": "automatic box",
                    "custom_field": "keep",
                }
            ],
        )
        original_human = self.human.read_bytes()
        original_prediction = prediction.read_bytes()

        label_data.migrate_review_status(self.root)

        self.assertEqual(
            label_data.read_records(self.human),
            [
                {column: row.get(column, "") for column in label_data.HUMAN_COLUMNS}
                for row in humans
            ],
        )
        saved = label_data.read_records(prediction)
        self.assertEqual(saved[0]["reviewed"], "true")
        self.assertEqual(saved[0]["class"], "cat")
        self.assertEqual(saved[0]["box"], "automatic box")
        self.assertEqual(saved[0]["custom_field"], "keep")
        self.assertEqual(label_data.load_rows(self.human)[0]["reviewed"], "true")
        self.assertEqual(
            label_data._csv_backups(self.human)[0].read_bytes(), original_human
        )
        self.assertEqual(
            label_data._csv_backups(prediction)[0].read_bytes(), original_prediction
        )
        snapshots = self.human.read_bytes(), prediction.read_bytes()
        label_data.migrate_review_status(self.root)
        self.assertEqual((self.human.read_bytes(), prediction.read_bytes()), snapshots)

    def test_review_migration_keeps_flags_in_their_original_runs(self):
        older_run = "deepfaune_finetuned_20261028-120000_old"
        self.write(
            self.human,
            [
                {
                    "location_id": "camera",
                    "image_file": "photo.jpg",
                    "box": "",
                    "manual_label": "fox",
                    "reviewed_model": older_run,
                }
            ],
        )

        label_data.migrate_human_labels(self.root)

        old_predictions = label_data.predictions_path(self.root, older_run)
        self.assertEqual(
            label_data.read_records(old_predictions)[0]["reviewed"], "true"
        )
        self.assertFalse(label_data.predictions_path(self.root).exists())
        self.assertEqual(label_data.load_rows(self.human)[0]["reviewed"], "")

    def test_failed_review_migration_retains_legacy_flags_for_retry(self):
        self.write(
            self.human,
            [
                {
                    "location_id": "camera",
                    "image_file": "photo.jpg",
                    "box": "",
                    "manual_label": "fox",
                    "reviewed_model": self.model.name,
                }
            ],
        )
        original = self.human.read_bytes()
        with (
            patch.object(
                label_data, "save_prediction_reviews", side_effect=OSError("disk full")
            ),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            label_data.migrate_review_status(self.root)
        self.assertEqual(self.human.read_bytes(), original)
        label_data.migrate_review_status(self.root)
        self.assertEqual(
            label_data.read_records(label_data.predictions_path(self.root))[0][
                "reviewed"
            ],
            "true",
        )

    def test_reviewer_ignores_deleted_images_reappearing_on_disk(self):
        from src.labelling.review_labels import LabelReview

        label_data.write_records(self.human, [], label_data.HUMAN_COLUMNS)
        label_data.write_records(
            self.root / "labels/deleted_images.csv",
            [{"location_id": "camera", "image_file": "deleted.jpg"}],
            ("location_id", "image_file"),
        )
        label_data.write_records(
            label_data.predictions_path(self.root),
            [{"location_id": "camera", "image_file": "deleted.jpg", "class": "fox"}],
            label_data.PREDICTION_COLUMNS,
        )
        images = self.root / "images/2026/camera"
        images.mkdir(parents=True)
        for name in ("deleted.jpg", "new.jpg"):
            (images / name).touch()

        review = LabelReview(self.human)

        self.assertEqual(
            [review.rows[index]["image_file"] for index in review.pending],
            ["new.jpg"],
        )

    def test_reviewer_skips_unchanged_saves_and_bounds_its_backups(self):
        from src.labelling import review_labels
        from src.labelling.review_labels import LabelReview

        self.write(
            self.human,
            [
                {
                    "location_id": "camera",
                    "image_file": "photo.jpg",
                    "box": "",
                    "manual_label": "fox",
                }
            ],
        )
        original = self.human.read_bytes()
        review = LabelReview(self.human)
        review.save()
        self.assertEqual(self.human.read_bytes(), original)
        self.assertEqual(list(self.human.parent.glob("*.bak")), [])
        review.set_mode("All")
        # Back up every save here so the pruning to five backups is exercised.
        with patch.object(review_labels, "BACKUP_EVERY_SAVES", 1):
            for label in ("cat", "hare", "dog", "badger", "marten", "bird", "crow"):
                review.position = 0
                review.choose(label)
        self.assertEqual(len(list(self.human.parent.glob("*.bak"))), 5)
        self.assertEqual(label_data.read_records(self.human)[0]["manual_label"], "crow")

    def test_migration_preserves_human_annotations_and_timestamps_separately(self):
        rows = [
            {
                "location_id": "camera",
                "image_file": "image.jpg",
                "box": "[0.5, 0.5, 0.2, 0.2]",
                "manual_label": label,
                "class": "fox",
                "timestamp_exif": "2026-10-29 12:00:00",
                "confidence": "0.9",
            }
            for label in ("cat ", "fox")
        ]
        self.write(self.legacy, rows)
        original = self.legacy.read_bytes()

        label_data.migrate_human_labels(self.root)

        with self.human.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            human = list(reader)
            self.assertEqual(reader.fieldnames, list(label_data.HUMAN_COLUMNS))
        self.assertEqual([row["manual_label"] for row in human], ["cat ", "fox"])
        self.assertNotIn("timestamp_exif", human[0])
        self.assertEqual(self.legacy.read_bytes(), original)
        joined = label_data.load_rows(self.human)
        self.assertEqual(joined[0]["timestamp_exif"], "2026-10-29 12:00:00")
        self.assertEqual(joined[0]["class"], "")
        before = self.human.read_bytes()
        label_data.migrate_human_labels(self.root)
        self.assertEqual(self.human.read_bytes(), before)

    def test_migration_archives_accidental_model_output_and_preserves_predictions(self):
        self.write(
            self.legacy,
            [
                {
                    "location_id": "camera",
                    "image_file": "reviewed.jpg",
                    "box": "manual box",
                    "manual_label": "cat",
                    "class": "fox",
                }
            ],
        )
        self.write(
            self.human,
            [
                {
                    "location_id": "camera",
                    "image_file": "new.jpg",
                    "box": "automatic box",
                    "manual_label": "",
                    "class": "hare",
                    "classifier_model": self.model.name,
                }
            ],
        )
        original = self.human.read_bytes()

        label_data.migrate_human_labels(self.root)

        human = label_data.read_records(self.human)
        self.assertEqual(tuple(human[0]), label_data.HUMAN_COLUMNS)
        self.assertEqual(human[0]["manual_label"], "cat")
        predictions = label_data.read_records(label_data.predictions_path(self.root))
        self.assertEqual(predictions[0]["class"], "hare")
        backups = list(
            self.human.parent.glob("human_labels.csv.before-separation-*.bak")
        )
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), original)

    def test_newest_model_predictions_join_manual_labels_without_using_older_model(
        self,
    ):
        self.write(
            self.human,
            [
                {
                    "location_id": "camera",
                    "image_file": "image.jpg",
                    "box": "manual box",
                    "manual_label": "cat",
                }
            ],
        )
        self.write(
            label_data.predictions_path(self.root),
            [
                {
                    "location_id": "camera",
                    "image_file": "image.jpg",
                    "class": "fox",
                    "box": "automatic box",
                }
            ],
        )
        joined = label_data.load_rows(self.human)
        self.assertEqual(joined[0]["class"], "fox")
        self.assertEqual(joined[0]["manual_label"], "cat")
        self.assertEqual(joined[0]["box"], "manual box")

        newer = self.root / "models/deepfaune_finetuned_20261031-120000_new"
        newer.mkdir()
        (newer / "weights.pt").touch()
        joined = label_data.load_rows(self.human)
        self.assertEqual(joined[0]["class"], "")
        self.assertEqual(joined[0]["manual_label"], "cat")
        self.assertEqual(
            label_data.predictions_path(self.root),
            self.root / "labels" / f"labels_{newer.name}" / "predictions.csv",
        )

    def test_prediction_only_images_are_not_lost(self):
        self.write(
            self.human,
            [
                {
                    "location_id": "camera",
                    "image_file": "reviewed.jpg",
                    "box": "",
                    "manual_label": "fox",
                }
            ],
        )
        self.write(
            label_data.predictions_path(self.root),
            [
                {
                    "location_id": "camera",
                    "image_file": "new.jpg",
                    "class": "hare",
                    "box": "",
                }
            ],
        )
        rows = label_data.load_rows(self.human)
        self.assertEqual(
            [row["image_file"] for row in rows], ["reviewed.jpg", "new.jpg"]
        )
        self.assertEqual(rows[1]["manual_label"], "")

    def test_incomplete_training_run_is_not_selected(self):
        (self.root / "models/deepfaune_finetuned_20261101-120000_incomplete").mkdir()
        self.assertEqual(
            label_data.predictions_path(self.root),
            self.root / "labels" / f"labels_{self.model.name}" / "predictions.csv",
        )

    def test_model_predictions_are_stored_under_labels(self):
        self.assertEqual(
            label_data.predictions_path(self.root),
            self.root / "labels" / f"labels_{self.model.name}" / "predictions.csv",
        )

    def test_validation_predictions_are_stored_under_labels(self):
        self.assertEqual(
            label_data.validation_predictions_dir(self.root, self.model.name),
            self.root
            / "labels"
            / f"labels_{self.model.name}"
            / "validation_predictions",
        )

    def test_training_keeps_burst_timestamps_outside_human_labels(self):
        from src.labelling import finetune_classifier

        rows = [
            {
                "location_id": "camera",
                "image_file": f"image_{index}.jpg",
                "box": "[0.5, 0.5, 0.2, 0.2]",
                "manual_label": "fox",
                "class": "fox",
                "timestamp_exif": "" if index == 4 else f"2026-10-29 12:00:0{index}",
                "timestamp": f"2026-10-29 12:00:0{index}",
            }
            for index in range(5)
        ]
        self.write(self.legacy, rows)
        label_data.migrate_human_labels(self.root)
        paths = {
            ("camera", row["image_file"]): self.root / row["image_file"] for row in rows
        }
        with (
            patch.object(finetune_classifier, "CSV_PATH", self.human),
            patch.object(finetune_classifier, "image_paths", return_value=paths),
        ):
            training = finetune_classifier.load_labelled_rows()
            groups = finetune_classifier.assign_sequence_groups(training)

        self.assertEqual(len(training), 5)
        self.assertEqual(len(set(groups)), 2)
        self.assertNotIn("timestamp_exif", label_data.read_records(self.human)[0])

    def test_training_bursts_compare_cet_and_offset_timestamps_as_instants(self):
        import pandas as pd
        from src.labelling import finetune_classifier

        training = pd.DataFrame(
            [
                {"location_id": "camera", "timestamp_exif": "2026-07-01T20:30:00"},
                {"location_id": "camera", "timestamp_exif": "2026-07-01T19:35:00Z"},
                {"location_id": "camera", "timestamp_exif": "2026-07-01T20:00:00Z"},
            ]
        )
        groups = finetune_classifier.assign_sequence_groups(training)
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[1], groups[2])

    def test_reviewer_saves_only_human_columns_and_keeps_model_predictions(self):
        from src.labelling.review_labels import LabelReview

        self.write(
            self.human,
            [
                {
                    "location_id": "camera",
                    "image_file": "image.jpg",
                    "box": "",
                    "manual_label": "",
                }
            ],
        )
        prediction = label_data.predictions_path(self.root)
        self.write(
            prediction,
            [
                {
                    "location_id": "camera",
                    "image_file": "image.jpg",
                    "class": "fox",
                    "box": "[0.5, 0.5, 0.2, 0.2]",
                }
            ],
        )
        before = prediction.read_bytes()

        review = LabelReview(self.human)
        review.choose("cat")

        saved = label_data.read_records(self.human)
        self.assertEqual(tuple(saved[0]), label_data.HUMAN_COLUMNS)
        self.assertEqual(saved[0]["manual_label"], "cat")
        self.assertEqual(prediction.read_bytes(), before)

    def test_inference_writes_only_current_model_and_never_changes_human_labels(self):
        from PIL import Image
        from src.labelling import label_images

        self.write(
            self.human,
            [
                {
                    "location_id": "camera",
                    "image_file": "reviewed.jpg",
                    "box": "",
                    "manual_label": "cat",
                }
            ],
        )
        original = self.human.read_bytes()
        paths = {}
        for name in ("reviewed.jpg", "new.jpg"):
            path = self.root / name
            Image.new("RGB", (40, 40)).save(path)
            paths[("camera", name)] = path
        classifier = Mock()
        classifier.weights_path = self.model / "weights.pt"
        detector = Mock()
        detector.single_image_detection.return_value = {}
        with (
            patch.object(label_images, "repo_dir", self.root),
            patch.object(label_images, "image_paths", return_value=paths),
            patch.object(
                label_images, "load_species_classifier", return_value=classifier
            ),
            patch.object(
                label_images.pw_detection, "MegaDetectorV6", return_value=detector
            ),
            patch.object(
                label_images,
                "extract_exif_timestamp",
                return_value="2026-10-29T12:00:00",
            ),
            patch.dict(
                sys.modules,
                {"objc": SimpleNamespace(recycleAutoreleasePool=lambda: None)},
            ),
        ):
            label_images.process_images_with_pytorch_wildlife()
            self.assertEqual(detector.single_image_detection.call_count, 2)
            self.assertEqual(self.human.read_bytes(), original)
            saved_path = label_data.predictions_path(self.root, self.model.name)
            saved = label_data.read_records(saved_path)
            self.assertTrue(saved_path.is_relative_to(self.root / "labels"))
            self.assertEqual(len(saved), 2)
            self.assertNotIn("manual_label", saved[0])
            self.assertNotIn("timestamp", saved[0])
            self.assertEqual(saved[0]["timestamp_exif"], "2026-10-29T12:00:00")
            self.assertEqual(saved[0]["classifier_model"], self.model.name)
            label_data.save_prediction_reviews(
                saved_path, {("camera", "reviewed.jpg"): True}
            )
            label_images.process_images_with_pytorch_wildlife(force=True)
            saved = {
                row["image_file"]: row for row in label_data.read_records(saved_path)
            }
            self.assertEqual(saved["reviewed.jpg"]["reviewed"], "true")
            self.assertEqual(saved["new.jpg"]["reviewed"], "")
            detector.reset_mock()
            label_images.process_images_with_pytorch_wildlife(
                output_csv_path=self.human
            )
            detector.single_image_detection.assert_not_called()
            self.assertEqual(list(self.model.glob("*.bak")), [])
            newer = self.root / "models/deepfaune_finetuned_20261031-120000_new"
            newer.mkdir()
            (newer / "weights.pt").touch()
            classifier.weights_path = newer / "weights.pt"
            label_images.process_images_with_pytorch_wildlife()
            self.assertEqual(detector.single_image_detection.call_count, 2)
            self.assertEqual(
                len(label_data.read_records(label_data.predictions_path(self.root))),
                2,
            )
            self.assertEqual(self.human.read_bytes(), original)
            self.assertTrue(
                all(
                    not row.get("reviewed")
                    for row in label_data.read_records(
                        label_data.predictions_path(self.root)
                    )
                )
            )


if __name__ == "__main__":
    unittest.main()
