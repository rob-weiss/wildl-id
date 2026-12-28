import csv
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.background import data_consistency
from src.labelling.label_data import HUMAN_COLUMNS
from src.labelling.species import GAME_SPECIES
from src.background.job_control import exclusive_run, request_path, request_run


class LocalConsistencyTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "labels").mkdir()
        (self.root / "images/2026/Forest").mkdir(parents=True)
        (self.root / "images/2026/Forest/image_1.jpg").write_bytes(b"image")
        self.write_csv("human_labels.csv", ["location_id", "image_file", "box", "manual_label"], [])
        self.write_csv("image_metadata.csv", [
            "location_id", "image_file", "timestamp_exif", "lighting", "temperature_celsius",
        ], [])
        self.write_csv("deleted_images.csv", ["location_id", "image_file"], [])

    def write_csv(self, name, columns, rows):
        with (self.root / "labels" / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows(rows)

    def test_duplicates_conflicts_and_missing_originals_are_separate(self):
        self.write_csv("human_labels.csv", ["location_id", "image_file", "box", "manual_label"], [
            ["Forest", "image_1.jpg", "", "fox"],
            ["Forest", "image_1.jpg", "", "fox"],
            ["Forest", "image_1.jpg", "", "hare"],
            ["Forest", "missing.jpg", "", "fox"],
            ["Forest", "deleted.jpg", "", "fox"],
        ])
        self.write_csv("image_metadata.csv", [
            "location_id", "image_file", "timestamp_exif", "lighting", "temperature_celsius",
        ], [
            ["Forest", "missing.jpg", "", "", ""],
        ])
        self.write_csv("deleted_images.csv", ["location_id", "image_file"], [
            ["Forest", "deleted.jpg"],
        ])
        findings = data_consistency.check_local(self.root)
        self.assertEqual(findings["duplicate_annotations"]["count"], 1)
        self.assertEqual(findings["differing_annotations"]["count"], 1)
        self.assertEqual(findings["missing_originals"]["count"], 1)
        self.assertIn("Forest/missing.jpg", findings["missing_originals"]["examples"])

    def test_invalid_identity_is_explicit_failure(self):
        self.write_csv("image_metadata.csv", [
            "location_id", "image_file", "timestamp_exif", "lighting", "temperature_celsius",
        ], [
            ["Forest", "", "", "", ""],
        ])
        with self.assertRaisesRegex(ValueError, "image_metadata.csv.*line 2"):
            data_consistency.check_local(self.root)

    def test_missing_dataset_is_not_treated_as_clean(self):
        (self.root / "labels/human_labels.csv").unlink()
        with self.assertRaises(FileNotFoundError):
            data_consistency.check_local(self.root)

    def test_incomplete_metadata_schema_is_not_treated_as_clean(self):
        self.write_csv("image_metadata.csv", ["location_id", "image_file"], [])
        with self.assertRaisesRegex(ValueError, "image_metadata.csv.*columns"):
            data_consistency.check_local(self.root)

    def test_invalid_path_identity_is_rejected(self):
        self.write_csv("deleted_images.csv", ["location_id", "image_file"], [
            ["Forest", "../image.jpg"],
        ])
        with self.assertRaisesRegex(ValueError, "deleted_images.csv.*invalid identity"):
            data_consistency.check_local(self.root)

    def test_inventory_compares_full_paths(self):
        with patch.object(data_consistency, "cloud_paths", return_value={
            "2026/Forest/image_1.jpg", "2025/Forest/retained.jpg",
        }):
            (self.root / "images/2026/Forest/pending.jpg").write_bytes(b"image")
            findings = data_consistency.compare_inventories(self.root)
        self.assertEqual(findings["local_only"]["examples"], ["2026/Forest/pending.jpg"])
        self.assertEqual(findings["cloud_only"]["examples"], ["2025/Forest/retained.jpg"])

    def test_irrelevant_images_not_uploaded_are_not_local_only(self):
        for name in ("image_none.jpg", "image_keep.jpg"):
            (self.root / "images/2026/Forest" / name).write_bytes(b"image")
        self.write_csv("human_labels.csv", HUMAN_COLUMNS, [
            ["Forest", "image_none.jpg", "", "none"],
            ["Forest", "image_keep.jpg", "", next(iter(GAME_SPECIES))],
        ])
        with patch.object(data_consistency, "cloud_paths", return_value={"2026/Forest/image_1.jpg"}):
            findings = data_consistency.compare_inventories(self.root)
        self.assertEqual(findings["local_only"]["examples"], ["2026/Forest/image_keep.jpg"])

    def test_changing_cloud_inventory_is_not_reported_as_complete(self):
        state = self.root / "state.json"
        with patch.object(data_consistency, "cloud_paths", side_effect=[set(), {"2026/Forest/new.jpg"}]):
            self.assertEqual(data_consistency.run_check(self.root, state, self.root / "job.lock"), 1)
        self.assertIn("changed", json.loads(state.read_text())["error"])

    def test_cloud_listing_failure_does_not_return_empty_inventory(self):
        with patch.object(data_consistency.subprocess, "run", side_effect=subprocess.TimeoutExpired("aws", 60)):
            with self.assertRaises(subprocess.TimeoutExpired):
                data_consistency.cloud_paths()

    def test_cloud_listing_follows_pagination(self):
        outputs = [
            {"Stacks": [{"Outputs": [{"OutputKey": "ImagesBucketName", "OutputValue": "bucket"}]}]},
            {"IsTruncated": True, "KeyCount": 1, "NextContinuationToken": "token", "Contents": [{"Key": "images/one.jpg"}]},
            {"IsTruncated": False, "KeyCount": 1, "Contents": [{"Key": "images/two.jpg"}]},
        ]
        with patch.object(data_consistency.subprocess, "run", side_effect=[
            SimpleNamespace(stdout=json.dumps(output)) for output in outputs
        ]):
            self.assertEqual(data_consistency.cloud_paths(), {"one.jpg", "two.jpg"})

    def test_cloud_listing_rejects_missing_continuation_token(self):
        outputs = [
            {"Stacks": [{"Outputs": [{"OutputKey": "ImagesBucketName", "OutputValue": "bucket"}]}]},
            {"IsTruncated": True, "KeyCount": 1, "Contents": [{"Key": "images/one.jpg"}]},
        ]
        with patch.object(data_consistency.subprocess, "run", side_effect=[
            SimpleNamespace(stdout=json.dumps(output)) for output in outputs
        ]):
            with self.assertRaises(ValueError):
                data_consistency.cloud_paths()

    def test_cloud_listing_rejects_incomplete_response(self):
        outputs = [
            {"Stacks": [{"Outputs": [{"OutputKey": "ImagesBucketName", "OutputValue": "bucket"}]}]},
            {},
        ]
        with patch.object(data_consistency.subprocess, "run", side_effect=[
            SimpleNamespace(stdout=json.dumps(output)) for output in outputs
        ]):
            with self.assertRaises(ValueError):
                data_consistency.cloud_paths()

    def test_cloud_listing_rejects_missing_objects_from_nonempty_page(self):
        outputs = [
            {"Stacks": [{"Outputs": [{"OutputKey": "ImagesBucketName", "OutputValue": "bucket"}]}]},
            {"IsTruncated": False, "KeyCount": 1},
        ]
        with patch.object(data_consistency.subprocess, "run", side_effect=[
            SimpleNamespace(stdout=json.dumps(output)) for output in outputs
        ]):
            with self.assertRaises(ValueError):
                data_consistency.cloud_paths()

    def test_cloud_failure_is_persisted_not_reported_as_complete(self):
        state = self.root / "state.json"
        with patch.object(data_consistency, "cloud_paths", side_effect=subprocess.TimeoutExpired("aws", 120)):
            self.assertEqual(data_consistency.run_check(self.root, state, self.root / "job.lock"), 1)
        result = json.loads(state.read_text())
        self.assertEqual(result["outcome"], "failed")
        self.assertIn("cloud", result["error"])
        self.assertNotIn("local_only", result.get("findings", {}))

    def test_failed_attempt_retains_previous_findings(self):
        state = self.root / "state.json"
        with patch.object(data_consistency, "cloud_paths", return_value={"2025/Forest/retained.jpg"}):
            self.assertEqual(data_consistency.run_check(self.root, state, self.root / "job.lock"), 0)
        with patch.object(data_consistency, "cloud_paths", side_effect=subprocess.TimeoutExpired("aws", 120)):
            self.assertEqual(data_consistency.run_check(self.root, state, self.root / "job.lock"), 1)
        result = json.loads(state.read_text())
        self.assertEqual(result["outcome"], "failed")
        self.assertEqual(result["last_complete"]["findings"]["cloud_only"]["count"], 1)

    def test_busy_lock_is_persisted_as_failure(self):
        state = self.root / "state.json"
        lock = self.root / "job.lock"
        with exclusive_run(lock):
            self.assertEqual(data_consistency.run_check(self.root, state, lock), 1)
        self.assertEqual(json.loads(state.read_text())["outcome"], "failed")

    def test_check_does_not_change_input_files(self):
        inputs = [
            self.root / "labels/human_labels.csv",
            self.root / "labels/image_metadata.csv",
            self.root / "labels/deleted_images.csv",
            self.root / "images/2026/Forest/image_1.jpg",
        ]
        before = {path: path.read_bytes() for path in inputs}
        with patch.object(data_consistency, "cloud_paths", return_value={"2026/Forest/image_1.jpg"}):
            self.assertEqual(data_consistency.run_check(self.root, self.root / "state.json", self.root / "job.lock"), 0)
        self.assertEqual({path: path.read_bytes() for path in inputs}, before)

    def test_changing_csv_is_not_reported_as_complete(self):
        state = self.root / "state.json"

        def mutate():
            with (self.root / "labels/image_metadata.csv").open("a") as stream:
                stream.write("Forest,another.jpg\n")
            return set()

        with patch.object(data_consistency, "cloud_paths", side_effect=mutate):
            self.assertEqual(data_consistency.run_check(self.root, state, self.root / "job.lock"), 1)
        self.assertIn("changed", json.loads(state.read_text())["error"])

    def test_identical_csv_rewrite_during_check_is_not_reported_as_change(self):
        state = self.root / "state.json"
        metadata = self.root / "labels/image_metadata.csv"

        def rewrite_same_bytes():
            metadata.write_bytes(metadata.read_bytes())  # new mtime/ctime, same content
            return set()

        with patch.object(data_consistency, "cloud_paths", side_effect=rewrite_same_bytes):
            self.assertEqual(data_consistency.run_check(self.root, state, self.root / "job.lock"), 0)
        self.assertEqual(json.loads(state.read_text())["outcome"], "complete")

    def test_inventory_changed_during_local_analysis_is_not_complete(self):
        state = self.root / "state.json"
        original = data_consistency.check_local

        def mutate(root):
            findings = original(root)
            (self.root / "images/2026/Forest/image_1.jpg").unlink()
            return findings

        with (
            patch.object(data_consistency, "check_local", side_effect=mutate),
            patch.object(data_consistency, "cloud_paths", return_value=set()),
        ):
            self.assertEqual(data_consistency.run_check(self.root, state, self.root / "job.lock"), 1)
        self.assertIn("changed", json.loads(state.read_text())["error"])


class ConsistencyScheduleTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.requests = self.root / "requests"
        (self.root / "data-consistency.paused").touch()

    def test_paused_scheduled_check_skips(self):
        with patch.object(data_consistency, "run_check") as run_check:
            self.assertEqual(
                data_consistency.main(requests_dir=self.requests, log_dir=self.root), 0
            )
        run_check.assert_not_called()

    def test_requested_check_runs_while_paused(self):
        request_run("data-consistency", self.requests)
        with patch.object(data_consistency, "run_check", return_value=0) as run_check:
            self.assertEqual(
                data_consistency.main(requests_dir=self.requests, log_dir=self.root), 0
            )
        run_check.assert_called_once()
        self.assertFalse(request_path("data-consistency", self.requests).exists())
