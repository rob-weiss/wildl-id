import csv
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib import import_module
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

wildl_id = import_module("wildl_id")


class WildlifeCommandLineTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(
            wildl_id, "label_new_images", return_value=True, create=True
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.lock_path = Path(temporary.name) / "mail-job.lock"
        self.pause_path = Path(temporary.name) / "mail-job.paused"
        self.requests_dir = Path(temporary.name) / "requests"
        for name, value in (
            ("MAIL_LOCK_PATH", self.lock_path),
            ("MAIL_PAUSE_PATH", self.pause_path),
            ("REQUESTS_DIR", self.requests_dir),
        ):
            path_patch = patch.object(wildl_id, name, value)
            path_patch.start()
            self.addCleanup(path_patch.stop)

    def test_paused_scheduled_run_skips_download(self):
        self.pause_path.touch()
        with (
            patch.object(sys, "argv", ["wildl_id.py", "--download", "--notify"]),
            patch.object(wildl_id, "download_images") as download,
            patch.object(wildl_id, "send_alerts") as alerts,
            redirect_stdout(StringIO()) as output,
        ):
            self.assertEqual(wildl_id.main(), 0)

        download.assert_not_called()
        alerts.assert_not_called()
        self.assertIn("paused", output.getvalue())

    def test_manual_run_ignores_pause(self):
        self.pause_path.touch()
        with (
            patch.object(sys, "argv", ["wildl_id.py", "--download", "--manual"]),
            patch.object(wildl_id, "download_images", return_value=True) as download,
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(wildl_id.main(), 0)

        download.assert_called_once_with(organize=True)

    def test_mail_request_runs_while_paused(self):
        job_control = import_module("src.background.job_control")
        self.pause_path.touch()
        job_control.request_run("mail-job", self.requests_dir)
        with (
            patch.object(sys, "argv", ["wildl_id.py", "--download", "--notify"]),
            patch.object(wildl_id, "download_images", return_value=True) as download,
            patch.object(wildl_id, "send_alerts", return_value=True),
            redirect_stdout(StringIO()),
        ):
            wildl_id.main()

        download.assert_called_once_with(organize=True)
        self.assertFalse(job_control.request_path("mail-job", self.requests_dir).exists())
        self.assertTrue(self.pause_path.exists())

    def test_label_run_consumes_labelling_request(self):
        job_control = import_module("src.background.job_control")
        job_control.request_run("labelling", self.requests_dir)
        with (
            patch.object(sys, "argv", ["wildl_id.py", "--label"]),
            redirect_stdout(StringIO()),
        ):
            wildl_id.main()

        self.assertFalse(job_control.request_path("labelling", self.requests_dir).exists())

    def test_download_skips_while_another_run_holds_lock(self):
        job_control = import_module("src.background.job_control")
        with (
            job_control.exclusive_run(self.lock_path),
            patch.object(sys, "argv", ["wildl_id.py", "--download", "--manual"]),
            patch.object(wildl_id, "download_images") as download,
            redirect_stdout(StringIO()) as output,
        ):
            self.assertEqual(wildl_id.main(), 0)

        download.assert_not_called()
        self.assertIn("already running", output.getvalue())

    def test_standalone_alerts_do_not_overlap_mail_job(self):
        job_control = import_module("src.background.job_control")
        with (
            job_control.exclusive_run(self.lock_path),
            patch.object(sys, "argv", ["wildl_id.py", "--notify"]),
            patch.object(wildl_id, "send_alerts", return_value=True) as alerts,
            redirect_stdout(StringIO()) as output,
        ):
            self.assertNotEqual(wildl_id.main(), 0)
            alerts.assert_not_called()
        self.assertIn("already running", output.getvalue())

    def test_standalone_alerts_hold_lock(self):
        job_control = import_module("src.background.job_control")
        lock_available = []

        def send_alerts():
            with job_control.exclusive_run(self.lock_path) as acquired:
                lock_available.append(acquired)
            return True

        with (
            patch.object(sys, "argv", ["wildl_id.py", "--notify"]),
            patch.object(wildl_id, "send_alerts", side_effect=send_alerts),
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(wildl_id.main(), 0)
        self.assertEqual(lock_available, [False])

    def test_organize_does_not_run_while_labelling_holds_lock(self):
        job_control = import_module("src.background.job_control")
        with (
            job_control.exclusive_run(self.lock_path),
            patch.object(sys, "argv", ["wildl_id.py", "--organize"]),
            patch.object(wildl_id, "organize_images") as organize,
            redirect_stdout(StringIO()),
        ):
            self.assertNotEqual(wildl_id.main(), 0)
            organize.assert_not_called()

    def test_interactive_organize_does_not_overlap_labelling(self):
        job_control = import_module("src.background.job_control")
        with (
            job_control.exclusive_run(self.lock_path),
            patch.object(sys, "argv", ["wildl_id.py"]),
            patch("builtins.input", side_effect=["1", "6"]),
            patch.object(wildl_id, "organize_images") as organize,
            redirect_stdout(StringIO()),
        ):
            self.assertNotEqual(wildl_id.main(), 0)
            organize.assert_not_called()

    def test_interactive_download_does_not_overlap_mail_job(self):
        job_control = import_module("src.background.job_control")
        with (
            job_control.exclusive_run(self.lock_path),
            patch.object(sys, "argv", ["wildl_id.py"]),
            patch("builtins.input", side_effect=["5", "6"]),
            patch.object(wildl_id, "download_images", return_value=True) as download,
            redirect_stdout(StringIO()) as output,
        ):
            self.assertNotEqual(wildl_id.main(), 0)
            download.assert_not_called()
        self.assertIn("already running", output.getvalue())

    def test_interactive_download_holds_lock(self):
        job_control = import_module("src.background.job_control")
        lock_available = []

        def download():
            with job_control.exclusive_run(self.lock_path) as acquired:
                lock_available.append(acquired)
            return True

        with (
            patch.object(sys, "argv", ["wildl_id.py"]),
            patch("builtins.input", side_effect=["5", "6"]),
            patch.object(wildl_id, "download_images", side_effect=download),
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(wildl_id.main(), 0)
        self.assertEqual(lock_available, [False])

    def test_interactive_error_returns_failure_on_exit(self):
        with (
            patch.object(sys, "argv", ["wildl_id.py"]),
            patch("builtins.input", side_effect=["5", "6"]),
            patch.object(wildl_id, "download_images", side_effect=OSError("disk full")),
            redirect_stdout(StringIO()) as output,
        ):
            self.assertNotEqual(wildl_id.main(), 0)
        self.assertIn("disk full", output.getvalue())

    def test_download_option_is_accepted(self):
        with patch.object(sys, "argv", ["wildl_id.py", "--download"]):
            args = wildl_id.parse_arguments()

        self.assertTrue(args.download)

    def test_force_cli_reaches_label_and_pipeline_actions(self):
        for flag, action in (("--label", "label_images"), ("--all", "run_all")):
            with (
                self.subTest(flag=flag),
                patch.object(sys, "argv", ["wildl_id.py", flag, "--force"]),
                patch.object(wildl_id, action, return_value=True) as invoked,
                redirect_stdout(StringIO()),
            ):
                self.assertEqual(wildl_id.main(), 0)
                invoked.assert_called_once_with(
                    camera="seissiger", reprocess_missing=False, force=True
                )

    def test_label_action_forwards_resume_and_force_options(self):
        for force in (False, True):
            with (
                self.subTest(force=force),
                patch.object(
                    wildl_id, "process_images_with_pytorch_wildlife"
                ) as process,
                redirect_stdout(StringIO()),
            ):
                self.assertTrue(wildl_id.label_images(camera="zeiss", force=force))
                process.assert_called_once_with(
                    camera="zeiss", reprocess_missing=False, force=force
                )

    def test_pipeline_forwards_force_to_labelling(self):
        with (
            patch.object(wildl_id, "organize_images", return_value=True),
            patch.object(wildl_id, "label_images", return_value=True) as label,
            patch.object(wildl_id, "generate_visualizations", return_value=True),
            redirect_stdout(StringIO()),
        ):
            self.assertTrue(wildl_id.run_all(camera="zeiss", force=True))

        label.assert_called_once_with(
            camera="zeiss", reprocess_missing=False, force=True
        )

    def test_menu_has_download_choice_five_and_exit_choice_six(self):
        output = StringIO()
        with redirect_stdout(output):
            wildl_id.print_menu()

        menu = output.getvalue()
        self.assertIn("5. Download new images from email", menu)
        self.assertIn("6. Exit", menu)

    def test_help_examples_use_consistent_indentation(self):
        output = StringIO()
        with (
            patch.object(sys, "argv", ["wildl_id.py", "--help"]),
            redirect_stdout(output),
            self.assertRaises(SystemExit) as error,
        ):
            wildl_id.parse_arguments()

        self.assertEqual(error.exception.code, 0)
        help_text = output.getvalue()
        self.assertIn(
            "\nExamples:\n    wildl_id.py                    Run interactive menu\n",
            help_text,
        )
        self.assertIn("\n    wildl_id.py --organize", help_text)
        self.assertNotIn("\n  wildl_id.py --organize", help_text)
        self.assertIn("Generate visualisations and analysis reports", help_text)

    def test_menu_uses_british_english(self):
        output = StringIO()
        with redirect_stdout(output):
            wildl_id.print_menu()

        menu = output.getvalue()
        self.assertIn("Organise new images", menu)
        self.assertIn("visualisations", menu.lower())
        self.assertNotIn("Organize", menu)
        self.assertNotIn("Visualizations", menu)

    def test_download_action_organizes_when_result_has_pending_images(self):
        result = SimpleNamespace(
            saved_images=2,
            duplicates=0,
            pending_organization=True,
            failures=(),
        )
        with (
            patch.object(wildl_id, "download_main", return_value=result),
            patch.object(wildl_id, "organize_images", return_value=True) as organize,
        ):
            self.assertTrue(wildl_id.download_images())

        organize.assert_called_once_with()

    def test_download_action_skips_organizer_without_pending_images(self):
        result = SimpleNamespace(
            saved_images=0,
            duplicates=0,
            pending_organization=False,
            failures=(),
        )
        with (
            patch.object(wildl_id, "download_main", return_value=result),
            patch.object(wildl_id, "organize_images") as organize,
        ):
            self.assertTrue(wildl_id.download_images())

        organize.assert_not_called()

    def test_download_action_returns_failure_when_organizer_fails(self):
        result = SimpleNamespace(
            saved_images=1,
            duplicates=0,
            pending_organization=True,
            failures=(),
        )
        with (
            patch.object(wildl_id, "download_main", return_value=result),
            patch.object(wildl_id, "organize_images", return_value=False),
        ):
            self.assertFalse(wildl_id.download_images())

    def test_download_action_organizes_partial_success_and_returns_failure(self):
        result = SimpleNamespace(
            saved_images=1,
            duplicates=0,
            pending_organization=True,
            failures=("INBOX UID 4: transient failure",),
        )
        with (
            patch.object(wildl_id, "download_main", return_value=result),
            patch.object(wildl_id, "organize_images", return_value=True) as organize,
        ):
            self.assertFalse(wildl_id.download_images())

        organize.assert_called_once_with()

    def test_download_cli_calls_download_action(self):
        with (
            patch.object(sys, "argv", ["wildl_id.py", "--download"]),
            patch.object(wildl_id, "download_images", return_value=True) as download,
        ):
            self.assertEqual(wildl_id.main(), 0)

        download.assert_called_once_with(organize=True)

    def test_download_cli_returns_nonzero_on_download_failure(self):
        with (
            patch.object(sys, "argv", ["wildl_id.py", "--download"]),
            patch.object(wildl_id, "download_images", return_value=False),
        ):
            self.assertEqual(wildl_id.main(), 1)

    def test_download_and_notify_cli_runs_alerts_after_download(self):
        calls = []
        with (
            patch.object(sys, "argv", ["wildl_id.py", "--download", "--notify"]),
            patch.object(
                wildl_id,
                "download_images",
                side_effect=lambda **kwargs: calls.append("download") or True,
            ),
            patch.object(
                wildl_id,
                "label_new_images",
                side_effect=lambda **kwargs: calls.append("label") or True,
            ),
            patch.object(
                wildl_id,
                "send_alerts",
                side_effect=lambda: calls.append("notify") or True,
            ),
        ):
            self.assertEqual(wildl_id.main(), 0)

        self.assertEqual(calls, ["download", "label", "notify"])

    def test_send_alerts_skips_when_not_configured(self):
        result = SimpleNamespace(enabled=False, sent=0, failures=())
        with (
            patch.object(wildl_id, "alerts_main", return_value=result),
            redirect_stdout(StringIO()),
        ):
            self.assertTrue(wildl_id.send_alerts())

    def test_send_alerts_returns_failure_on_alert_errors(self):
        result = SimpleNamespace(enabled=True, sent=1, failures=("offline",))
        with (
            patch.object(wildl_id, "alerts_main", return_value=result),
            redirect_stdout(StringIO()),
        ):
            self.assertFalse(wildl_id.send_alerts())

    def test_download_and_organize_cli_only_runs_organizer_once(self):
        with (
            patch.object(sys, "argv", ["wildl_id.py", "--download", "--organize"]),
            patch.object(wildl_id, "download_images", return_value=True) as download,
            patch.object(wildl_id, "organize_images", return_value=True) as organize,
        ):
            self.assertEqual(wildl_id.main(), 0)

        download.assert_called_once_with(organize=False)
        organize.assert_called_once_with()

    def test_download_and_all_cli_only_runs_organizer_once(self):
        with (
            patch.object(sys, "argv", ["wildl_id.py", "--download", "--all"]),
            patch.object(wildl_id, "download_images", return_value=True) as download,
            patch.object(wildl_id, "run_all", return_value=True) as run_all,
            patch.object(wildl_id, "organize_images") as organize,
        ):
            self.assertEqual(wildl_id.main(), 0)

        download.assert_called_once_with(organize=False)
        run_all.assert_called_once_with(
            camera="seissiger", reprocess_missing=False, force=False
        )
        organize.assert_not_called()

    def test_menu_download_choice_runs_action_and_six_exits(self):
        output = StringIO()
        with (
            patch.object(sys, "argv", ["wildl_id.py"]),
            patch("builtins.input", side_effect=["5", "6"]),
            patch.object(wildl_id, "download_images", return_value=True) as download,
            redirect_stdout(output),
        ):
            self.assertEqual(wildl_id.main(), 0)

        download.assert_called_once_with()
        self.assertIn("5. Download new images from email", output.getvalue())

    def test_all_runs_supported_actions_in_order(self):
        calls = []
        with (
            patch.object(
                wildl_id,
                "organize_images",
                side_effect=lambda: calls.append("organize") or True,
            ),
            patch.object(
                wildl_id,
                "label_images",
                side_effect=lambda **kwargs: calls.append("label") or True,
            ),
            patch.object(
                wildl_id,
                "generate_visualizations",
                side_effect=lambda: calls.append("visualise") or True,
            ),
        ):
            result = wildl_id.run_all()

        self.assertTrue(result)
        self.assertEqual(calls, ["organize", "label", "visualise"])

    def test_all_stops_and_returns_failure(self):
        calls = []
        with (
            patch.object(
                wildl_id,
                "organize_images",
                side_effect=lambda: calls.append("organize") or False,
            ),
            patch.object(
                wildl_id,
                "label_images",
                side_effect=lambda **kwargs: calls.append("label") or True,
            ),
            patch.object(
                wildl_id,
                "generate_visualizations",
                side_effect=lambda: calls.append("visualise") or True,
            ),
        ):
            result = wildl_id.run_all()

        self.assertFalse(result)
        self.assertEqual(calls, ["organize"])

    def test_main_returns_nonzero_when_requested_action_fails(self):
        with (
            patch.object(sys, "argv", ["wildl_id.py", "--organize"]),
            patch.object(wildl_id, "organize_images", return_value=False),
        ):
            result = wildl_id.main()

        self.assertEqual(result, 1)

    def test_main_returns_nonzero_when_visualisation_rejects_input(self):
        with (
            patch.object(sys, "argv", ["wildl_id.py", "--visualize"]),
            patch.object(wildl_id, "visualisation_main", return_value=False),
        ):
            result = wildl_id.main()

        self.assertEqual(result, 1)


class IncrementalMailLabellingTests(unittest.TestCase):
    def test_human_labelled_image_without_model_prediction_is_labelled(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            human = root / "labels" / "human_labels.csv"
            human.parent.mkdir()
            human.write_text(
                "location_id,image_file,box,manual_label\ncamera1,old.jpg,,fox\n",
                encoding="utf-8",
            )
            previous = root / "labels" / "labels_previous" / "predictions.csv"
            active = root / "labels" / "labels_latest" / "predictions.csv"
            for path in (previous, active):
                path.parent.mkdir()
                path.write_text(
                    "location_id,image_file,class,box\n",
                    encoding="utf-8",
                )
            image = root / "images" / "2025" / "camera1" / "old.jpg"
            image.parent.mkdir(parents=True)
            image.touch()

            def infer(**kwargs):
                self.assertEqual(kwargs["image_keys"], {("camera1", "old.jpg")})
                self.assertEqual(wildl_id.label_data.read_records(previous), [])
                self.assertEqual(wildl_id.label_data.read_records(active), [])
                active.write_text(
                    "location_id,image_file,class,box\ncamera1,old.jpg,fox,new-box\n",
                    encoding="utf-8",
                )

            with (
                patch.object(wildl_id, "DEFAULT_CSV", human),
                patch.object(wildl_id, "BACKFILL_MODEL_PATH", root / "backfill", create=True),
                patch.object(wildl_id.label_data, "predictions_path", return_value=active),
                patch.object(wildl_id, "image_paths", return_value={("camera1", "old.jpg"): image}),
                patch.object(
                    wildl_id, "process_images_with_pytorch_wildlife", side_effect=infer
                ) as process,
            ):
                self.assertTrue(wildl_id.label_new_images())
                process.assert_called_once()
            self.assertEqual(wildl_id.label_data.read_records(human)[0]["manual_label"], "fox")

    def test_other_model_predictions_are_not_relabelled(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            human = root / "labels" / "human_labels.csv"
            human.parent.mkdir()
            human.write_text(
                "location_id,image_file,manual_label\ncamera1,human.jpg,fox\n",
                encoding="utf-8",
            )
            previous = root / "labels" / "labels_previous" / "predictions.csv"
            previous.parent.mkdir()
            previous.write_text(
                "location_id,image_file,class\ncamera1,previous.jpg,unknown\n"
                "camera1,human.jpg,fox\n",
                encoding="utf-8",
            )
            active = root / "labels" / "labels_latest" / "predictions.csv"
            paths = {
                ("camera1", name): root / "2026" / "camera1" / name
                for name in ("human.jpg", "previous.jpg", "new.jpg")
            }
            with (
                patch.object(wildl_id, "DEFAULT_CSV", human),
                patch.object(
                    wildl_id, "BACKFILL_MODEL_PATH", root / "backfill", create=True
                ),
                patch.object(
                    wildl_id.label_data, "predictions_path", return_value=active
                ),
                patch.object(wildl_id, "image_paths", return_value=paths),
                patch.object(
                    wildl_id, "process_images_with_pytorch_wildlife"
                ) as process,
            ):
                self.assertTrue(wildl_id.label_new_images())
            self.assertEqual(
                process.call_args.kwargs["image_keys"], {("camera1", "new.jpg")}
            )

    def test_approved_backfill_continues_then_retires_when_complete(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            human = root / "labels" / "human_labels.csv"
            human.parent.mkdir()
            human.write_text(
                "location_id,image_file,manual_label\ncamera1,old.jpg,fox\n",
                encoding="utf-8",
            )
            active = root / "labels" / "labels_latest" / "predictions.csv"
            marker = root / "backfill"
            marker.write_text("latest\n", encoding="utf-8")
            paths = {("camera1", "old.jpg"): root / "2025" / "camera1" / "old.jpg"}
            with (
                patch.object(wildl_id, "DEFAULT_CSV", human),
                patch.object(wildl_id, "BACKFILL_MODEL_PATH", marker, create=True),
                patch.object(
                    wildl_id.label_data, "predictions_path", return_value=active
                ),
                patch.object(wildl_id, "image_paths", return_value=paths),
                patch.object(
                    wildl_id, "process_images_with_pytorch_wildlife"
                ) as process,
            ):
                self.assertTrue(wildl_id.label_new_images())
                self.assertEqual(
                    process.call_args.kwargs["image_keys"], {("camera1", "old.jpg")}
                )
                self.assertTrue(marker.exists())
                active.parent.mkdir()
                active.write_text(
                    "location_id,image_file,class,classifier_model\n"
                    "camera1,old.jpg,fox,latest\n",
                    encoding="utf-8",
                )
                self.assertTrue(wildl_id.label_new_images())
                self.assertFalse(marker.exists())
                self.assertEqual(process.call_count, 1)

    def test_manual_labelling_does_not_run_while_mail_job_holds_lock(self):
        job_control = import_module("src.background.job_control")
        with tempfile.TemporaryDirectory() as temporary:
            lock = Path(temporary) / "job.lock"
            with (
                patch.object(wildl_id, "MAIL_LOCK_PATH", lock),
                job_control.exclusive_run(lock),
                patch.object(sys, "argv", ["wildl_id.py", "--label"]),
                patch.object(wildl_id, "label_images") as label,
                redirect_stdout(StringIO()),
            ):
                self.assertNotEqual(wildl_id.main(), 0)
                label.assert_not_called()

    def test_backfill_does_not_switch_silently_to_a_new_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            human = root / "labels" / "human_labels.csv"
            marker = root / "backfill"
            marker.write_text("previous\n", encoding="utf-8")
            active = root / "labels" / "labels_latest" / "predictions.csv"
            with (
                patch.object(wildl_id, "DEFAULT_CSV", human),
                patch.object(wildl_id, "BACKFILL_MODEL_PATH", marker, create=True),
                patch.object(
                    wildl_id.label_data, "predictions_path", return_value=active
                ),
                patch.object(
                    wildl_id, "process_images_with_pytorch_wildlife"
                ) as process,
                redirect_stdout(StringIO()) as output,
            ):
                self.assertFalse(wildl_id.label_new_images())
                self.assertTrue(marker.exists())
                process.assert_not_called()
                self.assertIn("previous", output.getvalue())

    def test_saved_unknown_prediction_is_not_labelled_again(self):
        with tempfile.TemporaryDirectory() as temporary:
            csv_path = Path(temporary) / "labels.csv"
            with csv_path.open("w", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "location_id",
                        "image_file",
                        "class",
                        "manual_label",
                        "classifier_model",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "location_id": "camera1",
                        "image_file": "unknown.jpg",
                        "class": "unknown",
                        "classifier_model": "deepfaune_finetuned_latest",
                    }
                )
            with (
                patch.object(wildl_id, "DEFAULT_CSV", csv_path),
                patch.object(
                    wildl_id,
                    "image_paths",
                    return_value={
                        ("camera1", "unknown.jpg"): Path(temporary) / "unknown.jpg"
                    },
                ),
                patch.object(
                    wildl_id, "process_images_with_pytorch_wildlife"
                ) as process,
            ):
                self.assertTrue(wildl_id.label_new_images())
                process.assert_not_called()

    def test_only_new_unclassified_photos_are_written_to_active_csv(self):
        with tempfile.TemporaryDirectory() as temporary:
            csv_path = Path(temporary) / "labels.csv"
            with csv_path.open("w", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=["location_id", "image_file", "class", "manual_label"],
                )
                writer.writeheader()
                writer.writerows(
                    [
                        {
                            "location_id": "camera1",
                            "image_file": "classified.jpg",
                            "class": "fox",
                        },
                        {
                            "location_id": "camera1",
                            "image_file": "reviewed.jpg",
                            "class": "",
                            "manual_label": "badger",
                        },
                        {
                            "location_id": "camera1",
                            "image_file": "unknown.jpg",
                            "class": "unknown",
                        },
                    ]
                )
            before = csv_path.read_bytes()
            paths = {
                ("camera1", name): Path(temporary) / name
                for name in ("classified.jpg", "reviewed.jpg", "unknown.jpg", "new.jpg")
            }
            with (
                patch.object(wildl_id, "DEFAULT_CSV", csv_path, create=True),
                patch.object(wildl_id, "image_paths", return_value=paths, create=True),
                patch.object(
                    wildl_id, "process_images_with_pytorch_wildlife"
                ) as process,
            ):
                self.assertTrue(callable(getattr(wildl_id, "label_new_images", None)))
                self.assertTrue(wildl_id.label_new_images(camera="seissiger"))
            process.assert_called_once_with(
                camera="seissiger",
                output_csv_path=csv_path,
                image_keys={("camera1", "unknown.jpg"), ("camera1", "new.jpg")},
            )
            self.assertEqual(csv_path.read_bytes(), before)

    def test_newest_images_are_labelled_first_within_run_limit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = {}
            for year, name in (
                (2024, "old.jpg"),
                (2026, "newest.jpg"),
                (2025, "mid.jpg"),
            ):
                path = root / str(year) / "camera1" / name
                path.parent.mkdir(parents=True)
                path.touch()
                paths[("camera1", name)] = path
            with (
                patch.object(wildl_id, "DEFAULT_CSV", root / "absent.csv"),
                patch.object(wildl_id, "image_paths", return_value=paths),
                patch.object(wildl_id, "MAX_LABELS_PER_RUN", 2),
                patch.object(
                    wildl_id, "process_images_with_pytorch_wildlife"
                ) as process,
            ):
                self.assertTrue(wildl_id.label_new_images())
            self.assertEqual(
                process.call_args.kwargs["image_keys"],
                {("camera1", "newest.jpg"), ("camera1", "mid.jpg")},
            )

    def test_empty_scan_does_not_load_models(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(
                wildl_id, "DEFAULT_CSV", Path(temporary) / "absent.csv", create=True
            ),
            patch.object(wildl_id, "image_paths", return_value={}, create=True),
            patch.object(wildl_id, "process_images_with_pytorch_wildlife") as process,
        ):
            self.assertTrue(callable(getattr(wildl_id, "label_new_images", None)))
            self.assertTrue(wildl_id.label_new_images())
            process.assert_not_called()

    def test_model_failure_returns_failure_without_modifying_labels(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(
                wildl_id, "DEFAULT_CSV", Path(temporary) / "absent.csv", create=True
            ),
            patch.object(
                wildl_id,
                "image_paths",
                return_value={("camera1", "new.jpg"): Path(temporary) / "new.jpg"},
                create=True,
            ),
            patch.object(
                wildl_id,
                "process_images_with_pytorch_wildlife",
                side_effect=RuntimeError("fixture failure"),
            ),
        ):
            self.assertTrue(callable(getattr(wildl_id, "label_new_images", None)))
            self.assertFalse(wildl_id.label_new_images())


if __name__ == "__main__":
    unittest.main()
