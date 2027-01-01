import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib import import_module
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.labelling.label_data import HUMAN_COLUMNS
from src.labelling.species import GAME_SPECIES

publisher = import_module("src.labelling.publish_images")
build_force_upload_command = publisher.build_force_upload_command
build_sync_command = publisher.build_sync_command
publish_images = publisher.publish_images
run_aws = publisher.run_aws


class PublishImagesTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.images_directory = Path(self.temporary_directory.name) / "images"
        self.images_directory.mkdir()
        self.deleted_images_path = (
            Path(self.temporary_directory.name) / "labels" / "deleted_images.csv"
        )
        self.deleted_images_path.parent.mkdir()
        self.deleted_images_path.write_text(
            "location_id,image_file\n", encoding="utf-8"
        )

    def stack_output_result(self, outputs=None):
        if outputs is None:
            outputs = {
                "ImagesBucketName": "wildl-id-images-test",
                "CloudFrontDistributionId": "E123EXAMPLE",
            }
        response = {
            "Stacks": [
                {
                    "Outputs": [
                        {"OutputKey": key, "OutputValue": value}
                        for key, value in outputs.items()
                    ]
                }
            ]
        }
        return subprocess.CompletedProcess([], 0, json.dumps(response), "")

    def test_upload_generates_and_syncs_preview_files(self):
        image = self.images_directory / "2026" / "Wendeplatte" / "fox.jpg"
        image.parent.mkdir(parents=True)
        Image.new("RGB", (800, 600), "brown").save(image)
        commands = []

        def run_command(command, *_args, **_kwargs):
            commands.append(command)
            if command[:2] == ["aws", "cloudformation"]:
                return self.stack_output_result()
            return subprocess.CompletedProcess([], 0, "", "")

        with patch.object(publisher, "run_aws", side_effect=run_command):
            publish_images(
                "wildl-id-images", "wildl-id", "eu-central-1",
                self.images_directory, "upload", False, False, None,
            )

        preview = (
            self.images_directory.parent / "thumbnails"
            / "2026" / "Wendeplatte" / "fox.jpg.webp"
        )
        sync_commands = [command for command in commands if command[:3] == ["aws", "s3", "sync"]]
        self.assertTrue(preview.is_file())
        self.assertEqual(len(sync_commands), 2)
        self.assertIn("s3://wildl-id-images-test/images/", sync_commands[0])
        self.assertIn("s3://wildl-id-images-test/thumbnails/", sync_commands[1])

    def test_publisher_dry_run_reports_preview_work_without_writing_files(self):
        image = self.images_directory / "2026" / "Wendeplatte" / "fox.jpg"
        image.parent.mkdir(parents=True)
        Image.new("RGB", (800, 600), "brown").save(image)
        commands = []

        def run_command(command, *_args, **_kwargs):
            commands.append(command)
            if command[:2] == ["aws", "cloudformation"]:
                return self.stack_output_result()
            return subprocess.CompletedProcess([], 0, "dryrun", "")

        output = StringIO()
        with patch.object(publisher, "run_aws", side_effect=run_command):
            with redirect_stdout(output):
                publish_images(
                    "wildl-id-images", "wildl-id", "eu-central-1",
                    self.images_directory, "upload", False, True, None,
                )

        self.assertFalse((self.images_directory.parent / "thumbnails").exists())
        self.assertIn("1 planned", output.getvalue())
        self.assertFalse(
            any("s3://wildl-id-images-test/thumbnails/" in command for command in commands)
        )

    def test_force_upload_also_regenerates_and_uploads_its_preview(self):
        image = self.images_directory / "2026" / "Wendeplatte" / "fox.jpg"
        image.parent.mkdir(parents=True)
        Image.new("RGB", (800, 600), "brown").save(image)
        commands = []

        def run_command(command, *_args, **_kwargs):
            commands.append(command)
            if command[:2] == ["aws", "cloudformation"]:
                return self.stack_output_result()
            return subprocess.CompletedProcess([], 0, "", "")

        with patch.object(publisher, "run_aws", side_effect=run_command):
            publish_images(
                "wildl-id-images", "wildl-id", "eu-central-1",
                self.images_directory, "upload", False, False,
                "2026/Wendeplatte/fox.jpg",
            )

        preview = (
            self.images_directory.parent / "thumbnails"
            / "2026" / "Wendeplatte" / "fox.jpg.webp"
        )
        self.assertTrue(preview.is_file())
        self.assertTrue(
            any(
                command[:3] == ["aws", "s3", "cp"]
                and command[4] == (
                    "s3://wildl-id-images-test/thumbnails/2026/Wendeplatte/fox.jpg.webp"
                )
                for command in commands
            )
        )

    def test_deleted_source_preview_is_removed_before_thumbnail_sync(self):
        self.deleted_images_path.write_text(
            "location_id,image_file\nWendeplatte,fox.jpg\n",
            encoding="utf-8",
        )
        preview = (
            self.images_directory.parent / "thumbnails"
            / "2025" / "Wendeplatte" / "fox.jpg.webp"
        )
        preview.parent.mkdir(parents=True)
        Image.new("RGB", (40, 30), "brown").save(preview, format="WEBP")
        listings = {
            "images/": ["images/2025/Wendeplatte/fox.jpg"],
            "thumbnails/": ["thumbnails/2025/Wendeplatte/fox.jpg.webp"],
        }
        commands = []

        def run_command(command, *_args, **_kwargs):
            commands.append(command)
            if command[:2] == ["aws", "cloudformation"]:
                return self.stack_output_result()
            if command[:3] == ["aws", "s3api", "list-objects-v2"]:
                prefix = command[command.index("--prefix") + 1]
                contents = [{"Key": key} for key in listings[prefix]]
                return subprocess.CompletedProcess(
                    [],
                    0,
                    json.dumps({
                        "IsTruncated": False,
                        "KeyCount": len(contents),
                        "Contents": contents,
                    }),
                    "",
                )
            if command[:3] == ["aws", "s3", "sync"] and "thumbnails/" in command[4]:
                self.assertFalse(preview.exists())
            return subprocess.CompletedProcess([], 0, "", "")

        with patch.object(publisher, "run_aws", side_effect=run_command):
            publish_images(
                "wildl-id-images", "wildl-id", "eu-central-1",
                self.images_directory, "upload", False, False, None,
            )

        self.assertFalse(preview.exists())
        self.assertTrue(
            any(
                command[:3] == ["aws", "s3", "rm"]
                and command[3]
                == "s3://wildl-id-images-test/thumbnails/2025/Wendeplatte/fox.jpg.webp"
                for command in commands
            )
        )

    def test_irrelevant_image_removes_local_and_cloud_thumbnail_only(self):
        image = self.images_directory / "2026" / "Wendeplatte" / "fox.jpg"
        image.parent.mkdir(parents=True)
        Image.new("RGB", (800, 600), "brown").save(image)
        thumbnails_dir = self.images_directory.parent / "thumbnails"
        preview = thumbnails_dir / "2026" / "Wendeplatte" / "fox.jpg.webp"
        preview.parent.mkdir(parents=True)
        Image.new("RGB", (640, 480), "brown").save(preview, format="WEBP")
        human_labels = self.deleted_images_path.parent / "human_labels.csv"
        human_labels.write_text(
            ",".join(HUMAN_COLUMNS) + "\n"
            f"Wendeplatte,fox.jpg,,none\n",
            encoding="utf-8",
        )
        commands = []

        def run_command(command, *_args, **_kwargs):
            commands.append(command)
            if command[:2] == ["aws", "cloudformation"]:
                return self.stack_output_result()
            if command[:3] == ["aws", "s3api", "list-objects-v2"]:
                listing = {
                    "IsTruncated": False,
                    "KeyCount": 1,
                    "Contents": [
                        {"Key": "thumbnails/2026/Wendeplatte/fox.jpg.webp"}
                    ],
                }
                return subprocess.CompletedProcess([], 0, json.dumps(listing), "")
            return subprocess.CompletedProcess([], 0, "", "")

        with patch.object(publisher, "run_aws", side_effect=run_command):
            publish_images(
                "wildl-id-images", "wildl-id", "eu-central-1",
                self.images_directory, "upload", False, False, None,
            )

        self.assertTrue(image.exists())
        self.assertFalse(preview.exists())
        self.assertIn(
            [
                "aws", "s3", "rm",
                "s3://wildl-id-images-test/thumbnails/2026/Wendeplatte/fox.jpg.webp",
            ],
            commands,
        )

    def test_keyring_credential_process_returns_aws_json(self):
        helper = self.images_directory.parent / "secret-tool"
        helper.write_text(
            "#!/bin/sh\n"
            "case \"$5\" in\n"
            "  access-key-id) printf 'TESTACCESSKEY\\n';;\n"
            "  secret-access-key) printf 'test-secret-value\\n';;\n"
            "  *) exit 1;;\n"
            "esac\n",
            encoding="utf-8",
        )
        helper.chmod(0o700)
        provider = Path(publisher.__file__).with_name("aws_keyring_credentials.py")
        result = subprocess.run(
            [sys.executable, str(provider)],
            capture_output=True,
            text=True,
            env={**os.environ, "PATH": str(helper.parent)},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), {
            "Version": 1,
            "AccessKeyId": "TESTACCESSKEY",
            "SecretAccessKey": "test-secret-value",
        })

    def test_keyring_credential_process_fails_without_exposing_key(self):
        helper = self.images_directory.parent / "secret-tool"
        helper.write_text(
            "#!/bin/sh\n"
            "if [ \"$5\" = access-key-id ]; then printf 'TESTACCESSKEY\\n'; "
            "else printf 'sensitive detail' >&2; exit 1; fi\n",
            encoding="utf-8",
        )
        helper.chmod(0o700)
        provider = Path(publisher.__file__).with_name("aws_keyring_credentials.py")
        result = subprocess.run(
            [sys.executable, str(provider)],
            capture_output=True,
            text=True,
            env={**os.environ, "PATH": str(helper.parent)},
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("Secret Service", result.stderr)
        self.assertNotIn("sensitive detail", result.stderr)
        self.assertNotIn("TESTACCESSKEY", result.stderr)

    def test_keyring_credential_process_rejects_empty_secret(self):
        helper = self.images_directory.parent / "secret-tool"
        helper.write_text(
            "#!/bin/sh\n"
            "if [ \"$5\" = access-key-id ]; then printf 'TESTACCESSKEY\\n'; fi\n",
            encoding="utf-8",
        )
        helper.chmod(0o700)
        provider = Path(publisher.__file__).with_name("aws_keyring_credentials.py")
        result = subprocess.run(
            [sys.executable, str(provider)],
            capture_output=True,
            text=True,
            env={**os.environ, "PATH": str(helper.parent)},
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("secret-access-key", result.stderr)

    def test_sync_command_mirrors_image_prefix_with_deletions_and_checksums(self):
        command = build_sync_command(
            Path("/tmp/images"), "image-bucket", "upload", True, False
        )
        self.assertEqual(
            command,
            [
                "aws",
                "s3",
                "sync",
                "/tmp/images/",
                "s3://image-bucket/images/",
                "--checksum-algorithm",
                "SHA256",
                "--delete",
            ],
        )

    @patch.object(publisher, "run_aws")
    def test_publish_deletes_only_s3_images_in_deleted_ledger(self, run):
        self.deleted_images_path.write_text(
            "location_id,image_file\n"
            "Wendeplatte,image_0015526.jpg\n",
            encoding="utf-8",
        )
        listing = {
            "IsTruncated": False,
            "KeyCount": 2,
            "Contents": [
                {"Key": "images/2025/Wendeplatte/image_0015526.jpg"},
                {"Key": "images/2025/Wendeplatte/image_0015527.jpg"},
            ],
        }
        thumbnail_listing = {
            "IsTruncated": False,
            "KeyCount": 2,
            "Contents": [
                {"Key": "thumbnails/2025/Wendeplatte/image_0015526.jpg.webp"},
                {"Key": "thumbnails/2025/Wendeplatte/image_0015527.jpg.webp"},
            ],
        }
        run.side_effect = [
            self.stack_output_result({
                "ImagesBucketName": "image-bucket",
                "CloudFrontDistributionId": "E123EXAMPLE",
            }),
            subprocess.CompletedProcess([], 0, json.dumps(listing), ""),
            subprocess.CompletedProcess([], 0, json.dumps(thumbnail_listing), ""),
            subprocess.CompletedProcess([], 0, "", ""),
            subprocess.CompletedProcess([], 0, "", ""),
            subprocess.CompletedProcess([], 0, "", ""),
            subprocess.CompletedProcess([], 0, "", ""),
        ]
        publish_images(
            "wildl-id-images",
            "wildl-id",
            "eu-central-1",
            self.images_directory,
            direction="upload",
            delete_extraneous=False,
            dry_run=False,
            force_upload=None,
        )
        commands = [call.args[0] for call in run.call_args_list]
        remove_commands = [
            command for command in commands if command[:3] == ["aws", "s3", "rm"]
        ]
        self.assertEqual(
            remove_commands,
            [
                [
                    "aws",
                    "s3",
                    "rm",
                    "s3://image-bucket/images/2025/Wendeplatte/image_0015526.jpg",
                ],
                [
                    "aws",
                    "s3",
                    "rm",
                    "s3://image-bucket/thumbnails/2025/Wendeplatte/image_0015526.jpg.webp",
                ],
            ],
        )

    @patch.object(publisher, "run_aws")
    def test_dry_run_previews_tombstone_deletions_without_invalidating(self, run):
        self.deleted_images_path.write_text(
            "location_id,image_file\n"
            "Wendeplatte,image_0015526.jpg\n",
            encoding="utf-8",
        )
        tombstoned = (
            self.images_directory
            / "2025"
            / "Wendeplatte"
            / "image_0015526.jpg"
        )
        tombstoned.parent.mkdir(parents=True)
        tombstoned.write_bytes(b"deleted")
        listing = {
            "IsTruncated": False,
            "KeyCount": 1,
            "Contents": [
                {"Key": "images/2025/Wendeplatte/image_0015526.jpg"},
            ],
        }
        thumbnail_listing = {
            "IsTruncated": False,
            "KeyCount": 1,
            "Contents": [
                {"Key": "thumbnails/2025/Wendeplatte/image_0015526.jpg.webp"},
            ],
        }
        run.side_effect = [
            self.stack_output_result(),
            subprocess.CompletedProcess([], 0, json.dumps(listing), ""),
            subprocess.CompletedProcess([], 0, json.dumps(thumbnail_listing), ""),
            subprocess.CompletedProcess([], 0, "dryrun: delete", ""),
            subprocess.CompletedProcess([], 0, "dryrun: delete", ""),
            subprocess.CompletedProcess([], 0, "dryrun: upload", ""),
        ]

        publish_images(
            "wildl-id-images",
            "wildl-id",
            "eu-central-1",
            self.images_directory,
            direction="upload",
            delete_extraneous=False,
            dry_run=True,
            force_upload=None,
        )

        commands = [call.args[0] for call in run.call_args_list]
        remove_commands = [
            command for command in commands if command[:3] == ["aws", "s3", "rm"]
        ]
        self.assertEqual(len(remove_commands), 2)
        self.assertTrue(all(command[-1] == "--dryrun" for command in remove_commands))
        sync_command = next(
            command for command in commands if command[:3] == ["aws", "s3", "sync"]
        )
        self.assertIn("--exclude", sync_command)
        self.assertIn("2025/Wendeplatte/image_0015526.jpg", sync_command)
        self.assertFalse(any("cloudfront" in command for command in commands))

    @patch.object(publisher, "run_aws")
    def test_publish_removes_local_tombstones_before_sync(self, run):
        tombstoned = (
            self.images_directory
            / "2026"
            / "Wendeplatte"
            / "image_0015526.jpg"
        )
        retained = (
            self.images_directory
            / "2026"
            / "Wendeplatte"
            / "image_0015527.jpg"
        )
        tombstoned.parent.mkdir(parents=True)
        tombstoned.write_bytes(b"deleted")
        Image.new("RGB", (100, 60), "blue").save(retained)
        self.deleted_images_path.write_text(
            "location_id,image_file\n"
            "Wendeplatte,image_0015526.jpg\n",
            encoding="utf-8",
        )
        listing = {
            "IsTruncated": False,
            "KeyCount": 1,
            "Contents": [
                {"Key": "images/2026/Wendeplatte/image_0015526.jpg"},
            ],
        }

        def run_command(command, *_args, **_kwargs):
            if command[:2] == ["aws", "cloudformation"]:
                return self.stack_output_result({
                    "ImagesBucketName": "image-bucket",
                    "CloudFrontDistributionId": "E123EXAMPLE",
                })
            if command[:3] == ["aws", "s3", "sync"]:
                self.assertFalse(tombstoned.exists())
            if command[:3] == ["aws", "s3api", "list-objects-v2"]:
                prefix = command[command.index("--prefix") + 1]
                contents = listing["Contents"] if prefix == "images/" else []
                response = {
                    "IsTruncated": False,
                    "KeyCount": len(contents),
                    "Contents": contents,
                }
                return subprocess.CompletedProcess([], 0, json.dumps(response), "")
            return subprocess.CompletedProcess([], 0, "", "")

        run.side_effect = run_command
        publish_images(
            "wildl-id-images",
            "wildl-id",
            "eu-central-1",
            self.images_directory,
            direction="upload",
            delete_extraneous=False,
            dry_run=False,
            force_upload=None,
        )

        self.assertFalse(tombstoned.exists())
        self.assertTrue(retained.exists())

    @patch.object(publisher, "run_aws")
    def test_upload_skips_irrelevant_images_but_download_keeps_them(self, run):
        human_labels = self.deleted_images_path.parent / "human_labels.csv"
        human_labels.write_text(
            ",".join(HUMAN_COLUMNS) + "\n"
            f"Wendeplatte,image_keep.jpg,,{next(iter(GAME_SPECIES))}\n"
            "Wendeplatte,image_none.jpg,,none\n",
            encoding="utf-8",
        )
        for name in ("image_keep.jpg", "image_none.jpg", "image_unlabelled.jpg"):
            path = self.images_directory / "2026" / "Wendeplatte" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (100, 60), "blue").save(path)

        def run_command(command, *_args, **_kwargs):
            if command[:2] == ["aws", "cloudformation"]:
                return self.stack_output_result()
            if command[:3] == ["aws", "s3api", "list-objects-v2"]:
                return subprocess.CompletedProcess(
                    [], 0,
                    json.dumps({"IsTruncated": False, "KeyCount": 0, "Contents": []}),
                    "",
                )
            return subprocess.CompletedProcess([], 0, "", "")

        run.side_effect = run_command

        publish_images(
            "wildl-id-images", "wildl-id", "eu-central-1", self.images_directory,
            direction="upload", delete_extraneous=True, dry_run=False, force_upload=None,
        )
        upload = next(
            call.args[0] for call in run.call_args_list
            if call.args[0][:3] == ["aws", "s3", "sync"]
        )
        self.assertIn("--exclude", upload)
        excluded = [upload[index + 1] for index, value in enumerate(upload) if value == "--exclude"]
        self.assertEqual(excluded, ["2026/Wendeplatte/image_none.jpg"])
        self.assertTrue((self.images_directory / "2026/Wendeplatte/image_none.jpg").exists())

        run.reset_mock()
        run.side_effect = None
        run.return_value = self.stack_output_result()
        publish_images(
            "wildl-id-images", "wildl-id", "eu-central-1", self.images_directory,
            direction="download", delete_extraneous=False, dry_run=False, force_upload=None,
        )
        download = next(
            call.args[0] for call in run.call_args_list
            if call.args[0][:3] == ["aws", "s3", "sync"]
        )
        self.assertNotIn("--exclude", download)

    def test_sync_command_dry_run_adds_aws_cli_dryrun_flag(self):
        command = build_sync_command(
            Path("/tmp/images"), "image-bucket", "upload", True, True
        )

        self.assertIn("--dryrun", command)
        self.assertIn("--delete", command)

    def test_sync_command_adds_multiline_progress_when_requested(self):
        command = build_sync_command(
            Path("/tmp/images"), "image-bucket", "upload", False, False, progress=True
        )

        self.assertIn("--progress-multiline", command)

    @patch("src.labelling.publish_images.subprocess.run")
    def test_run_aws_streams_progress_instead_of_capturing_it(self, run):
        run.return_value = subprocess.CompletedProcess([], 0)

        run_aws(
            ["aws", "s3", "sync"],
            "wildl-id",
            "eu-central-1",
            stream_output=True,
        )

        run.assert_called_once_with(
            [
                "aws",
                "s3",
                "sync",
                "--profile",
                "wildl-id",
                "--region",
                "eu-central-1",
                "--no-cli-pager",
            ],
            check=True,
            text=True,
        )

    def test_force_upload_command_targets_only_the_requested_image(self):
        image = self.images_directory / "2026" / "Camera A" / "fox 1.jpg"
        image.parent.mkdir(parents=True)
        image.write_bytes(b"image")

        command = build_force_upload_command(
            self.images_directory, "image-bucket", "2026/Camera A/fox 1.jpg"
        )

        self.assertEqual(
            command,
            [
                "aws",
                "s3",
                "cp",
                str(image),
                "s3://image-bucket/images/2026/Camera A/fox 1.jpg",
                "--checksum-algorithm",
                "SHA256",
            ],
        )

    def test_force_upload_rejects_paths_outside_images(self):
        with self.assertRaises(ValueError):
            build_force_upload_command(
                self.images_directory, "image-bucket", "../outside.jpg"
            )

    @patch("src.labelling.publish_images.subprocess.run")
    def test_dry_run_never_invalidates_cloudfront(self, run):
        run.side_effect = [
            self.stack_output_result(),
            subprocess.CompletedProcess([], 0, "dryrun: upload", ""),
        ]

        output = StringIO()
        with redirect_stdout(output):
            publish_images(
                "wildl-id-images",
                "wildl-id",
                "eu-central-1",
                self.images_directory,
                direction="upload",
                delete_extraneous=True,
                dry_run=True,
                force_upload=None,
            )

        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(len(commands), 2)
        self.assertIn("--dryrun", commands[1])
        self.assertFalse(any("cloudfront" in command for command in commands))
        self.assertNotIn('"Stacks"', output.getvalue())

    @patch("src.labelling.publish_images.subprocess.run")
    def test_missing_stack_outputs_stop_before_sync(self, run):
        run.return_value = self.stack_output_result({"ImagesBucketName": "bucket"})

        with self.assertRaisesRegex(RuntimeError, "CloudFrontDistributionId"):
            publish_images(
                "wildl-id-images",
                "wildl-id",
                "eu-central-1",
                self.images_directory,
                direction="upload",
                delete_extraneous=True,
                dry_run=True,
                force_upload=None,
            )

        self.assertEqual(run.call_count, 1)

    @patch("src.labelling.publish_images.subprocess.run")
    def test_failed_sync_does_not_invalidate_cloudfront(self, run):
        run.side_effect = [
            self.stack_output_result(),
            subprocess.CalledProcessError(1, ["aws", "s3", "sync"]),
        ]

        with self.assertRaises(subprocess.CalledProcessError):
            publish_images(
                "wildl-id-images",
                "wildl-id",
                "eu-central-1",
                self.images_directory,
                direction="upload",
                delete_extraneous=True,
                dry_run=False,
                force_upload=None,
            )

        commands = [call.args[0] for call in run.call_args_list]
        self.assertFalse(any("cloudfront" in command for command in commands))

    @patch("src.labelling.publish_images.subprocess.run")
    def test_successful_sync_invalidates_cloudfront(self, run):
        run.side_effect = [
            self.stack_output_result(),
            subprocess.CompletedProcess([], 0, "", ""),
            subprocess.CompletedProcess([], 0, "", ""),
        ]

        publish_images(
            "wildl-id-images",
            "wildl-id",
            "eu-central-1",
            self.images_directory,
            direction="upload",
            delete_extraneous=True,
            dry_run=False,
            force_upload=None,
        )

        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(len(commands), 3)
        self.assertEqual(commands[2][:3], ["aws", "cloudfront", "create-invalidation"])
        self.assertIn("E123EXAMPLE", commands[2])
        self.assertIn("/*", commands[2])

    @patch("time.sleep")
    @patch("src.labelling.publish_images.subprocess.run")
    def test_progress_waits_for_cloudfront_invalidation_completion(self, run, sleep):
        invalidation_result = subprocess.CompletedProcess(
            [], 0, json.dumps({"Invalidation": {"Id": "I123EXAMPLE"}}), ""
        )
        run.side_effect = [
            self.stack_output_result(),
            subprocess.CompletedProcess([], 0),
            invalidation_result,
            subprocess.CompletedProcess([], 0, "InProgress", ""),
            subprocess.CompletedProcess([], 0, "Completed", ""),
        ]
        output = StringIO()

        with redirect_stdout(output):
            publish_images(
                "wildl-id-images",
                "wildl-id",
                "eu-central-1",
                self.images_directory,
                direction="upload",
                delete_extraneous=True,
                dry_run=False,
                force_upload=None,
                progress=True,
            )

        commands = [call.args[0] for call in run.call_args_list]
        self.assertIn("I123EXAMPLE", commands[-2])
        self.assertIn("get-invalidation", commands[-2])
        self.assertIn("InProgress", output.getvalue())
        self.assertIn("Completed", output.getvalue())
        sleep.assert_called_once_with(20)


if __name__ == "__main__":
    unittest.main()
