import csv
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

notification_log = import_module("src.alerting.notification_log")
species = import_module("src.labelling.species")


class NotificationLogTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "logs" / "push_alerts.csv"

    def test_recent_notifications_are_newest_first_and_limited(self):
        start = datetime(2026, 11, 1, 12, tzinfo=UTC)
        for minute in range(7):
            notification_log.record_notification(
                f"Title {minute}",
                f"Message, with comma\nline {minute}",
                start + timedelta(minutes=minute),
                self.path,
            )

        recent = notification_log.recent_notifications(5, self.path)

        self.assertEqual(
            [item["title"] for item in recent],
            ["Title 6", "Title 5", "Title 4", "Title 3", "Title 2"],
        )
        self.assertEqual(recent[0]["message"], "Message, with comma\nline 6")
        self.assertEqual(recent[0]["sent"], start + timedelta(minutes=6))

    def test_missing_log_has_no_notifications(self):
        self.assertEqual(notification_log.recent_notifications(5, self.path), [])

    def test_old_multilingual_event_uses_german_for_new_dialect(self):
        translations = {
            "en-GB": {"title": "Fox", "message": "English"},
            "de": {"title": "Fuchs", "message": "Deutsch"},
            "swabian": {"title": "Fuchs", "message": "Schwäbisch"},
        }
        with patch.object(notification_log.i18n, "LANGUAGES", tuple(translations)):
            notification_log.record_notification(
                "Fox", "English", datetime.now(UTC), self.path,
                event_id="old-event", translations=translations,
            )
        with patch.object(
            notification_log.i18n, "LANGUAGES", (*translations, "ravensberg")
        ):
            item = notification_log.recent_notifications(1, self.path, language="ravensberg")[0]
        self.assertEqual((item["title"], item["message"]), ("Fuchs", "Deutsch"))

    def test_multilingual_event_is_idempotent_and_preserves_legacy_history_and_image(self):
        self.path.parent.mkdir(parents=True)
        with self.path.open("w", newline="", encoding="utf-8") as target:
            writer = csv.writer(target)
            writer.writerow(("sent", "title", "message"))
            writer.writerow(("2026-10-29T20:00:00+00:00", "Old", "Old message"))
        legacy = self.path.read_bytes()
        source = self.path.parent / "image.jpg"
        source.write_bytes(b"image contents")
        sent = datetime(2026, 10, 30, 20, tzinfo=UTC)
        translations = {
            "en-GB": {"title": "Fox", "message": "English"},
            "de": {"title": "Fuchs", "message": "Deutsch"},
            "swabian": {"title": "Fuchs", "message": "Schwäbisch"},
            "ravensberg": {"title": "Foss", "message": "Platt"},
        }
        for _ in range(2):
            notification_log.record_notification(
                "Fox", "English", sent, self.path, image_path=source,
                event_id="test-event", translations=translations,
            )
        source.unlink()
        recent = notification_log.recent_notifications(None, self.path, language="de")
        self.assertEqual([(row["title"], row["message"]) for row in recent], [
            ("Fuchs", "Deutsch"), ("Old", "Old message")
        ])
        image = notification_log.notification_image_path(recent[0]["image_file"], self.path)
        self.assertEqual(image.read_bytes(), b"image contents")
        self.assertEqual(
            notification_log.recent_notifications(1, self.path, language="swabian")[0]["message"],
            "Schwäbisch",
        )
        self.assertEqual(self.path.read_bytes(), legacy)

    def test_multilingual_event_write_failure_is_reported(self):
        translations = {
            language: {"title": "Title", "message": "Message"}
            for language in ("en-GB", "de", "swabian", "ravensberg")
        }
        with (
            patch.object(
                notification_log.state_storage, "write_json_atomic",
                side_effect=OSError("disk full"),
            ),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            notification_log.record_notification(
                "Title", "Message", datetime.now(UTC), self.path,
                event_id="test-event", translations=translations,
            )
        self.assertEqual(notification_log.recent_notifications(None, self.path), [])

    def test_attachment_snapshot_survives_source_deletion_and_preserves_csv_schema(
        self,
    ):
        sent = datetime(2026, 11, 2, 20, tzinfo=UTC)
        source = self.path.parent.parent / "photo.jpg"
        source.write_bytes(b"exact sent image")
        notification_log.record_notification(
            "Old", "Message", sent - timedelta(minutes=1), self.path
        )
        notification_log.record_notification(
            "New", "Message", sent, self.path, image_path=source
        )
        source.unlink()

        recent = notification_log.recent_notifications(None, self.path)
        cached = notification_log.notification_image_path(
            recent[0]["image_file"], self.path
        )

        self.assertEqual(cached.read_bytes(), b"exact sent image")
        self.assertTrue(recent[0]["attachment_recorded"])
        self.assertEqual(len(recent), 2)
        with self.path.open(newline="", encoding="utf-8") as handle:
            self.assertEqual(
                tuple(csv.DictReader(handle).fieldnames), notification_log.FIELDS
            )
        self.assertIsNone(
            notification_log.notification_image_path("../photo.jpg", self.path)
        )

    def test_failed_image_copy_is_recorded_without_allowing_legacy_guessing(self):
        notification_log.record_notification(
            "Image",
            "Message",
            datetime.now(UTC),
            self.path,
            image_path=self.path.parent / "missing.jpg",
        )

        recent = notification_log.recent_notifications(1, self.path)

        self.assertEqual(len(recent), 1)
        self.assertTrue(recent[0]["attachment_recorded"])
        self.assertIsNone(recent[0]["image_file"])

    def test_text_only_notifications_explicitly_have_no_image(self):
        notification_log.record_notification(
            "Text", "Message", datetime.now(UTC), self.path
        )

        recent = notification_log.recent_notifications(1, self.path)

        self.assertTrue(recent[0]["attachment_recorded"])
        self.assertIsNone(recent[0]["image_file"])

    def test_rolling_window_counts_all_recent_notifications_and_excludes_future(self):
        now = datetime(2026, 11, 2, 20, tzinfo=UTC)
        for index in range(7):
            notification_log.record_notification(
                f"Recent {index}", "Message", now - timedelta(minutes=index), self.path
            )
        notification_log.record_notification(
            "Boundary", "Message", now - timedelta(hours=24), self.path
        )
        notification_log.record_notification(
            "Old", "Message", now - timedelta(hours=24, seconds=1), self.path
        )
        notification_log.record_notification(
            "Future", "Message", now + timedelta(seconds=1), self.path
        )

        recent = notification_log.recent_notifications(
            None, self.path, hours=24, now=now
        )

        self.assertEqual(
            [item["title"] for item in recent],
            [f"Recent {index}" for index in range(7)] + ["Boundary"],
        )

    def test_legacy_species_body_uses_shared_timestamp_without_rewriting_log(
        self,
    ):
        sent = datetime(2026, 11, 2, 19, 14, tzinfo=UTC)
        notification_log.record_notification(
            "🐗 Wild boar at Grenzweg",
            "1 🐗 wild boar at 20:10 (02-11-2026)",
            sent,
            self.path,
        )
        original = self.path.read_bytes()

        recent = notification_log.recent_notifications(5, self.path)

        self.assertEqual(recent[0]["title"], "🐗 Wild boar at Grenzweg")
        self.assertEqual(recent[0]["message"], "🕒 2. Nov 26 20:10")
        self.assertEqual(self.path.read_bytes(), original)

    def test_summary_and_unrelated_bodies_are_not_shortened(self):
        sent = datetime(2026, 11, 2, 19, 14, tzinfo=UTC)
        for title, message, expected in (
            (
                "Wildl-ID daily summary",
                "Total: 3 sightings\nBy species: 3 wild boar",
                "Total: 3 sightings\nBy species: 3 wild boar",
            ),
            (
                "Test notification",
                "1 wild boar at 20:10 (02-11-2026)",
                "1 wild boar at 20:10 (02-11-2026)",
            ),
            (
                "🐗 Wild boar at Grenzweg",
                "20:10 (02-11-2026)",
                "🕒 2. Nov 26 20:10",
            ),
            (
                "🐗 Wild boar at Grenzweg",
                "🕒 2. Nov 26 20:10",
                "🕒 2. Nov 26 20:10",
            ),
        ):
            with self.subTest(title=title):
                notification_log.record_notification(title, message, sent, self.path)
                self.assertEqual(
                    notification_log.recent_notifications(1, self.path)[0]["message"],
                    expected,
                )

    def test_daily_summary_removes_second_clock_only_for_display(self):
        sent = datetime(2026, 12, 12, 7, tzinfo=UTC)
        for separator in ("-", "–"):
            message = (
                f"🕒 11. Dec 26 07:00 CET {separator} 🕒 12. Dec 26 07:00 CET\n"
                "Total: 3 sightings"
            )
            with self.subTest(separator=separator):
                notification_log.record_notification(
                    "Wildl-ID daily summary", message, sent, self.path
                )
                original = self.path.read_bytes()
                recent = notification_log.recent_notifications(1, self.path)
                self.assertEqual(
                    recent[0]["message"],
                    f"🕒 11. Dec 26 07:00 CET {separator} 12. Dec 26 07:00 CET\n"
                    "Total: 3 sightings",
                )
                self.assertEqual(self.path.read_bytes(), original)

        notification_log.record_notification("Other", message, sent, self.path)
        self.assertEqual(
            notification_log.recent_notifications(1, self.path)[0]["message"],
            message,
        )

    def test_daily_summary_uses_current_species_emojis_without_changing_history(self):
        message = (
            "🕒 11. Dec 26 07:00 CET – 12. Dec 26 07:00 CET\n"
            "Total: 4 sightings\n"
            "By species: 2 foxes 🦊, 1 roe deer 🦌, 1 wild boar 🐗\n"
            "Foxes at Oak: 2 foxes 🦊, 1 unknown species 🐾"
        )
        notification_log.record_notification(
            "Wildl-ID daily summary", message, datetime.now(UTC), self.path
        )
        original = self.path.read_bytes()
        with (
            patch.dict(
                species.LABEL_EMOJIS,
                {"fox": "🐈", "roe deer": "🐐", "wild boar": "🐻"},
            ),
            patch.object(species, "DEFAULT_EMOJI", "🐕"),
        ):
            recent = notification_log.recent_notifications(1, self.path)
        self.assertEqual(
            recent[0]["message"],
            "🕒 11. Dec 26 07:00 CET – 12. Dec 26 07:00 CET\n"
            "Total: 4 sightings\n"
            "By species: 2 foxes 🐈, 1 roe deer 🐐, 1 wild boar 🐻\n"
            "Foxes at Oak: 2 foxes 🐈, 1 unknown species 🐕",
        )
        self.assertEqual(self.path.read_bytes(), original)

    def test_notification_status_is_saved_and_read(self):
        status_path = self.path.with_name("push_alerts_status.json")
        checked = datetime(2026, 11, 1, 12, 30, tzinfo=UTC)

        notification_log.record_status(
            True,
            2,
            ("RuntimeError: request failed for https://ntfy.sh/private-topic",),
            checked,
            status_path,
        )

        self.assertEqual(
            notification_log.latest_status(status_path),
            {
                "checked": checked,
                "enabled": True,
                "sent": 2,
                "failures": ["RuntimeError"],
            },
        )

    def test_topic_status_identifies_secret_store_and_keeps_legacy_errors(self):
        status_path = self.path.with_name("push_alerts_status.json")
        checked = datetime(2026, 11, 1, 12, 30, tzinfo=UTC)
        for failure, expected in (
            (
                "RuntimeError: ntfy topic file is missing or unreadable",
                "ntfy topic file missing or unreadable",
            ),
            (
                "Daily summary: ValueError: ntfy topic file is invalid",
                "ntfy topic file invalid",
            ),
            (
                "RuntimeError: ntfy topic is missing from Secret Service or keyring unavailable or locked",
                "Secret Service topic missing or keyring locked/unavailable",
            ),
            (
                "Daily summary: RuntimeError: ntfy topic is missing from Secret Service or keyring unavailable or locked",
                "Secret Service topic missing or keyring locked/unavailable",
            ),
            (
                "RuntimeError: ntfy topic is missing from macOS Keychain",
                "Keychain topic missing",
            ),
        ):
            with self.subTest(failure=failure):
                notification_log.record_status(True, 0, (failure,), checked, status_path)
                status = notification_log.latest_status(status_path)
                self.assertEqual(status["failures"], [expected])

    def test_unwritable_log_does_not_raise(self):
        self.path.parent.parent.joinpath("logs").write_text("not a directory")

        notification_log.record_notification(
            "Title", "Message", datetime.now(UTC), self.path
        )

    def test_unwritable_status_does_not_raise(self):
        blocked_path = self.path.parent.parent / "blocked"
        blocked_path.write_text("not a directory", encoding="utf-8")

        notification_log.record_status(
            True, 1, (), datetime.now(UTC), blocked_path / "status.json"
        )


if __name__ == "__main__":
    unittest.main()
