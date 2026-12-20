import csv
import json
import tempfile
import unittest
from datetime import UTC, datetime, timedelta, timezone
from importlib import import_module
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo

from PIL import Image

alerts = import_module("src.alerting.push_alerts")
notification_log = import_module("src.alerting.notification_log")

CET = timezone(timedelta(hours=1))
NOW = datetime(2026, 10, 30, 21, 0, tzinfo=CET)


class PushAlertTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.notification_log = root / "push_alerts.csv"
        log_patch = patch.object(notification_log, "LOG_PATH", self.notification_log)
        log_patch.start()
        self.addCleanup(log_patch.stop)
        self.images = root / "images"
        self.config = root / "push-alerts.json"
        self.state = root / "state.json"
        self.config.write_text("{}", encoding="utf-8")
        self.topic = root / "ntfy-topic"
        self.topic.write_text("topic-x\n", encoding="utf-8")
        topics_patch = patch.object(
            alerts, "_read_ntfy_topics",
            side_effect=lambda: {"en-GB": alerts.topic_settings.read_topic(self.topic)},
            create=True,
        )
        topics_patch.start()
        self.addCleanup(topics_patch.stop)
        self.analysed = []
        self.results = {}
        self.published = []
        self.factory_calls = 0

    def test_language_topics_are_private_distinct_and_all_required(self):
        root = Path(self.temp.name)
        paths = {
            language: root / f"topic-{language}"
            for language in ("en-GB", "de", "swabian", "ravensberg")
        }
        for language, path in paths.items():
            path.write_text(f"fake-{language}\n", encoding="utf-8")
            path.chmod(0o600)
        self.assertEqual(
            alerts.topic_settings.read_topics(paths),
            {language: f"fake-{language}" for language in paths},
        )
        with self.assertRaisesRegex(ValueError, "languages"):
            alerts.topic_settings.read_topics({"en-GB": paths["en-GB"]})
        paths["de"].write_text("fake-en-GB\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "distinct") as error:
            alerts.topic_settings.read_topics(paths)
        self.assertNotIn("fake-en-GB", str(error.exception))
        paths["de"].write_text("fake-de\n", encoding="utf-8")
        paths["de"].chmod(0o644)
        with self.assertRaisesRegex(ValueError, "private"):
            alerts.topic_settings.read_topics(paths)
        paths["de"].chmod(0o600)
        paths["de"].unlink()
        with self.assertRaisesRegex(RuntimeError, "missing or unreadable"):
            alerts.topic_settings.read_topics(paths)
        paths["de"].symlink_to(paths["en-GB"])
        with self.assertRaisesRegex(ValueError, "private"):
            alerts.topic_settings.read_topics(paths)

    def test_capture_time_respects_explicit_exif_offset(self):
        import piexif

        path = self.images / "offset.jpg"
        path.parent.mkdir(parents=True)
        exif = piexif.dump(
            {"Exif": {
                piexif.ExifIFD.DateTimeOriginal: b"2026:07:01 21:00:00",
                piexif.ExifIFD.OffsetTimeOriginal: b"+02:00",
            }}
        )
        Image.new("RGB", (8, 8)).save(path, exif=exif)

        self.assertEqual(
            alerts._capture_time(path).astimezone(UTC),
            datetime(2026, 7, 1, 19, tzinfo=UTC),
        )

    def image(self, name, captured, location="Wendeplatte", result=("wild boar",)):
        path = self.images / "2026" / location / name
        path.parent.mkdir(parents=True, exist_ok=True)
        exif = Image.Exif()
        exif[0x0132] = captured.strftime("%Y:%m:%d %H:%M:%S")
        Image.new("RGB", (8, 8)).save(path, exif=exif)
        self.results[path] = result
        return path

    def analyser_factory(self, min_confidence):
        self.factory_calls += 1

        def analyse(path):
            self.analysed.append(path.name)
            return self.results[path]

        return analyse

    def run_alerts(self, publisher=None):
        return alerts.send_push_alerts(
            self.config,
            self.state,
            self.images,
            analyser_factory=self.analyser_factory,
            publisher=publisher or (lambda *args: self.published.append(args)),
            now=NOW,
        )

    def test_missing_config_disables_alerts(self):
        self.config.unlink()

        result = self.run_alerts()

        self.assertFalse(result.enabled)
        self.assertFalse(self.state.exists())

    def test_sender_reads_topic_from_private_file_without_secret_service(self):
        topic_file = Path(self.temp.name) / "ntfy-topic"
        topic_file.write_text("test-topic\n", encoding="utf-8")
        with patch("subprocess.run", side_effect=AssertionError("secret store used")):
            result = alerts.send_push_alerts(
                self.config, self.state, self.images, now=NOW
            )
        self.assertTrue(result.enabled)
        self.assertEqual(result.failures, ())
        self.assertTrue(self.state.exists())

    def test_sender_rejects_missing_or_invalid_topic_file(self):
        topic_file = Path(self.temp.name) / "invalid-topic"
        with patch.object(
            alerts, "_read_ntfy_topics",
            side_effect=lambda: {"en-GB": alerts.topic_settings.read_topic(topic_file)},
        ):
            for content in (None, "", "not a valid topic"):
                with self.subTest(content=content):
                    if content is not None:
                        topic_file.write_text(content, encoding="utf-8")
                    result = alerts.send_push_alerts(
                        self.config, self.state, self.images, now=NOW
                    )
                    self.assertTrue(result.failures)
                    self.assertFalse(self.state.exists())

    def test_disabled_configuration_sends_neither_alerts_nor_daily_summary(self):
        self.config.write_text(
            json.dumps({"enabled": False, "daily_summary": True}),
            encoding="utf-8",
        )
        result = self.run_alerts()
        self.assertFalse(result.enabled)
        self.assertEqual(result.sent, 0)
        self.assertEqual(result.failures, ())
        self.assertEqual(self.published, [])
        self.assertFalse(self.state.exists())

    def test_default_alert_configuration_comes_from_project(self):
        project = Path(__file__).resolve().parents[1]
        with (
            patch.object(alerts, "CONFIG_PATH", project / "config/push-alerts.json"),
            patch.object(
                alerts, "_read_ntfy_topics",
                return_value={"en-GB": "test-en", "de": "test-de", "swabian": "test-sw"},
            ),
        ):
            result = alerts.send_push_alerts(
                state_path=self.state,
                images_dir=self.images,
                now=NOW,
                publisher=lambda *_: self.fail("Unexpected notification"),
            )
        self.assertTrue(result.enabled)
        self.assertEqual(result.failures, ())
        self.assertEqual(alerts.CONFIG_PATH, project / "config/push-alerts.json")

    def test_first_run_marks_existing_images_seen_without_alerts(self):
        self.image("image_0000001.jpg", NOW)

        result = self.run_alerts()
        second = self.run_alerts()

        self.assertEqual((result.sent, second.sent), (0, 0))
        self.assertEqual(self.published, [])
        self.assertEqual(self.factory_calls, 0)

    def test_new_target_species_is_published_once(self):
        self.run_alerts()
        self.image("image_0000002.jpg", NOW - timedelta(minutes=5))
        self.image(
            "image_0000003.jpg",
            NOW - timedelta(minutes=4),
            location="Douglasien",
            result=["raccoon", "raccoon", "fox"],
        )
        self.image("image_0000004.jpg", NOW, result=["roe deer"])

        result = self.run_alerts()
        again = self.run_alerts()

        self.assertEqual((result.sent, result.failures), (2, ()))
        self.assertEqual(again.sent, 0)
        sent = [
            (server, topic, alert.location, alert.species, alert.count)
            for server, topic, alert in self.published
        ]
        self.assertEqual(
            sent,
            [
                ("https://ntfy.sh", "topic-x", "Wendeplatte", "wild boar", 1),
                ("https://ntfy.sh", "topic-x", "Douglasien", "raccoon", 2),
            ],
        )
        self.assertEqual(self.factory_calls, 1)
        logged = notification_log.recent_notifications(5, self.notification_log)
        self.assertTrue(all(item["image_file"] for item in logged))
        self.assertEqual(
            [(item["title"], item["message"]) for item in logged],
            [
                (
                    "🦝 Raccoons at Douglasien",
                    "🕒 30. Oct 26 20:56",
                ),
                (
                    "🐗 Wild boar at Wendeplatte",
                    "🕒 30. Oct 26 20:55",
                ),
            ],
        )

    def test_alert_text_has_emoji_only_in_title_and_timestamp_body(self):
        alerts_to_format = (
            (
                alerts.Alert("Wendeplatte", "wild boar", 1, NOW, None),
                (
                    "🐗 Wild boar at Wendeplatte",
                    "🕒 30. Oct 26 21:00",
                ),
            ),
            (
                alerts.Alert("Douglasien", "raccoon", 2, NOW, None),
                (
                    "🦝 Raccoons at Douglasien",
                    "🕒 30. Oct 26 21:00",
                ),
            ),
            (
                alerts.Alert("Madenhäule", "roe deer", 3, NOW, None),
                (
                    "🦌 Roe deer at Madenhäule",
                    "🕒 30. Oct 26 21:00",
                ),
            ),
        )

        for alert, expected in alerts_to_format:
            with self.subTest(species=alert.species, count=alert.count):
                self.assertEqual(alerts.alert_text(alert), expected)

    def test_cooldown_suppresses_repeat_alerts_per_site_and_species(self):
        self.run_alerts()
        self.image("image_0000002.jpg", NOW - timedelta(minutes=40))
        self.image("image_0000003.jpg", NOW - timedelta(minutes=20))
        self.image("image_0000004.jpg", NOW)

        result = self.run_alerts()

        self.assertEqual(result.sent, 2)
        self.assertEqual(
            [alert.captured for _, _, alert in self.published],
            [NOW - timedelta(minutes=40), NOW],
        )

    def test_old_images_are_skipped_without_analysis(self):
        self.run_alerts()
        self.image("image_0000002.jpg", NOW - timedelta(hours=4))

        result = self.run_alerts()

        self.assertEqual(result.sent, 0)
        self.assertEqual(self.analysed, [])

    def test_old_seen_images_are_archived_without_duplicate_alerts(self):
        self.image("old.jpg", NOW - timedelta(days=70))
        self.image("recent.jpg", NOW - timedelta(days=30))
        self.image("boundary.jpg", datetime(2026, 8, 30, 21, tzinfo=CET))
        self.state.write_text(
            json.dumps({
                "seen": {"Wendeplatte": ["old.jpg", "recent.jpg", "boundary.jpg", "missing.jpg"]},
                "last_alerts": {
                    "old": (NOW - timedelta(days=70)).isoformat(),
                    "recent": (NOW - timedelta(days=1)).isoformat(),
                    "unknown": "invalid",
                },
            }),
            encoding="utf-8",
        )

        self.run_alerts()
        stored = json.loads(self.state.read_text())
        self.assertEqual(
            set(stored["seen"]["Wendeplatte"]),
            {"recent.jpg", "boundary.jpg", "missing.jpg"},
        )
        self.assertEqual(alerts._load_state(self.state)["archive"]["Wendeplatte"], {"old.jpg"})
        self.assertEqual(set(stored["last_alerts"]), {"recent", "unknown"})

        self.assertEqual(self.run_alerts().sent, 0)
        self.assertEqual(self.analysed, [])

    def test_default_alert_state_migrates_existing_seen_history(self):
        legacy = self.state.parent / "legacy" / "state.json"
        legacy.parent.mkdir()
        legacy.write_text(
            json.dumps({"seen": {"Wendeplatte": ["existing.jpg"]}, "last_alerts": {}}),
            encoding="utf-8",
        )
        self.image("existing.jpg", NOW)
        self.image("new.jpg", NOW)
        new_state = self.state.parent / "logs" / "state" / "push-alerts.json"
        with (
            patch.object(alerts, "STATE_PATH", new_state),
            patch.object(alerts, "LEGACY_STATE_PATH", legacy, create=True),
        ):
            result = alerts._send_species_alerts(
                self.config,
                images_dir=self.images,
                analyser_factory=self.analyser_factory,
                publisher=lambda *args: self.published.append(args),
                now=NOW,
            )
        self.assertEqual(result.sent, 1)
        self.assertEqual(self.analysed, ["new.jpg"])
        self.assertTrue(new_state.exists())
        self.assertTrue(legacy.exists())

    def test_image_is_attached_by_default(self):
        self.run_alerts()
        path = self.image("image_0000002.jpg", NOW)

        self.run_alerts()

        self.assertEqual(self.published[0][2].image_path, path)

    def test_failed_publish_is_retried_next_run(self):
        self.run_alerts()
        self.image("image_0000002.jpg", NOW)

        def failing(*args):
            raise OSError("offline")

        failed = self.run_alerts(publisher=failing)
        self.assertEqual(
            notification_log.latest_status(),
            {
                "checked": NOW,
                "enabled": True,
                "sent": 0,
                "failures": ["OSError"],
            },
        )
        retried = self.run_alerts()

        self.assertEqual(len(failed.failures), 1)
        self.assertIn("offline", failed.failures[0])
        self.assertEqual(retried.sent, 1)

    def test_partial_delivery_retries_only_unconfirmed_topics_after_restart(self):
        topics = {
            "en-GB": "fake-en", "de": "fake-de", "swabian": "fake-sw",
            "ravensberg": "fake-ravensberg",
        }
        attempts = []

        def publisher(server, topic, alert):
            attempts.append((topic, alert))
            if topic == topics["de"]:
                raise OSError("offline")

        with patch.object(alerts, "_read_ntfy_topics", return_value=topics, create=True):
            self.run_alerts()
            image = self.image("partial.jpg", NOW, result=["wild boar"])
            first = self.run_alerts(publisher=publisher)
            self.assertEqual(first.sent, 0)
            self.assertTrue(any("de" in failure and "offline" in failure for failure in first.failures))
            self.assertEqual({topic for topic, _ in attempts}, set(topics.values()))
            self.assertEqual({alert.image_path for _, alert in attempts}, {image})
            state_text = self.state.read_text(encoding="utf-8")
            for topic in topics.values():
                self.assertNotIn(topic, state_text)
            self.assertEqual(len(notification_log.recent_notifications(5, self.notification_log)), 1)
            attempts.clear()
            second = self.run_alerts(
                publisher=lambda server, topic, alert: attempts.append((topic, alert))
            )
            self.assertEqual(second.sent, 1)
            self.assertEqual(second.failures, ())
            self.assertEqual([topic for topic, _ in attempts], [topics["de"]])
            self.assertEqual(attempts[0][1].language, "de")
            self.assertEqual(self.analysed.count("partial.jpg"), 1)
            self.assertEqual(len(notification_log.recent_notifications(5, self.notification_log)), 1)
            attempts.clear()
            self.assertEqual(self.run_alerts(
                publisher=lambda server, topic, alert: attempts.append((topic, alert))
            ).sent, 0)
            self.assertEqual(attempts, [])

    def test_partial_delivery_tracks_rotated_topics_without_exposing_them(self):
        topics = {"en-GB": "fake-en", "de": "fake-de", "swabian": "fake-sw"}
        attempts = []

        def publisher(server, topic, alert):
            attempts.append(topic)
            if topic == "fake-sw":
                raise OSError("failed at https://ntfy.example/fake-sw")

        with patch.object(alerts, "_read_ntfy_topics", return_value=topics):
            self.run_alerts()
            self.image("rotation.jpg", NOW)
            first = self.run_alerts(publisher=publisher)
            self.assertEqual(first.sent, 0)
            self.assertNotIn("fake-sw", " ".join(first.failures))
            topics["de"] = "fake-new-de"
            attempts.clear()
            second = self.run_alerts(
                publisher=lambda server, topic, alert: attempts.append(topic)
            )
        self.assertEqual(second.sent, 1)
        self.assertCountEqual(attempts, ["fake-new-de", "fake-sw"])
        self.assertEqual(len(notification_log.recent_notifications(5, self.notification_log)), 1)
        state_text = self.state.read_text(encoding="utf-8")
        for topic in (*topics.values(), "fake-de"):
            self.assertNotIn(topic, state_text)

    def test_history_attachment_failure_does_not_repeat_confirmed_deliveries(self):
        topics = {"en-GB": "fake-en", "de": "fake-de", "swabian": "fake-sw"}
        attempts = []
        with patch.object(alerts, "_read_ntfy_topics", return_value=topics):
            self.run_alerts()
            image = self.image("missing-attachment.jpg", NOW)

            def publisher(server, topic, alert):
                attempts.append(topic)
                if len(attempts) == 3:
                    image.unlink()

            failed = self.run_alerts(publisher=publisher)
            self.assertEqual(failed.sent, 0)
            self.assertTrue(any("history" in failure for failure in failed.failures))
            self.image("missing-attachment.jpg", NOW)
            attempts.clear()
            retried = self.run_alerts(
                publisher=lambda server, topic, alert: attempts.append(topic)
            )
        self.assertEqual(retried.sent, 1)
        self.assertEqual(retried.failures, ())
        self.assertEqual(attempts, [])
        self.assertEqual(len(notification_log.recent_notifications(5, self.notification_log)), 1)

    def test_multiple_species_keep_separate_pending_delivery_state(self):
        topics = {"en-GB": "fake-en", "de": "fake-de", "swabian": "fake-sw"}
        attempts = []

        def publisher(server, topic, alert):
            attempts.append((alert.species, topic))
            if alert.species == "wild boar" and topic == "fake-de":
                raise OSError("offline")

        with patch.object(alerts, "_read_ntfy_topics", return_value=topics):
            self.run_alerts()
            self.image("two-species.jpg", NOW, result=["wild boar", "raccoon"])
            first = self.run_alerts(publisher=publisher)
            self.assertEqual(first.sent, 1)
            self.assertEqual(len(attempts), 6)
            self.assertEqual(len(notification_log.recent_notifications(5, self.notification_log)), 2)
            attempts.clear()
            second = self.run_alerts(
                publisher=lambda server, topic, alert: attempts.append((alert.species, topic))
            )
        self.assertEqual(second.sent, 1)
        self.assertEqual(attempts, [("wild boar", "fake-de")])
        self.assertEqual(self.analysed.count("two-species.jpg"), 1)
        self.assertEqual(len(notification_log.recent_notifications(5, self.notification_log)), 2)

    def test_history_uses_first_success_time_after_delayed_retry(self):
        self.run_alerts()
        self.image("delayed.jpg", NOW)
        first = self.run_alerts(publisher=lambda *args: (_ for _ in ()).throw(OSError("offline")))
        self.assertTrue(first.failures)
        later = NOW + timedelta(days=1)
        retried = alerts.send_push_alerts(
            self.config, self.state, self.images,
            analyser_factory=self.analyser_factory,
            publisher=lambda *args: None,
            now=later,
        )
        self.assertEqual(retried.sent, 1)
        notifications = notification_log.recent_notifications(
            5, self.notification_log, hours=24, now=later
        )
        self.assertEqual([item["sent"] for item in notifications], [later])

    def test_configured_species_control_immediate_alerts(self):
        self.config.write_text('{"species": ["fox"]}', encoding="utf-8")
        self.run_alerts()
        self.image("fox.jpg", NOW, result=["fox", "wild boar"])

        result = self.run_alerts()

        self.assertEqual((result.sent, result.failures), (1, ()))
        self.assertEqual(self.published[0][2].species, "fox")

    def test_config_rejects_plain_http_server(self):
        self.config.write_text(
            json.dumps({"server": "http://ntfy.example"}), encoding="utf-8"
        )

        result = self.run_alerts()

        self.assertIn("https", result.failures[0])

    def test_ntfy_request_attaches_image_with_utf8_query(self):
        path = self.image("image_0000002.jpg", NOW, location="Madenhäule")
        alert = alerts.Alert("Madenhäule", "wild boar", 3, NOW, path)

        request = alerts.ntfy_request("https://ntfy.sh", "topic x", alert)

        url = urlsplit(request.full_url)
        query = parse_qs(url.query)
        self.assertEqual(request.get_method(), "PUT")
        self.assertEqual(url.path, "/topic%20x")
        self.assertEqual(query["title"], ["🐗 Wild boars at Madenhäule"])
        self.assertEqual(query["message"], ["🕒 30. Oct 26 21:00"])
        self.assertNotIn("tags", query)
        self.assertEqual(query["filename"], ["image_0000002.jpg"])
        self.assertEqual(request.data, path.read_bytes())

    def test_sighting_requests_translate_title_and_month_without_changing_attachment(self):
        path = self.image("deer.jpg", NOW, location="Madenhäule")
        for language, title, month in (
            ("en-GB", "🐗 Wild boars at Madenhäule", "Oct"),
            ("de", "🐗 Wildschweine bei Madenhäule", "Okt"),
            ("swabian", "🐗 Wildsäu bei Madenhäule", "Okt"),
            ("ravensberg", "🐗 Wildschweine bi Madenhäule", "Okt"),
        ):
            with self.subTest(language=language):
                alert = alerts.Alert("Madenhäule", "wild boar", 3, NOW, path, language)
                request = alerts.ntfy_request("https://ntfy.sh", "fake-topic", alert)
                query = parse_qs(urlsplit(request.full_url).query)
                self.assertEqual(query["title"], [title])
                self.assertEqual(query["message"], [f"🕒 30. {month} 26 21:00"])
                self.assertEqual(request.data, path.read_bytes())

    def test_ntfy_request_without_image_sends_message_body(self):
        alert = alerts.Alert("Wendeplatte", "raccoon", 1, NOW, None)

        request = alerts.ntfy_request("https://ntfy.sh", "topic", alert)

        self.assertEqual(request.data, "🕒 30. Oct 26 21:00".encode())
        self.assertNotIn("tags", parse_qs(urlsplit(request.full_url).query))
        self.assertNotIn("filename", parse_qs(urlsplit(request.full_url).query))


class DailySummaryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.notification_log = root / "push_alerts.csv"
        log_patch = patch.object(notification_log, "LOG_PATH", self.notification_log)
        log_patch.start()
        self.addCleanup(log_patch.stop)
        self.config = root / "config.json"
        self.config.write_text('{"daily_summary": true}', encoding="utf-8")
        self.topic = root / "ntfy-topic"
        self.topic.write_text("topic-x\n", encoding="utf-8")
        topics_patch = patch.object(
            alerts, "_read_ntfy_topics",
            side_effect=lambda: {"en-GB": alerts.topic_settings.read_topic(self.topic)},
        )
        topics_patch.start()
        self.addCleanup(topics_patch.stop)
        self.state = root / "summary-state.json"
        self.labels = root / "labels.csv"
        self.now = datetime(2026, 10, 31, 7, tzinfo=ZoneInfo("Europe/Berlin"))
        self.published = []
        self.write_rows([])

    def write_rows(self, rows):
        with self.labels.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "location_id",
                    "image_file",
                    "timestamp_exif",
                    "timestamp",
                    "class",
                    "manual_label",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)

    def row(self, name, stamp, species="fox", manual="", location="Wendeplatte"):
        return dict(
            location_id=location,
            image_file=name,
            timestamp_exif=stamp,
            timestamp="",
            **{"class": species},
            manual_label=manual,
        )

    def run_summary(self, **kwargs):
        return alerts.send_daily_summary(
            self.config,
            self.state,
            self.labels,
            now=kwargs.pop("now", self.now),
            publisher=kwargs.pop(
                "publisher", lambda request: self.published.append(request)
            ),
            **kwargs,
        )

    def test_missing_summary_topic_reports_failure(self):
        self.topic.unlink()
        result = self.run_summary()
        self.assertEqual(result.sent, 0)
        self.assertIn("topic", result.failures[0].lower())
        self.assertFalse(self.state.exists())
        self.assertEqual(self.published, [])

    def test_default_summary_state_migrates_without_sending_twice(self):
        legacy = self.state.parent / "legacy" / "daily-summary.json"
        legacy.parent.mkdir()
        legacy.write_text('{"last_sent":"2026-10-31"}\n', encoding="utf-8")
        target = self.state.parent / "logs" / "daily-summary.json"
        with (
            patch.object(alerts, "SUMMARY_STATE_PATH", target),
            patch.object(alerts, "LEGACY_SUMMARY_STATE_PATH", legacy),
        ):
            result = alerts.send_daily_summary(
                self.config,
                csv_path=self.labels,
                now=self.now,
                publisher=lambda request: self.published.append(request),
            )
        self.assertEqual(result.sent, 0)
        self.assertEqual(self.published, [])
        self.assertTrue(target.exists())
        self.assertTrue(legacy.exists())

    def test_digest_reads_human_labels_joined_with_metadata_and_predictions(self):
        label_data = import_module("src.labelling.label_data")
        labels_dir = self.labels.parent / "repo" / "labels"
        human = labels_dir / "human_labels.csv"
        label_data.write_records(
            human,
            [
                {
                    "location_id": "Wendeplatte",
                    "image_file": name,
                    "manual_label": label,
                }
                for name, label in (("boar.jpg", "wild boar"), ("fox.jpg", ""))
            ],
            label_data.HUMAN_COLUMNS,
        )
        label_data.write_records(
            labels_dir / "image_metadata.csv",
            [
                {
                    "location_id": "Wendeplatte",
                    "image_file": name,
                    "timestamp_exif": "2026-10-30T20:00:00",
                }
                for name in ("boar.jpg", "fox.jpg")
            ],
            label_data.METADATA_COLUMNS,
        )
        label_data.write_records(
            label_data.predictions_path(labels_dir.parent),
            [{"location_id": "Wendeplatte", "image_file": "fox.jpg", "class": "fox"}],
            label_data.PREDICTION_COLUMNS,
        )

        result = alerts.send_daily_summary(
            self.config,
            self.state,
            human,
            now=self.now,
            publisher=self.published.append,
        )

        self.assertEqual((result.sent, result.failures), (1, ()))
        message = self.published[0].data.decode()
        self.assertIn("Total: 2 sightings", message)
        self.assertIn("By species: 1 fox 🦊, 1 wild boar 🐗", message)

    def test_digest_counts_unique_photos_with_manual_labels_and_exact_window(self):
        row = self.row("one.jpg", "2026-10-30 07:00:00", manual="roe deer")
        self.write_rows(
            [
                row,
                row,
                self.row("two.jpg", "2026-10-31 06:59:59", location="Douglasien"),
                self.row("old.jpg", "2026-10-30 06:59:59"),
                self.row("future.jpg", "2026-10-31 07:00:00"),
                dict(
                    self.row("legacy-only.jpg", ""),
                    timestamp="2026-10-31 06:00:00",
                ),
                self.row("empty.jpg", "2026-10-31 06:00:00", manual="none"),
                self.row("human.jpg", "2026-10-31 06:00:00", species="human"),
                self.row("invalid.jpg", "not a timestamp"),
                self.row("undated.jpg", ""),
            ]
        )

        result = self.run_summary()
        again = self.run_summary()

        self.assertEqual((result.sent, result.failures, again.sent), (1, (), 0))
        request = self.published[0]
        self.assertIn("Wendeplatte: 1 roe deer 🦌", request.data.decode())
        self.assertIn("Douglasien: 1 fox 🦊", request.data.decode())
        self.assertIn("Total: 2 sightings", request.data.decode())
        self.assertIn("By species: 1 fox 🦊, 1 roe deer 🦌", request.data.decode())
        self.assertTrue(
            request.data.decode().startswith(
                "🕒 30. Oct 26 07:00 CET – 31. Oct 26 07:00 CET\n"
            )
        )
        logged = notification_log.recent_notifications(5, self.notification_log)
        self.assertEqual(
            [(item["title"], item["message"]) for item in logged],
            [("Wildl-ID daily summary", request.data.decode())],
        )
        self.assertEqual(urlsplit(request.full_url).path, "/topic-x")
        self.assertEqual(
            parse_qs(urlsplit(request.full_url).query)["priority"], ["default"]
        )

    def test_not_due_before_seven_berlin_even_on_utc_host(self):
        result = self.run_summary(now=datetime(2026, 10, 31, 5, 59, tzinfo=UTC))
        self.assertEqual(result.sent, 0)
        self.assertFalse(self.state.exists())

    def test_configured_summary_species_are_independent_of_immediate_alerts(self):
        self.config.write_text(
            json.dumps(
                {
                    "daily_summary": True,
                    "species": ["wild boar"],
                    "summary_species": ["fox"],
                }
            ),
            encoding="utf-8",
        )
        self.write_rows(
            [
                self.row("fox.jpg", "2026-10-31 06:00:00"),
                self.row("boar.jpg", "2026-10-31 06:00:00", species="wild boar"),
            ]
        )

        result = self.run_summary()

        self.assertEqual((result.sent, result.failures), (1, ()))
        self.assertIn("Total: 1 sighting", self.published[0].data.decode())

    def test_invalid_summary_species_fail_without_sending_or_recording_success(self):
        for value in ([], "fox", [""], [123], None):
            with self.subTest(value=value):
                self.config.write_text(
                    json.dumps({"daily_summary": True, "summary_species": value}),
                    encoding="utf-8",
                )
                result = self.run_summary()
                self.assertEqual(result.sent, 0)
                self.assertIn("summary_species", result.failures[0])
                self.assertFalse(self.state.exists())
        self.assertEqual(self.published, [])

    def test_only_landing_page_species_contribute_to_total_and_location_counts(self):
        relevant = [
            "roe deer",
            "wild boar",
            "badger",
            "marten",
            "fox",
            "hare",
            "raccoon",
        ]
        rows = [
            self.row(f"relevant-{index}.jpg", "2026-10-31 06:00:00", species=species)
            for index, species in enumerate(relevant)
        ]
        rows.extend(
            [
                self.row("fox.jpg", "2026-10-31 06:00:00", location="Douglasien"),
                self.row(
                    "manual.jpg",
                    "2026-10-31 06:00:00",
                    species="woodpecker",
                    manual="hare",
                    location="Douglasien",
                ),
                self.row(
                    "excluded.jpg",
                    "2026-10-31 06:00:00",
                    species="fox",
                    manual="squirrel",
                    location="Bird camera",
                ),
                self.row(
                    "bird.jpg",
                    "2026-10-31 06:00:00",
                    species="woodpecker",
                    location="Bird camera",
                ),
                self.row("unknown.jpg", "2026-10-31 06:00:00", species="unknown"),
            ]
        )
        self.write_rows(rows)

        result = self.run_summary()

        self.assertEqual((result.sent, result.failures), (1, ()))
        body = self.published[0].data.decode()
        self.assertIn("Total: 9 sightings", body)
        self.assertIn("Wendeplatte: 1 badger 🦡", body)
        self.assertIn("Douglasien: 1 fox 🦊, 1 hare 🐇", body)
        self.assertNotIn("Bird camera", body)
        self.assertNotIn("woodpecker", body)
        self.assertIn("1 roe deer", body)

    def test_summary_breaks_down_global_and_location_totals_by_species(self):
        rows = [
            self.row(
                f"boar-{index}.jpg",
                "2026-10-31 06:00:00",
                species="wild boar",
                location="Grenzweg",
            )
            for index in range(3)
        ]
        rows.extend(
            [
                self.row(
                    "roe.jpg",
                    "2026-10-31 06:00:00",
                    species="roe deer",
                    location="Grenzweg",
                ),
                self.row(
                    "second-roe.jpg",
                    "2026-10-31 06:00:00",
                    species="roe deer",
                    location="Douglasien",
                ),
                self.row("fox.jpg", "2026-10-31 06:00:00", location="Douglasien"),
            ]
        )
        self.write_rows(rows)

        result = self.run_summary()

        self.assertEqual((result.sent, result.failures), (1, ()))
        self.assertEqual(
            self.published[0].data.decode().splitlines()[1:],
            [
                "Total: 6 sightings in the last 24 hours.",
                "By species: 3 wild boars 🐗, 2 roe deer 🦌, 1 fox 🦊",
                "Douglasien: 1 fox 🦊, 1 roe deer 🦌",
                "Grenzweg: 3 wild boars 🐗, 1 roe deer 🦌",
            ],
        )

    def test_summer_seven_is_five_utc(self):
        result = self.run_summary(now=datetime(2026, 7, 1, 5, tzinfo=UTC))
        self.assertEqual(result.sent, 1)

    def test_dst_transition_still_uses_twenty_four_elapsed_hours(self):
        self.now = datetime(2026, 10, 25, 7, tzinfo=ZoneInfo("Europe/Berlin"))
        self.write_rows(
            [
                self.row("old.jpg", "2026-10-24 06:59:59"),
                self.row("included.jpg", "2026-10-24 07:00:00"),
            ]
        )
        self.run_summary()
        self.assertIn("Total: 1 sighting", self.published[0].data.decode())

    def test_wake_after_seven_uses_scheduled_window(self):
        self.write_rows(
            [
                self.row("early.jpg", "2026-10-30 07:01:00"),
                self.row("late.jpg", "2026-10-31 08:00:00"),
            ]
        )
        self.run_summary(now=self.now + timedelta(hours=3))
        self.assertIn("Total: 1 sighting", self.published[0].data.decode())

    def test_failed_publish_retries_without_marking_day_sent(self):
        def failing(request):
            raise OSError("offline")

        failed = self.run_summary(publisher=failing)
        self.assertIn("offline", failed.failures[0])
        self.assertNotIn("last_sent", json.loads(self.state.read_text(encoding="utf-8")))
        self.assertEqual(self.run_summary().sent, 1)

    def test_summary_retries_only_unconfirmed_languages_with_original_content(self):
        topics = {
            "en-GB": "fake-en", "de": "fake-de", "swabian": "fake-sw",
            "ravensberg": "fake-ravensberg",
        }
        attempts = []
        self.write_rows([self.row("fox.jpg", "2026-10-31 06:00:00")])

        def publisher(request):
            topic = urlsplit(request.full_url).path.lstrip("/")
            attempts.append((topic, request.data.decode()))
            if topic == topics["de"]:
                raise OSError("offline")

        with patch.object(alerts, "_read_ntfy_topics", return_value=topics):
            first = self.run_summary(publisher=publisher)
            self.assertEqual(first.sent, 0)
            self.assertTrue(any("de" in failure and "offline" in failure for failure in first.failures))
            self.assertEqual({topic for topic, _ in attempts}, set(topics.values()))
            self.assertIn("1 Fuchs", dict(attempts)["fake-de"])
            self.assertEqual(len(notification_log.recent_notifications(5, self.notification_log)), 1)
            self.write_rows([])
            attempts.clear()
            second = self.run_summary(
                publisher=lambda request: attempts.append(
                    (urlsplit(request.full_url).path.lstrip("/"), request.data.decode())
                ),
                now=self.now + timedelta(hours=1),
            )
        self.assertEqual(second.sent, 1)
        self.assertEqual([topic for topic, _ in attempts], ["fake-de"])
        self.assertIn("1 Fuchs", attempts[0][1])
        self.assertEqual(len(notification_log.recent_notifications(5, self.notification_log)), 1)
        for topic in topics.values():
            self.assertNotIn(topic, self.state.read_text(encoding="utf-8"))

    def test_old_pending_summary_survives_language_addition(self):
        topics = {"en-GB": "fake-en", "de": "fake-de", "swabian": "fake-sw"}
        self.write_rows([self.row("fox.jpg", "2026-10-31 06:00:00")])

        def publisher(request):
            if urlsplit(request.full_url).path.lstrip("/") == "fake-de":
                raise OSError("offline")

        with (
            patch.object(alerts.i18n, "LANGUAGES", tuple(topics)),
            patch.object(alerts, "_read_ntfy_topics", return_value=topics),
        ):
            self.assertEqual(self.run_summary(publisher=publisher).sent, 0)
        topics["ravensberg"] = "fake-ravensberg"
        attempts = []
        with (
            patch.object(alerts.i18n, "LANGUAGES", tuple(topics)),
            patch.object(alerts, "_read_ntfy_topics", return_value=topics),
        ):
            result = self.run_summary(
                publisher=lambda request: attempts.append(
                    (urlsplit(request.full_url).path.lstrip("/"), request.data.decode())
                ),
                now=self.now + timedelta(hours=1),
            )
        self.assertEqual(result.sent, 1)
        self.assertCountEqual([topic for topic, _ in attempts], ["fake-de", "fake-ravensberg"])
        self.assertEqual(dict(attempts)["fake-de"], dict(attempts)["fake-ravensberg"])

    def test_missing_labels_reports_failure_instead_of_empty_summary(self):
        self.labels.unlink()
        result = self.run_summary()
        self.assertTrue(result.failures)
        self.assertFalse(self.state.exists())

    def test_disabled_summary_does_not_read_labels_or_publish(self):
        self.config.write_text("{}", encoding="utf-8")
        self.labels.unlink()
        result = self.run_summary()
        self.assertFalse(result.enabled)
        self.assertEqual(self.published, [])

    def test_empty_day_is_reported_and_next_day_sends_again(self):
        self.run_summary()
        self.run_summary(now=self.now + timedelta(days=1))
        self.assertEqual(len(self.published), 2)
        self.assertIn("Total: 0 sightings", self.published[0].data.decode())
        self.assertIn("No relevant species sightings", self.published[0].data.decode())

    def test_existing_notification_entry_point_runs_digest(self):
        expected = alerts.AlertResult(True, 1, ())
        with (
            patch.object(alerts, "send_daily_summary", return_value=expected) as daily,
            patch.object(
                alerts,
                "_send_species_alerts",
                return_value=alerts.AlertResult(True, 0, ()),
            ),
        ):
            result = alerts.send_push_alerts(config_path=self.config, now=self.now)
        self.assertEqual(result.sent, 1)
        daily.assert_called_once_with(self.config, now=self.now)


if __name__ == "__main__":
    unittest.main()
