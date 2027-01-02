import asyncio
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime, timedelta
from importlib import import_module
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import httpx
from nicegui import core, run, ui
from nicegui.testing.user import User
from PIL import Image
from src.labelling.label_data import format_datetime
from src.labelling import species
from web import app as web_app
from web import background, gallery

review_module = import_module("src.labelling.review_app")
notification_log = import_module("src.alerting.notification_log")


class NotificationConfigurationTests(unittest.TestCase):
    def test_disabled_notifications_are_reported_as_disabled(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "alerts.json"
            config.write_text('{"enabled":false}', encoding="utf-8")
            with patch.object(web_app.push_alerts, "CONFIG_PATH", config):
                self.assertEqual(web_app.notification_config_status(), "disabled")


class LocalThumbnailRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_local_thumbnail_route_serves_files_without_write_access(self):
        mount = next(
            (
                route
                for route in web_app.app.routes
                if getattr(route, "path", None) == "/local-thumbnails"
            ),
            None,
        )
        self.assertIsNotNone(mount, "local thumbnail route is missing")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "fox.jpg.webp").write_bytes(b"preview bytes")
            original_directory = mount.app.directory
            original_directories = mount.app.all_directories
            mount.app.directory = directory
            mount.app.all_directories = [directory]
            try:
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=web_app.app),
                    base_url="http://test",
                ) as client:
                    response = await client.get("/local-thumbnails/fox.jpg.webp")
                    write_response = await client.post(
                        "/local-thumbnails/fox.jpg.webp", content=b"changed"
                    )
            finally:
                mount.app.directory = original_directory
                mount.app.all_directories = original_directories

        self.assertEqual((response.status_code, response.content), (200, b"preview bytes"))
        self.assertEqual(write_response.status_code, 405)


class LanguagePreferenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_language_selection_is_available_by_default(self):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=web_app.app), base_url="http://test"
        ) as client:
            response = await client.post("/language/de")
            self.assertEqual(response.status_code, 204)
            self.assertEqual(client.cookies.get("wildl_language"), "de")
            page = await client.get("/chat")
            self.assertIn('window.wildlReloadPageLabel = "Seite neu laden";', page.text)

    async def test_recovery_button_uses_the_browsers_language(self):
        with patch.object(web_app, "LANGUAGE_UI_ENABLED", True):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=web_app.app), base_url="http://test"
            ) as client:
                await client.post("/language/de")
                response = await client.get("/chat")
                self.assertIn('window.wildlReloadPageLabel = "Seite neu laden";', response.text)

    async def test_language_cookie_is_per_browser_and_rejects_unknown_values(self):
        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=web_app.app), base_url="http://test"
            ) as first,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=web_app.app), base_url="http://test"
            ) as second,
        ):
            with patch.object(web_app, "LANGUAGE_UI_ENABLED", False):
                self.assertEqual((await first.post("/language/de")).status_code, 404)
            with patch.object(web_app, "LANGUAGE_UI_ENABLED", True):
                response = await first.post("/language/de")
                self.assertEqual(response.status_code, 204)
                self.assertEqual(first.cookies.get("wildl_language"), "de")
                self.assertIsNone(second.cookies.get("wildl_language"))
                invalid = await second.post("/language/invalid")
                self.assertEqual(invalid.status_code, 422)
                self.assertIsNone(second.cookies.get("wildl_language"))


class VisitorComposeTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("docker"), "Docker Compose is required")
    def test_visitor_is_separate_and_has_no_writable_bind_mounts(self):
        root = Path(__file__).resolve().parents[1]
        environment = os.environ | {
            "HOST_UID": str(os.getuid()),
            "HOST_GID": str(os.getgid()),
        }
        result = subprocess.run(
            ["docker", "compose", "--profile", "visitor", "config", "--format", "json"],
            cwd=root,
            env=environment,
            check=True,
            capture_output=True,
            text=True,
        )
        services = json.loads(result.stdout)["services"]
        self.assertIn("visitor", services)
        visitor = services["visitor"]
        self.assertEqual(visitor["environment"]["WILDL_ID_VISITOR_MODE"], "1")
        self.assertTrue(all(volume["read_only"] for volume in visitor["volumes"]))
        visitor_mount_targets = {volume["target"] for volume in visitor["volumes"]}
        self.assertNotIn("/app/config", visitor_mount_targets)
        self.assertTrue(
            {
                "/app/config/ballistics.json",
                "/app/config/camera_locations.json",
                "/app/config/game_species.json",
                "/app/config/huntable_species.json",
                "/app/config/ntfy-topic-en-gb",
                "/app/config/ntfy-topic-de",
                "/app/config/ntfy-topic-swabian",
                "/app/config/ntfy-topic-ravensberg",
                "/app/config/relevant_species.json",
                "/app/config/species_emojis.json",
            }.issubset(visitor_mount_targets)
        )
        self.assertTrue(
            set(visitor["networks"]).isdisjoint(services["web"]["networks"])
        )
        self.assertEqual(
            [(port["host_ip"], str(port["published"])) for port in visitor["ports"]],
            [("127.0.0.1", "8081")],
        )

    @unittest.skipUnless(shutil.which("docker"), "Docker Compose is required")
    def test_both_app_modes_mount_thumbnails_read_only_and_receive_base_url(self):
        root = Path(__file__).resolve().parents[1]
        environment = os.environ | {
            "HOST_UID": str(os.getuid()),
            "HOST_GID": str(os.getgid()),
            "WILDL_ID_THUMBNAIL_BASE_URL": "https://cdn.example.test/thumbnails",
        }
        result = subprocess.run(
            ["docker", "compose", "--profile", "visitor", "config", "--format", "json"],
            cwd=root,
            env=environment,
            check=True,
            capture_output=True,
            text=True,
        )
        services = json.loads(result.stdout)["services"]

        for service_name in ("web", "visitor"):
            service = services[service_name]
            thumbnail_mount = next(
                (
                    volume
                    for volume in service["volumes"]
                    if volume["target"] == "/app/thumbnails"
                ),
                None,
            )
            self.assertIsNotNone(thumbnail_mount, service_name)
            self.assertTrue(thumbnail_mount["read_only"])
            self.assertEqual(
                service["environment"]["WILDL_ID_THUMBNAIL_BASE_URL"],
                "https://cdn.example.test/thumbnails",
            )

    def test_status_checks_every_language_topic(self):
        def topic(language="en-GB"):
            return ("", "not ready (notification topic missing)") if language == "de" else ("fake", "ready")

        with patch.object(web_app, "notification_topic", side_effect=topic):
            checks = dict(web_app.service_status_checks())
        self.assertIn("not ready", checks["Notification topic"])

    @unittest.skipUnless(shutil.which("docker"), "Docker Compose is required")
    def test_tunnel_reaches_visitor_but_not_admin_and_exposes_no_ports(self):
        root = Path(__file__).resolve().parents[1]
        environment = os.environ | {
            "HOST_UID": str(os.getuid()),
            "HOST_GID": str(os.getgid()),
        }
        result = subprocess.run(
            [
                "docker", "compose", "--profile", "tunnel",
                "config", "--format", "json",
            ],
            cwd=root,
            env=environment,
            check=True,
            capture_output=True,
            text=True,
        )
        services = json.loads(result.stdout)["services"]
        self.assertIn("tunnel", services)
        tunnel = services["tunnel"]
        self.assertTrue(set(tunnel["networks"]) & set(services["visitor"]["networks"]))
        self.assertTrue(set(tunnel["networks"]).isdisjoint(services["web"]["networks"]))
        self.assertFalse(tunnel.get("ports"))
        self.assertTrue(tunnel["read_only"])
        self.assertNotIn("TUNNEL_TOKEN", tunnel.get("environment", {}))
        self.assertIn("--token-file", tunnel["command"])
        self.assertTrue(tunnel.get("secrets"))


class WebTestIsolationTests(unittest.TestCase):
    def test_synchronous_review_does_not_leak_outbox_into_web_lifespans(self):
        root = Path(__file__).resolve().parents[1]
        environment = os.environ | {
            "PYTHONPATH": os.pathsep.join((str(root), str(root / "tests"))),
        }
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "unittest",
                "test_review_labels.LabelReviewTests.test_auto_label_unseen_button_is_not_rendered",
                "test_web_app.WebAppTests.test_brand_logo_and_tab_icon_are_served",
                "test_web_app.WebAppTests.test_visitor_cannot_open_admin_pages",
            ],
            cwd=root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("cannot reuse already awaited coroutine", result.stderr)


CONNECTION_RECOVERY_HARNESS = r"""
const fs = require("fs");
const script = fs.readFileSync(0, "utf8");
const scenario = JSON.parse(process.argv[1]);
let now = 0;
const intervals = [];
const result = { reloads: 0, fetches: [] };
const listeners = {};
const popup = {
  children: [],
  style: {},
  appendChild(child) { this.children.push(child); },
};
global.Date = { now: () => now };
global.setInterval = (callback) => intervals.push(callback);
global.document = {
  visibilityState: scenario.hidden ? "hidden" : "visible",
  readyState: "complete",
  getElementById: (id) => (id === "popup" ? popup : null),
  createElement: () => ({ style: {}, addEventListener(type, callback) { this[type] = callback; } }),
  addEventListener: (type, callback) => { listeners[type] = callback; },
};
global.sessionStorage = {
  store: scenario.lastAutoReloadAt ? { wildlAutoReloadAt: String(scenario.lastAutoReloadAt) } : {},
  getItem(key) { return key in this.store ? this.store[key] : null; },
  setItem(key, value) { this.store[key] = value; },
};
global.window = {
  socket: { connected: scenario.connected },
  location: { reload: () => { result.reloads += 1; } },
  addEventListener: (type, callback) => { listeners[type] = callback; },
};
global.fetch = async (url, options) => {
  result.fetches.push({ url, redirect: options.redirect });
  if (scenario.probe === "network-error") throw new TypeError("Failed to fetch");
  if (scenario.reconnectDuringProbe) window.socket.connected = true;
  return scenario.probe === "redirect"
    ? { ok: false, status: 0, type: "opaqueredirect" }
    : { ok: scenario.probe === "ok", status: scenario.probe === "ok" ? 200 : 502, type: "basic" };
};
(async () => {
  eval(script);
  for (const elapsed of [0, 5000, 11000]) {
    now = elapsed;
    intervals.forEach((callback) => callback());
    await new Promise((resolve) => setImmediate(resolve));
  }
  if (scenario.clickButton) popup.children[0].click();
  result.buttons = popup.children.length;
  result.buttonText = popup.children[0].textContent;
  console.log(JSON.stringify(result));
})();
"""


@unittest.skipIf(shutil.which("node") is None, "Node.js is required")
class ConnectionRecoveryScriptTests(unittest.TestCase):
    def run_script(self, language="en-GB", **scenario):
        from web.connection_recovery import connection_recovery_script

        scenario = {"connected": False, "probe": "ok"} | scenario
        result = subprocess.run(
            ["node", "-e", CONNECTION_RECOVERY_HARNESS, json.dumps(scenario)],
            input=connection_recovery_script(language),
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_reload_button_uses_page_language(self):
        self.assertEqual(self.run_script(language="de")["buttonText"], "Seite neu laden")
        self.assertEqual(self.run_script(language="swabian")["buttonText"], "Seit neu lada")
        self.assertEqual(self.run_script()["buttonText"], "Reload page")

    def test_reload_label_is_safe_inside_a_script_element(self):
        from web.connection_recovery import connection_recovery_script

        text = 'Neu "</script><img src=x>"'
        catalogue = web_app.i18n.Catalogue(
            {"connection.reload": {"en-GB": "Reload page", "de": text}}
        )
        with patch.object(web_app.i18n, "default_catalogue", return_value=catalogue):
            self.assertNotIn("</script>", connection_recovery_script("de"))
            self.assertEqual(self.run_script(language="de")["buttonText"], text)

    def test_reloads_when_access_redirects_after_prolonged_disconnect(self):
        result = self.run_script(probe="redirect")

        self.assertEqual(result["reloads"], 1)
        self.assertEqual(result["fetches"], [{"url": "/health", "redirect": "manual"}])

    def test_reloads_when_server_is_healthy_but_socket_stays_disconnected(self):
        result = self.run_script(probe="ok")
        self.assertEqual(result["fetches"], [{"url": "/health", "redirect": "manual"}])
        self.assertEqual(result["reloads"], 1)

    def test_automatic_reload_is_rate_limited_per_tab(self):
        result = self.run_script(probe="ok", lastAutoReloadAt=1000)
        self.assertEqual(result["reloads"], 0)

    def test_manual_reload_button_is_not_rate_limited(self):
        result = self.run_script(connected=True, clickButton=True, lastAutoReloadAt=1000)
        self.assertEqual(result["reloads"], 1)

    def test_does_not_reload_if_connection_returns_during_redirect_probe(self):
        result = self.run_script(probe="redirect", reconnectDuringProbe=True)
        self.assertEqual(result["reloads"], 0)

    def test_keeps_waiting_while_server_is_unreachable(self):
        for probe in ("network-error", "bad-gateway"):
            with self.subTest(probe=probe):
                self.assertEqual(self.run_script(probe=probe)["reloads"], 0)

    def test_does_not_probe_while_connected_or_hidden(self):
        self.assertEqual(self.run_script(connected=True)["fetches"], [])
        self.assertEqual(self.run_script(hidden=True)["fetches"], [])

    def test_popup_reload_button_reloads_page(self):
        result = self.run_script(connected=True, clickButton=True)

        self.assertEqual(result["buttons"], 1)
        self.assertEqual(result["reloads"], 1)

    def test_page_loading_bar_uses_translated_label_and_escapes_markup(self):
        from web import page_loading

        html = page_loading.page_loading_head_html("de")
        self.assertIn('window.wildlPageLoadingLabel = "Seite wird geladen"', html)
        self.assertIn("page-loading-bar", html)
        catalogue = web_app.i18n.Catalogue(
            {"connection.page_loading": {"en-GB": "Loading", "de": "</script><img>"}}
        )
        with patch.object(web_app.i18n, "default_catalogue", return_value=catalogue):
            self.assertNotIn("</script><img>", page_loading.page_loading_head_html("de"))


def call_cloud_image_url(image_path, images_root, base_url):
    mapper = getattr(review_module, "cloud_image_url", None)
    return mapper(image_path, images_root, base_url) if mapper else None


class FakeVisualisationRunStore:
    def __init__(self, current_directory=None, result=None, error=None):
        self.current_directory = current_directory
        self.result = result
        self.error = error
        self.is_running = False
        self.generate_calls = 0
        self.lookup_languages = []

    def directory_for(self, language):
        self.lookup_languages.append(language)
        return self.current_directory if language == "en-GB" else None

    async def generate(self, csv_path, language="en-GB"):
        self.generate_calls += 1
        if self.error is not None:
            raise self.error
        self.current_directory = self.result
        return self.result


class FakeFilteredPlotRunStore:
    def __init__(self, output_directory):
        self.output_directory = output_directory
        self.runs = []
        self.calls = []

    async def generate(self, csv_path, prompt, plot_type, language="en-GB"):
        self.calls.append((csv_path, prompt, plot_type))
        run_directory = self.output_directory / f"run-{len(self.runs) + 1}"
        run_directory.mkdir(parents=True)
        filename = (
            "14_fox_daily_yearly_activity_pattern.svg"
            if plot_type == "daily-yearly"
            else "09_individual_species_timelines.svg"
        )
        path = run_directory / filename
        path.write_text("<svg/>", encoding="utf-8")
        plot_run = SimpleNamespace(
            directory=run_directory,
            prompt=prompt,
            plot_type=plot_type,
            paths=[path],
            language=language,
        )
        self.runs.append(plot_run)
        return plot_run

    async def remove_plot(self, plot_run, path):
        path.unlink()
        plot_run.paths.remove(path)
        if not plot_run.paths:
            plot_run.directory.rmdir()
            self.runs.remove(plot_run)


class WebAppTests(unittest.IsolatedAsyncioTestCase):
    async def test_map_and_home_rankings_use_browser_language(self):
        import pandas as pd
        from web import camera_map

        locations = self.root / "camera_locations.json"
        locations.write_text(json.dumps({"cameras": [
            {"location_id": "A", "latitude": 48.64, "longitude": 9.01,
             "view_direction": 90, "view_angle": 60}
        ]}), encoding="utf-8")
        now = datetime.now(UTC)
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class"],
            [{"location_id": "A", "image_file": f"fox-{i}.jpg",
              "timestamp_exif": now.isoformat(), "class": "fox"} for i in range(2)],
        )
        wind = {"A": [camera_map.WindHour(
            pd.Timestamp("2026-03-20T14:00:00Z"), 10, 90, 15
        )]}
        with (
            patch.object(web_app, "LANGUAGE_UI_ENABLED", True),
            patch.object(web_app, "NOTIFICATION_TOPIC_FILE", self.root / "no-topic"),
            patch.object(notification_log, "recent_notifications", return_value=[]),
            patch.dict(os.environ, {"WILDL_ID_CAMERA_LOCATIONS": str(locations)}),
            patch.object(camera_map, "fetch_wind", return_value=wind),
            patch("nicegui.ui.timer"),
        ):
            async with self.http_client() as english:
                async with (
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=web_app.app), base_url="http://test"
                    ) as german,
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=web_app.app), base_url="http://test"
                    ) as swabian,
                ):
                    await german.post("/language/de")
                    await swabian.post("/language/swabian")
                    users = [User(client) for client in (english, german, swabian)]
                    for visitor in (False, True):
                        with self.subTest(visitor=visitor), patch.object(web_app, "VISITOR_MODE", visitor):
                            for user, month, reset_label, heading, sightings in (
                                (users[0], "Mar", "Reset map view", "Best seats now", "2 foxes"),
                                (users[1], "Mär", "Kartenansicht zurücksetzen", "Beste Sitze jetzt", "2 Füchse"),
                                (users[2], "Mär", "Kartenansicht zurücksetza", "Beschte Sitz jetz", "2 Füchse"),
                            ):
                                await user.open("/map")
                                await user.should_see(f"🕒 20. {month} 26 15:00 CET")
                                await user.should_see("Sightings: last 14 days")
                                reset = next(iter(user.find(marker="reset-map-view").elements))
                                self.assertEqual(reset.props["aria-label"], reset_label)
                                await user.open("/")
                                await user.should_see(heading)
                                table = next(iter(user.find(marker="home-seat-rankings").elements))
                                self.assertIn(sightings, table.rows[0]["sightings"])

    async def test_hunting_seasons_translate_dates_and_safety_information(self):
        self.write_csv(["location_id", "image_file", "class"], [])
        with (
            patch.object(web_app, "LANGUAGE_UI_ENABLED", True),
            patch.object(web_app, "NOTIFICATION_TOPIC_FILE", self.root / "no-topic"),
            patch.object(notification_log, "recent_notifications", return_value=[]),
        ):
            for visitor in (False, True):
                with self.subTest(visitor=visitor), patch.object(web_app, "VISITOR_MODE", visitor):
                    async with self.http_client() as client:
                        user = User(client)
                        for language, heading in (("de", "Jagdzeiten"), ("swabian", "Jagdzeita")):
                            await client.post(f"/language/{language}")
                            await user.open("/")
                            await user.should_see(heading)
                            chart = next(iter(user.find(marker="hunting-seasons-chart").elements))
                            for text in (
                                "Rehwild · Böcke / Schmalrehe",
                                "1. Mai 26 – 31. Jan 27",
                                "Ganzjährig",
                                "1. Apr 26 – 31. Mär 27",
                                "Quelle und wichtige Hinweise",
                                "Dies ist eine Zusammenfassung, keine Rechtsberatung.",
                            ):
                                self.assertIn(text, chart.content)

    async def test_hunting_forecast_refreshes_in_the_browser_language(self):
        self.write_csv(["location_id", "image_file", "class"], [])
        with (
            patch.object(web_app, "LANGUAGE_UI_ENABLED", True),
            patch.object(web_app, "NOTIFICATION_TOPIC_FILE", self.root / "no-topic"),
            patch.object(notification_log, "recent_notifications", return_value=[]),
            patch.object(web_app, "datetime", wraps=datetime) as clock,
            patch.object(ui, "timer") as timer,
        ):
            clock.now.return_value = datetime(2026, 9, 29, 23, 59)
            async with self.http_client() as client:
                await client.post("/language/de")
                user = User(client)
                await user.open("/")
                forecast = next(iter(user.find(marker="hunting-summary-forecast").elements))
                self.assertIn(
                    "Jagdzeit für 🐇 Hase, 🦦 Marder und 🕊️ Taube beginnt in 2 Tagen",
                    forecast.content,
                )
                clock.now.return_value = datetime(2026, 9, 30)
                refresh = next(
                    call.args[1] for call in timer.call_args_list
                    if call.args[1].__name__ == "refresh_today"
                )
                refresh()
                self.assertIn(
                    "Jagdzeit für 🐇 Hase, 🦦 Marder und 🕊️ Taube beginnt in 1 Tag",
                    forecast.content,
                )
                chart = next(iter(user.find(marker="hunting-seasons-chart").elements))
                self.assertIn('aria-label="Heute: 30. Sep 26"', chart.content)

    async def test_recent_longest_visits_use_browser_language(self):
        now = datetime.now(UTC) - timedelta(minutes=1)
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class"],
            [
                {"location_id": "camera1", "image_file": f"fox-{minute}.jpg",
                 "timestamp_exif": (now - timedelta(minutes=minute)).isoformat(), "class": "fox"}
                for minute in (0, 27)
            ],
        )
        with (
            patch.object(web_app, "LANGUAGE_UI_ENABLED", True),
            patch.object(web_app, "NOTIFICATION_TOPIC_FILE", self.root / "no-topic"),
            patch.object(notification_log, "recent_notifications", return_value=[]),
            patch.dict(os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}),
            patch.object(gallery.ui, "timer"),
        ):
            async with self.http_client() as client:
                await client.post("/language/de")
                user = User(client)
                await user.open("/")
                await user.should_see("Längste Besuche")
                table = next(iter(user.find(marker="longest-sightings-table").elements))
                self.assertEqual(table.rows[0]["label"], "🦊 Fuchs")
                self.assertEqual(table.rows[0]["duration"], "27 Minuten")
                self.assertEqual(table.rows[0]["animal_detections"], "Unbekannt")
                self.assertIn("Tierart", [column["label"] for column in table.columns])

    async def test_translations_with_quotes_remain_intact_in_accessible_labels(self):
        entries = json.loads(web_app.i18n.CATALOGUE_PATH.read_text(encoding="utf-8"))
        entries["navigation.expand"]["de"] = 'Navigation "auf"'
        entries["gallery.toggle_boxes"]["de"] = 'Rahmen "an/aus"'
        entries["gallery.next_image"]["de"] = 'Nächstes "Bild"'
        catalogue_path = self.root / "translations.json"
        catalogue_path.write_text(json.dumps(entries), encoding="utf-8")
        catalogue = web_app.i18n.load_catalogue(catalogue_path)
        self.write_valid_review_data()
        with (
            patch.object(web_app, "LANGUAGE_UI_ENABLED", True),
            patch.object(web_app, "TRANSLATIONS", catalogue),
            patch.object(gallery.i18n, "default_catalogue", return_value=catalogue),
        ):
            async with self.http_client() as client:
                await client.post("/language/de")
                user = User(client)
                await user.open("/gallery")
                for marker, label in (
                    ("navigation-toggle", 'Navigation "auf"'),
                    ("gallery-boxes", 'Rahmen "an/aus"'),
                    ("gallery-image-next", 'Nächstes "Bild"'),
                ):
                    element = next(iter(user.find(marker=marker).elements))
                    self.assertEqual(element.props["aria-label"], label)

    async def test_gallery_image_dates_follow_browser_language_in_both_modes(self):
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class"],
            [{"location_id": "camera1", "image_file": "fox.jpg",
              "timestamp_exif": "2026-03-20T14:30:00", "class": "fox"}],
        )
        with (
            patch.object(web_app, "LANGUAGE_UI_ENABLED", True),
            patch.dict(os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}),
            patch.object(gallery.ui, "timer"),
        ):
            for visitor in (False, True):
                with self.subTest(visitor=visitor), patch.object(web_app, "VISITOR_MODE", visitor):
                    async with self.http_client() as english:
                        async with httpx.AsyncClient(
                            transport=httpx.ASGITransport(app=web_app.app),
                            base_url="http://test",
                        ) as german:
                            await german.post("/language/de")
                            english_user, german_user = User(english), User(german)
                            await english_user.open("/gallery")
                            await german_user.open("/gallery")
                            for user, month, heading, next_label, boxes_label, species in (
                                (english_user, "Mar", "Gallery", "Next image", "Toggle bounding boxes", "fox"),
                                (german_user, "Mär", "Galerie", "Nächstes Bild", "Begrenzungsrahmen umschalten", "Fuchs"),
                            ):
                                self.assertTrue(user.find(kind=ui.label, content=heading).elements)
                                self.assertEqual(
                                    next(iter(user.find(marker="gallery-boxes").elements)).props["aria-label"],
                                    boxes_label,
                                )
                                thumbnail = next(iter(user.find(marker="thumbnail-info").elements))
                                self.assertIn(f"20. {month} 26 14:30", thumbnail.text)
                                self.assertIn(f"🦊 {species}", thumbnail.text)
                                frame = next(iter(user.find(marker="visit-frame").elements))
                                self.assertIn(f"20. {month} 26 14:30", frame.props["aria-label"])
                                user.find(kind=ui.interactive_image).click()
                                caption = next(iter(user.find(marker="gallery-image-caption").elements))
                                self.assertIn(f"20. {month} 26 14:30", caption.text)
                                self.assertIn(f"🦊 {species}", caption.text)
                                next_button = next(iter(user.find(marker="gallery-image-next").elements))
                                self.assertEqual(next_button.props["aria-label"], next_label)

    async def test_home_and_navigation_use_each_browsers_language(self):
        self.write_valid_review_data()
        self.job_status = background.MailJobStatus(
            running_pid=4242, paused=False, progress=(24, 100, "02:26")
        )
        with (
            patch.object(web_app, "LANGUAGE_UI_ENABLED", True),
            patch.object(web_app, "NOTIFICATION_TOPIC_FILE", self.root / "no-topic"),
            patch.object(notification_log, "recent_notifications", return_value=[]),
            patch.object(gallery.ui, "timer") as timer,
        ):
            async with self.http_client() as english:
                async with (
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=web_app.app),
                        base_url="http://test",
                    ) as german,
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=web_app.app),
                        base_url="http://test",
                    ) as swabian,
                ):
                    await german.post("/language/de")
                    await swabian.post("/language/swabian")
                    english_user, german_user, swabian_user = (
                        User(english), User(german), User(swabian)
                    )
                    refreshes = []
                    for user in (english_user, german_user, swabian_user):
                        previous_calls = len(timer.call_args_list)
                        await user.open("/")
                        refreshes.append(next(
                            call.args[1] for call in timer.call_args_list[previous_calls:]
                            if call.args[0] == 5
                            and call.args[1].__name__ != "refresh_if_changed"
                        ))
                    await english_user.should_see("Wildlife analysis")
                    await german_user.should_see("Wildtieranalyse")
                    await swabian_user.should_see("Wilde Tier entdecka")
                    await german_user.should_see("Letzte 24 Stunden")
                    await swabian_user.should_see("Letzte 24 Schtonda")
                    await german_user.should_see(
                        "24 / 100 Bilder beschriftet · noch etwa 02:26"
                    )
                    await swabian_user.should_see(
                        "24 / 100 Bilder beschriftet · no etwa 02:26"
                    )
                    for user, collapsed, expanded in (
                        (english_user, "Expand navigation", "Collapse navigation"),
                        (german_user, "Navigation ausklappen", "Navigation einklappen"),
                        (swabian_user, "Navigation aufklappa", "Navigation zuklappa"),
                    ):
                        toggle = next(iter(user.find(marker="navigation-toggle").elements))
                        self.assertEqual(toggle.props["aria-label"], collapsed)
                        user.find(marker="navigation-toggle").click()
                        self.assertEqual(toggle.props["aria-label"], expanded)
                    for user, label in (
                        (english_user, "Open navigation"),
                        (german_user, "Navigation öffnen"),
                        (swabian_user, "Navigation aufmacha"),
                    ):
                        button = next(iter(user.find(marker="mobile-navigation-button").elements))
                        self.assertEqual(button.props["aria-label"], label)
                    self.job_status = background.MailJobStatus(
                        running_pid=4242, paused=False, progress=(25, 100, "02:25")
                    )
                    for refresh in refreshes:
                        refresh()
                    await english_user.should_see(
                        "Labelling 25 / 100 images · about 02:25 left"
                    )
                    await german_user.should_see(
                        "25 / 100 Bilder beschriftet · noch etwa 02:25"
                    )
                    await swabian_user.should_see(
                        "25 / 100 Bilder beschriftet · no etwa 02:25"
                    )

    async def test_navigation_uses_the_browser_language(self):
        with patch.object(web_app, "LANGUAGE_UI_ENABLED", True):
            async with self.http_client() as english:
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=web_app.app),
                    base_url="http://test",
                ) as german:
                    self.assertEqual((await german.post("/language/de")).status_code, 204)
                    english_user, german_user = User(english), User(german)
                    await english_user.open("/status")
                    await german_user.open("/status")
                    await english_user.should_see("Language")
                    await english_user.should_see("Gallery")
                    await german_user.should_see("Sprache")
                    await german_user.should_see("Galerie")
                    await german_user.should_see("Überprüfung")
                    await german_user.should_see("Vorhersagen")
                    await german_user.should_see("Kamerakarte")
                    await german_user.open("/chat")
                    await german_user.should_see("Sprache")
                    await english_user.should_see("Gallery")

    async def test_language_selector_is_in_desktop_and_mobile_navigation(self):
        for visitor in (False, True):
            with self.subTest(visitor=visitor), patch.object(web_app, "VISITOR_MODE", visitor):
                async with self.app_user("/chat") as user:
                    drawer = next(iter(user.find(kind=ui.left_drawer).elements))
                    mobile = next(iter(user.find(marker="mobile-navigation-menu").elements))
                    footer = next(iter(user.find(kind=ui.footer).elements))
                    selectors = user.find(marker="language-selector").elements
                    self.assertEqual(len(selectors), 2)
                    for container in (drawer, mobile):
                        selector = next(
                            element for element in selectors if element in container.descendants()
                        )
                        options = {
                            item.text for item in selector.descendants()
                            if isinstance(item, ui.item_label)
                        }
                        self.assertEqual(
                            options, {"English", "Deutsch", "Schwäbisch", "Ravensberger Platt"}
                        )
                        flags = [
                            item for item in selector.descendants()
                            if isinstance(item, ui.html) and "<svg" in item.content
                        ]
                        self.assertGreaterEqual(len(flags), 3)
                    self.assertFalse(any(item in footer.descendants() for item in selectors))

    async def test_ravensberger_language_is_persisted_in_both_modes(self):
        for visitor in (False, True):
            with self.subTest(visitor=visitor), patch.object(web_app, "VISITOR_MODE", visitor):
                async with self.http_client() as client:
                    self.assertEqual((await client.post("/language/ravensberg")).status_code, 204)
                    user = User(client)
                    await user.open("/chat")
                    buttons = user.find(marker="language-selector").elements
                    self.assertTrue(all(
                        "Ravensberger Platt" in button.props["aria-label"]
                        for button in buttons
                    ))
                    await user.should_see("Ask about sightings")

    async def test_swabian_navigation_uses_dialect_where_words_differ(self):
        async with self.http_client() as client:
            await client.post("/language/swabian")
            user = User(client)
            await user.open("/chat")
            labels = {
                element.props.get("aria-label")
                for element in user.find(kind=ui.item).elements
            }
            self.assertIn("Startseit", labels)
            self.assertIn("Vorhersaga", labels)

    async def test_chat_gallery_link_opens_matching_filters_in_both_modes(self):
        self.write_csv(
            ["location_id", "image_file", "class", "timestamp_exif"],
            [
                {"location_id": "Fuchs & Eiche", "image_file": "match.jpg",
                 "class": "fox", "timestamp_exif": "2026-01-02T10:00:00"},
                {"location_id": "Fuchs & Eiche", "image_file": "hare.jpg",
                 "class": "hare", "timestamp_exif": "2026-01-02T10:00:00"},
                {"location_id": "Oak", "image_file": "fox.jpg",
                 "class": "fox", "timestamp_exif": "2026-01-02T10:00:00"},
                {"location_id": "Fuchs & Eiche", "image_file": "old.jpg",
                 "class": "fox", "timestamp_exif": "2025-01-02T10:00:00"},
            ],
        )
        with (
            patch.dict(os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}),
            patch("web.hailo_bridge.stream_chat", side_effect=lambda *_: iter(["Answer."])),
        ):
            for visitor in (False, True):
                with self.subTest(visitor=visitor), patch.object(web_app, "VISITOR_MODE", visitor):
                    async with self.app_user("/chat") as user:
                        question = (
                            "When was the last fox sighted at Fuchs & Eiche in 2026?"
                            if visitor else "How many foxes at Fuchs & Eiche in 2026?"
                        )
                        user.find("Ask about sightings").type(question)
                        user.find("Send").click()
                        await user.should_see("Answer.")
                        link = next(iter(user.find(
                            kind=ui.link, content="View matching images in gallery"
                        ).elements))
                        await user.open(link.props["href"])
                        await user.should_see(
                            "1 images · only 🦊 fox · at Fuchs & Eiche · 📅 1. Jan 26 – 31. Dec 26"
                        )
                        self.assertEqual(
                            next(iter(user.find("Smart filter").elements)).value,
                            ("fox at Fuchs & Eiche in 2026" if visitor
                             else "foxes at Fuchs & Eiche in 2026"),
                        )

    async def test_chat_response_contains_facts_and_gallery_link(self):
        self.write_csv(
            ["location_id", "image_file", "class", "timestamp_exif"],
            [{"location_id": "Oak", "image_file": "fox.jpg", "class": "fox",
              "timestamp_exif": "2026-01-02T10:00:00"}],
        )
        with patch("web.hailo_bridge.stream_chat", return_value=iter(["Answer."])):
            async with self.app_user("/chat") as user:
                user.find("Ask about sightings").type("When was the last fox sighting?")
                user.find("Send").click()
                await user.should_see("Answer.")
                response = next(iter(
                    user.find(marker="chat-assistant-response").elements
                ))
                facts = next(iter(
                    user.find(marker="chat-verified-facts").elements
                ))
                link = next(iter(user.find(marker="chat-gallery-link").elements))
                descendants = list(response.descendants())
                self.assertTrue(any(item is facts for item in descendants))
                self.assertTrue(any(item is link for item in descendants))
                self.assertFalse(facts.value)
                self.assertTrue(response.props["sent"])
                self.assertIn("w-full", response.classes)
                self.assertEqual(response.props.get("bg-color"), "green-2")
                prompt = next(item for item in user.find(kind=ui.chat_message).elements
                              if item.props.get("name") == "You")
                self.assertFalse(prompt.props["sent"])
                self.assertEqual(prompt.props.get("bg-color"), "grey-4")
                self.assertEqual(len(user.find(kind=ui.chat_message).elements), 2)

    async def test_chat_examples_follow_search_guidance(self):
        async with self.app_user("/chat") as user:
            guidance = next(iter(user.find(marker="chat-search-guidance").elements))
            examples = next(iter(user.find(marker="chat-examples").elements))
            self.assertLess(guidance.id, examples.id)
            await user.should_see("search filters for species, locations, dates and more.")
            await user.should_see("When was the last fox sighting?")
            self.assertIn("text-sm", examples.classes)
            self.assertIn("leading-relaxed", examples.classes)

    async def test_chat_prompt_uses_compact_padding(self):
        with patch("nicegui.ui.add_head_html", wraps=ui.add_head_html) as add_head_html:
            async with self.app_user("/chat") as user:
                await user.should_see("Ask about sightings")
        styles = "\n".join(call.args[0] for call in add_head_html.call_args_list)
        self.assertIn(
            ".sightings-chat-transcript .q-message-text--sent",
            styles,
        )
        self.assertIn(
            ".sightings-chat-prompt .q-message-text--received",
            styles,
        )
        self.assertIn("padding-block: 4px", styles)
        self.assertIn("min-height: 0", styles)

    async def test_chat_gallery_links_preserve_empty_results_and_reject_bad_queries(self):
        self.write_csv(
            ["location_id", "image_file", "class", "timestamp_exif"],
            [{"location_id": "Oak", "image_file": "fox.jpg", "class": "fox",
              "timestamp_exif": "2026-01-02T10:00:00"}],
        )
        with (
            patch.dict(os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}),
            patch("web.hailo_bridge.stream_chat", side_effect=lambda *_: iter(["Answer."])),
        ):
            async with self.app_user("/chat") as user:
                user.find("Ask about sightings").type("How many foxes in 2025?")
                user.find("Send").click()
                await user.should_see("Answer.")
                link = next(iter(user.find(
                    kind=ui.link, content="View matching images in gallery"
                ).elements))
                user.find("Ask about sightings").type("How many foxes with injured legs?")
                user.find("Send").click()
                await user.should_see("Unsupported or unrecognized search condition")
                self.assertEqual(
                    len(user.find(kind=ui.link, content="View matching images in gallery").elements),
                    1,
                )
                await user.open(link.props["href"])
                await user.should_see("0 images · only 🦊 fox · 📅 1. Jan 25 – 31. Dec 25")

    async def test_chat_summary_includes_verified_breakdown_and_gallery_link(self):
        self.write_csv(
            ["location_id", "image_file", "class", "timestamp_exif"],
            [{"location_id": "Oak", "image_file": "fox.jpg", "class": "fox",
              "timestamp_exif": "2026-12-01T10:00:00"},
             {"location_id": "Oak", "image_file": "hare.jpg", "class": "hare",
              "timestamp_exif": "2026-12-02T10:00:00"}],
        )
        with (
            patch.dict(os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}),
            patch("web.hailo_bridge.stream_chat", return_value=iter(["Summary."])),
        ):
            async with self.app_user("/chat") as user:
                user.find("Ask about sightings").type("Summarise December at Oak.")
                user.find("Send").click()
                await user.should_see("Summary.")
                facts = next(iter(user.find(kind=ui.expansion, content="Verified facts").elements))
                self.assertTrue(any("1 🦊 fox" in getattr(item, "text", "")
                                    and "1 🐇 hare" in getattr(item, "text", "")
                                    for item in facts.descendants()))
                link = next(iter(user.find(
                    kind=ui.link, content="View matching images in gallery"
                ).elements))
                await user.open(link.props["href"])
                await user.should_see("2 images · at Oak · in December")

    async def test_chat_enter_facts_and_prompt_recall_are_page_local(self):
        rows = [{"location_id": "Oak", "image_file": "fox.jpg", "class": "fox",
                 "manual_label": "", "timestamp_exif": "2026-01-02T10:00:00"}]
        with (
            patch("web.sightings_chat.load_rows", return_value=rows),
            patch("web.hailo_bridge.stream_chat",
                  side_effect=[iter(["First answer."]), iter(["Second answer."])]),
        ):
            async with self.http_client() as client:
                first, second = User(client), User(client)
                await first.open("/chat")
                await second.open("/chat")
                await first.should_see("Chat")
                prompt = next(iter(first.find("Ask about sightings").elements))
                first.find("Ask about sightings").type("Unsent draft").trigger("keydown.up")
                self.assertEqual(prompt.value, "Unsent draft")
                first.find("Ask about sightings").clear()
                first.find("Ask about sightings").type("When was the last fox sighting?")
                first.find("Ask about sightings").trigger("keydown.enter")
                await first.should_see("First answer.")
                facts = next(iter(first.find(kind=ui.expansion, content="Verified facts").elements))
                self.assertFalse(facts.value)
                self.assertTrue(any("2. Jan 26" in getattr(item, "text", "")
                                    for item in facts.descendants()))
                self.assertEqual(prompt.value, "")
                first.find("Ask about sightings").trigger("keydown.up")
                self.assertEqual(prompt.value, "When was the last fox sighting?")
                first.find("Ask about sightings").clear().type("How many foxes?")
                first.find("Send").click()
                await first.should_see("Second answer.")
                first.find("Ask about sightings").trigger("keydown.up")
                self.assertEqual(prompt.value, "How many foxes?")
                second_prompt = next(iter(second.find("Ask about sightings").elements))
                self.assertEqual(second_prompt.value, "")
                second.find("Ask about sightings").type("Second draft").trigger("keydown.up")
                self.assertEqual(second_prompt.value, "Second draft")
                await first.open("/chat")
                reloaded_prompt = next(iter(first.find("Ask about sightings").elements))
                first.find("Ask about sightings").type("Fresh draft").trigger("keydown.up")
                self.assertEqual(reloaded_prompt.value, "Fresh draft")
                await first.should_not_see("Edit last prompt")
                await first.should_not_see("First answer.")

    async def test_sightings_chat_is_available_in_both_site_modes(self):
        for visitor in (False, True):
            with self.subTest(visitor=visitor), patch.object(web_app, "VISITOR_MODE", visitor):
                async with self.app_user("/sightings-chat") as user:
                    await user.should_see("Chat")
                    await user.should_see("Ask about sightings")
                    await user.should_see("How many raccoons in December?")
                    await user.should_not_see("How many foxes at night?")
                    await user.should_not_see("Press Up Arrow in the input")
                    link = next(iter(user.find(kind=ui.link, content="gallery").elements))
                    self.assertEqual(link.props["href"], "/gallery")

    async def test_sightings_chat_is_isolated_and_reload_clears_history(self):
        rows = [{"location_id": "Oak", "image_file": "fox.jpg", "class": "fox",
                 "manual_label": "", "timestamp_exif": "2026-01-02T10:00:00"}]
        with (
            patch("web.sightings_chat.load_rows", return_value=rows),
            patch("web.hailo_bridge.stream_chat", return_value=iter(["Model explanation."])),
        ):
            async with self.http_client() as client:
                first, second = User(client), User(client)
                await first.open("/sightings-chat")
                await second.open("/sightings-chat")
                first.find("Ask about sightings").type("When was the last fox sighting?")
                first.find("Send").click()
                await first.should_see("Model explanation.")
                await second.should_not_see("Model explanation.")
                await first.open("/sightings-chat")
                await first.should_not_see("Model explanation.")

    async def test_sightings_chat_reports_model_failures(self):
        rows = [{"location_id": "Oak", "image_file": "fox.jpg", "class": "fox",
                 "manual_label": "", "timestamp_exif": "2026-01-02T10:00:00"}]
        for error in ("Model is busy", "Model service unavailable"):
            with (
                self.subTest(error=error),
                patch("web.sightings_chat.load_rows", return_value=rows),
                patch("web.hailo_bridge.stream_chat", side_effect=RuntimeError(error)),
            ):
                async with self.app_user("/sightings-chat") as user:
                    user.find("Ask about sightings").type("When was the last fox sighting?")
                    user.find("Send").click()
                    await user.should_see(error)
                    await user.should_not_see(marker="chat-assistant-response")

    async def test_sightings_chat_shows_loading_and_streams_before_completion(self):
        rows = [{"location_id": "Oak", "image_file": "fox.jpg", "class": "fox",
                 "manual_label": "", "timestamp_exif": "2026-01-02T10:00:00"}]
        waiting_for_first = threading.Event()
        start = threading.Event()
        resume = threading.Event()
        self.addCleanup(start.set)
        self.addCleanup(resume.set)

        def stream(_path, _messages):
            yield ""
            waiting_for_first.set()
            if not start.wait(5):
                raise RuntimeError("Test stream timed out before first chunk")
            yield "First"
            if not resume.wait(5):
                raise RuntimeError("Test stream timed out")
            yield " second"

        with (
            patch("web.sightings_chat.load_rows", return_value=rows),
            patch("web.hailo_bridge.stream_chat", side_effect=stream) as model,
        ):
            async with self.app_user("/sightings-chat") as user:
                user.find("Ask about sightings").type("When was the last fox sighting?")
                user.find("Send").click()
                self.assertTrue(await asyncio.to_thread(waiting_for_first.wait, 3))
                await user.should_see("Generating response")
                await user.should_not_see(marker="chat-assistant-response")
                start.set()
                await user.should_see("First")
                await user.should_see("Generating response")
                await user.should_not_see("Verified facts")
                await user.should_not_see("View matching images in gallery")
                response = next(iter(
                    user.find(marker="chat-assistant-response").elements
                ))
                self.assertTrue(response.props["sent"])
                user.find("Ask about sightings").type("How many foxes?").trigger("keydown.enter")
                await asyncio.sleep(0.05)
                self.assertEqual(model.call_count, 1)
                self.assertEqual(next(iter(user.find("Ask about sightings").elements)).value,
                                 "How many foxes?")
                await user.should_not_see("First second")
                resume.set()
                await user.should_see("First second")
                await user.should_not_see("Generating response")
                await user.should_see("Verified facts")
                await user.should_see("View matching images in gallery")

    async def test_sightings_chat_reports_empty_stream_without_response_bubble(self):
        rows = [{"location_id": "Oak", "image_file": "fox.jpg", "class": "fox",
                 "manual_label": "", "timestamp_exif": "2026-01-02T10:00:00"}]
        with (
            patch("web.sightings_chat.load_rows", return_value=rows),
            patch("web.hailo_bridge.stream_chat", return_value=iter([""])),
        ):
            async with self.app_user("/sightings-chat") as user:
                user.find("Ask about sightings").type("When was the last fox sighting?")
                user.find("Send").click()
                await user.should_see("Model returned an empty response")
                await user.should_not_see(marker="chat-assistant-response")
                await user.should_not_see("Generating response")

    async def test_sightings_chat_reports_interrupted_stream(self):
        rows = [{"location_id": "Oak", "image_file": "fox.jpg", "class": "fox",
                 "manual_label": "", "timestamp_exif": "2026-01-02T10:00:00"}]

        def stream(_path, _messages):
            yield "Partial"
            raise RuntimeError("Model stream interrupted")

        with (
            patch("web.sightings_chat.load_rows", return_value=rows),
            patch("web.hailo_bridge.stream_chat", side_effect=stream),
        ):
            async with self.app_user("/sightings-chat") as user:
                user.find("Ask about sightings").type("When was the last fox sighting?")
                user.find("Send").click()
                await user.should_see("Partial")
                await user.should_see("Model stream interrupted")
                await user.should_not_see("Generating response")
                await user.should_not_see("Verified facts")
                await user.should_not_see("View matching images in gallery")

    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.csv_path = self.root / "labels.csv"
        self.csv_patch = patch.object(
            web_app, "DEFAULT_CSV", self.csv_path, create=True
        )
        self.csv_patch.start()
        self.addCleanup(self.csv_patch.stop)
        self.source_images = self.root / "source-images"
        images_patch = patch.object(gallery, "IMAGES_DIR", self.source_images)
        images_patch.start()
        self.addCleanup(images_patch.stop)
        self.job_status = background.MailJobStatus(
            running_pid=None, paused=False, progress=None, events=[]
        )
        for name, value in (
            ("mail_job_status", lambda: self.job_status),
            ("agent_status", lambda label: "running (pid 7)"),
        ):
            background_patch = patch.object(background, name, value)
            background_patch.start()
            self.addCleanup(background_patch.stop)
        for name, value in (
            ("LOCK_PATH", self.root / "mail-job.lock"),
            ("REQUESTS_DIR", self.root / "requests"),
        ):
            job_control_patch = patch.object(web_app.job_control, name, value)
            job_control_patch.start()
            self.addCleanup(job_control_patch.stop)
        requested_patch = patch.dict(background._requested_at, clear=True)
        requested_patch.start()
        self.addCleanup(requested_patch.stop)

    @asynccontextmanager
    async def http_client(self):
        try:
            async with web_app.app.router.lifespan_context(web_app.app):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=web_app.app),
                    base_url="http://test",
                ) as client:
                    yield client
        finally:
            run.reset()

    @asynccontextmanager
    async def app_user(self, path):
        async with self.http_client() as client:
            user = User(client)
            await user.open(path)
            yield user

    def patch_run_store(self, store):
        run_store_patch = patch.object(
            web_app, "visualisation_runs", store, create=True
        )
        run_store_patch.start()
        self.addCleanup(run_store_patch.stop)

    def patch_filtered_plot_store(self, store):
        run_store_patch = patch.object(
            web_app, "filtered_plot_runs", store, create=True
        )
        run_store_patch.start()
        self.addCleanup(run_store_patch.stop)

    def write_csv(self, fieldnames, rows):
        with self.csv_path.open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def write_valid_review_data(self):
        self.write_csv(
            ["location_id", "image_file", "class"],
            [{"location_id": "camera1", "image_file": "photo.png", "class": "fox"}],
        )
        annotated_images = self.root / "images"
        annotated_images.mkdir()
        Image.new("RGB", (16, 16), "green").save(annotated_images / "camera1_photo.png")

    def write_original_image(self, name, taken):
        path = self.source_images / str(taken.year) / "camera1" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        exif = Image.Exif()
        exif[0x0132] = taken.strftime("%Y:%m:%d %H:%M:%S")
        Image.new("RGB", (16, 16), "green").save(path, exif=exif)
        return path

    async def test_gallery_page_loading_keeps_event_loop_responsive(self):
        self.write_valid_review_data()
        loop = asyncio.get_running_loop()
        responsive = []
        original_load = gallery.load_rows

        def slow_load(path):
            heartbeat = threading.Event()
            loop.call_soon_threadsafe(heartbeat.set)
            responsive.append(heartbeat.wait(timeout=0.2))
            return original_load(path)

        with patch.object(gallery, "load_rows", side_effect=slow_load):
            for path in ("/", "/gallery"):
                with self.subTest(path=path):
                    responsive.clear()
                    async with self.app_user(path) as user:
                        await user.should_see(
                            "View full gallery" if path == "/" else "Gallery"
                        )
                        self.assertTrue(responsive)
                        self.assertTrue(all(responsive), "Dataset loading blocked the heartbeat")

    async def test_recent_gallery_refresh_keeps_event_loop_responsive(self):
        self.write_valid_review_data()
        loop = asyncio.get_running_loop()
        responsive = []
        original_load = gallery.load_rows

        def slow_load(path):
            heartbeat = threading.Event()
            loop.call_soon_threadsafe(heartbeat.set)
            responsive.append(heartbeat.wait(timeout=0.2))
            return original_load(path)

        with patch.object(gallery.ui, "timer") as timer:
            async with self.app_user("/") as user:
                refresh = timer.call_args_list[0].args[1]
                with patch.object(gallery, "load_rows", side_effect=slow_load):
                    await refresh()
                await user.should_see("View full gallery")
                self.assertTrue(responsive)
                self.assertTrue(all(responsive), "Dataset refresh blocked the heartbeat")

    async def test_gallery_waits_for_slow_dataset(self):
        self.write_valid_review_data()
        original_load = gallery.load_rows

        def slow_load(path):
            threading.Event().wait(timeout=3.2)
            return original_load(path)

        with patch.object(gallery, "load_rows", side_effect=slow_load):
            async with self.app_user("/gallery") as user:
                await user.should_see("Gallery")

    async def test_connection_survives_a_delayed_heartbeat(self):
        async with self.http_client() as client:
            with patch.object(core.sio.eio, "ping_interval", 0.01):
                endpoint = "/_nicegui_ws/socket.io/"
                query = {"EIO": "4", "transport": "polling"}
                response = await client.get(endpoint, params=query)
                self.assertEqual(response.status_code, 200)
                query["sid"] = json.loads(response.text[1:])["sid"]
                try:
                    ping = await client.get(endpoint, params=query)
                    self.assertEqual(ping.text, "2")
                    await asyncio.sleep(5)
                    pong = await client.post(endpoint, params=query, content="3")
                    self.assertEqual(pong.status_code, 200)
                    next_ping = await client.get(endpoint, params=query)
                    self.assertEqual(next_ping.text, "2")
                finally:
                    await client.post(endpoint, params=query, content="1")

    def test_cloud_image_url_encodes_nested_path_segments(self):
        images_root = self.root / "images"
        image_path = images_root / "2026" / "München" / "fox 1.jpg"

        self.assertEqual(
            call_cloud_image_url(
                image_path, images_root, "https://cdn.example.test/images/"
            ),
            "https://cdn.example.test/images/2026/M%C3%BCnchen/fox%201.jpg",
        )

    def test_cloud_image_url_returns_none_without_base_url(self):
        images_root = self.root / "images"

        self.assertIsNone(
            call_cloud_image_url(images_root / "photo.jpg", images_root, None)
        )

    def test_cloud_image_url_returns_none_for_annotated_fallback(self):
        images_root = self.root / "images"
        annotated_path = self.root / "labels" / "images" / "camera1_photo.png"

        self.assertIsNone(
            call_cloud_image_url(
                annotated_path, images_root, "https://cdn.example.test/images"
            )
        )

    async def test_review_page_passes_cloud_image_base_url(self):
        self.write_valid_review_data()
        reviewer = Mock()
        base_url = "https://cdn.example.test/images"

        with (
            patch.dict(os.environ, {"WILDL_ID_IMAGE_BASE_URL": base_url}),
            patch.object(web_app, "ReviewApp", return_value=reviewer) as factory,
        ):
            async with self.app_user("/review") as user:
                await user.should_see(kind=ui.image)

        self.assertGreater(factory.call_count, 0)
        for call_args in factory.call_args_list:
            self.assertEqual(call_args.args, (self.csv_path,))
            self.assertEqual(
                call_args.kwargs, {"image_base_url": base_url, "language": "en-GB"}
            )

    async def test_review_page_uses_each_browser_language_and_preserves_mode_values(self):
        self.write_valid_review_data()
        with patch.object(web_app, "LANGUAGE_UI_ENABLED", True):
            async with self.http_client() as english:
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=web_app.app),
                    base_url="http://test",
                ) as german:
                    await german.post("/language/de")
                    for client, heading, mode_label, unseen, latest, unsexed, empty, zoom, fox in (
                        (english, "Wildlife label review", "Review mode", "Unseen",
                         "Latest model incorrect", "Roe deer without sex",
                         "No images match this review mode", "Zoom in", "fox"),
                        (german, "Wildtierbilder prüfen", "Prüfmodus", "Ungesehen",
                         "Neueste Modellfehler", "Rehe ohne Geschlecht",
                         "Keine Bilder für diesen Prüfmodus", "Vergrößern", "Fuchs"),
                    ):
                        user = User(client)
                        await user.open("/review")
                        await user.should_see(heading)
                        await user.should_see(fox)
                        mode = next(iter(user.find(kind=ui.select, content=mode_label).elements))
                        options = (
                            {item: item for item in mode.options}
                            if isinstance(mode.options, list) else mode.options
                        )
                        self.assertEqual(options, {
                            "Unseen": unseen, "Latest model incorrect": latest,
                            "Roe deer without sex": unsexed,
                        })
                        zoom_button = next(
                            button for button in user.find(kind=ui.button).elements
                            if button.props.get("icon") == "zoom_in"
                        )
                        self.assertEqual(zoom_button.props["aria-label"], zoom)
                        mode.set_value("Latest model incorrect")
                        await user.should_see(empty)
                        await user.should_see("Exclude true labels")

    async def test_swabian_cleanup_keeps_full_german_safety_warning_and_can_cancel(self):
        self.write_valid_review_data()
        self.write_csv(
            ["location_id", "image_file", "class", "manual_label"],
            [{"location_id": "camera1", "image_file": "photo.png",
              "class": "fox", "manual_label": "cat"}],
        )
        image = self.root / "images" / "camera1_photo.png"
        with patch.object(web_app, "LANGUAGE_UI_ENABLED", True):
            async with self.http_client() as client:
                await client.post("/language/swabian")
                user = User(client)
                await user.open("/review")
                await user.should_see("Wildtierbilder prüafa")
                user.find("Irrelevante entferna").click()
                await user.should_see("Irrelevante Bilder entfernen?")
                await user.should_see(
                    "1 Originalbild und seine Annotationen werden unwiderruflich gelöscht. "
                    "Zugehörige CSV-Zeilen werden nach einer Sicherung entfernt. "
                    "Gelöschte Pfade werden protokolliert."
                )
                table = next(iter(user.find(kind=ui.table).elements))
                self.assertEqual(table.rows[0]["class"], "cat")
                self.assertEqual(table.rows[0]["display_class"], "Katz")
                user.find("Abbrecha").click()
                self.assertTrue(image.exists())
                self.assertIn("cat", self.csv_path.read_text(encoding="utf-8"))

    async def test_review_viewer_prefers_local_image_when_cloud_url_is_configured(self):
        self.write_valid_review_data()
        images_root = self.root / "source-images"
        local_image = images_root / "2026" / "camera1" / "photo.png"
        local_image.parent.mkdir(parents=True)
        Image.new("RGB", (16, 16), "green").save(local_image)
        base_url = "https://cdn.example.test/images"
        created_reviewers = []
        review_app_class = web_app.ReviewApp

        def create_reviewer(csv_path, image_base_url=None, language="en-GB"):
            reviewer = review_app_class(
                csv_path, image_base_url=image_base_url, language=language
            )
            created_reviewers.append(reviewer)
            return reviewer

        with (
            patch.dict(os.environ, {"WILDL_ID_IMAGE_BASE_URL": base_url}),
            patch.object(web_app, "ReviewApp", side_effect=create_reviewer),
            patch.object(review_module, "IMAGES_DIR", images_root),
            patch.object(
                review_module.LabelReview, "original_path", return_value=local_image
            ),
        ):
            async with self.app_user("/review") as user:
                await user.should_see("Wildlife label review")

        reviewer = created_reviewers[-1]
        self.assertNotIn(base_url, str(reviewer.image._props))
        self.assertEqual(str(reviewer.image.source), str(local_image))
        self.assertEqual(reviewer.current_image_path, local_image)
        self.assertEqual(reviewer.image_size, (16, 16))

    async def test_review_page_shows_two_modes_and_one_icon_cleanup(self):
        self.write_valid_review_data()

        async with self.app_user("/review") as user:
            await user.should_see("Wildlife label review")
            await user.should_see("fox")
            await user.should_see("Remove irrelevant")
            toggle = next(iter(user.find(marker="navigation-toggle").elements))
            buttons = user.find(kind=ui.button).elements
            cleanup = next(b for b in buttons if b.text == "Remove irrelevant")
            self.assertEqual(cleanup.props.get("icon"), "delete")
            captions = {button.text for button in buttons}
            self.assertNotIn("🗑️ Remove empty", captions)
            self.assertNotIn("🗑️ Remove unknown", captions)
            self.assertEqual(toggle.props.get("icon"), "chevron_right")
            user.find(marker="navigation-toggle").click()
            self.assertEqual(toggle.props.get("icon"), "chevron_left")
            user.find(marker="navigation-toggle").click()
            self.assertEqual(toggle.props.get("icon"), "chevron_right")
            mode = next(iter(user.find(kind=ui.select, content="Review mode").elements))
            self.assertEqual(mode.options, {
                "Unseen": "Unseen", "Latest model incorrect": "Latest model incorrect",
                "Roe deer without sex": "Roe deer without sex",
            })

    async def test_page_shows_missing_csv_error(self):
        async with self.app_user("/review") as user:
            await user.should_see("Review data unavailable")

    async def test_page_shows_invalid_csv_schema_error(self):
        self.write_csv(["invalid"], [{"invalid": "value"}])

        async with self.app_user("/review") as user:
            await user.should_see("Review data unavailable")

    async def test_page_shows_unreadable_csv_error(self):
        self.csv_path.mkdir()

        async with self.app_user("/review") as user:
            await user.should_see("Review data unavailable")

    def assert_footer_links(self, user):
        footers = user.find(kind=ui.footer).elements
        self.assertEqual(len(footers), 1)
        links = [
            element
            for element in next(iter(footers)).descendants()
            if isinstance(element, ui.link)
        ]
        self.assertEqual(
            [(link.text, link.props["href"]) for link in links],
            [
                ("Homepage", "https://robinweiss.de"),
                ("Docs", "https://robinweiss.de/wildlife/"),
                ("GitHub", "https://github.com/rob-weiss/wildl-id"),
            ],
        )
        for link in links:
            self.assertEqual(link.props["target"], "_blank")
            self.assertIn("noopener", link.props["rel"].split())
            self.assertIn("noreferrer", link.props["rel"].split())

    async def test_navigation_starts_as_icon_rail_on_every_page(self):
        for path in (
            "/",
            "/review",
            "/gallery",
            "/chat",
            "/visualisations",
            "/predictions",
            "/map",
            "/ballistics",
            "/status",
        ):
            with (
                self.subTest(path=path),
                patch("web.camera_map.fetch_wind", return_value={}),
                patch("web.ballistics.fetch_wind", return_value={}),
            ):
                async with self.app_user(path) as user:
                    self.assert_footer_links(user)
                    drawers = user.find(kind=ui.left_drawer).elements
                    self.assertEqual(len(drawers), 1)
                    drawer = next(iter(drawers))
                    self.assertTrue(drawer.value)
                    self.assertTrue(drawer.props.get("mini"))
                    self.assertEqual(drawer.props.get("behavior"), "desktop")
                    self.assertIn("@media (max-width: 640px)", user.client.head_html)
                    self.assertIn(
                        ".q-drawer { display: none !important; }",
                        user.client.head_html,
                    )
                    self.assertIn(
                        ".q-page-container { padding-left: 0 !important; }",
                        user.client.head_html,
                    )
                    theme = next(iter(user.find(kind=ui.colors).elements))
                    self.assertEqual(theme.props.get("primary"), "#214a3a")
                    self.assertIn("color: #53675d", user.client.head_html)
                    self.assertIn("background: #f4f6f4;", user.client.head_html)
                    links = {
                        item.props["href"]
                        for item in drawer.descendants()
                        if isinstance(item, ui.item) and "href" in item.props
                    }
                    self.assertEqual(
                        links,
                        {
                            "/",
                            "/review",
                            "/gallery",
                            "/chat",
                            "/visualisations",
                            "/predictions",
                            "/map",
                            "/ballistics",
                            "/status",
                        },
                    )
                    user.find(marker="navigation-toggle").click()
                    self.assertFalse(drawer.props.get("mini"))
                    user.find(marker="navigation-toggle").click()
                    self.assertTrue(drawer.props.get("mini"))

    async def test_mobile_navigation_offers_same_links_as_desktop(self):
        for visitor in (False, True):
            with self.subTest(visitor=visitor), patch.object(web_app, "VISITOR_MODE", visitor):
                async with self.app_user("/") as user:
                    button = next(iter(user.find(marker="mobile-navigation-button").elements))
                    menu = next(iter(user.find(marker="mobile-navigation-menu").elements))
                    drawer = next(iter(user.find(kind=ui.left_drawer).elements))
                    self.assertEqual(button.props.get("aria-label"), "Open navigation")
                    self.assertFalse(menu.value)
                    desktop_links = {
                        item.props["href"]
                        for item in drawer.descendants()
                        if isinstance(item, ui.item) and "href" in item.props
                    }
                    mobile_links = {
                        item.props["href"]
                        for item in menu.descendants()
                        if isinstance(item, ui.item) and "href" in item.props
                    }
                    self.assertEqual(mobile_links, desktop_links)

    async def test_ballistics_waits_for_initial_calculations(self):
        def slow_wind(hours):
            threading.Event().wait(timeout=3.2)
            return 0.0, 0

        with (
            patch("web.ballistics.get_max_seat_wind", side_effect=slow_wind),
            patch("web.ballistics.fetch_wind", return_value={}),
        ):
            async with self.app_user("/ballistics") as user:
                await user.should_see("Ballistics & Wind Drift")
                await user.should_see(marker="ballistics-svg")

    async def test_visitor_cannot_open_admin_pages(self):
        with patch.object(web_app, "VISITOR_MODE", True, create=True):
            async with self.http_client() as client:
                for path in ("/review", "/status"):
                    with self.subTest(path=path):
                        response = await client.get(path)
                        self.assertEqual(response.status_code, 404)

    async def test_visitor_navigation_excludes_admin_pages(self):
        with patch.object(web_app, "VISITOR_MODE", True, create=True):
            async with self.app_user("/gallery") as user:
                self.assert_footer_links(user)
                drawer = next(iter(user.find(kind=ui.left_drawer).elements))
                links = {
                    item.props["href"]
                    for item in drawer.descendants()
                    if isinstance(item, ui.item) and "href" in item.props
                }
                self.assertIn("/gallery", links)
                self.assertNotIn("/review", links)
                self.assertNotIn("/status", links)

    async def test_visitor_home_hides_review_link(self):
        with patch.object(web_app, "VISITOR_MODE", True):
            async with self.app_user("/") as user:
                await user.should_not_see(marker="recent-review-labels")
                await user.should_see(marker="recent-full-gallery")
                await user.should_see(
                    "Explore wildlife sightings, camera images, activity trends, forecasts, maps, and ballistics."
                )

    async def test_recent_gallery_links_match_header_style_and_wrap_together(self):
        self.write_csv(["location_id", "image_file", "class"], [])
        async with self.app_user("/") as user:
            heading_row = next(
                iter(user.find(marker="recent-heading-row").elements)
            )
            links_group = next(
                iter(user.find(marker="recent-heading-links").elements)
            )
            self.assertIn("flex-wrap", heading_row.classes)
            self.assertIn("shrink-0", links_group.classes)
            for marker, href in (
                ("recent-full-gallery", "/gallery"),
                ("recent-review-labels", "/review"),
            ):
                link = next(iter(user.find(marker=marker).elements))
                self.assertEqual(link.props["href"], href)
                self.assertIn("text-sm", link.classes)
                self.assertTrue(
                    any(
                        descendant is link
                        for descendant in links_group.descendants()
                    )
                )

    async def test_notification_guidance_and_feed_follow_browser_language(self):
        self.write_csv(["location_id", "image_file", "class"], [])
        calls = []

        def recent(*args, **kwargs):
            calls.append(kwargs.get("language"))
            return []

        with (
            patch.object(web_app, "LANGUAGE_UI_ENABLED", True),
            patch.object(
                web_app, "notification_topic",
                side_effect=lambda language="en-GB": (f"fake-topic-{language}", "ready"),
            ),
            patch.object(notification_log, "recent_notifications", side_effect=recent),
        ):
            async with self.http_client() as client:
                user = User(client)
                for language, heading, copy_label in (
                    ("en-GB", "Latest notifications", "Copy topic"),
                    ("de", "Neueste Benachrichtigungen", "Thema kopieren"),
                    ("swabian", "Neischte Benachrichtigunga", "Thema kopiera"),
                    ("ravensberg", "Nuiggeste Benachrichtigungen", "Thema kopieren"),
                ):
                    await client.post(f"/language/{language}")
                    await user.open("/")
                    await user.should_see(heading)
                    menu = next(iter(user.find(marker="notification-setup-menu").elements))
                    labels = [
                        element.text for element in menu.descendants()
                        if isinstance(element, ui.label)
                    ]
                    self.assertIn(f"fake-topic-{language}", labels)
                    copy = next(iter(user.find(marker="notification-copy-topic").elements))
                    self.assertEqual(copy.props["aria-label"], copy_label)
                    self.assertEqual(copy.props["data-topic"], f"fake-topic-{language}")
                    self.assertEqual(calls[-1], language)

    async def test_home_notification_setup_displays_configured_topic(self):
        topic_file = self.root / "ntfy-topic"
        topic_file.write_text("test-topic-123\n", encoding="utf-8")
        with patch.object(web_app, "NOTIFICATION_TOPIC_FILE", topic_file, create=True):
            async with self.app_user("/") as user:
                menu = next(iter(user.find(marker="notification-setup-menu").elements))
                labels = [
                    element.text
                    for element in menu.descendants()
                    if isinstance(element, ui.label)
                ]
                self.assertIn("test-topic-123", labels)
                self.assertIn(
                    "Daily summaries cover all relevant species: "
                    "🦡 badger, 🦊 fox, 🐇 hare, 🦦 marten, 🦝 raccoon, "
                    "🦌 roe deer, 🐗 wild boar.",
                    labels,
                )
                self.assertIn(
                    "Live notifications are sent for: "
                    "🦡 badger, 🦝 raccoon, 🐗 wild boar.",
                    labels,
                )
                links = [
                    element
                    for element in menu.descendants()
                    if isinstance(element, ui.link)
                ]
                self.assertTrue(
                    any("apps.apple.com" in link.props.get("href", "") for link in links)
                )
                tooltip = next(
                    iter(user.find(marker="notification-setup-tooltip").elements)
                )
                self.assertIn("test-topic-123", tooltip.text)

    @unittest.skipUnless(shutil.which("node"), "Node.js is required")
    async def test_notification_copy_button_copies_topic_and_reports_result(self):
        harness = """
        const [script, scenario] = JSON.parse(process.argv[1]);
        const result = {copied: null, emitted: []};
        const navigator = scenario === 'missing' ? {} : {clipboard: {writeText: async value => {
            if (scenario === 'denied') throw new Error('clipboard denied');
            result.copied = value;
        }}};
        const emit = value => result.emitted.push(value);
        const handler = new Function('navigator', 'emit', `return (${script})`)(navigator, emit);
        handler({currentTarget: {dataset: {topic: 'test-topic-123'}}})
            .then(() => console.log(JSON.stringify(result)));
        """
        for visitor in (False, True):
            with (
                self.subTest(visitor=visitor),
                patch.object(web_app, "VISITOR_MODE", visitor),
                patch.object(web_app, "notification_topic", return_value=("test-topic-123", "ready")),
                patch.object(notification_log, "recent_notifications", return_value=[]),
            ):
                async with self.app_user("/") as user:
                    button = next(iter(user.find(marker="notification-copy-topic").elements))
                    menu = next(iter(user.find(marker="notification-setup-menu").elements))
                    self.assertIn(button, menu.descendants())
                    self.assertEqual(button.props["data-topic"], "test-topic-123")
                    self.assertEqual(button.props["aria-label"], "Copy topic")
                    listener = next(
                        listener for listener in button._event_listeners.values()
                        if listener.type == "click"
                    )
                    for scenario, expected in (
                        ("success", {"copied": "test-topic-123", "emitted": [True]}),
                        ("denied", {"copied": None, "emitted": [False]}),
                        ("missing", {"copied": None, "emitted": [False]}),
                    ):
                        result = subprocess.run(
                            ["node", "-e", harness, json.dumps([listener.js_handler, scenario])],
                            capture_output=True, text=True, timeout=10, check=True,
                        )
                        self.assertEqual(json.loads(result.stdout), expected)
                        user.find(marker="notification-copy-topic").trigger(
                            "click", scenario == "success"
                        )
                        await user.should_see(
                            "Topic copied" if scenario == "success" else "Could not copy topic"
                        )

    async def test_visitor_home_displays_notification_topic(self):
        topic_file = self.root / "ntfy-topic"
        topic_file.write_text("private-topic-456\n", encoding="utf-8")
        self.csv_path.write_text(
            "location_id,image_file,class\n", encoding="utf-8"
        )
        with (
            patch.object(web_app, "VISITOR_MODE", True),
            patch.object(web_app, "NOTIFICATION_TOPIC_FILE", topic_file, create=True),
        ):
            async with self.app_user("/") as user:
                await user.should_see("private-topic-456")
                await user.should_see(marker="notification-setup-menu")
                menu = next(iter(user.find(marker="notification-setup-menu").elements))
                labels = [
                    element.text
                    for element in menu.descendants()
                    if isinstance(element, ui.label)
                ]
                self.assertIn(
                    "Daily summaries cover all relevant species: "
                    "🦡 badger, 🦊 fox, 🐇 hare, 🦦 marten, 🦝 raccoon, "
                    "🦌 roe deer, 🐗 wild boar.",
                    labels,
                )
                self.assertIn(
                    "Live notifications are sent for: "
                    "🦡 badger, 🦝 raccoon, 🐗 wild boar.",
                    labels,
                )

    async def test_home_notification_setup_reports_missing_topic(self):
        with patch.object(
            web_app, "NOTIFICATION_TOPIC_FILE", self.root / "missing", create=True
        ):
            async with self.app_user("/") as user:
                menu = next(iter(user.find(marker="notification-setup-menu").elements))
                labels = [
                    element.text
                    for element in menu.descendants()
                    if isinstance(element, ui.label)
                ]
                self.assertIn("Notification topic is not configured.", labels)
                await user.should_not_see(marker="notification-copy-topic")

    async def test_status_summary_is_green_and_above_job_controls_when_healthy(self):
        with (
            patch.object(web_app, "notification_config_status", return_value="ready"),
            patch.object(web_app, "notification_topic", return_value=("private", "ready")),
            patch.object(web_app.notification_log, "latest_status", return_value=None),
        ):
            async with self.app_user("/status") as user:
                await user.should_see("Everything is working")
                summary = next(iter(user.find(marker="status-summary").elements))
                controls = next(iter(user.find(marker="run-now").elements))
                self.assertIn("bg-green-100", summary.classes)
                self.assertLess(summary.id, controls.id)
                self.job_status.service_state = "failed; last result: exit-code (exit 1)"
                await web_app.status_summary.refresh()
                await user.should_see("Failures need attention")
                await user.should_not_see("Everything is working")
                summary = next(iter(user.find(marker="status-summary").elements))
                self.assertIn("bg-red-100", summary.classes)
                await user.should_see("Mail download and labelling")

    async def test_status_page_uses_browser_language_for_controls_and_readiness(self):
        with (
            patch.object(web_app, "LANGUAGE_UI_ENABLED", True),
            patch.object(
                web_app, "service_status_checks",
                return_value=[("Mail readiness", "ready (required credentials present)")],
            ),
            patch.object(web_app.notification_log, "latest_status", return_value=None),
            patch.object(background, "consistency_schedule", return_value=None),
            patch.object(background, "image_publish_status", return_value=None),
            patch.object(background, "job_service_status", return_value=None),
            patch.object(background, "job_state", return_value="idle"),
            patch("nicegui.ui.timer"),
        ):
            async with self.http_client() as client:
                await client.post("/language/de")
                user = User(client)
                await user.open("/status")
                for text in (
                    "Hintergrundaufgaben", "E-Mail-Download und Beschriftung",
                    "Jetzt ausführen", "Dienste", "E-Mail-Bereitschaft",
                    "bereit (erforderliche Zugangsdaten vorhanden)",
                    "Benachrichtigungsstatus", "Noch keine Läufe aufgezeichnet",
                ):
                    await user.should_see(text)

    def test_status_values_preserve_diagnostics_and_translate_months(self):
        self.assertEqual(
            web_app.translated_status("finished 🕒 20. Dec 26 05:01", "de"),
            "abgeschlossen 🕒 20. Dez 26 05:01",
        )
        self.assertEqual(
            web_app.translated_status("running (pid 42)", "swabian"),
            "Läuft (PID 42)",
        )
        self.assertEqual(
            web_app.translated_status("failed: sensor offline", "de"),
            "fehlgeschlagen: sensor offline",
        )
        self.assertEqual(
            web_app.translated_status(
                "last result: success (exit 0); finished 🕒 20. Dec 26 03:00", "de"
            ),
            "Letztes Ergebnis: erfolgreich (Exit 0); abgeschlossen 🕒 20. Dez 26 03:00",
        )
        self.assertEqual(
            web_app.translated_status("connected (4 connections)", "de"),
            "verbunden (4 Verbindungen)",
        )
        self.assertEqual(
            web_app.translated_status("unavailable (host status stale)", "de"),
            "nicht verfügbar (Hoststatus veraltet)",
        )
        self.assertEqual(
            web_app.translated_status("not ready (notification topic invalid)", "de"),
            "nicht bereit (Benachrichtigungsthema ungültig)",
        )

    def test_status_job_action_notifies_in_selected_language(self):
        with (
            patch.object(web_app.background, "run_now", return_value="Mail job requested"),
            patch.object(web_app.ui, "notify") as notify,
            patch.object(web_app.mail_job_details, "refresh"),
        ):
            web_app.start_mail_job("de")
        notify.assert_called_once_with("E-Mail-Aufgabe angefordert")

    def test_status_translates_known_events_but_keeps_unknown_diagnostics(self):
        self.assertEqual(
            web_app.translated_status_event("Downloaded 2 images; skipped 1 duplicates", "de"),
            "2 Bilder heruntergeladen; 1 Duplikate übersprungen",
        )
        self.assertEqual(
            web_app.translated_status_event("✗ unknown hardware error", "de"),
            "✗ unknown hardware error",
        )

    async def test_status_summary_warns_about_unavailable_checks_and_findings(self):
        with (
            patch.object(web_app, "notification_config_status", return_value="ready"),
            patch.object(web_app, "notification_topic", return_value=("private", "ready")),
            patch.object(web_app.notification_log, "latest_status", return_value=None),
            patch.object(background, "image_publish_status", return_value=(
                "active (waiting)", "tomorrow", "unavailable (host status stale)",
            )),
            patch.object(background, "consistency_schedule", return_value=(
                "active (waiting)", "tomorrow", "finished",
            )),
            patch.object(background, "consistency_result", return_value={
                "status": "complete", "findings": {
                    key: {"count": int(key == "local_only"), "examples": []}
                    for key in ("duplicate_annotations", "differing_annotations",
                                "missing_originals", "local_only", "cloud_only")
                },
            }),
        ):
            async with self.app_user("/status") as user:
                await user.should_see("Some checks need attention")
                summary = next(iter(user.find(marker="status-summary").elements))
                self.assertIn("bg-yellow-100", summary.classes)
                labels = [element.text for element in summary.descendants()
                          if isinstance(element, ui.label)]
                self.assertTrue(any("Image publishing" in label for label in labels))
                self.assertTrue(any("1 local images not uploaded to cloud yet" in label for label in labels))
                await user.should_not_see("Everything is working")

    async def test_status_summary_reports_notification_failures_and_unconfigured_checks(self):
        with (
            patch.object(web_app, "notification_config_status", return_value="not ready (missing)"),
            patch.object(web_app.notification_log, "latest_status", return_value={
                "enabled": True, "checked": datetime.now(UTC), "sent": 0,
                "failures": ["send failed"],
            }),
        ):
            async with self.app_user("/status") as user:
                await user.should_see("Failures need attention")
                summary = next(iter(user.find(marker="status-summary").elements))
                self.assertIn("bg-red-100", summary.classes)
                labels = [element.text for element in summary.descendants()
                          if isinstance(element, ui.label)]
                self.assertTrue(any("Notification sends" in label for label in labels))
                self.assertTrue(any("Notification configuration" in label for label in labels))

    async def test_status_page_shows_running_job_progress_and_services(self):
        self.job_status = background.MailJobStatus(
            running_pid=4242,
            paused=False,
            progress=(24, 100, "02:26"),
            events=["Downloaded 2 images; skipped 1 duplicates"],
            last_activity=datetime(2026, 11, 1, 15, 45, tzinfo=UTC),
            service_state="idle; last result: success (exit 0)",
        )
        async with self.app_user("/status") as user:
            await user.should_see("Background jobs")
            await user.should_see("Current job")
            await user.should_see("Running (pid 4242)")
            await user.should_see("Labelling 24 / 100 images · about 02:26 left")
            await user.should_see("Downloaded 2 images; skipped 1 duplicates")
            await user.should_see("idle; last result: success (exit 0)")
            await user.should_see("Last activity")
            await user.should_see("🕒 1. Nov 26 16:45")
            await user.should_see("Web app")
            await user.should_see("running (pid 7)")
            switch = next(iter(user.find(marker="automatic-runs").elements))
            self.assertTrue(switch.value)

    async def test_status_shows_mail_readiness_separate_from_web_health(self):
        with (
            patch.dict("os.environ", {"WILDL_ID_HOST_STATUS": str(self.root / "host.json")}),
            patch.object(background, "mail_readiness", return_value="not ready (keyring locked)"),
            patch.object(background, "keyring_status", return_value="locked"),
        ):
            async with self.app_user("/status") as user:
                await user.should_see("Mail readiness")
                await user.should_see("not ready (keyring locked)")
                await user.should_see("Keyring")
                await user.should_see("locked")
                await user.should_see("Web app")
                await user.should_see("running (pid 7)")
                readiness = next(iter(user.find(
                    content="not ready (keyring locked)", kind=ui.label
                ).elements))
                self.assertIn("status-warning", readiness.classes)

    async def test_status_shows_tunnel_and_notification_readiness_without_secrets(self):
        snapshot = self.root / "host.json"
        snapshot.write_text(json.dumps({
            "checked": time.time(),
            "tunnel_helper": "active (exited)",
            "tunnel_credential": "not ready (keyring locked)",
            "tunnel_connector": "running",
            "tunnel_connection": "connected (4 connections)",
        }))
        config = self.root / "push.json"
        config.write_text('{"cooldown_minutes":-1}')
        topic = self.root / "topic"
        topic.write_text("invalid secret with spaces")
        with (
            patch.dict("os.environ", {"WILDL_ID_HOST_STATUS": str(snapshot)}),
            patch.object(import_module("src.alerting.push_alerts"), "CONFIG_PATH", config),
            patch.object(web_app, "NOTIFICATION_TOPIC_FILE", topic),
        ):
            async with self.app_user("/status") as user:
                await user.should_see("Tunnel startup")
                await user.should_see("active (exited)")
                await user.should_see("Tunnel credential")
                await user.should_see("not ready (keyring locked)")
                await user.should_see("Tunnel connector")
                await user.should_see("running")
                await user.should_see("Tunnel connection")
                await user.should_see("connected (4 connections)")
                await user.should_see("not ready (notification configuration invalid)")
                await user.should_see("not ready (notification topic invalid)")
                await user.should_not_see("invalid secret with spaces")

    async def test_status_shows_valid_notification_configuration_and_topic(self):
        config = self.root / "push.json"
        config.write_text("{}")
        topic = self.root / "topic"
        topic.write_text("private-topic")
        with (
            patch.object(import_module("src.alerting.push_alerts"), "CONFIG_PATH", config),
            patch.object(web_app, "NOTIFICATION_TOPIC_FILE", topic),
        ):
            async with self.app_user("/status") as user:
                await user.should_see("Notification configuration")
                await user.should_see("Notification topic")
                await user.should_not_see("private-topic")
                self.assertGreaterEqual(len(user.find(content="ready", kind=ui.label).elements), 2)

    async def test_status_shows_chat_model_and_bridge_from_host_snapshot(self):
        snapshot = self.root / "host.json"
        snapshot.write_text(json.dumps({
            "checked": time.time(),
            "chat_model": "not ready (qwen2.5-coder:1.5b not installed)",
            "chat_bridge": "active (running)",
        }))
        with patch.dict("os.environ", {"WILDL_ID_HOST_STATUS": str(snapshot)}):
            async with self.app_user("/status") as user:
                await user.should_see("Chat model")
                await user.should_see("not ready (qwen2.5-coder:1.5b not installed)")
                await user.should_see("Chat bridge")
                await user.should_see("active (running)")
                warning = next(iter(user.find(
                    content="not ready (qwen2.5-coder:1.5b not installed)", kind=ui.label
                ).elements))
                self.assertIn("status-warning", warning.classes)

    async def test_status_shows_image_publish_schedule_and_result(self):
        with patch.object(background, "image_publish_status", return_value=(
            "active (waiting)", "🕒 14. Dec 26 03:00",
            "last result: success (exit 0); finished 🕒 13. Dec 26 12:48",
        )):
            async with self.app_user("/status") as user:
                await user.should_see("Image publishing")
                await user.should_see("active (waiting)")
                await user.should_see("🕒 14. Dec 26 03:00")
                await user.should_see("last result: success (exit 0); finished 🕒 13. Dec 26 12:48")

    async def test_status_warns_when_completion_timestamp_is_invalid(self):
        message = "last result: success (exit 0); finished unavailable (invalid completion timestamp)"
        with patch.object(background, "image_publish_status", return_value=(
            "active (waiting)", "not scheduled", message,
        )):
            async with self.app_user("/status") as user:
                await user.should_see(message)
                warning = next(iter(user.find(content=message, kind=ui.label).elements))
                self.assertIn("status-warning", warning.classes)

    async def test_status_shows_consistency_findings_without_claiming_data_loss(self):
        result = {
            "status": "complete",
            "checked": datetime(2026, 12, 13, tzinfo=UTC).timestamp(),
            "findings": {
                "duplicate_annotations": {"count": 1, "examples": ["Forest/image.jpg"]},
                "differing_annotations": {"count": 0, "examples": []},
                "missing_originals": {"count": 0, "examples": []},
                "local_only": {"count": 0, "examples": []},
                "cloud_only": {"count": 1, "examples": ["2025/Forest/retained.jpg"]},
            },
        }
        with (
            patch.object(background, "consistency_schedule", return_value=("active (waiting)", "tomorrow", "finished")),
            patch.object(background, "consistency_result", return_value=result),
        ):
            async with self.app_user("/status") as user:
                await user.should_see("Data consistency")
                await user.should_see("active (waiting)")
                await user.should_see("complete")
                await user.should_see("Exact duplicate annotations: 1")
                await user.should_see("Forest/image.jpg")
                await user.should_see("Cloud-only paths: 1")

    async def test_status_keeps_finding_examples_open_during_refresh(self):
        result = {
            "status": "complete",
            "checked": datetime(2026, 12, 13, tzinfo=UTC).timestamp(),
            "findings": {
                "duplicate_annotations": {"count": 0, "examples": []},
                "differing_annotations": {"count": 0, "examples": []},
                "missing_originals": {"count": 1, "examples": ["Forest/missing.jpg"]},
                "local_only": {"count": 0, "examples": []},
                "cloud_only": {"count": 0, "examples": []},
            },
        }
        with (
            patch.object(background, "consistency_schedule", return_value=("active", "tomorrow", "finished")),
            patch.object(background, "consistency_result", return_value=result),
        ):
            async with self.app_user("/status") as user:
                details = next(iter(user.find(marker="finding-missing_originals").elements))
                self.assertFalse(details.value)
                details.value = True
                await web_app.service_details.refresh()
                details = next(iter(user.find(marker="finding-missing_originals").elements))
                self.assertTrue(details.value)
                await user.should_see("Forest/missing.jpg")

    async def test_status_shows_failed_check_with_older_findings(self):
        result = {
            "status": "failed: cloud unavailable",
            "checked": datetime(2026, 12, 13, tzinfo=UTC).timestamp(),
            "findings_status": "previous complete check (stale)",
            "findings_checked": datetime(2026, 12, 10, tzinfo=UTC).timestamp(),
            "findings": {
                "duplicate_annotations": {"count": 0, "examples": []},
                "differing_annotations": {"count": 0, "examples": []},
                "missing_originals": {"count": 1, "examples": ["Forest/missing.jpg"]},
                "local_only": {"count": 0, "examples": []},
                "cloud_only": {"count": 0, "examples": []},
            },
        }
        with (
            patch.object(background, "consistency_schedule", return_value=("active", "tomorrow", "failed")),
            patch.object(background, "consistency_result", return_value=result),
        ):
            async with self.app_user("/status") as user:
                await user.should_see("failed: cloud unavailable")
                await user.should_see("previous complete check (stale)")
                await user.should_see("Missing local originals: 1")
                issue = next(iter(user.find(content="failed: cloud unavailable", kind=ui.label).elements))
                self.assertIn("status-warning", issue.classes)

    async def test_status_identifies_other_image_job_using_mail_lock(self):
        self.job_status.shared_job_pid = 4242
        async with self.app_user("/status") as user:
            await user.should_see("Another image job holds the lock (pid 4242)")

    async def test_status_counts_recent_sends_when_latest_poll_sent_zero(self):
        log_path = self.root / "logs" / "push_alerts.csv"
        now = datetime.now(UTC)
        for index in range(7):
            notification_log.record_notification(
                f"Recent {index}", "Message", now - timedelta(minutes=index), log_path
            )
        notification_log.record_notification(
            "Old", "Message", now - timedelta(hours=25), log_path
        )
        notification_log.record_status(
            True, 0, (), now, log_path.with_name("push_alerts_status.json")
        )

        with patch.object(notification_log, "LOG_PATH", log_path):
            async with self.app_user("/status") as user:
                await user.should_see("7 sent")
                await user.should_see("0 sent")
            async with self.app_user("/") as user:
                await user.should_see("Recent 6")
                await user.should_not_see(kind=ui.label, content="Old")

    async def test_status_page_shows_notification_run_status(self):
        log_path = self.root / "logs" / "push_alerts.csv"
        notification_log.record_status(
            True,
            2,
            ("RuntimeError: ntfy topic is missing from macOS Keychain",),
            datetime(2026, 11, 1, 12, 30, tzinfo=UTC),
            log_path.with_name("push_alerts_status.json"),
        )
        with patch.object(notification_log, "LOG_PATH", log_path):
            async with self.app_user("/status") as user:
                await user.should_see("Notification status")
                await user.should_see("Configured")
                await user.should_see("🕒 1. Nov 26 13:30")
                await user.should_see("2 sent")
                await user.should_see("1 failure")
                await user.should_see("Keychain topic missing")

    async def test_status_page_distinguishes_paused_notifications(self):
        config = self.root / "push.json"
        config.write_text('{"enabled":false}', encoding="utf-8")
        log_path = self.root / "logs" / "push_alerts.csv"
        notification_log.record_status(
            False, 0, (), datetime(2026, 11, 1, 12, 30, tzinfo=UTC),
            log_path.with_name("push_alerts_status.json"),
        )
        with (
            patch.object(web_app.push_alerts, "CONFIG_PATH", config),
            patch.object(notification_log, "LOG_PATH", log_path),
        ):
            async with self.app_user("/status") as user:
                await user.should_see("Disabled")
                await user.should_not_see("Not configured")

    async def test_status_switch_pauses_and_resumes_automatic_runs(self):
        with patch.object(web_app.job_control, "set_paused") as set_paused:
            async with self.app_user("/status") as user:
                await user.should_see("Idle")
                switch = next(iter(user.find(marker="automatic-runs").elements))
                switch.value = False
                switch.value = True

        self.assertEqual(
            [call.args[0] for call in set_paused.call_args_list], [True, False]
        )

    async def test_status_run_now_starts_one_manual_run(self):
        with patch.object(
            background, "run_now", return_value="Mail job started"
        ) as run_now:
            async with self.app_user("/status") as user:
                user.find(marker="run-now").click()
                await user.should_see("Mail job started")

        run_now.assert_called_once_with()

    async def test_status_relabelling_button_starts_manual_job(self):
        with patch.object(
            background, "run_labelling_now", return_value="Labelling started"
        ) as start:
            async with self.app_user("/status") as user:
                user.find(marker="relabel-now").click()
                await user.should_see("Labelling started")

        start.assert_called_once_with()

    def patch_host_job_tiles(self):
        for name, value in (
            ("image_publish_status", ("active (waiting)", "tomorrow", "finished")),
            ("consistency_schedule", ("active (waiting)", "tomorrow", "finished")),
        ):
            tile_patch = patch.object(background, name, return_value=value)
            tile_patch.start()
            self.addCleanup(tile_patch.stop)

    async def assert_job_switch_pauses_and_resumes(self, job, marker):
        self.patch_host_job_tiles()
        with patch.object(web_app.job_control, "set_paused") as set_paused:
            async with self.app_user("/status") as user:
                await user.should_see("Data consistency")
                switch = next(iter(user.find(marker=marker).elements))
                switch.value = False
                switch.value = True

        path = web_app.job_control.pause_path(job)
        self.assertEqual(
            [call.args for call in set_paused.call_args_list], [(True, path), (False, path)]
        )

    async def assert_job_run_now_requests_job(self, job, marker, message):
        self.patch_host_job_tiles()
        with (
            patch.object(background, "job_state", return_value="idle"),
            patch.object(background, "request_job", return_value=message) as request,
        ):
            async with self.app_user("/status") as user:
                await user.should_see("Data consistency")
                user.find(marker=marker).click()
                await user.should_see(message)

        request.assert_called_once_with(job)

    async def test_publish_switch_pauses_and_resumes(self):
        await self.assert_job_switch_pauses_and_resumes(
            "image-publish", "automatic-image-publish"
        )

    async def test_publish_run_now_requests_job(self):
        await self.assert_job_run_now_requests_job(
            "image-publish", "run-image-publish", "Image publishing requested"
        )

    async def test_consistency_switch_pauses_and_resumes(self):
        await self.assert_job_switch_pauses_and_resumes(
            "data-consistency", "automatic-data-consistency"
        )

    async def test_consistency_run_now_requests_job(self):
        await self.assert_job_run_now_requests_job(
            "data-consistency", "run-data-consistency", "Consistency check requested"
        )

    async def test_run_now_disabled_while_requested(self):
        self.patch_host_job_tiles()
        with patch.object(background, "job_state", return_value="requested"):
            async with self.app_user("/status") as user:
                await user.should_see("Run requested")
                button = next(iter(user.find(marker="run-image-publish").elements))
                self.assertFalse(button.enabled)

    async def test_navigation_header_keeps_height_and_shows_one_logo_per_state(self):
        async with self.app_user("/") as user:
            header = next(iter(user.find(marker="navigation-header").elements))
            self.assertIn("h-24", header.classes)
            links = [
                element
                for element in header.descendants()
                if isinstance(element, ui.link)
            ]
            self.assertEqual([link.props["href"] for link in links], ["/", "/"])
            icon_link, logo_link = links
            self.assertIn("q-mini-drawer-only", icon_link.classes)
            self.assertIn("q-mini-drawer-hide", logo_link.classes)
            self.assertEqual(
                [
                    image.source
                    for image in logo_link.descendants()
                    if image.parent_slot.name != "error"
                ],
                ["/assets/wildl-id-logo.svg"],
            )
            toggle = next(iter(user.find(marker="navigation-toggle").elements))
            self.assertIn(toggle, header.descendants())

    async def test_side_navigation_uses_review_label_and_descriptive_tooltips(self):
        async with self.app_user("/review") as user:
            drawer = next(iter(user.find(kind=ui.left_drawer).elements))
            review_items = [
                item
                for item in drawer.descendants()
                if isinstance(item, ui.item) and item.props.get("href") == "/review"
            ]
            self.assertEqual(len(review_items), 1)
            self.assertEqual(review_items[0].props.get("aria-label"), "Review")

            tooltips = {tooltip.text for tooltip in user.find(kind=ui.tooltip).elements}
            self.assertIn(
                "Review: Check detections and correct species labels.", tooltips
            )
            self.assertIn(
                "Gallery: Browse wildlife images and filter your sightings.", tooltips
            )
            self.assertIn(
                "Camera map: Camera locations and wind for the next three hours.",
                tooltips,
            )

    async def test_home_centres_summary_and_moves_page_descriptions_to_navigation(self):
        async with self.app_user("/") as user:
            await user.should_see(
                "Explore wildlife sightings, camera images, activity trends, forecasts, maps, and ballistics."
            )
            logo = next(iter(user.find(marker="home-logo").elements))
            self.assertIn("mx-auto", logo.classes)
            recent_heading = next(
                iter(user.find(kind=ui.label, content="Last 24 hours").elements)
            )
            self.assertGreater(recent_heading.id, logo.id)

    async def test_home_shows_status_summary_only_when_red_with_status_link(self):
        with (
            patch.object(web_app, "notification_config_status", return_value="ready"),
            patch.object(web_app, "notification_topic", return_value=("private", "ready")),
            patch.object(web_app.notification_log, "latest_status", return_value=None),
        ):
            async with self.app_user("/") as user:
                await user.should_not_see("Everything is working")
                await user.should_not_see(marker="status-summary")
                latest = next(
                    iter(user.find(kind=ui.label, content="Latest notifications").elements)
                )
                self.assertIsNotNone(latest)
                self.job_status.service_state = "failed; last result: exit-code (exit 1)"
                await web_app.status_summary.refresh()
                await user.should_see("Failures need attention")
                summary = next(iter(user.find(marker="status-summary").elements))
                self.assertIn("bg-red-100", summary.classes)
                await user.should_see("Open status page")
                link = next(iter(user.find(kind=ui.link, content="Open status page").elements))
                self.assertEqual(link.props["href"], "/status")

    async def test_predictions_page_plots_all_landing_page_species(self):
        import pandas as pd
        from web import predictions

        origin = pd.Timestamp.now(tz="UTC").floor("h") + pd.Timedelta(hours=1)
        frame = pd.DataFrame(
            [
                {
                    "species": species,
                    "valid_time": stamp,
                    "expected_count": 0.2,
                    "activity_index": 0.1,
                    "above_peak": False,
                    "method": "poisson",
                }
                for species in gallery.RECENT_SPECIES
                for stamp in pd.date_range(origin, periods=24, freq="h")
            ]
        )
        result = predictions.ForecastResult(
            frame,
            origin,
            origin - pd.Timedelta(hours=2),
            pd.Timestamp("2026-03-29T22:30Z"),
            "UTC",
            True,
        )
        with (
            patch.object(
                predictions,
                "read_model",
                return_value={"config": {"sites": [{"location_id": "camera1"}]}},
            ),
            patch.object(
                predictions, "forecast_next24", return_value=result
            ) as forecast,
            patch("nicegui.ui.timer"),
        ):
            async with self.app_user("/predictions") as user:
                await user.should_see("Next 24 hours")
                await user.should_see(
                    "Exploratory forecast (trained model where supported)"
                )
                await user.should_see("Trained activity model")
                await user.should_see("Model: Poisson regression")
                await user.should_see("Peak 10.0% of recorded maximum")
                await user.should_see("Model cutoff 🕒 30. Mar 26 00:30 CEST")
                await user.should_see("All times are German local time")
                await user.should_not_see("Observation coverage is unverified")
                await user.should_not_see("Forecast ready: continuous operation assumed")
                await user.should_see("Forecast ready")
                await user.should_not_see("Assume continuous observation")
                await user.should_not_see(marker="forecast-assumption")
                await user.should_not_see("Images/hour")
                await user.should_not_see("expected images")
                charts = user.find(kind=ui.echart).elements
                self.assertEqual(len(charts), len(gallery.RECENT_SPECIES))
                for chart in charts:
                    self.assertEqual(len(chart.options["series"][0]["data"]), 24)
                self.assertEqual(forecast.call_args.args[2], "camera1")
                self.assertTrue(forecast.call_args.kwargs["assume_continuous"])

    async def test_predictions_page_allows_slow_initial_forecast(self):
        async def slow_forecast(_, _language):
            await asyncio.sleep(3.2)
            ui.label("Forecast ready")

        with patch.object(web_app, "build_predictions_page", side_effect=slow_forecast):
            async with self.http_client() as client:
                response = await client.get("/predictions")
                self.assertEqual(response.status_code, 200)
                self.assertIn("Forecast ready", response.text)

    async def test_prediction_chart_and_timestamps_use_browser_language(self):
        import pandas as pd
        from web import predictions

        origin = pd.Timestamp("2026-03-20T14:00Z")
        frame = pd.DataFrame([
            {
                "species": species, "valid_time": origin, "expected_count": 0.2,
                "activity_index": 0.1, "above_peak": False, "method": "poisson",
            }
            for species in gallery.RECENT_SPECIES
        ])
        result = predictions.ForecastResult(
            frame, origin, origin, origin, "Europe/Berlin", False
        )
        best = {species: None for species in gallery.RECENT_SPECIES}
        best["fox"] = predictions.SpeciesLocation("camera1", origin, 0.1)
        summary = predictions.BestLocationResult(best, (), False)
        with (
            patch.object(web_app, "LANGUAGE_UI_ENABLED", True),
            patch.object(predictions, "read_model", return_value={
                "config": {"sites": [{"location_id": "camera1"}]}
            }),
            patch.object(predictions, "forecast_next24", return_value=result),
            patch.object(predictions, "best_location_forecast", return_value=summary),
            patch("nicegui.ui.timer") as timer,
        ):
            async with self.http_client() as client:
                await client.post("/language/de")
                user = User(client)
                await user.open("/predictions")
                await user.should_see("Nächste 24 Stunden")
                await user.should_see("Aktivität nach Tierart")
                await user.should_see("Vorhersage bereit: letzter Eintrag vor über 24 Stunden")
                await user.should_see("Explorative Vorhersage (trainiertes Modell, sofern unterstützt)")
                await user.should_see("Das Öffnen dieser Seite trainiert keine Modelle erneut.")
                chart = next(iter(user.find(marker="forecast-fox").elements))
                self.assertEqual(chart.options["series"][0]["name"], "Fuchs")
                self.assertEqual(chart.options["yAxis"]["name"], "Relative Aktivität")
                self.assertEqual(chart.options["xAxis"]["data"], ["🕒 20. Mär 26 15:00 CET"])
                await user.should_see("🕒 20. Mär 26 15:00 CET")
                callback = next(
                    call.args[1] for call in timer.call_args_list
                    if call.args[1].__name__ == "refresh_summary"
                )
                await callback()
                table = next(iter(user.find(marker="forecast-best-locations").elements))
                fox = next(row for row in table.rows if row["species_id"] == "fox")
                self.assertEqual(fox["species"], "Fuchs")
                self.assertEqual(fox["activity_label"], "Relative Aktivität für Fuchs")
                self.assertEqual(fox["window"], "🕒 20. Mär 26 15:00 CET – 🕒 20. Mär 26 16:00 CET")

    async def test_predictions_page_shows_best_available_location(self):
        import pandas as pd
        from web import predictions

        origin = pd.Timestamp.now(tz="UTC").floor("h") + pd.Timedelta(hours=1)
        frame = pd.DataFrame([
            {
                "species": species,
                "valid_time": stamp,
                "expected_count": 0.2,
                "activity_index": 0.1,
                "above_peak": False,
                "method": "poisson",
            }
            for species in gallery.RECENT_SPECIES
            for stamp in pd.date_range(origin, periods=24, freq="h")
        ])
        result = predictions.ForecastResult(
            frame, origin, origin, origin, "Europe/Berlin", False
        )
        species_results = {species: None for species in gallery.RECENT_SPECIES}
        species_results["wild boar"] = predictions.SpeciesLocation(
            "Grenzweg", pd.Timestamp("2026-12-13T04:00Z"), 0.2
        )
        species_results["fox"] = predictions.SpeciesLocation(
            "Eichelesgarten", pd.Timestamp("2026-12-13T02:00Z"), 0.9
        )
        species_results["roe deer"] = predictions.SpeciesLocation(
            "Grenzweg", pd.Timestamp("2026-12-13T04:00Z"), 1.2
        )
        summary = predictions.BestLocationResult(
            species_results, ("offline",), False,
            predictions.CombinedLocation("Grenzweg", pd.Timestamp("2026-12-13T04:00Z")),
        )
        with (
            patch.object(predictions, "read_model", return_value={
                "config": {"sites": [{"location_id": "camera1"}]}
            }),
            patch.object(predictions, "forecast_next24", return_value=result),
            patch.object(predictions, "best_location_forecast", return_value=summary),
            patch("nicegui.ui.timer") as timer,
        ):
            async with self.app_user("/predictions") as user:
                callback = next(
                    call.args[1] for call in timer.call_args_list
                    if call.args[1].__name__ == "refresh_summary"
                )
                await callback()
                await user.should_see("offline")
                await user.should_see("Overall predicted camera activity: Grenzweg")
                await user.should_see("Combined busiest hour")
                table = next(iter(user.find(marker="forecast-best-locations").elements))
                self.assertIsInstance(table, ui.table)
                rows = {row["species"]: row for row in table.rows}
                self.assertEqual(len(rows), len(gallery.RECENT_SPECIES))
                self.assertEqual(rows["Wild boar"]["location"], "Grenzweg")
                self.assertEqual(rows["Wild boar"]["activity"], "20.0%")
                self.assertEqual(rows["Wild boar"]["window"],
                                 "🕒 13. Dec 26 05:00 CET – 🕒 13. Dec 26 06:00 CET")
                self.assertEqual(rows["Fox"]["location"], "Eichelesgarten")
                self.assertEqual(rows["Fox"]["activity"], "90.0%")
                self.assertEqual(rows["Hare"]["location"], "Unavailable")
                self.assertEqual(rows["Hare"]["activity"], "Not available")
                self.assertIn("activity_fraction", rows["Hare"])
                self.assertEqual(rows["Hare"]["activity_fraction"], None)
                self.assertEqual(rows["Wild boar"]["emoji"], "🐗")
                self.assertEqual(rows["Roe deer"]["activity"], "120.0%")
                self.assertEqual(rows["Roe deer"]["activity_fraction"], 1.)

    async def test_predictions_encounter_table_and_window_dates(self):
        import pandas as pd
        from web import predictions

        origin = pd.Timestamp("2026-12-18T23:00Z")
        frame = pd.DataFrame([
            {"species": species, "valid_time": stamp, "expected_count": float("nan"),
             "encounter_probability": .2, "activity_index": .2, "above_peak": False,
             "method": "environment", "environment": "sun, moon, season, weather",
             "model_name": "Logistic regression" if species == "raccoon"
             else "Gradient-boosted trees",
             "evaluation_status": "Held-out Brier skill -3.6% versus constant baseline"}
            for species in gallery.RECENT_SPECIES
            for stamp in pd.date_range(origin, periods=24, freq="h")
        ])
        result = predictions.ForecastResult(
            frame, origin, None, pd.Timestamp("2026-10-19T00:00Z"),
            "Europe/Berlin", True, window_hours=3)
        best = {species: None for species in gallery.RECENT_SPECIES}
        best["fox"] = predictions.SpeciesLocation("Grenzweg", origin, .2)
        best["roe deer"] = predictions.SpeciesLocation("Grenzweg", origin, .329)
        best["raccoon"] = predictions.SpeciesLocation("Grenzweg", origin, .33)
        best["badger"] = predictions.SpeciesLocation("Grenzweg", origin, .669)
        best["marten"] = predictions.SpeciesLocation("Grenzweg", origin, .67)
        summary = predictions.BestLocationResult(best, (), False)
        with (
            patch.object(predictions, "read_model", return_value={
                "schema": 3, "config": {"sites": [{"location_id": "camera1"}]}}),
            patch.object(predictions, "forecast_next24", return_value=result),
            patch.object(predictions, "best_location_forecast", return_value=summary),
            patch("nicegui.ui.timer") as timer,
        ):
            async with self.app_user("/predictions") as user:
                callback = next(call.args[1] for call in timer.call_args_list
                                if call.args[1].__name__ == "refresh_summary")
                await callback()
                table = next(iter(user.find(marker="forecast-best-locations").elements))
                self.assertEqual(table.columns[2]["label"], "Encounter chance")
                fox = next(row for row in table.rows if row["species"] == "Fox")
                self.assertEqual(fox["window"],
                                 "🕒 19. Dec 26 00:00 CET – 🕒 19. Dec 26 03:00 CET")
                await user.should_see("24 hourly starts:")
                await user.should_see("Last window ends: 🕒 20. Dec 26 02:00 CET")
                await user.should_see("Model cutoff 🕒 19. Oct 26 02:00 CEST")
                await user.should_see("No camera captures")
                await user.should_see("Held-out Brier skill -3.6%")
                info = next(iter(user.find(marker="forecast-info").elements))
                self.assertIn("How predictions work", info.text)
                await user.should_see("not a neural network")
                await user.should_see("grouped into visits")
                await user.should_see("final test period")
                await user.should_see("unknown coverage is not treated as zero activity")
                await user.should_see("negative skill means worse")
                fox_model = next(iter(user.find(marker="forecast-model-fox").elements))
                raccoon_model = next(iter(user.find(marker="forecast-model-raccoon").elements))
                self.assertEqual(fox_model.text, "Model: Gradient-boosted trees")
                self.assertEqual(raccoon_model.text, "Model: Logistic regression")
                rows = {row["species"]: row for row in table.rows}
                self.assertIn("activity_fraction", rows["Fox"])
                for species, fraction, colour in (
                    ("Fox", .2, "negative"), ("Roe deer", .329, "negative"),
                    ("Raccoon", .33, "warning"), ("Badger", .669, "warning"),
                    ("Marten", .67, "positive"),
                ):
                    with self.subTest(species=species):
                        self.assertEqual(rows[species]["activity_fraction"], fraction)
                        self.assertEqual(rows[species]["activity_colour"], colour)
                self.assertEqual(rows["Fox"]["emoji"], "🦊")
                await user.should_see("🦊")
                await user.should_see("Low <33%")
                await user.should_see("High ≥67%")

    async def test_encounter_forecast_translates_evaluation_and_fallbacks(self):
        import pandas as pd
        from web import predictions

        origin = pd.Timestamp("2026-03-20T14:00Z")
        frame = pd.DataFrame([
            {
                "species": species, "valid_time": origin, "expected_count": float("nan"),
                "encounter_probability": .2, "activity_index": .2, "above_peak": False,
                "method": "calendar", "model_name": "Logistic regression",
                "evaluation_status": "Held-out Brier skill -3.6% versus constant baseline; 12 positive windows",
                "evaluation_skill": -3.6, "evaluation_positive_windows": 12,
            }
            for species in gallery.RECENT_SPECIES
        ])
        frame.loc[
            frame.species == "badger", ["evaluation_skill", "evaluation_positive_windows"]
        ] = float("nan")
        result = predictions.ForecastResult(
            frame, origin, origin, origin, "Europe/Berlin", False,
            weather_status="Weather unavailable; calendar, sun and moon fallback used",
            window_hours=3, history_status="Recent activity used where development tests supported it",
            weather_fallback="calendar", history_used=True, coverage_assumed=True,
        )
        with (
            patch.object(web_app, "LANGUAGE_UI_ENABLED", True),
            patch.object(predictions, "read_model", return_value={
                "schema": 3, "config": {"sites": [{"location_id": "camera1"}]}
            }),
            patch.object(predictions, "forecast_next24", return_value=result),
            patch("nicegui.ui.timer"),
        ):
            async with self.http_client() as client:
                await client.post("/language/de")
                user = User(client)
                await user.open("/predictions")
                await user.should_see("Modell: Logistische Regression")
                await user.should_see("Brier-Skill -3.6% gegenüber konstanter Basis; 12 positive Zeitfenster")
                await user.should_see("Keine Bewertung auf zurückgehaltenen Daten verfügbar")
                await user.should_see("Wetter nicht verfügbar; Ersatzmodell mit Kalender, Sonne und Mond verwendet")
                await user.should_see("Jüngste Aktivität verwendet, wo Entwicklungstests dies stützen")
                await user.should_see("historische Kamera-Betriebszeit ist nicht überprüft")

    async def test_swabian_forecast_is_available_in_visitor_mode(self):
        import pandas as pd
        from web import predictions

        origin = pd.Timestamp("2026-03-20T14:00Z")
        frame = pd.DataFrame([
            {
                "species": species, "valid_time": origin, "expected_count": 0.2,
                "activity_index": 0.1, "above_peak": False, "method": "poisson",
            }
            for species in gallery.RECENT_SPECIES
        ])
        result = predictions.ForecastResult(
            frame, origin, origin, origin, "Europe/Berlin", False
        )
        with (
            patch.object(web_app, "LANGUAGE_UI_ENABLED", True),
            patch.object(web_app, "VISITOR_MODE", True),
            patch.object(predictions, "read_model", return_value={
                "config": {"sites": [{"location_id": "camera1"}]}
            }),
            patch.object(predictions, "forecast_next24", return_value=result),
            patch("nicegui.ui.timer"),
        ):
            async with self.http_client() as client:
                await client.post("/language/swabian")
                user = User(client)
                await user.open("/predictions")
                await user.should_see("Nächschte 24 Schtonda")
                await user.should_see("Vorhersag bereit: letzter Eintrag vor über 24 Schtonda")
                chart = next(iter(user.find(marker="forecast-fox").elements))
                self.assertEqual(chart.options["series"][0]["name"], "Fuchs")
                self.assertEqual(chart.options["xAxis"]["data"], ["🕒 20. Mär 26 15:00 CET"])

    async def test_predictions_page_explains_recent_history_forecast(self):
        import pandas as pd
        from web import predictions

        origin = pd.Timestamp.now(tz="UTC").floor("h") + pd.Timedelta(hours=1)
        frame = pd.DataFrame(
            [
                {
                    "species": species,
                    "valid_time": stamp,
                    "expected_count": 0.2,
                    "activity_index": 1.0,
                    "above_peak": False,
                    "method": "recent-history",
                }
                for species in gallery.RECENT_SPECIES
                for stamp in pd.date_range(origin, periods=24, freq="h")
            ]
        )
        result = predictions.ForecastResult(
            frame, origin, origin - pd.Timedelta(hours=27), None, "Europe/Berlin", True
        )
        with (
            patch.object(
                predictions,
                "read_model",
                return_value={
                    "baseline_only": True,
                    "config": {"sites": [{"location_id": "old"}, {"location_id": "new"}]},
                },
            ),
            patch.object(predictions, "most_recent_camera", return_value="new"),
            patch.object(predictions, "forecast_next24", return_value=result) as forecast,
            patch("nicegui.ui.timer"),
        ):
            async with self.app_user("/predictions") as user:
                await user.should_see("Recent-history forecast (no trained model installed)")
                await user.should_see("Forecast ready: last record over 24 hours ago")
                await user.should_not_see("Observation coverage is unverified")
                await user.should_not_see("Forecast ready: continuous operation assumed")
                await user.should_see("Seven-day same-hour average")
                await user.should_see("Model: Seven-day same-hour average")
                await user.should_not_see("not a neural network")
                self.assertEqual(forecast.call_args.args[2], "new")
                await user.should_not_see(marker="forecast-units")

    async def test_predictions_page_forecasts_without_checkpoint(self):
        import pandas as pd
        from web import predictions

        now = pd.Timestamp.now(tz="UTC").floor("h")
        csv_path = self.root / "forecast-labels.csv"
        pd.DataFrame(
            [
                {
                    "location_id": "camera1",
                    "image_file": "start.jpg",
                    "class": "none",
                    "timestamp_exif": (now - pd.Timedelta(days=9)).isoformat(),
                },
                {
                    "location_id": "camera1",
                    "image_file": "fox.jpg",
                    "class": "fox",
                    "timestamp_exif": (now - pd.Timedelta(hours=2)).isoformat(),
                },
            ]
        ).to_csv(csv_path, index=False)
        with (
            patch.object(web_app, "DEFAULT_CSV", csv_path),
            patch.object(predictions, "DEFAULT_MODEL", self.root / "missing-model.json"),
            patch.object(predictions, "ENCOUNTER_MODEL", self.root / "missing-encounter.json"),
            patch.dict(os.environ, {}, clear=True),
            patch.object(
                predictions.camera_map,
                "read_camera_locations",
                return_value=[SimpleNamespace(location_id="camera1")],
            ),
            patch("nicegui.ui.timer"),
        ):
            async with self.app_user("/predictions") as user:
                await user.should_see("Recent-history forecast (no trained model installed)")
                await user.should_see("Peak 14.3% of recorded maximum")
                chart = next(iter(user.find(marker="forecast-fox").elements))
                self.assertEqual(len(chart.options["series"][0]["data"]), 24)

    async def test_map_label_toggle_starts_visible_on_map_and_hidden_on_home_then_toggles(self):
        from web import camera_map

        with (
            patch.object(camera_map, "fetch_wind", return_value={}),
            patch("nicegui.ui.timer"),
        ):
            for path, initial in (("/", "false"), ("/map", "true")):
                with self.subTest(path=path):
                    async with self.app_user(path) as user:
                        button = next(iter(user.find(marker="toggle-map-labels").elements))
                        user.find(marker="home-camera-map" if path == "/" else "camera-map").trigger("init", {})
                        self.assertEqual(button.props.get("aria-pressed"), initial)
                        user.find(marker="toggle-map-labels").click()
                        self.assertEqual(button.props.get("aria-pressed"), "true" if initial == "false" else "false")
                        user.find(marker="toggle-map-labels").click()
                        self.assertEqual(button.props.get("aria-pressed"), initial)

    async def test_map_pages_load_current_label_script_without_stale_caching(self):
        from web import camera_map

        with (
            patch.object(camera_map, "fetch_wind", return_value={}),
            patch("nicegui.ui.timer"),
        ):
            async with self.http_client() as client:
                for path in ("/", "/map"):
                    with self.subTest(path=path):
                        page = await client.get(path)
                        match = re.search(
                            r'<script src="(/assets/camera-map-labels\.js\?v=[0-9a-f]{16})"></script>',
                            page.text,
                        )
                        self.assertIsNotNone(match)
                        asset = await client.get(match.group(1))
                        self.assertEqual(asset.status_code, 200)
                        self.assertEqual(asset.headers["cache-control"], "no-store")
                        self.assertIn(b"installSeatLabels", asset.content)
                        version = hashlib.sha256(asset.content).hexdigest()[:16]
                        self.assertTrue(match.group(1).endswith(f"?v={version}"))

    async def test_map_reset_restores_initial_view_on_both_pages(self):
        from web import camera_map

        locations = self.root / "camera_locations.json"
        with (
            patch.dict(os.environ, {"WILDL_ID_CAMERA_LOCATIONS": str(locations)}),
            patch.object(camera_map, "fetch_wind", return_value={}),
            patch("nicegui.ui.timer"),
        ):
            for cameras, expected_method, expected_args in (
                ([{"location_id": "North", "latitude": 48.64, "longitude": 9.01}],
                 "fitBounds", ([[48.64, 9.01]], {"padding": [48, 48], "maxZoom": 17})),
                ([{"location_id": "North", "latitude": 48.64, "longitude": 9.01},
                  {"location_id": "South", "latitude": 48.60, "longitude": 8.98}],
                 "fitBounds", ([[48.64, 9.01], [48.60, 8.98]],
                               {"padding": [48, 48], "maxZoom": 17})),
                ([], "setView", ((48.637, 9.011), 13)),
            ):
                locations.write_text(json.dumps({"cameras": cameras}), encoding="utf-8")
                for path, map_marker in (("/", "home-camera-map"), ("/map", "camera-map")):
                    with self.subTest(path=path, cameras=cameras):
                        async with self.app_user(path) as user:
                            leaflet = next(iter(user.find(marker=map_marker).elements))
                            reset = next(iter(user.find(marker="reset-map-view").elements))
                            leaflet.set_center((1.0, 2.0)).set_zoom(5)
                            with patch.object(leaflet, "run_map_method") as run_method:
                                user.find(marker=map_marker).trigger("init", {})
                                user.find(marker="reset-map-view").click()
                            self.assertEqual(
                                run_method.call_args_list,
                                [call(expected_method, *expected_args)] * 2,
                            )
                            self.assertIs(
                                reset.parent_slot.parent, leaflet.parent_slot.parent
                            )

    async def test_map_isolated_from_navigation_stacking(self):
        from web import camera_map

        with (
            patch.object(camera_map, "fetch_wind", return_value={}),
            patch("nicegui.ui.timer"),
        ):
            for path, marker in (("/", "home-camera-map"), ("/map", "camera-map")):
                with self.subTest(path=path):
                    async with self.app_user(path) as user:
                        leaflet = next(iter(user.find(marker=marker).elements))
                        self.assertEqual(
                            leaflet.parent_slot.parent.style.get("isolation"), "isolate"
                        )

    async def test_camera_map_shows_satellite_cameras_and_wind_slider(self):
        import pandas as pd
        from nicegui import ui as nicegui_ui
        from web import camera_map

        locations = self.root / "camera_locations.json"
        locations.write_text(
            '{"cameras": ['
            '{"location_id": "North", "latitude": 48.64, "longitude": 9.01},'
            '{"location_id": "South", "latitude": null, "longitude": null}]}',
            encoding="utf-8",
        )
        start = pd.Timestamp("2026-10-31T12:00", tz="UTC")
        wind = {
            "North": [
                camera_map.WindHour(
                    start + pd.Timedelta(hours=hour),
                    5.0 + hour,
                    (270.0, 0.0, 90.0)[hour % 3],
                    9.0,
                )
                for hour in range(24)
            ]
        }
        with (
            patch.dict(os.environ, {"WILDL_ID_CAMERA_LOCATIONS": str(locations)}),
            patch.object(camera_map, "fetch_wind", return_value=wind) as fetch,
            patch("nicegui.ui.timer"),
            patch(
                "nicegui.ui.add_head_html",
                wraps=nicegui_ui.add_head_html,
            ) as add_head_html,
        ):
            async with self.app_user("/map") as user:
                await user.should_see("Camera map")
                await user.should_see(
                    "The grey arc shows where the wind blows over the selected hours. "
                    "The view sector is red when the arc overlaps it, yellow when "
                    "within 30°, green when further away."
                )
                await user.should_see("Missing coordinates")
                await user.should_see("🕒 31. Oct 26 13:00 CET")
                leaflet = next(iter(user.find(marker="camera-map").elements))
                kinds = [layer.to_dict()["type"] for layer in leaflet.layers]
                self.assertEqual(kinds.count("polyline"), 1)
                self.assertEqual(kinds.count("polygon"), 2)
                for layer in leaflet.layers:
                    shape = layer.to_dict()
                    if shape["type"] in ("polyline", "polygon"):
                        self.assertEqual(shape["args"][1]["seatIndicator"], [48.64, 9.01])
                self.assertEqual(kinds[:2], ["tileLayer", "circleMarker"])
                self.assertIn("World_Imagery", leaflet.layers[0].url_template)
                self.assertEqual(leaflet.layers[0].options["className"], "camera-map-tile")
                self.assertTrue(any(
                    "outline: 1px solid transparent" in call.args[0]
                    for call in add_head_html.call_args_list
                ))
                self.assertEqual(
                    [camera.location_id for camera in fetch.call_args.args[0]],
                    ["North"],
                )
                hours = next(iter(user.find(marker="wind-hours").elements))
                self.assertEqual(list(hours.options), list(range(1, 11)))
                self.assertEqual(hours.value, 5)
                slider = next(iter(user.find(marker="wind-hour").elements))
                self.assertEqual(slider.props["max"], 4)
                hours.set_value(3)
                self.assertEqual(slider.props["max"], 2)
                slider.set_value(2)
                await user.should_see("🕒 31. Oct 26 15:00 CET")
                self.assertEqual(len(user.find(marker="seat-rank").elements), 1)

    async def test_map_markers_link_to_the_exact_gallery_location(self):
        from web import camera_map

        locations = self.root / "camera_locations.json"
        locations.write_text(
            json.dumps({"cameras": [
                {"location_id": "Fuchs & Eiche", "latitude": 48.64, "longitude": 9.01}
            ]}),
            encoding="utf-8",
        )
        self.write_csv(["location_id", "image_file", "class"], [])
        with (
            patch.dict(os.environ, {"WILDL_ID_CAMERA_LOCATIONS": str(locations)}),
            patch.object(camera_map, "fetch_wind", return_value={}),
            patch("nicegui.ui.timer"),
        ):
            for path, map_marker, hours in (
                ("/", "home-camera-map", 24),
                ("/map", "camera-map", 336),
            ):
                with self.subTest(path=path):
                    async with self.app_user(path) as user:
                        leaflet = next(iter(user.find(marker=map_marker).elements))
                        marker = next(
                            layer for layer in leaflet.layers
                            if layer.to_dict()["type"] == "circleMarker"
                        )
                        with patch.object(type(marker), "run_method") as calls:
                            user.find(marker=map_marker).trigger("init", {})
                        self.assertTrue(any(
                            call.args[0] == ":on"
                            and "getTooltip()" in call.args[2]
                            for call in calls.call_args_list
                        ))
                        self.assertTrue(any(
                            call.args[0] == "bindTooltip"
                            and f"location=Fuchs%20%26%20Eiche&amp;hours={hours}"
                            in call.args[1]
                            for call in calls.call_args_list
                        ))
                        if path == "/map":
                            slider = next(iter(user.find(marker="sighting-days").elements))
                            with patch.object(type(marker), "run_method") as calls:
                                slider.set_value(1)
                            self.assertTrue(any(
                                call.args[0] == "bindTooltip"
                                and "location=Fuchs%20%26%20Eiche&amp;hours=24"
                                in call.args[1]
                                for call in calls.call_args_list
                            ))
                            with patch.object(type(marker), "run_method") as calls:
                                slider.set_value(0)
                            self.assertTrue(any(
                                call.args[0] == "bindTooltip"
                                and "/gallery?location=Fuchs%20%26%20Eiche" in call.args[1]
                                and "hours=" not in call.args[1]
                                for call in calls.call_args_list
                            ))

    async def test_map_gallery_window_uses_rolling_hours_and_exact_location(self):
        now = datetime.now().astimezone()
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class"],
            [
                {"location_id": location, "image_file": name,
                 "timestamp_exif": (now - timedelta(hours=hours)).isoformat(),
                 "class": "fox"}
                for location, name, hours in (
                    ("Fuchs & Eiche", "recent.jpg", 2),
                    ("Fuchs & Eiche", "old.jpg", 25),
                    ("Fuchs & Eiche Ost", "other.jpg", 2),
                )
            ],
        )
        with patch.dict(
            os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}
        ):
            async with self.app_user(
                "/gallery?location=Fuchs%20%26%20Eiche&hours=24"
            ) as user:
                await user.should_see("1 images · at Fuchs & Eiche · last 24 hours")
                prompt = next(iter(user.find(kind=ui.input, content="Smart filter").elements))
                self.assertEqual(prompt.value, "at Fuchs & Eiche last 24 hours")
                species = next(iter(user.find(kind=ui.select, content="Species").elements))
                with user.client:
                    species.set_value(["only fox"])
                await user.should_see(
                    "1 images · only 🦊 fox · at Fuchs & Eiche · last 24 hours"
                )

    async def test_gallery_rejects_invalid_map_time_windows(self):
        async with self.http_client() as client:
            for hours in (0, -1, 2161):
                with self.subTest(hours=hours):
                    response = await client.get(f"/gallery?location=Oak&hours={hours}")
                    self.assertEqual(response.status_code, 422)

    async def test_gallery_location_query_selects_only_exact_site(self):
        from urllib.parse import quote

        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class"],
            [
                {"location_id": location, "image_file": f"{index}.jpg",
                 "timestamp_exif": "2026-11-02T10:00:00", "class": "fox"}
                for index, location in enumerate(
                    ("Fuchs & Eiche", "Fuchs & Eiche Ost", "Other")
                )
            ],
        )
        with patch.dict(
            os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}
        ):
            for visitor in (False, True):
                with self.subTest(visitor=visitor), patch.object(web_app, "VISITOR_MODE", visitor):
                    async with self.app_user("/gallery?location=" + quote("Fuchs & Eiche")) as user:
                        await user.should_see("1 images · at Fuchs & Eiche")
                        select = next(iter(user.find(kind=ui.select, content="Locations").elements))
                        self.assertEqual(select.value, ["at Fuchs & Eiche"])
                        species = next(iter(user.find(kind=ui.select, content="Species").elements))
                        with user.client:
                            species.set_value(["only fox"])
                        await user.should_see("1 images · only 🦊 fox · at Fuchs & Eiche")
                        with user.client:
                            select.set_value([])
                        await user.should_see("3 images · only 🦊 fox")

            async with self.app_user("/gallery?location=Missing") as user:
                await user.should_see("0 images · at Missing")

    async def test_home_seat_ranking_recovers_and_tracks_map_wind_refresh(self):
        import pandas as pd
        from web import camera_map

        camera = camera_map.Camera("camera1", 48.6, 9.0, 270, 60)
        first = pd.Timestamp.now(tz="UTC").floor("h")
        forecasts = [
            {
                "camera1": [
                    camera_map.WindHour(
                        first + pd.Timedelta(hours=hour), 10, direction, 15
                    )
                    for hour in range(24)
                ]
            }
            for direction in (270, 90)
        ]
        with (
            patch.object(camera_map, "read_camera_locations", return_value=[camera]),
            patch.object(
                camera_map, "fetch_wind", side_effect=[OSError("offline"), *forecasts]
            ),
            patch.object(gallery.ui, "timer") as timer,
        ):
            async with self.app_user("/") as user:
                await user.should_see("Seat ranking unavailable")
                refresh = next(
                    call.args[1]
                    for call in timer.call_args_list
                    if call.args[0] == camera_map.WIND_CACHE_SECONDS
                )
                await refresh()
                await user.should_not_see("Seat ranking unavailable")
                table = next(iter(user.find(marker="home-seat-rankings").elements))
                self.assertEqual(table.rows[0]["gap"], "150°")
                self.assertEqual(
                    [column["label"] for column in table.columns if column["name"] == "sightings"],
                    ["Sightings in the last 24h"],
                )
                await user.should_not_see("Sightings (in the last 24h)")
                await refresh()
                table = next(iter(user.find(marker="home-seat-rankings").elements))
                self.assertEqual(table.rows[0]["gap"], "0°")

    async def test_home_map_below_best_seats_uses_one_day_and_five_wind_hours(self):
        import pandas as pd
        from web import camera_map

        now = datetime.now().astimezone() - timedelta(minutes=1)
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class"],
            [
                {
                    "location_id": "camera1",
                    "image_file": name,
                    "timestamp_exif": taken.isoformat(),
                    "class": species,
                }
                for name, taken, species in (
                    ("recent.jpg", now, "fox"),
                    ("recent.jpg", now, "fox"),
                    ("second.jpg", now - timedelta(minutes=5), "fox"),
                    ("recent-badger.jpg", now - timedelta(minutes=7), "badger"),
                    ("old.jpg", now - timedelta(days=2), "badger"),
                )
            ],
        )
        camera = camera_map.Camera("camera1", 48.6, 9.0, 270, 60)
        first = pd.Timestamp.now(tz="UTC").floor("h")
        wind = {
            "camera1": [
                camera_map.WindHour(
                    first + pd.Timedelta(hours=hour), 10, 270 if hour < 5 else 90, 15
                )
                for hour in range(24)
            ]
        }
        with (
            patch.object(camera_map, "read_camera_locations", return_value=[camera]),
            patch.object(camera_map, "fetch_wind", return_value=wind) as fetch,
            patch.object(gallery.ui, "timer"),
        ):
            async with self.app_user("/") as user:
                heading = next(
                    iter(user.find(kind=ui.label, content="Best seats now").elements)
                )
                map_links = user.find(
                    kind=ui.link, content="View details on map"
                )
                self.assertEqual(len(map_links.elements), 1)
                map_link = next(iter(map_links.elements))
                leaflet = next(iter(user.find(marker="home-camera-map").elements))
                self.assertLess(heading.id, leaflet.id)
                self.assertEqual(map_link.props["href"], "/map")
                self.assertLess(heading.id, map_link.id)
                self.assertLess(map_link.id, leaflet.id)
                await user.should_not_see(marker="sighting-days")
                await user.should_not_see(marker="wind-hours")
                await user.should_not_see(marker="wind-hour")
                await user.should_not_see(kind=ui.label, content="Camera map")
                await user.should_see("next 5 h")
                table = next(iter(user.find(marker="home-seat-rankings").elements))
                self.assertEqual(
                    [
                        (row["rank"], row["location"], row["gap"], row["sightings"])
                        for row in table.rows
                    ],
                    [(1, "camera1", "150°", "2 foxes 🦊, 1 badger 🦡")],
                )
                self.assertEqual(table.rows[0]["colour"], "#6c9b6466")
                self.assertNotIn(
                    "polyline", [layer.to_dict()["type"] for layer in leaflet.layers]
                )
                polygons = [
                    layer
                    for layer in leaflet.layers
                    if layer.to_dict()["type"] == "polygon"
                ]
                self.assertEqual(len(polygons), 2)
                for polygon in polygons:
                    self.assertEqual(
                        polygon.to_dict()["args"][1]["seatIndicator"],
                        [camera.latitude, camera.longitude],
                    )
                arc = polygons[-1].to_dict()
                self.assertEqual(
                    arc["args"][0],
                    camera_map.sector_polygon(
                        camera.latitude, camera.longitude, 90, 0, 150
                    ),
                )
                marker = next(
                    layer
                    for layer in leaflet.layers
                    if layer.to_dict()["type"] == "circleMarker"
                )
                with patch.object(type(marker), "run_method") as calls:
                    user.find(marker="home-camera-map").trigger("init", {})
                    label = calls.call_args.args[1]
                    self.assertIn('data-species="fox"', label)
                    self.assertIn('data-species="badger"', label)
                fetch.assert_called_once()

    async def test_map_seat_sightings_match_slider_and_refresh_without_fetching_wind(
        self,
    ):
        import pandas as pd
        from web import camera_map

        now = datetime.now().astimezone() - timedelta(minutes=1)
        fields = ["location_id", "image_file", "timestamp_exif", "class"]
        rows = [
            {
                "location_id": "camera1",
                "image_file": name,
                "timestamp_exif": taken.isoformat(),
                "class": species,
            }
            for name, taken, species in (
                ("fox.jpg", now, "fox"),
                ("badger.jpg", now - timedelta(days=3), "badger"),
            )
        ]
        self.write_csv(fields, rows)
        camera = camera_map.Camera("camera1", 48.6, 9.0, 270, 60)
        first = pd.Timestamp.now(tz="UTC").floor("h")
        wind = {
            "camera1": [
                camera_map.WindHour(first + pd.Timedelta(hours=hour), 10, 270, 15)
                for hour in range(24)
            ]
        }
        with (
            patch.object(camera_map, "read_camera_locations", return_value=[camera]),
            patch.object(camera_map, "fetch_wind", return_value=wind) as fetch,
            patch.object(gallery.ui, "timer") as timer,
        ):
            async with self.app_user("/map") as user:
                sightings = next(iter(user.find(marker="seat-sightings").elements))
                self.assertIn('data-species="fox"', sightings.content)
                self.assertIn('data-species="badger"', sightings.content)
                slider = next(iter(user.find(marker="sighting-days").elements))
                slider.set_value(1)
                sightings = next(iter(user.find(marker="seat-sightings").elements))
                self.assertIn('data-species="fox"', sightings.content)
                self.assertNotIn('data-species="badger"', sightings.content)
                slider.set_value(0)
                self.assertNotIn(
                    "data-species=",
                    next(iter(user.find(marker="seat-sightings").elements)).content,
                )
                slider.set_value(1)
                rows.append(
                    {
                        "location_id": "camera1",
                        "image_file": "marten.jpg",
                        "timestamp_exif": now.isoformat(),
                        "class": "marten",
                    }
                )
                self.write_csv(fields, rows)
                refresh = next(
                    call.args[1] for call in timer.call_args_list if call.args[0] == 60
                )
                await refresh()
                self.assertIn(
                    'data-species="marten"',
                    next(iter(user.find(marker="seat-sightings").elements)).content,
                )
                fetch.assert_called_once()

    async def test_camera_map_days_slider_updates_species_without_fetching_wind(self):
        from web import camera_map

        now = datetime.now().astimezone() - timedelta(minutes=1)
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class"],
            [
                {
                    "location_id": "camera1",
                    "image_file": name,
                    "timestamp_exif": taken.isoformat(),
                    "class": species,
                }
                for name, taken, species in (
                    ("fox.jpg", now, "fox"),
                    ("badger.jpg", now - timedelta(days=3), "badger"),
                    ("old.jpg", now - timedelta(days=20), "wild boar"),
                )
            ],
        )
        cameras = [camera_map.Camera("camera1", 48.6, 9.0)]
        with (
            patch.object(camera_map, "read_camera_locations", return_value=cameras),
            patch.object(
                camera_map, "fetch_wind", side_effect=OSError("offline")
            ) as fetch,
            patch.object(
                camera_map.ui if hasattr(camera_map, "ui") else gallery.ui, "timer"
            ),
        ):
            async with self.app_user("/map") as user:
                slider = next(iter(user.find(marker="sighting-days").elements))
                self.assertEqual(slider.value, 14)
                leaflet = next(iter(user.find(marker="camera-map").elements))
                marker = next(
                    layer
                    for layer in leaflet.layers
                    if layer.to_dict()["type"] == "circleMarker"
                )
                with patch.object(type(marker), "run_method") as marker_calls:
                    user.find(marker="camera-map").trigger("init", {})
                    label = marker_calls.call_args.args[1]
                    self.assertIn('data-species="fox"', label)
                    self.assertIn('data-species="badger"', label)
                    self.assertNotIn('data-species="wild boar"', label)
                    slider.set_value(1)
                    label = marker_calls.call_args.args[1]
                    self.assertIn('data-species="fox"', label)
                    self.assertNotIn('data-species="badger"', label)
                    await user.should_see("Sightings: last 1 day")
                    self.assertEqual(slider.props["min"], 0)
                    slider.set_value(0)
                    label = marker_calls.call_args.args[1]
                    self.assertNotIn("data-species=", label)
                    self.assertIn("camera1", label)
                    await user.should_see("Sightings: off")
                    self.assertIn(marker, leaflet.layers)
                    slider.set_value(7)
                    label = marker_calls.call_args.args[1]
                    self.assertIn('data-species="badger"', label)
                    fetch.assert_called_once()

    async def test_camera_map_ranks_seats_and_draws_views(self):
        import pandas as pd
        from web import camera_map

        locations = self.root / "camera_locations.json"
        locations.write_text(
            '{"cameras": ['
            '{"location_id": "East", "latitude": 48.64, "longitude": 9.01,'
            ' "view_direction": 90, "view_angle": 60},'
            '{"location_id": "West", "latitude": 48.65, "longitude": 9.02,'
            ' "view_direction": 270, "view_angle": 60}]}',
            encoding="utf-8",
        )
        start = pd.Timestamp("2026-10-31T12:00", tz="UTC")
        wind = {
            name: [
                camera_map.WindHour(
                    start + pd.Timedelta(hours=hour),
                    10.0,
                    270.0 if hour < 5 else 90.0,
                    15.0,
                )
                for hour in range(24)
            ]
            for name in ("East", "West")
        }
        with (
            patch.dict(os.environ, {"WILDL_ID_CAMERA_LOCATIONS": str(locations)}),
            patch.object(camera_map, "fetch_wind", return_value=wind),
        ):
            async with self.app_user("/map") as user:
                await user.should_see("Seats 13:00-18:00")
                leaflet = next(iter(user.find(marker="camera-map").elements))
                kinds = [layer.to_dict()["type"] for layer in leaflet.layers]
                self.assertEqual(kinds.count("polygon"), 6)
                hours = next(iter(user.find(marker="wind-hours").elements))
                hours.set_value(3)
                await user.should_see("Seats 13:00-16:00")

                rows = sorted(
                    user.find(marker="seat-rank").elements, key=lambda row: row.id
                )
                self.assertEqual(len(rows), 2)
                self.assertIn("#6c9b64", rows[0]._style["background-color"])
                self.assertIn("#a84235", rows[1]._style["background-color"])
                slider = next(iter(user.find(marker="wind-hour").elements))
                self.assertEqual(slider.props["max"], 2)
                slider.set_value(2)
                await user.should_see("🕒 31. Oct 26 15:00 CET")

    async def test_camera_map_without_coordinates_is_safe(self):
        from web import camera_map

        with (
            patch.dict(
                os.environ,
                {"WILDL_ID_CAMERA_LOCATIONS": str(self.root / "missing.json")},
            ),
            patch.object(camera_map, "fetch_wind") as fetch,
        ):
            async with self.app_user("/map") as user:
                await user.should_see("Camera locations unavailable")
                fetch.assert_not_called()

    async def test_predictions_page_missing_model_is_safe(self):
        from web import predictions

        with (
            patch.object(
                predictions,
                "read_model",
                side_effect=predictions.ForecastUnavailable(
                    "Trained Poisson model unavailable"
                ),
            ),
            patch("nicegui.ui.timer"),
        ):
            async with self.app_user("/predictions") as user:
                await user.should_see("Trained Poisson model unavailable")
                self.assertEqual(
                    len(user.find(kind=ui.echart).elements), len(gallery.RECENT_SPECIES)
                )

    async def test_forecast_errors_use_browser_language_without_hiding_details(self):
        from web import predictions

        with (
            patch.object(web_app, "LANGUAGE_UI_ENABLED", True),
            patch.object(
                predictions, "read_model",
                side_effect=predictions.ForecastUnavailable(
                    "No recent camera records in the past seven days",
                    code="no_recent_records",
                ),
            ),
            patch("nicegui.ui.timer"),
        ):
            async with self.http_client() as client:
                await client.post("/language/de")
                user = User(client)
                await user.open("/predictions")
                await user.should_see("Keine aktuellen Kameraeinträge in den letzten sieben Tagen")

    async def test_predictions_queue_camera_change_while_loading(self):
        import asyncio
        from dataclasses import replace

        import pandas as pd
        from web import predictions

        origin = pd.Timestamp.now(tz="UTC").floor("h") + pd.Timedelta(hours=1)
        frame = pd.DataFrame(
            [
                {
                    "species": species,
                    "valid_time": stamp,
                    "expected_count": 0.2,
                    "activity_index": 0.1,
                    "above_peak": False,
                    "method": "poisson",
                }
                for species in gallery.RECENT_SPECIES
                for stamp in pd.date_range(origin, periods=24, freq="h")
            ]
        )
        first = predictions.ForecastResult(
            frame,
            origin,
            origin - pd.Timedelta(hours=1),
            origin - pd.Timedelta(days=30),
            "Europe/Berlin",
            False,
        )
        second = replace(
            first, frame=frame.assign(expected_count=0.6, activity_index=0.8)
        )
        started, release = asyncio.Event(), asyncio.Event()
        calls = []
        block_next = {"enabled": False}

        async def predict_in_background(function, *args, **kwargs):
            if function is predictions.most_recent_camera:
                return "camera1"
            if function is predictions.best_location_forecast:
                return predictions.BestLocationResult(
                    {species: None for species in gallery.RECENT_SPECIES}, (), False
                )
            calls.append(args[2])
            if block_next["enabled"] and not started.is_set():
                started.set()
                await release.wait()
            return second if args[2] == "camera2" else first

        with (
            patch.object(
                predictions,
                "read_model",
                return_value={
                    "config": {
                        "sites": [
                            {"location_id": "camera1"},
                            {"location_id": "camera2"},
                        ]
                    }
                },
            ),
            patch("nicegui.run.io_bound", side_effect=predict_in_background),
            patch("nicegui.ui.timer"),
        ):
            async with self.app_user("/predictions") as user:
                block_next["enabled"] = True
                user.find(marker="forecast-refresh").click()
                await asyncio.wait_for(started.wait(), timeout=2)
                camera = next(iter(user.find(marker="forecast-camera").elements))
                try:
                    self.assertFalse(camera.enabled)
                    camera.set_value("camera2")
                    await asyncio.sleep(0.01)
                finally:
                    release.set()
                await user.should_see("Peak 80.0% of recorded maximum")
                self.assertEqual(calls[-1], "camera2")

    async def test_visit_chart_offers_exports_only_for_visit_results(self):
        directory = self.root / "filtered"
        directory.mkdir()
        visit_path = directory / "09_independent_visit_timelines.svg"
        visit_path.write_text("<svg/>", encoding="utf-8")
        for name in ("visits.csv", "visit_images.csv"):
            (directory / name).write_text("visit_id\nexample\n", encoding="utf-8")
        image_directory = self.root / "image-plots"
        image_directory.mkdir()
        image_path = image_directory / "09_individual_species_timelines.svg"
        image_path.write_text("<svg/>", encoding="utf-8")
        store = FakeFilteredPlotRunStore(self.root)
        store.runs = [
            SimpleNamespace(prompt="foxes", paths=[image_path], language="en-GB"),
            SimpleNamespace(prompt="foxes", paths=[visit_path], language="en-GB"),
        ]
        self.patch_filtered_plot_store(store)
        self.patch_run_store(FakeVisualisationRunStore())

        async with self.app_user("/visualisations") as user:
            await user.should_see(marker="download-visits")
            await user.should_see(marker="download-visit-images")
            selector = next(iter(user.find("Filtered SVGs").elements))
            selector.set_value(str(image_path))
            await user.should_not_see(marker="download-visits")
            selector.set_value(str(visit_path))
            await user.should_see(marker="download-visits")

    async def test_visualisations_only_show_runs_in_browser_language(self):
        english = self.root / "english.svg"
        german = self.root / "german.svg"
        english.write_text("<svg/>", encoding="utf-8")
        german.write_text("<svg/>", encoding="utf-8")
        store = FakeFilteredPlotRunStore(self.root)
        store.runs = [
            SimpleNamespace(prompt="fox", paths=[english], language="en-GB"),
            SimpleNamespace(prompt="fox", paths=[german], language="de"),
        ]
        self.patch_filtered_plot_store(store)
        overview_store = FakeVisualisationRunStore()
        self.patch_run_store(overview_store)
        with patch.object(web_app, "LANGUAGE_UI_ENABLED", True):
            async with self.http_client() as client:
                await client.post("/language/de")
                user = User(client)
                await user.open("/visualisations")
                selector = next(iter(user.find("Filtered SVGs").elements))
                self.assertIn(str(german), selector.options)
                self.assertNotIn(str(english), selector.options)
                self.assertIn("de", overview_store.lookup_languages)

    async def test_visit_frames_on_home_and_gallery_keep_exif_order(self):
        now = datetime.now().astimezone() - timedelta(minutes=1)
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class"],
            [
                {
                    "location_id": "camera1",
                    "image_file": name,
                    "timestamp_exif": (now - timedelta(minutes=minutes)).isoformat(),
                    "class": species,
                }
                for name, minutes, species in (
                    ("old.jpg", 60, "fox"),
                    ("first.jpg", 20, "fox"),
                    ("boar.jpg", 10, "wild boar"),
                    ("last.jpg", 0, "fox"),
                )
            ],
        )
        visit_ids = []
        with (
            patch.dict(
                os.environ,
                {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"},
            ),
            patch.object(gallery.ui, "timer"),
        ):
            for path in ("/", "/gallery"):
                async with self.app_user(path) as user:
                    frames = sorted(
                        user.find(marker="visit-frame").elements,
                        key=lambda frame: frame.id,
                    )
                    by_image = {
                        frame.props["data-image-file"]: frame for frame in frames
                    }
                    single_description = by_image["boar.jpg"].props["aria-label"]
                    single_time = (
                        (now - timedelta(minutes=10))
                        .astimezone(gallery.CAMERA_TIMEZONE)
                        .strftime("🕒 %-d. %b %y %H:%M")
                    )
                    self.assertEqual(single_description.count(single_time), 1)
                    self.assertNotIn(" – ", single_description)
                    long_description = by_image["last.jpg"].props["aria-label"]
                    self.assertIn(" – ", long_description)
                    self.assertIn("20 minutes", long_description)
                    # Shown by CSS on touch devices, which have no hover.
                    self.assertEqual(
                        [
                            label.text
                            for label in user.find(marker="visit-summary").elements
                        ],
                        ["2 images · 20 minutes"] * 2,
                    )
                    self.assertIn("@media (hover: none)", user.client.head_html)
                    self.assertEqual(
                        [frame.props["data-image-file"] for frame in frames],
                        ["last.jpg", "boar.jpg", "first.jpg", "old.jpg"],
                    )
                    self.assertEqual(
                        frames[0].props["data-visit-id"],
                        frames[2].props["data-visit-id"],
                    )
                    self.assertNotEqual(
                        frames[0].props["data-visit-id"],
                        frames[3].props["data-visit-id"],
                    )
                    self.assertEqual(
                        frames[0].style["border"], frames[2].style["border"]
                    )
                    self.assertIn("gallery-thumbnail", frames[0].classes)
                    for frame in frames:
                        self.assertIn("overflow-hidden", frame.classes)
                        self.assertEqual(
                            frame.style["--thumbnail-frame-colour"],
                            frame.style["border"].split()[-1],
                        )
                        hover_events = {
                            listener.type
                            for listener in frame._event_listeners.values()
                        }
                        self.assertTrue({"mouseenter", "mouseleave"} <= hover_events)
                    self.assertNotEqual(
                        frames[0].style["border"], frames[1].style["border"]
                    )
                    visit_ids.append([frame.props["data-visit-id"] for frame in frames])
                    toggle = "recent-boxes" if path == "/" else "gallery-boxes"
                    user.find(marker=toggle).click()
                    refreshed = sorted(
                        user.find(marker="visit-frame").elements,
                        key=lambda frame: frame.id,
                    )
                    self.assertEqual(
                        [frame.props["data-visit-id"] for frame in refreshed],
                        visit_ids[-1],
                    )
        self.assertEqual(visit_ids[0], visit_ids[1])

    async def test_home_shows_three_longest_positive_visits_and_refreshes(self):
        now = datetime.now(UTC) - timedelta(minutes=1)
        fields = ["location_id", "image_file", "timestamp_exif", "class"]
        rows = [
            {
                "location_id": location,
                "image_file": name,
                "timestamp_exif": (now - timedelta(minutes=minutes)).isoformat(),
                "class": species,
            }
            for name, minutes, species, location in (
                ("fox1.jpg", 50, "fox", "camera1"),
                ("fox2.jpg", 30, "fox", "camera1"),
                ("fox3.jpg", 10, "fox", "camera1"),
                ("short1.jpg", 25, "fox", "camera2"),
                ("short2.jpg", 5, "fox", "camera2"),
                ("squirrel1.jpg", 15, "squirrel", "camera1"),
                ("squirrel2.jpg", 10, "squirrel", "camera1"),
                ("single.jpg", 5, "badger", "camera1"),
                ("marten1.jpg", 8, "marten", "camera1"),
                ("marten2.jpg", 5, "marten", "camera1"),
                ("boar1.jpg", 5, "wild boar", "camera1"),
                ("boar2.jpg", 5, "wild boar", "camera1"),
                ("human1.jpg", 20, "human", "camera1"),
                ("human2.jpg", 10, "human", "camera1"),
            )
        ]
        self.write_csv(fields, rows)
        with (
            patch.dict(
                os.environ,
                {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"},
            ),
            patch.object(gallery.ui, "timer") as timer,
        ):
            async with self.app_user("/") as user:
                table = next(iter(user.find(marker="longest-sightings-table").elements))
                self.assertEqual(
                    [
                        (row["species"], row["location"], row["duration"])
                        for row in table.rows
                    ],
                    [
                        ("fox", "camera1", "40 minutes"),
                        ("fox", "camera2", "20 minutes"),
                        ("squirrel", "camera1", "5 minutes"),
                    ],
                )
                self.assertEqual(
                    [row["image_count"] for row in table.rows], [3, 2, 2]
                )
                self.assertEqual(
                    table.rows[0]["started"],
                    (now - timedelta(minutes=50)).astimezone(
                        gallery.CAMERA_TIMEZONE
                    ).strftime("%H:%M"),
                )
                self.assertEqual(
                    table.rows[0]["ended"],
                    (now - timedelta(minutes=10)).astimezone(
                        gallery.CAMERA_TIMEZONE
                    ).strftime("%H:%M"),
                )
                heading = next(
                    iter(user.find(kind=ui.label, content="Best seats now").elements)
                )
                self.assertLess(table.id, heading.id)
                self.write_csv(fields, rows[:1])
                refresh = next(
                    call.args[1] for call in timer.call_args_list if call.args[0] == 60
                )
                await refresh()
                await user.should_not_see(marker="longest-sightings-table")
                await user.should_not_see(kind=ui.label, content="Longest visits")

    async def test_longest_visits_count_detected_animals_and_show_missing_boxes(self):
        now = datetime.now(UTC) - timedelta(minutes=1)
        box = "[0.1, 0.1, 0.2, 0.2]"
        extra = "[[0.4, 0.4, 0.2, 0.2]]"
        rows = [
            {"location_id": "A", "image_file": name, "class": "fox",
             "timestamp_exif": (now - timedelta(minutes=minutes)).isoformat(),
             "box": primary, "additional_boxes": others}
            for name, minutes, primary, others in (
                ("first.jpg", 20, box, extra),
                ("second.jpg", 10, box, ""),
                ("third.jpg", 0, "", ""),
            )
        ]
        self.write_csv(
            ["location_id", "image_file", "class", "timestamp_exif", "box", "additional_boxes"],
            rows,
        )
        for visitor in (False, True):
            with self.subTest(visitor=visitor), patch.object(web_app, "VISITOR_MODE", visitor):
                async with self.app_user("/") as user:
                    table = next(iter(user.find(marker="longest-sightings-table").elements))
                    self.assertIn("animal_detections", table.rows[0])
                    self.assertEqual(table.rows[0]["animal_detections"], "≥3")
                    self.assertEqual(table.rows[0]["image_count"], 3)
                    self.assertIn("Animal detections", [col["label"] for col in table.columns])

        rows[2]["box"] = box
        self.write_csv(
            ["location_id", "image_file", "class", "timestamp_exif", "box", "additional_boxes"],
            rows,
        )
        async with self.app_user("/") as user:
            table = next(iter(user.find(marker="longest-sightings-table").elements))
            self.assertEqual(table.rows[0]["animal_detections"], "4")

        for row in rows:
            row["box"] = ""
        self.write_csv(
            ["location_id", "image_file", "class", "timestamp_exif", "box", "additional_boxes"],
            rows,
        )
        async with self.app_user("/") as user:
            table = next(iter(user.find(marker="longest-sightings-table").elements))
            self.assertEqual(table.rows[0]["animal_detections"], "Unknown")

    async def test_longest_visits_track_saved_human_corrections_in_both_modes(self):
        labels_dir = self.root / "labels"
        human_csv = labels_dir / "human_labels.csv"
        taken = datetime.now(UTC) - timedelta(minutes=1)
        predictions = [
            {
                "location_id": "camera1",
                "image_file": f"fox{index}.jpg",
                "class": "fox",
                "timestamp_exif": (taken - timedelta(minutes=minutes)).isoformat(),
            }
            for index, minutes in enumerate((40, 20, 0))
        ]
        gallery.label_data.write_records(
            labels_dir / "labels_deepfaune_pretrained" / "predictions.csv",
            predictions,
            gallery.label_data.PREDICTION_COLUMNS,
        )
        for visitor in (False, True):
            gallery.label_data.write_records(
                human_csv, [], gallery.label_data.HUMAN_COLUMNS
            )
            with (
                self.subTest(visitor=visitor),
                patch.object(web_app, "VISITOR_MODE", visitor),
                patch.object(web_app, "DEFAULT_CSV", human_csv),
                patch.object(gallery.ui, "timer") as timer,
            ):
                async with self.app_user("/") as user:
                    table = next(iter(user.find(marker="longest-sightings-table").elements))
                    self.assertEqual(table.rows[0]["species"], "fox")
                    self.assertEqual(table.rows[0]["duration"], "40 minutes")
                    check_changes = next(
                        call.args[1]
                        for call in timer.call_args_list
                        if call.args[0] == 5
                        and call.args[1].__name__ == "refresh_if_changed"
                    )
                    gallery.label_data.write_records(
                        human_csv,
                        [{**predictions[1], "manual_label": "none"}],
                        gallery.label_data.HUMAN_COLUMNS,
                    )
                    await check_changes()
                    await user.should_not_see(marker="longest-sightings-table")
                    gallery.label_data.write_records(
                        human_csv,
                        [{**row, "manual_label": "badger"} for row in predictions],
                        gallery.label_data.HUMAN_COLUMNS,
                    )
                    await check_changes()
                    table = next(
                        iter(user.find(marker="longest-sightings-table").elements)
                    )
                    self.assertEqual(
                        [
                            (row["species"], row["image_count"], row["duration"])
                            for row in table.rows
                        ],
                        [("badger", 3, "40 minutes")],
                    )
                    with patch.object(
                        gallery, "load_rows", wraps=gallery.load_rows
                    ) as load:
                        await check_changes()
                        load.assert_not_called()

    async def test_home_species_buttons_count_photos_and_survive_refresh(self):
        now = (datetime.now() - timedelta(minutes=1)).isoformat()
        fields = ["location_id", "image_file", "timestamp_exif", "class", "manual_label"]
        rows = [
            {
                "location_id": "camera1",
                "image_file": name,
                "timestamp_exif": now,
                "class": automatic,
                "manual_label": manual,
            }
            for name, automatic, manual in (
                ("fox1.jpg", "fox", ""),
                ("fox1.jpg", "fox", ""),
                ("fox2.jpg", "human", "fox"),
                ("badger.jpg", "fox", "badger"),
                ("unlabelled.jpg", "", ""),
            )
        ]
        self.write_csv(fields, rows)
        with (
            patch.dict(
                os.environ,
                {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"},
            ),
            patch.object(gallery.ui, "timer") as timer,
        ):
            async with self.app_user("/") as user:
                await user.should_not_see("Smart filter")
                await user.should_not_see("Example filters")
                await user.should_not_see("Filter guide")
                fox = next(iter(user.find(marker="recent-species-fox").elements))
                badger = next(iter(user.find(marker="recent-species-badger").elements))
                self.assertIn("(2)", fox.text)
                self.assertIn("(1)", badger.text)
                self.assertTrue(fox.visible)
                self.assertTrue(badger.visible)
                await user.should_not_see("roe deer (0)")
                await user.should_not_see(marker="recent-species-unlabelled")
                await user.should_not_see(marker="recent-species-summary")
                full_gallery_link = next(
                    iter(user.find(marker="recent-full-gallery").elements)
                )
                self.assertEqual(full_gallery_link.props.get("href"), "/gallery")
                review_link = next(
                    iter(user.find(marker="recent-review-labels").elements)
                )
                self.assertEqual(review_link.text, "Review labels")
                self.assertEqual(review_link.props.get("href"), "/review")
                self.assertIs(review_link.parent_slot, full_gallery_link.parent_slot)
                self.assertLess(full_gallery_link.id, fox.id)
                await user.should_not_see(kind=ui.label, content="4 images")
                user.find(marker="recent-species-fox").click()
                self.assertEqual(len(user.find(marker="visit-frame").elements), 3)
                await user.should_not_see(kind=ui.label, content="3 images")
                user.find(marker="recent-species-badger").click()
                self.assertEqual(len(user.find(marker="visit-frame").elements), 4)
                user.find(marker="recent-species-fox").click()
                self.assertEqual(len(user.find(marker="visit-frame").elements), 1)
                user.find(marker="recent-species-all").click()
                self.assertEqual(len(user.find(marker="visit-frame").elements), 4)
                user.find(marker="recent-species-fox").click()
                rows.append(
                    {
                        "location_id": "camera1",
                        "image_file": "fox3.jpg",
                        "timestamp_exif": now,
                        "class": "fox",
                    }
                )
                self.write_csv(fields, rows)
                await timer.call_args_list[0].args[1]()
                self.assertEqual(len(user.find(marker="visit-frame").elements), 4)
                self.assertIn("(3)", fox.text)
                self.assertEqual(fox.props.get("aria-pressed"), "true")

    async def test_home_shows_only_relevant_species(self):
        now = (datetime.now() - timedelta(minutes=1)).isoformat()
        fields = ["location_id", "image_file", "timestamp_exif", "class", "manual_label"]
        self.write_csv(
            fields,
            [
                {
                    "location_id": "camera1",
                    "image_file": name,
                    "timestamp_exif": now,
                    "class": automatic,
                    "manual_label": manual,
                }
                for name, automatic, manual in (
                    ("human-unknown.jpg", "unknown", "unknown"),
                    ("unlabelled.jpg", "", ""),
                    ("empty.jpg", "none", ""),
                    ("squirrel.jpg", "squirrel", ""),
                    ("corrected.jpg", "squirrel", "fox"),
                )
            ],
        )
        with (
            patch.dict(
                os.environ,
                {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"},
            ),
            patch.object(gallery.ui, "timer"),
        ):
            async with self.app_user("/") as user:
                await user.should_see("fox (1)")
                await user.should_see("🦊 fox")
                for marker in ("unknown", "unlabelled", "none", "squirrel"):
                    await user.should_not_see(marker=f"recent-species-{marker}")

    async def test_home_reports_missing_images_without_total_count(self):
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class"],
            [{"location_id": "camera1", "image_file": "missing.jpg",
              "timestamp_exif": datetime.now().isoformat(), "class": "fox"}],
        )
        with patch.dict(os.environ, {"WILDL_ID_IMAGE_BASE_URL": ""}):
            async with self.app_user("/") as user:
                await user.should_see("1 not available locally or in the cloud")
                await user.should_not_see(kind=ui.label, content="0 images")

    async def test_home_preserves_portrait_image_ratio_in_thumbnail_and_viewer(self):
        taken = datetime.now() - timedelta(minutes=1)
        path = self.write_original_image("portrait.jpg", taken)
        exif = Image.Exif()
        exif[0x0132] = taken.strftime("%Y:%m:%d %H:%M:%S")
        Image.new("RGB", (800, 1200), "green").save(path, exif=exif)
        self.write_csv(
            ["location_id", "image_file", "class"],
            [{"location_id": "camera1", "image_file": "portrait.jpg", "class": "fox"}],
        )
        async with self.app_user("/") as user:
            images = user.find(kind=ui.interactive_image)
            thumbnail = next(iter(images.elements))
            self.assertNotIn("h-40", thumbnail.classes)
            images.click()
            viewer = next(
                image
                for image in user.find(kind=ui.interactive_image).elements
                if image is not thumbnail
            )
            self.assertNotIn("max-h-[75vh]", viewer.classes)
            user.find(marker="recent-viewer-image").trigger(
                "loaded", {"width": 800, "height": 1200}
            )
            await asyncio.sleep(0)
            self.assertEqual(viewer.style.get("width"), "min(85vw, 40vh)")

    async def test_temperature_appears_on_home_and_gallery_thumbnails_and_carousels(self):
        labels_dir = self.root / "labels"
        predictions_path = labels_dir / "labels_model" / "predictions.csv"
        metadata_path = labels_dir / "image_metadata.csv"
        predictions_path.parent.mkdir(parents=True)
        now = datetime.now(gallery.CAMERA_TIMEZONE)
        rows = [
            {
                "location_id": "camera1",
                "image_file": name,
                "timestamp_exif": (now - timedelta(minutes=minutes)).isoformat(),
                "class": "fox",
            }
            for name, minutes in (
                ("no-temperature.jpg", 0),
                ("warm.jpg", 1),
                ("cool.jpg", 2),
            )
        ]
        with predictions_path.open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        metadata_rows = [
            {
                "location_id": row["location_id"],
                "image_file": row["image_file"],
                "temperature_celsius": temperature,
            }
            for row, temperature in zip(rows, ("", "10", "7.6"))
        ]
        with metadata_path.open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=metadata_rows[0].keys())
            writer.writeheader()
            writer.writerows(metadata_rows)

        with (
            patch.object(web_app, "DEFAULT_CSV", predictions_path),
            patch.dict(
                os.environ,
                {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"},
            ),
            patch.object(gallery.ui, "timer"),
        ):
            for path, caption_marker, next_marker in (
                ("/", "recent-image-caption", "recent-image-next"),
                ("/gallery", "gallery-image-caption", "gallery-image-next"),
            ):
                async with self.app_user(path) as user:
                    thumbnail_details = user.find(marker="thumbnail-info")
                    self.assertEqual(len(thumbnail_details.elements), 3)
                    self.assertTrue(
                        all(
                            "whitespace-pre-line" in label.classes
                            for label in thumbnail_details.elements
                        )
                    )
                    warm_timestamp = now - timedelta(minutes=1)
                    cool_timestamp = now - timedelta(minutes=2)
                    warm_details = (
                        f"🦊 fox\u00a0\u00a0\u00a0📍 camera1\n"
                        f"{format_datetime(warm_timestamp)}\u00a0\u00a0\u00a0🌡️ 10 °C"
                    )
                    cool_details = (
                        f"🦊 fox\u00a0\u00a0\u00a0📍 camera1\n"
                        f"{format_datetime(cool_timestamp)}\u00a0\u00a0\u00a0🌡️ 8 °C"
                    )
                    missing_temperature_details = (
                        f"🦊 fox\u00a0\u00a0\u00a0📍 camera1\n{format_datetime(now)}"
                    )
                    self.assertEqual(
                        {label.text for label in thumbnail_details.elements},
                        {
                            missing_temperature_details,
                            warm_details,
                            cool_details,
                        },
                    )
                    self.assertTrue(
                        all(" · 📍" not in label.text for label in thumbnail_details.elements)
                    )
                    tooltip_texts = {
                        tooltip.text for tooltip in user.find(kind=ui.tooltip).elements
                    }
                    self.assertTrue(
                        any("🌡️ 10 °C" in text for text in tooltip_texts)
                    )
                    self.assertTrue(
                        any(
                            format_datetime(warm_timestamp) in text
                            for text in tooltip_texts
                        )
                    )
                    self.assertTrue(
                        any(format_datetime(now) in text for text in tooltip_texts)
                    )

                    thumbnails = user.find(kind=ui.interactive_image)
                    thumbnails.click()
                    caption = next(
                        iter(user.find(marker=caption_marker).elements)
                    )
                    self.assertNotIn("\n", caption.text)
                    self.assertIn(
                        "🦊 fox\u00a0\u00a0\u00a0📍 camera1\u00a0\u00a0\u00a0"
                        + format_datetime(now),
                        caption.text,
                    )
                    self.assertNotIn("🦊 fox · 📍", caption.text)
                    user.find(marker=next_marker).click()
                    self.assertIn(
                        "🦊 fox\u00a0\u00a0\u00a0📍 camera1\u00a0\u00a0\u00a0"
                        + format_datetime(warm_timestamp)
                        + "\u00a0\u00a0\u00a0🌡️ 10 °C",
                        caption.text,
                    )
                    user.find(marker=next_marker).click()
                    self.assertIn(
                        "🦊 fox\u00a0\u00a0\u00a0📍 camera1\u00a0\u00a0\u00a0"
                        + format_datetime(cool_timestamp)
                        + "\u00a0\u00a0\u00a0🌡️ 8 °C",
                        caption.text,
                    )

    async def test_home_hides_job_progress_when_idle(self):
        async with self.app_user("/") as user:
            await user.should_not_see(marker="home-job-progress")

    async def test_home_shows_indeterminate_progress_while_downloading(self):
        self.job_status = background.MailJobStatus(
            running_pid=4242, paused=False, progress=None
        )

        with patch.object(gallery.ui, "timer") as timer:
            async with self.app_user("/") as user:
                await user.should_see("Downloading and labelling")
                progress = next(iter(user.find(marker="home-job-progress").elements))
                self.assertTrue(progress.props.get("indeterminate"))
                self.job_status = background.MailJobStatus(
                    running_pid=None, paused=False, progress=None
                )
                progress_timer = next(
                    call.args[1]
                    for call in timer.call_args_list
                    if call.args[0] == 5 and call.args[1].__name__ != "refresh_if_changed"
                )
                progress_timer()
                await user.should_not_see(marker="home-job-progress")

    async def test_home_shows_determinate_progress_while_labelling(self):
        self.job_status = background.MailJobStatus(
            running_pid=4242,
            paused=False,
            progress=(24, 100, "02:26"),
        )

        async with self.app_user("/") as user:
            await user.should_see("Labelling 24 / 100 images · about 02:26 left")
            heading = next(
                iter(user.find(kind=ui.label, content="Last 24 hours").elements)
            )
            progress = next(iter(user.find(marker="home-job-progress").elements))
            self.assertGreater(progress.id, heading.id)
            self.assertAlmostEqual(progress.value, 0.24)

    async def test_home_recent_gallery_shows_boxes_and_refreshes_csv(self):
        now = datetime.now()
        fields = [
            "location_id",
            "image_file",
            "timestamp_exif",
            "class",
            "manual_label",
            "box",
        ]
        rows = [
            {
                "location_id": "camera1",
                "image_file": "fox.jpg",
                "timestamp_exif": (now - timedelta(hours=1)).isoformat(),
                "class": "human",
                "manual_label": "fox",
                "box": "[0.5, 0.5, 0.4, 0.2]",
            },
            {
                "location_id": "camera1",
                "image_file": "human.jpg",
                "timestamp_exif": now.isoformat(),
                "class": "human",
            },
            {
                "location_id": "camera1",
                "image_file": "old.jpg",
                "timestamp_exif": (now - timedelta(hours=25)).isoformat(),
                "class": "fox",
            },
        ]
        self.write_csv(fields, rows)
        with (
            patch.dict(
                os.environ,
                {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"},
            ),
            patch.object(gallery.ui, "timer") as timer,
        ):
            async with self.app_user("/") as user:
                await user.should_see("Last 24 hours")
                await user.should_see("fox (1)")
                image = next(iter(user.find(kind=ui.interactive_image).elements))
                self.assertTrue(image.source.endswith("/camera1/fox.jpg"))
                user.find(kind=ui.interactive_image).trigger(
                    "loaded", {"width": 1600, "height": 900}
                )
                self.assertIn('x="480.0" y="360.0" width="640.0"', image.content)
                self.assertNotIn("<text", image.content)
                self.assertNotIn("True:", image.content)
                user.find(kind=ui.interactive_image).click()
                viewer_image = next(
                    iter(user.find(marker="recent-viewer-image").elements)
                )
                user.find(marker="recent-viewer-image").trigger(
                    "loaded", {"width": 1600, "height": 900}
                )
                self.assertIn("<text", viewer_image.content)
                self.assertIn("True:", viewer_image.content)
                user.find(marker="recent-image-close").click()
                self.assertTrue(timer.call_args_list)
                self.assertCountEqual(
                    [call.args[0] for call in timer.call_args_list],
                    [0.5, 60, 5, 5, 5, 60, 900, 60, 60],
                )
                refresh = timer.call_args_list[0].args[1]
                rows[0]["timestamp_exif"] = (now - timedelta(hours=25)).isoformat()
                rows.append(
                    {
                        "location_id": "camera1",
                        "image_file": "boar.jpg",
                        "timestamp_exif": now.isoformat(),
                        "class": "wild boar",
                    }
                )
                self.write_csv(fields, rows)
                await refresh()
                await user.should_see("wild boar (1)")
                sources = [
                    image.source
                    for image in user.find(kind=ui.interactive_image).elements
                    if image is not viewer_image
                ]
                self.assertTrue(any(source.endswith("/boar.jpg") for source in sources))
                self.assertFalse(any(source.endswith("/fox.jpg") for source in sources))

    async def test_home_shows_new_photos_once_labelled_and_refreshes_annotations(self):
        now = datetime.now() - timedelta(minutes=1)
        fields = [
            "location_id",
            "image_file",
            "timestamp_exif",
            "class",
            "manual_label",
            "box",
        ]
        excluded = {
            "location_id": "camera1",
            "image_file": "excluded.jpg",
            "class": "human",
        }
        self.write_csv(fields, [excluded])
        self.write_original_image("recent.jpg", now)
        self.write_original_image("excluded.jpg", now)
        self.write_original_image("old.jpg", now - timedelta(hours=25))
        self.write_original_image("future.jpg", now + timedelta(hours=1))
        with patch.object(gallery.ui, "timer") as timer:
            async with self.app_user("/") as user:
                await user.should_see("No sightings in the last 24 hours")
                await user.should_not_see(kind=ui.interactive_image)
                self.write_csv(
                    fields,
                    [
                        excluded,
                        {
                            "location_id": "camera1",
                            "image_file": "recent.jpg",
                            "class": "fox",
                            "manual_label": "badger",
                            "box": "[0.5, 0.5, 0.4, 0.2]",
                        },
                    ],
                )
                await timer.call_args_list[0].args[1]()
                await user.should_see("badger (1)")
                await user.should_see("🦡 badger")
                await user.should_not_see("Automatic:")
                self.assertFalse(
                    any(
                        label.text == "Unlabelled"
                        for label in user.find(kind=ui.label).elements
                    )
                )
                image = next(iter(user.find(kind=ui.interactive_image).elements))
                user.find(kind=ui.interactive_image).trigger(
                    "loaded", {"width": 16, "height": 16}
                )
                self.assertNotIn("<text", image.content)
                self.write_original_image("new-arrival.jpg", now)
                await timer.call_args_list[0].args[1]()
                await user.should_see("badger (1)")

    def test_original_capture_time_preserves_embedded_exif_offset(self):
        import piexif

        path = self.write_original_image("offset.jpg", datetime(2026, 10, 25, 2, 50))
        exif = piexif.dump(
            {
                "Exif": {
                    piexif.ExifIFD.DateTimeOriginal: b"2026:10:25 02:50:00",
                    piexif.ExifIFD.OffsetTimeOriginal: b"+02:00",
                }
            }
        )
        Image.new("RGB", (16, 16), "green").save(path, exif=exif)

        rows = gallery.rows_with_originals([], gallery.image_paths(self.source_images))

        self.assertEqual(
            gallery.row_datetime(rows[0]).isoformat(), "2026-10-25T02:50:00+02:00"
        )

    def test_original_with_invalid_exif_does_not_use_filename_time(self):
        taken = datetime(2026, 10, 30, 12, 45)
        path = self.write_original_image("Aufnahme_261030_1245_test.jpg", taken)
        with Image.open(path) as original:
            original.load()
            exif = original.getexif()
            exif[0x0132] = "invalid capture time"
            original.save(path, exif=exif)
        rows = gallery.rows_with_originals([], gallery.image_paths(self.source_images))
        self.assertEqual(len(rows), 1)
        self.assertIsNone(gallery.row_datetime(rows[0]))

    async def test_gallery_shows_new_photos_without_label_rows(self):
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class"],
            [
                {
                    "location_id": "camera1",
                    "image_file": "labelled.jpg",
                    "timestamp_exif": "2026-10-01T12:00:00",
                    "class": "fox",
                }
            ],
        )
        self.write_original_image("labelled.jpg", datetime(2026, 10, 1, 12))
        self.write_original_image("new-arrival.jpg", datetime.now())
        async with self.app_user("/gallery") as user:
            await user.should_see("2 images · all images")
            await user.should_see("Unlabelled")

    async def test_gallery_excludes_local_images_marked_deleted(self):
        labels_dir = self.root / "repository" / "labels"
        labels_dir.mkdir(parents=True)
        human_csv = labels_dir / "human_labels.csv"
        human_csv.write_text(
            "location_id,image_file,box,manual_label\n", encoding="utf-8"
        )
        with (labels_dir / "deleted_images.csv").open(
            "w", newline="", encoding="utf-8"
        ) as target:
            writer = csv.DictWriter(target, fieldnames=["location_id", "image_file"])
            writer.writeheader()
            writer.writerow(
                {"location_id": "camera1", "image_file": "deleted.jpg"}
            )
        self.write_original_image("deleted.jpg", datetime.now())
        self.write_original_image("current.jpg", datetime.now())

        with (
            patch.object(web_app, "DEFAULT_CSV", human_csv),
            patch.object(gallery, "load_rows", return_value=[]),
        ):
            async with self.app_user("/gallery") as user:
                await user.should_see("1 images · all images")
                images = list(user.find(kind=ui.interactive_image).elements)
                self.assertEqual(len(images), 1)
                self.assertTrue(images[0].source.endswith("/current.jpg"))

    async def test_gallery_relevant_species_is_first_example_and_boxes_default_on(self):
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class"],
            [
                {
                    "location_id": "camera1",
                    "image_file": name,
                    "timestamp_exif": "2025-01-01T00:00:00",
                    "class": label,
                }
                for name, label in (
                    ("fox.jpg", "fox"),
                    ("squirrel.jpg", "squirrel"),
                    ("empty.jpg", "none"),
                )
            ],
        )
        with patch.dict(
            os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}
        ):
            async with self.app_user("/gallery") as user:
                await user.should_see("3 images · all images")
                await user.should_not_see(
                    kind=ui.switch, content="Relevant species only"
                )
                relevant = next(
                    iter(
                        user.find(
                            kind=ui.button, content="Relevant species only"
                        ).elements
                    )
                )
                self.assertEqual(relevant.parent_slot.children[0], relevant)
                user.find(kind=ui.button, content="Relevant species only").click()
                await user.should_see("1 images · relevant species")
                boxes = next(iter(user.find(marker="gallery-boxes").elements))
                self.assertEqual(boxes.props.get("aria-pressed"), "true")
                user.find("Smart filter").clear()
                user.find("Smart filter").type("only squirrels").trigger(
                    "keydown.enter"
                )
                await user.should_see("1 images · only")
                user.find("Smart filter").clear()
                user.find("Smart filter").trigger("keydown.enter")
                await user.should_see("3 images · all images")

    async def test_gallery_quick_species_filters_combine_with_map_window(self):
        now = datetime.now().astimezone()
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class", "manual_label"],
            [
                {"location_id": location, "image_file": name,
                 "timestamp_exif": (now - timedelta(hours=hours)).isoformat(),
                 "class": automatic, "manual_label": manual}
                for location, name, hours, automatic, manual in (
                    ("Oak", "fox.jpg", 2, "fox", ""),
                    ("Oak", "corrected.jpg", 3, "human", "fox"),
                    ("Oak", "badger.jpg", 2, "fox", "badger"),
                    ("Oak", "squirrel.jpg", 2, "squirrel", ""),
                    ("Oak", "old.jpg", 25, "fox", ""),
                    ("Pine", "elsewhere.jpg", 2, "fox", ""),
                )
            ],
        )
        with patch.dict(
            os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}
        ):
            async with self.app_user("/gallery?location=Oak&hours=24") as user:
                await user.should_see("4 images · at Oak · last 24 hours")
                fox = next(iter(user.find(marker="gallery-species-fox").elements))
                badger = next(iter(user.find(marker="gallery-species-badger").elements))
                all_species = next(iter(user.find(marker="gallery-species-all").elements))
                self.assertIn("(2)", fox.text)
                self.assertIn("(1)", badger.text)
                self.assertIn("(4)", all_species.text)
                user.find(marker="gallery-species-fox").click()
                await user.should_see("2 images · at Oak · last 24 hours")
                self.assertEqual(fox.props.get("aria-pressed"), "true")
                user.find(marker="gallery-species-badger").click()
                await user.should_see("3 images · at Oak · last 24 hours")
                user.find(marker="gallery-species-fox").click()
                await user.should_see("1 images · at Oak · last 24 hours")
                user.find(marker="gallery-species-all").click()
                await user.should_see("4 images · at Oak · last 24 hours")
                self.assertEqual(all_species.props.get("aria-pressed"), "true")
                user.find(marker="gallery-species-fox").click()
                user.find("Smart filter").clear()
                user.find("Smart filter").type("at Pine last 24 hours").trigger(
                    "keydown.enter"
                )
                await user.should_see("1 images · at Pine · last 24 hours")
                self.assertEqual(fox.props.get("aria-pressed"), "true")
                self.assertIn("(1)", fox.text)
                self.assertFalse(badger.visible)
                user.find(marker="gallery-species-all").click()
                await user.should_see("1 images · at Pine · last 24 hours")

    async def test_gallery_counts_distinct_photos_with_multiple_annotations(self):
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class", "manual_label"],
            [
                {"location_id": "Oak", "image_file": name,
                 "timestamp_exif": "2026-01-01T12:00:00",
                 "class": "fox", "manual_label": label}
                for name, label in (
                    ("shared.jpg", "fox"),
                    ("shared.jpg", "fox"),
                    ("shared.jpg", "badger"),
                    ("other.jpg", "fox"),
                )
            ],
        )
        with patch.dict(
            os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}
        ):
            async with self.app_user("/gallery") as user:
                await user.should_see("2 images · all images")
                all_species = next(iter(user.find(marker="gallery-species-all").elements))
                self.assertIn("(2)", all_species.text)
                self.assertEqual(len(user.find(marker="thumbnail-info").elements), 3)
                user.find(marker="gallery-species-badger").click()
                await user.should_see("1 images ·")

    async def test_gallery_bird_classes_are_in_dropdown_not_quick_filters(self):
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class"],
            [
                {"location_id": "Oak", "image_file": f"{label}.jpg",
                 "timestamp_exif": "2026-01-01T12:00:00", "class": label}
                for label in ("bird", "pigeon", "crow", "fox")
            ],
        )
        with patch.dict(
            os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}
        ):
            async with self.app_user("/gallery") as user:
                await user.should_see("4 images · all images")
                selector = next(iter(user.find(kind=ui.select, content="Species").elements))
                for species, expected in (("bird", 3), ("pigeon", 1), ("crow", 1)):
                    self.assertIn(f"only {species}", selector.options)
                    await user.should_not_see(marker=f"gallery-species-{species}")
                    with user.client:
                        selector.set_value([f"only {species}"])
                    await user.should_see(f"{expected} images ·")
                    with user.client:
                        selector.set_value([])
                    await user.should_see("4 images · all images")

    async def test_gallery_lighting_select_uses_canonical_csv_not_capture_time(self):
        predictions = self.root / "labels" / "labels_model" / "predictions.csv"
        metadata = self.root / "labels" / "image_metadata.csv"
        rows = [
            {"location_id": "Oak", "image_file": name, "class": "fox",
             "timestamp_exif": timestamp, "lighting": lighting}
            for name, timestamp, lighting in (
                ("dark-noon.jpg", "2025-01-01T12:00:00", "bright"),
                ("bright-midnight.jpg", "2025-01-02T00:00:00", "dark"),
                ("unknown.jpg", "2025-01-03T12:00:00", "dark"),
            )
        ]
        gallery.label_data.write_records(
            predictions, rows, gallery.label_data.PREDICTION_COLUMNS
        )
        gallery.label_data.write_records(
            metadata,
            [
                {"location_id": "Oak", "image_file": name, "lighting": lighting}
                for name, lighting in (
                    ("dark-noon.jpg", "dark"),
                    ("bright-midnight.jpg", "bright"),
                    ("unknown.jpg", ""),
                )
            ],
            gallery.label_data.METADATA_COLUMNS,
        )
        with (
            patch.object(web_app, "DEFAULT_CSV", predictions),
            patch.dict(os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}),
        ):
            async with self.app_user("/gallery") as user:
                lighting = next(iter(user.find(kind=ui.select, content="Lighting").elements))
                self.assertIn("dark", lighting.options)
                self.assertIn("bright", lighting.options)
                self.assertEqual(lighting.options["dark"], "Dark")
                self.assertEqual(lighting.options["bright"], "Bright")
                with user.client:
                    lighting.set_value("dark")
                await user.should_see("1 images · 🌙 dark lighting")
                cards = user.find(marker="visit-frame").elements
                self.assertEqual({card.props["data-image-file"] for card in cards}, {"dark-noon.jpg"})
                with user.client:
                    lighting.set_value("bright")
                await user.should_see("1 images · ☀️ bright lighting")
                cards = user.find(marker="visit-frame").elements
                self.assertEqual({card.props["data-image-file"] for card in cards}, {"bright-midnight.jpg"})

    async def test_home_species_notification_has_emoji_only_in_title(self):
        log_path = self.root / "push_alerts.csv"
        notification_log.record_notification(
            "🐗 Wild boar at Grenzweg",
            "1 🐗 wild boar at 20:10 (02-11-2026)",
            datetime.now(UTC) - timedelta(minutes=1),
            log_path,
        )
        with patch.object(notification_log, "LOG_PATH", log_path):
            async with self.app_user("/") as user:
                await user.should_see("🐗 Wild boar at Grenzweg")
                await user.should_see("🕒 2. Nov 26 20:10")
                await user.should_not_see(
                    "1 🐗 wild boar at 20:10 (02-11-2026)"
                )

    async def test_home_notification_shows_exact_cached_ntfy_image(self):
        log_path = self.root / "push_alerts.csv"
        image_path = self.root / "sent.jpg"
        Image.new("RGB", (40, 30), "green").save(image_path)
        original = image_path.read_bytes()
        notification_log.record_notification(
            "🐗 Wild boar at camera1",
            "20:10 (02-11-2026)",
            datetime.now(UTC) - timedelta(minutes=1),
            log_path,
            image_path=image_path,
        )
        image_path.unlink()
        with patch.object(notification_log, "LOG_PATH", log_path):
            async with self.app_user("/") as user:
                image = next(iter(user.find(marker="notification-image").elements))
                source = image.source
                self.assertTrue(source.startswith("/notification-images/"))
            async with self.http_client() as client:
                response = await client.get(source)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.content, original)
                self.assertEqual(
                    (
                        await client.get("/notification-images/not-an-image.txt")
                    ).status_code,
                    404,
                )

    def test_legacy_notification_image_uses_publishers_fixed_cet_camera_clock(self):
        first = self.write_original_image("correct.jpg", datetime(2026, 7, 1, 20, 10))
        second = self.write_original_image("wrong.jpg", datetime(2026, 7, 1, 21, 10))
        rows = [
            {
                "location_id": "camera1",
                "image_file": path.name,
                "timestamp_exif": taken,
                "class": "fox",
            }
            for path, taken in (
                (first, "2026-07-01T20:10:00"),
                (second, "2026-07-01T21:10:00"),
            )
        ]
        notice = {
            "title": "🦊 Fox at camera1",
            "message": "21:10 (01-07-2026)",
            "image_file": None,
            "attachment_recorded": False,
        }

        source = web_app.notification_image_source(
            notice, rows, gallery.image_paths(self.source_images)
        )

        self.assertTrue(source.endswith("/camera1/correct.jpg"))
        self.assertIsNone(
            web_app.notification_image_source(
                {**notice, "message": None},
                rows,
                gallery.image_paths(self.source_images),
            )
        )

    def test_legacy_notification_image_requires_unique_site_species_and_capture_time(
        self,
    ):
        taken = datetime(2026, 11, 2, 20, 10)
        first = self.write_original_image("first.jpg", taken)
        row = {
            "location_id": "camera1",
            "image_file": first.name,
            "timestamp_exif": taken.isoformat(),
            "class": "fox",
        }
        notice = {
            "title": "🦊 Fox at camera1",
            "message": "20:10 (02-11-2026)",
            "image_file": None,
            "attachment_recorded": False,
        }
        local = gallery.image_paths(self.source_images)
        source = web_app.notification_image_source(notice, [row], local)
        self.assertTrue(source.endswith("/camera1/first.jpg"))
        with patch.dict(species.LABEL_EMOJIS, {"fox": "F"}):
            self.assertEqual(
                web_app.notification_image_source(notice, [row], local), source
            )
        second = self.write_original_image("second.jpg", taken)
        local = gallery.image_paths(self.source_images)
        self.assertIsNone(
            web_app.notification_image_source(
                notice, [row, {**row, "image_file": second.name}], local
            )
        )
        self.assertIsNone(
            web_app.notification_image_source(
                {**notice, "attachment_recorded": True}, [row], local
            )
        )

    async def test_hunting_seasons_heading_has_expand_indicator_above_icons(self):
        self.write_csv(["location_id", "image_file", "class"], [])
        async with self.app_user("/") as user:
            heading = next(iter(user.find(marker="hunting-summary-heading").elements))
            indicator = next(iter(user.find(marker="hunting-seasons-toggle").elements))
            icons = next(iter(user.find(marker="hunting-summary-icons").elements))
            self.assertIs(indicator.parent_slot.parent, heading)
            self.assertIs(heading.parent_slot.parent, icons.parent_slot.parent)
            self.assertLess(heading.id, icons.id)

    async def test_hunting_seasons_use_configured_icons_as_text(self):
        self.write_csv(["location_id", "image_file", "class"], [])
        with (
            patch.dict(species.LABEL_EMOJIS, {"fox": "<F>"}),
            patch.object(web_app, "datetime", wraps=datetime) as clock,
        ):
            clock.now.return_value = datetime(2026, 5, 15, 12)
            async with self.app_user("/") as user:
                icons = next(iter(user.find(marker="hunting-summary-icons").elements))
                self.assertIn("&lt;F&gt;</span>", icons.content)
                charts = user.find(kind=ui.html).elements
                self.assertTrue(
                    any("&lt;F&gt; Fox" in chart.content for chart in charts)
                )

    async def test_hunting_summary_lists_openings(self):
        self.write_csv(["location_id", "image_file", "class"], [])
        for today, days in (
            (datetime(2026, 9, 30, 12), 1),
            (datetime(2026, 9, 3, 12), 28),
        ):
            with self.subTest(today=today), patch.object(
                web_app, "datetime", wraps=datetime
            ) as clock:
                clock.now.return_value = today
                async with self.app_user("/") as user:
                    forecast = next(
                        iter(user.find(marker="hunting-summary-forecast").elements)
                    )
                    unit = "day" if days == 1 else "days"
                    self.assertIn(
                        "Opening soon: "
                        "🐇 Hare, 🦦 Marten and 🕊️ Pigeon "
                        f"open in {days} {unit}.",
                        forecast.content,
                    )

    async def test_hunting_summary_counts_endings_inclusively(self):
        self.write_csv(["location_id", "image_file", "class"], [])
        for today, days, last_day_note in (
            (datetime(2026, 12, 30, 12), 2, ""),
            (datetime(2026, 12, 31, 12), 1, " (last day today)"),
        ):
            with self.subTest(today=today), patch.object(
                web_app, "datetime", wraps=datetime
            ) as clock:
                clock.now.return_value = today
                async with self.app_user("/") as user:
                    forecast = next(
                        iter(user.find(marker="hunting-summary-forecast").elements)
                    )
                    days_left = (
                        f"{days} day{'s' if days != 1 else ''} left{last_day_note}"
                    )
                    crow_days = 17 if days == 2 else 16
                    self.assertIn(
                        "Ending soon: "
                        f"🦡 Badger and 🐇 Hare have {days_left}, "
                        f"🐦‍⬛ Crow has {crow_days} days left.",
                        forecast.content,
                    )
                    self.assertEqual(forecast.content.count("🦡 Badger"), 1)

    async def test_hunting_summary_preserves_single_species_grammar(self):
        self.write_csv(["location_id", "image_file", "class"], [])
        with (
            patch.object(web_app, "HUNTABLE_SPECIES", {"hare"}),
            patch.object(web_app, "datetime", wraps=datetime) as clock,
        ):
            clock.now.return_value = datetime(2026, 9, 30, 12)
            async with self.app_user("/") as user:
                forecast = next(iter(user.find(marker="hunting-summary-forecast").elements))
                self.assertIn("🐇 Hare opens in 1 day", forecast.content)

    async def test_hunting_summary_groups_endings_in_german_in_both_modes(self):
        self.write_csv(["location_id", "image_file", "class"], [])
        for visitor in (False, True):
            with (
                self.subTest(visitor=visitor),
                patch.object(web_app, "VISITOR_MODE", visitor),
                patch.object(web_app, "LANGUAGE_UI_ENABLED", True),
                patch.object(web_app, "datetime", wraps=datetime) as clock,
            ):
                clock.now.return_value = datetime(2026, 12, 20, 12)
                async with self.http_client() as client:
                    await client.post("/language/de")
                    user = User(client)
                    await user.open("/")
                    forecast = next(iter(user.find(marker="hunting-summary-forecast").elements))
                    self.assertIn(
                        "Jagdzeit für 🦡 Dachs und 🐇 Hase: noch 12 Tage",
                        forecast.content,
                    )
                    self.assertIn("Jagdzeit für 🐦‍⬛ Krähe: noch 27 Tage", forecast.content)

    async def test_hunting_summary_filters_species_and_chart_range(self):
        self.write_csv(["location_id", "image_file", "class"], [])
        with (
            patch.object(web_app, "HUNTABLE_SPECIES", {"fox"}, create=True),
            patch.object(web_app, "datetime", wraps=datetime) as clock,
            patch.object(ui, "timer") as timer,
        ):
            clock.now.return_value = datetime(2026, 9, 30, 12)
            async with self.app_user("/") as user:
                forecast = next(
                    iter(user.find(marker="hunting-summary-forecast").elements)
                )
                self.assertIn(
                    "No species opening or ending within 28 days.", forecast.content
                )
                self.assertNotIn("Marten", forecast.content)
                clock.now.return_value = datetime(2027, 4, 1, 12)
                refresh = next(
                    call.args[1] for call in timer.call_args_list
                    if call.args[1].__name__ == "refresh_today"
                )
                refresh()
                self.assertEqual(forecast.content, "")

    async def test_hunting_summary_refreshes_at_midnight(self):
        self.write_csv(["location_id", "image_file", "class"], [])
        with (
            patch.object(web_app, "datetime", wraps=datetime) as clock,
            patch.object(ui, "timer") as timer,
        ):
            clock.now.return_value = datetime(2026, 9, 29, 23, 59)
            async with self.app_user("/") as user:
                forecast = next(
                    iter(user.find(marker="hunting-summary-forecast").elements)
                )
                self.assertIn("open in 2 days", forecast.content)
                clock.now.return_value = datetime(2026, 9, 30, 0, 0)
                refresh = next(
                    call.args[1] for call in timer.call_args_list
                    if call.args[1].__name__ == "refresh_today"
                )
                refresh()
                self.assertIn("open in 1 day", forecast.content)

    async def test_collapsed_hunting_seasons_show_only_current_species(self):
        self.write_csv(["location_id", "image_file", "class"], [])
        for today, expected, absent in (
            (datetime(2026, 5, 15, 12), ("🦌", "🐗", "🦊", "🦝"), ("🦡", "🦦", "🐇")),
            (datetime(2027, 2, 20, 12), ("🐗", "🦝"), ("🦌", "🦡", "🦦", "🦊", "🐇")),
            (datetime(2027, 4, 1, 12), (), ("🦌", "🐗", "🦡", "🦦", "🦊", "🐇", "🦝")),
        ):
            with self.subTest(today=today), patch.object(
                web_app, "datetime", wraps=datetime
            ) as clock:
                clock.now.return_value = today
                async with self.app_user("/") as user:
                    section = next(iter(user.find(marker="hunting-seasons-section").elements))
                    self.assertNotIn("open", section.props)
                    icons = next(iter(user.find(marker="hunting-summary-icons").elements))
                    for emoji in expected:
                        self.assertEqual(icons.content.count(emoji), 1)
                    for emoji in absent:
                        self.assertNotIn(emoji, icons.content)
                    if not expected:
                        self.assertIn("outside the chart period", icons.content)
                    else:
                        self.assertIn(
                            'style="font-size: 2rem; line-height: 1"', icons.content
                        )

    async def test_hunting_seasons_use_huntable_species_and_hide_summary_hint(self):
        self.write_csv(["location_id", "image_file", "class"], [])
        with (
            patch.object(
                web_app, "HUNTABLE_SPECIES", {"fox", "pigeon"}, create=True
            ),
            patch.object(web_app, "datetime", wraps=datetime) as clock,
        ):
            clock.now.return_value = datetime(2026, 10, 15, 12)
            async with self.app_user("/") as user:
                chart = next(iter(user.find(marker="hunting-seasons-chart").elements))
                icons = next(iter(user.find(marker="hunting-summary-icons").elements))
                self.assertIn("Fox", chart.content)
                self.assertIn("Pigeon", chart.content)
                self.assertNotIn("Hare", chart.content)
                self.assertNotIn("🐦‍⬛ Crow", chart.content)
                self.assertIn("🕊️", icons.content)
                self.assertNotIn("🐦‍⬛", icons.content)
                self.assertNotIn(
                    "Any listed category; legal conditions apply.", icons.content
                )

    async def test_hunting_seasons_current_date_marker_respects_chart_range(self):
        self.write_csv(["location_id", "image_file", "class"], [])
        for today, expected in (
            (datetime(2026, 3, 31, 12), None),
            (datetime(2026, 4, 1, 12), 'left:0.000%'),
            (datetime(2026, 12, 12, 12), 'left:69.863%'),
            (datetime(2027, 3, 31, 12), 'left:99.726%'),
            (datetime(2027, 4, 1, 12), None),
        ):
            with self.subTest(today=today), patch.object(
                web_app, "datetime", wraps=datetime
            ) as clock:
                clock.now.return_value = today
                async with self.app_user("/") as user:
                    chart = next(iter(user.find(marker="hunting-seasons-chart").elements))
                    if expected is None:
                        self.assertNotIn('aria-label="Today:', chart.content)
                    else:
                        self.assertRegex(
                            chart.content,
                            rf'aria-label="Today: {today.day}. {today:%b %y}"[^>]*{expected}',
                        )
                clock.now.assert_called_with(web_app.LOCAL_TIMEZONE)

    async def test_hunting_seasons_current_date_updates_after_midnight(self):
        self.write_csv(["location_id", "image_file", "class"], [])
        with (
            patch.object(web_app, "datetime", wraps=datetime) as clock,
            patch.object(ui, "timer") as timer,
        ):
            clock.now.return_value = datetime(2026, 12, 12, 23, 59)
            async with self.app_user("/") as user:
                chart = next(iter(user.find(marker="hunting-seasons-chart").elements))
                clock.now.return_value = datetime(2026, 12, 13, 0, 0)
                refresh = next(
                    call.args[1] for call in timer.call_args_list
                    if call.args[1].__name__ == "refresh_today"
                )
                refresh()
                self.assertIn('aria-label="Today: 13. Dec 26"', chart.content)
                self.assertNotIn('aria-label="Today: 12. Dec 26"', chart.content)
                clock.now.return_value = datetime(2027, 4, 1, 0, 0)
                refresh()
                self.assertNotIn('aria-label="Today:', chart.content)
                icons = next(iter(user.find(marker="hunting-summary-icons").elements))
                self.assertIn("outside the chart period", icons.content)

    async def test_home_hunting_seasons_show_dates_above_notifications(self):
        self.write_csv(["location_id", "image_file", "class"], [])
        async with self.app_user("/") as user:
            await user.should_see("Hunting seasons")
            chart = next(iter(user.find(marker="hunting-seasons-chart").elements))
            notifications = next(
                iter(user.find(kind=ui.label, content="Latest notifications").elements)
            )
            self.assertLess(chart.id, notifications.id)
            for text in (
                "Roe deer", "1. May 26 – 31. Jan 27", "1. Sep 26 – 31. Jan 27",
                "Wild boar", "Year-round", "Badger", "1. Aug 26 – 31. Dec 26",
                "1. Jun 26 – 31. Dec 26", "Marten", "1. Oct 26 – 15. Feb 27",
                "Fox", "1. Jul 26 – 15. Feb 27", "16. Apr 26 – 15. Feb 27",
                "Hare", "1. Oct 26 – 31. Dec 26", "Raccoon",
                "Pigeon", "1. Oct 26 – 10. Feb 27",
                "Crow", "1. Aug 26 – 15. Jan 27",
                "16. Feb 27 – 28. Feb 27", "Baden-Württemberg",
                "14. Apr 26", "parent animals", "outside nature reserves",
            ):
                with self.subTest(text=text):
                    self.assertIn(text, chart.content)
            self.assertNotIn("Any listed category; legal conditions apply.", chart.content)
            self.assertRegex(
                chart.content,
                r'<details .*?<summary.*?Source and important information</summary>'
                r'.*?href="[^"]*20260414_Jagdzeiten_2026\.pdf"',
            )
            self.assertIn(
                'title="Wild boar: Year-round" '
                'style="position:absolute;left:0.000%;width:100.000%',
                chart.content,
            )
            self.assertIn(
                'title="Fox · young: 16. Apr 26 – 15. Feb 27" '
                'style="position:absolute;left:4.110%;width:83.836%',
                chart.content,
            )

    async def test_home_shows_all_notifications_from_last_day_below_images(self):
        log_path = self.root / "push_alerts.csv"
        start = datetime.now(UTC) - timedelta(minutes=10)
        for index in range(6):
            notification_log.record_notification(
                f"Alert {index}",
                f"Message {index}",
                start + timedelta(minutes=index),
                log_path,
            )
        notification_log.record_notification(
            "Old alert", "Old message", start - timedelta(hours=25), log_path
        )
        with patch.object(notification_log, "LOG_PATH", log_path):
            async with self.app_user("/") as user:
                await user.should_see("Latest notifications")
                await user.should_see("Alert 5")
                await user.should_see("Alert 1")
                await user.should_see("Alert 0")
                await user.should_not_see("Old alert")
                heading = next(
                    iter(
                        user.find(
                            kind=ui.label, content="Latest notifications"
                        ).elements
                    )
                )
                images = next(
                    iter(user.find(kind=ui.label, content="Last 24 hours").elements)
                )
                self.assertGreater(heading.id, images.id)

    async def test_home_shows_dates_as_day_month_year(self):
        taken = datetime.now() - timedelta(minutes=1)
        self.write_original_image("recent.jpg", taken)
        self.write_csv(
            ["location_id", "image_file", "class"],
            [{"location_id": "camera1", "image_file": "recent.jpg", "class": "fox"}],
        )
        async with self.app_user("/") as user:
            await user.should_see(
                f"🦊 fox\u00a0\u00a0\u00a0📍 camera1\n{format_datetime(taken)}"
            )

    async def test_home_hides_unlabelled_photos_and_does_not_create_labels(self):
        self.write_original_image("recent.jpg", datetime.now() - timedelta(minutes=1))
        async with self.app_user("/") as user:
            await user.should_see("No sightings in the last 24 hours")
            await user.should_not_see("Unlabelled")
        self.assertFalse(self.csv_path.exists())

    async def test_home_shows_both_labels_even_without_box(self):
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class", "manual_label"],
            [
                {
                    "location_id": "camera1",
                    "image_file": "recent.jpg",
                    "timestamp_exif": (datetime.now() - timedelta(minutes=1)).isoformat(),
                    "class": "fox",
                    "manual_label": "badger",
                }
            ],
        )
        with patch.dict(
            os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}
        ):
            async with self.app_user("/") as user:
                await user.should_see("badger (1)")
                await user.should_not_see("Manual:")
                captions = [
                    element.text for element in user.find(marker="thumbnail-info").elements
                ]
                self.assertTrue(any("🦡 badger" in caption for caption in captions))
                self.assertTrue(all("🦊 fox" not in caption for caption in captions))

    async def test_home_thumbnail_box_has_no_label_text(self):
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class", "box"],
            [
                {
                    "location_id": "camera1",
                    "image_file": "recent.jpg",
                    "timestamp_exif": (datetime.now() - timedelta(minutes=1)).isoformat(),
                    "class": "fox",
                    "box": "[0.5, 0.5, 0.4, 0.2]",
                }
            ],
        )
        with patch.dict(
            os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}
        ):
            async with self.app_user("/") as user:
                await user.should_see("🦊 fox")
                image = next(iter(user.find(kind=ui.interactive_image).elements))
                user.find(kind=ui.interactive_image).trigger(
                    "loaded", {"width": 1600, "height": 900}
                )
                self.assertIn("<rect", image.content)
                self.assertNotIn("<text", image.content)

    async def test_home_thumbnail_shows_animal_count(self):
        now = (datetime.now() - timedelta(minutes=1)).isoformat()
        self.write_csv(
            [
                "location_id",
                "image_file",
                "timestamp_exif",
                "class",
                "box",
                "additional_boxes",
            ],
            [
                {
                    "location_id": "camera1",
                    "image_file": "deer.jpg",
                    "timestamp_exif": now,
                    "class": "roe deer",
                    "box": "[0.5, 0.5, 0.4, 0.2]",
                    "additional_boxes": "[[0.2, 0.2, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]]",
                },
                {
                    "location_id": "camera1",
                    "image_file": "person.jpg",
                    "timestamp_exif": now,
                    "class": "human",
                    "box": "[0.5, 0.5, 0.4, 0.2]",
                    "additional_boxes": "",
                },
            ],
        )
        with patch.dict(
            os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}
        ):
            async with self.app_user("/") as user:
                await user.should_see("🦌 roe deer")
                counts = user.find(marker="animal-count").elements
                self.assertEqual([label.text for label in counts], ["3"])
                images = user.find(kind=ui.interactive_image)
                images.trigger("loaded", {"width": 1600, "height": 900})
                self.assertIn(
                    3, [image.content.count("<rect") for image in images.elements]
                )

    async def test_home_recent_gallery_recovers_from_missing_csv(self):
        with patch.object(gallery.ui, "timer") as timer:
            async with self.app_user("/") as user:
                await user.should_see("Recent images unavailable")
                self.write_csv(["location_id", "image_file", "class"], [])
                await timer.call_args_list[0].args[1]()
                await user.should_see("No sightings in the last 24 hours")
                await user.should_not_see("Recent images unavailable")

    async def test_german_home_recent_gallery_recovers_in_selected_language(self):
        with (
            patch.object(web_app, "LANGUAGE_UI_ENABLED", True),
            patch.object(web_app, "notification_topic", return_value=("example", "ready")),
            patch.object(notification_log, "recent_notifications", return_value=[]),
            patch.object(gallery.ui, "timer") as timer,
        ):
            async with self.http_client() as client:
                await client.post("/language/de")
                user = User(client)
                await user.open("/")
                await user.should_see("Aktuelle Bilder nicht verfügbar")
                self.write_csv(["location_id", "image_file", "class"], [])
                await timer.call_args_list[0].args[1]()
                await user.should_see("Keine Sichtungen in den letzten 24 Stunden")

    async def test_home_recent_gallery_paginates_and_opens_images(self):
        now = (datetime.now() - timedelta(minutes=1)).isoformat()
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class"],
            [
                {
                    "location_id": "camera1",
                    "image_file": f"fox-{index}.jpg",
                    "timestamp_exif": now,
                    "class": "fox",
                }
                for index in range(gallery.PAGE_SIZE + 1)
            ],
        )
        with (
            patch.dict(
                os.environ,
                {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"},
            ),
            patch.object(gallery.ui, "timer") as timer,
        ):
            async with self.app_user("/") as user:
                await user.should_see("fox (49)")
                self.assertEqual(len(user.find(kind=ui.interactive_image).elements), 48)
                pagination = next(iter(user.find(kind=ui.pagination).elements))
                pagination.set_value(2)
                await user.should_see(content="camera1")
                images = user.find(kind=ui.interactive_image)
                self.assertEqual(len(images.elements), 1)
                images.click()
                await user.should_see("Close image")
                await user.should_see("49 / 49")
                dialog = next(iter(user.find(kind=ui.dialog).elements))
                self.assertTrue(dialog.value)
                next_button = next(iter(user.find(marker="recent-image-next").elements))
                self.assertTrue(next_button.props.get("disable"))
                user.find(marker="recent-image-previous").click()
                await user.should_see("48 / 49")
                self.assertTrue(
                    any(
                        image.source.endswith("/fox-47.jpg")
                        for image in user.find(kind=ui.interactive_image).elements
                    )
                )
                keyboard = user.find(kind=ui.keyboard)

                def press(key):
                    keyboard.trigger(
                        "key",
                        {
                            "action": "keydown",
                            "repeat": False,
                            "altKey": False,
                            "ctrlKey": False,
                            "metaKey": False,
                            "shiftKey": False,
                            "key": key,
                            "code": key,
                            "location": 0,
                        },
                    )

                press("ArrowLeft")
                await user.should_see("47 / 49")
                press("ArrowRight")
                await user.should_see("48 / 49")
                user.find(marker="recent-image-close").click()
                self.assertFalse(dialog.value)
                press("ArrowLeft")
                self.assertFalse(dialog.value)
                user.find(
                    kind=ui.interactive_image,
                    content=f"https://cdn.example.test/images/{datetime.fromisoformat(now).year}/camera1/fox-48.jpg",
                ).click()
                await user.should_see("49 / 49")
                self.write_csv(["location_id", "image_file", "timestamp_exif", "class"], [])
                await timer.call_args_list[0].args[1]()
                user.find(marker="recent-image-previous").click()
                await user.should_see("48 / 49")
                user.find(marker="recent-image-next").click()
                await user.should_see("49 / 49")
                press("ArrowRight")
                await user.should_see("49 / 49")
                press("Escape")
                self.assertFalse(dialog.value)
                press("ArrowLeft")
                self.assertFalse(dialog.value)

    async def test_gallery_page_applies_smart_filter(self):
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class"],
            [
                {
                    "location_id": "camera1",
                    "image_file": "fox.jpg",
                    "timestamp_exif": "2025-01-01T00:00:00",
                    "class": "fox",
                },
                {
                    "location_id": "camera1",
                    "image_file": "boar.jpg",
                    "timestamp_exif": "2025-01-02T00:00:00",
                    "class": "wild boar",
                },
            ],
        )
        with patch.dict(
            os.environ,
            {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"},
        ):
            async with self.app_user("/gallery") as user:
                await user.should_see("2 images · all images")
                user.find("Smart filter").type("only foxes").trigger("keydown.enter")
                await user.should_see("1 images · only 🦊 fox")

    async def test_gallery_shows_predictions_from_latest_model(self):
        from src.labelling import label_data

        labels_dir = self.root / "labels"
        human_csv = labels_dir / "human_labels.csv"
        label_data.write_records(
            human_csv,
            [
                {
                    "location_id": "camera1",
                    "image_file": "fox.jpg",
                    "box": "[0.5, 0.5, 0.4, 0.4]",
                    "manual_label": "fox",
                }
            ],
            label_data.HUMAN_COLUMNS,
        )
        label_data.write_records(
            labels_dir / "image_metadata.csv",
            [
                {
                    "location_id": "camera1",
                    "image_file": "fox.jpg",
                    "timestamp_exif": "2025-01-01T00:00:00",
                }
            ],
            label_data.METADATA_COLUMNS,
        )
        models_dir = self.root / "models"
        old_model = models_dir / "deepfaune_finetuned_20261028-120000_old"
        latest_model = models_dir / "deepfaune_finetuned_20261029-120000_latest"
        for model in (old_model, latest_model):
            model.mkdir(parents=True)
            (model / "weights.pt").touch()
        for model, predicted_label in (
            (old_model, "hare"),
            (latest_model, "wild boar"),
        ):
            label_data.write_records(
                label_data.predictions_path(self.root, model.name),
                [
                    {
                        "location_id": "camera1",
                        "image_file": "fox.jpg",
                        "class": predicted_label,
                    }
                ],
                label_data.PREDICTION_COLUMNS,
            )
        with (
            patch.dict(
                os.environ,
                {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"},
            ),
            patch.object(web_app, "DEFAULT_CSV", human_csv),
        ):
            async with self.app_user("/gallery") as user:
                await user.should_see("🦊 fox")
                await user.should_not_see("Automatic:")
                user.find(kind=ui.interactive_image).click()
                await user.should_see(
                    "🏷️ True: 🦊 fox | Predicted: 🐗 wild boar"
                )
                await user.should_not_see("Manual:")
                await user.should_not_see("Automatic: 🐇 hare")
                overlay = next(
                    iter(user.find(marker="gallery-viewer-image").elements)
                )
                self.assertIn(
                    "🏷️ True: 🦊 fox | Predicted: 🐗 wild boar",
                    overlay.content,
                )

    async def test_admin_gallery_edits_current_image_label_in_human_labels(self):
        (self.root / "labels").mkdir()
        human = self.root / "labels" / "human_labels.csv"
        with human.open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(
                target, fieldnames=["location_id", "image_file", "box", "manual_label"]
            )
            writer.writeheader()
            writer.writerow({
                "location_id": "camera1", "image_file": "fox.jpg",
                "box": "", "manual_label": "wild boar",
            })
            writer.writerow({
                "location_id": "camera1", "image_file": "other.jpg",
                "box": "", "manual_label": "fox",
            })
        metadata = self.root / "labels" / "image_metadata.csv"
        with metadata.open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(
                target,
                fieldnames=["location_id", "image_file", "timestamp_exif", "lighting", "temperature_celsius"],
            )
            writer.writeheader()
            for name in ("fox.jpg", "other.jpg"):
                writer.writerow({
                    "location_id": "camera1", "image_file": name,
                    "timestamp_exif": "2025-01-01T00:00:00", "lighting": "dark",
                    "temperature_celsius": "",
                })
        with (
            patch.object(web_app, "DEFAULT_CSV", human),
            patch.dict(
                os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}
            ),
        ):
            async with self.app_user("/gallery") as user:
                user.find(kind=ui.interactive_image).click()
                await user.should_see("🐗 wild boar")
                user.find(marker="gallery-image-edit-label").click()
                next(iter(user.find(marker="gallery-image-label-input").elements)).set_value("marten")
                user.find(marker="gallery-image-label-save").click()
                await user.should_see("🦦 marten")
        rows = {
            row["image_file"]: row["manual_label"]
            for row in csv.DictReader(human.open(encoding="utf-8"))
        }
        self.assertEqual(rows, {"fox.jpg": "marten", "other.jpg": "fox"})

    async def test_admin_gallery_shows_and_corrects_sex(self):
        (self.root / "labels").mkdir()
        human = self.root / "labels" / "human_labels.csv"
        human.write_text(
            "location_id,image_file,box,manual_label\ncamera1,fox.jpg,,roe deer\n",
            encoding="utf-8",
        )
        (human.parent / "image_metadata.csv").write_text(
            "location_id,image_file,timestamp_exif,lighting,temperature_celsius,sex\n"
            "camera1,fox.jpg,2025-01-01T00:00:00,dark,,male\n",
            encoding="utf-8",
        )
        with (
            patch.object(web_app, "DEFAULT_CSV", human),
            patch.dict(os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}),
        ):
            async with self.app_user("/gallery") as user:
                await user.should_see("♂ male")
                user.find(kind=ui.interactive_image).click()
                user.find(marker="gallery-image-edit-label").click()
                next(iter(user.find(marker="gallery-image-sex-input").elements)).set_value("female")
                user.find(marker="gallery-image-label-save").click()
                await user.should_see("♀ female")
        row = next(csv.DictReader(human.open(encoding="utf-8")))
        self.assertEqual((row["manual_label"], row["manual_sex"]), ("roe deer", "female"))

    async def test_visitor_gallery_has_no_label_edit_button(self):
        (self.root / "labels").mkdir()
        human = self.root / "labels" / "human_labels.csv"
        human.write_text("location_id,image_file,box,manual_label\ncamera1,fox.jpg,,fox\n", encoding="utf-8")
        (human.parent / "image_metadata.csv").write_text(
            "location_id,image_file,timestamp_exif,lighting,temperature_celsius\n"
            "camera1,fox.jpg,2025-01-01T00:00:00,dark,\n",
            encoding="utf-8",
        )
        with (
            patch.object(web_app, "DEFAULT_CSV", human),
            patch.object(web_app, "VISITOR_MODE", True),
            patch.dict(os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}),
        ):
            async with self.app_user("/gallery") as user:
                user.find(kind=ui.interactive_image).click()
                await user.should_see("fox")
                await user.should_not_see(marker="gallery-image-edit-label")

    async def test_gallery_viewer_states_single_label_when_labels_agree(self):
        self.write_csv(
            [
                "location_id",
                "image_file",
                "timestamp_exif",
                "class",
                "manual_label",
                "box",
            ],
            [
                {
                    "location_id": "camera1",
                    "image_file": "fox.jpg",
                    "timestamp_exif": "2025-01-01T00:00:00",
                    "class": "fox",
                    "manual_label": "fox",
                    "box": "[0.5, 0.5, 0.4, 0.4]",
                }
            ],
        )
        with patch.dict(
            os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}
        ):
            async with self.app_user("/gallery") as user:
                user.find(kind=ui.interactive_image).click()
                await user.should_see(
                    "1 / 1 · 🦊 fox\u00a0\u00a0\u00a0📍 camera1"
                    "\u00a0\u00a0\u00a0🕒 1. Jan 25"
                )
                await user.should_not_see("Manual:")
                await user.should_not_see("Predicted:")
                overlay = next(
                    iter(user.find(marker="gallery-viewer-image").elements)
                )
                self.assertIn("<tspan", overlay.content)
                self.assertIn("🦊 fox", overlay.content)
                self.assertNotIn("True:", overlay.content)
                self.assertNotIn("Predicted:", overlay.content)

    async def test_gallery_example_applies_filter(self):
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class"],
            [
                {
                    "location_id": "camera1",
                    "image_file": "fox.jpg",
                    "timestamp_exif": "2025-01-01T00:00:00",
                    "class": "fox",
                },
                {
                    "location_id": "camera1",
                    "image_file": "boar.jpg",
                    "timestamp_exif": "2025-01-02T00:00:00",
                    "class": "wild boar",
                },
            ],
        )
        with patch.dict(
            os.environ,
            {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"},
        ):
            async with self.app_user("/gallery") as user:
                await user.should_see("Example filters")
                user.find("Only foxes").click()
                await user.should_see("1 images · only 🦊 fox")

    async def test_example_filters_card_uses_status_panel_style(self):
        self.write_csv(["location_id", "image_file", "timestamp_exif", "class"], [])
        with patch("nicegui.ui.add_head_html", wraps=ui.add_head_html) as add_head_html:
            async with self.app_user("/gallery") as user:
                card = next(iter(
                    user.find(marker="gallery-example-filters").elements
                ))
                self.assertIn("status-panel", card.classes)
                self.assertNotIn("bg-green-50", card.classes)

        self.assertTrue(any(
            ".status-panel { border: 1px solid #dfe7df;" in call.args[0]
            and "padding: 1.25rem;" in call.args[0]
            for call in add_head_html.call_args_list
        ))

    async def test_gallery_filter_guide_and_dropdown_examples(self):
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class"],
            [
                {
                    "location_id": "camera1",
                    "image_file": "fox.jpg",
                    "timestamp_exif": "2025-01-01T00:00:00",
                    "class": "fox",
                },
                {
                    "location_id": "camera1",
                    "image_file": "boar.jpg",
                    "timestamp_exif": "2025-01-02T00:00:00",
                    "class": "wild boar",
                },
            ],
        )
        with patch.dict(
            os.environ,
            {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"},
        ):
            async with self.app_user("/gallery") as user:
                user.find("Filter guide").click()
                await user.should_see("Species and locations")
                await user.should_see("Dates and seasons")
                await user.should_see("Lighting and temperature")
                await user.should_see("Review status")
                await user.should_see("Order and result count")
                await user.should_see("Lighting")
                await user.should_see("Temperature")
                await user.should_see("Order")

    async def test_gallery_dropdowns_compose_dynamic_filters(self):
        today = date.today().isoformat()
        self.write_csv(
            [
                "location_id",
                "image_file",
                "timestamp_exif",
                "class",
                "manual_label",
            ],
            [
                {
                    "location_id": "camera1",
                    "image_file": "fox.jpg",
                    "timestamp_exif": f"{today}T10:00:00",
                    "class": "fox",
                },
                {
                    "location_id": "camera2",
                    "image_file": "boar.jpg",
                    "timestamp_exif": f"{today}T11:00:00",
                    "class": "wild boar",
                },
                {
                    "location_id": "camera2",
                    "image_file": "reviewed-fox.jpg",
                    "timestamp_exif": f"{today}T12:00:00",
                    "class": "fox",
                    "manual_label": "badger",
                },
                {
                    "location_id": "camera2",
                    "image_file": "squirrel.jpg",
                    "timestamp_exif": f"{today}T13:00:00",
                    "class": "squirrel",
                },
            ],
        )
        with patch.dict(
            os.environ,
            {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"},
        ):
            async with self.app_user("/gallery") as user:
                species = next(
                    iter(user.find(kind=ui.select, content="Species").elements)
                )
                self.assertEqual(
                    list(species.options),
                    [
                        f"only {label}"
                        for label in (
                            *sorted(gallery.RECENT_SPECIES | {"bird", "crow", "pigeon"}),
                            "human",
                            "none",
                            "unknown",
                        )
                    ],
                )
                user.find(kind=ui.select, content="Species").click()
                await user.should_see("🦡 badger")
                with user.client:
                    species.set_value(["only fox", "only wild boar"])

                user.find(kind=ui.select, content="Locations").click()
                await user.should_see("camera2")
                user.find("camera1").click()

                user.find(kind=ui.select, content="Dates").click()
                user.find("Last 7 days").click()
                user.find(kind=ui.select, content="Review status").click()
                user.find("Not yet labelled").click()
                user.find(kind=ui.select, content="Order").click()
                user.find("Newest 20").click()

                expected_prompt = (
                    "only fox only wild boar at camera1 last 7 days "
                    "unlabelled latest 20"
                )
                self.assertEqual(
                    user.find("Smart filter").elements.pop().value, expected_prompt
                )
                await user.should_see(
                    "1 images · only 🦊 fox, 🐗 wild boar · at camera1"
                )

    async def test_gallery_automatic_label_filter_selects_predictions_only(self):
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class", "manual_label"],
            [
                {
                    "location_id": "camera1",
                    "image_file": "automatic.jpg",
                    "timestamp_exif": "2026-11-03T12:00:00",
                    "class": "none",
                    "manual_label": "",
                },
                {
                    "location_id": "camera1",
                    "image_file": "manual.jpg",
                    "timestamp_exif": "2026-11-02T12:00:00",
                    "class": "",
                    "manual_label": "fox",
                },
            ],
        )
        with patch.dict(
            os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}
        ):
            async with self.app_user("/gallery") as user:
                user.find(kind=ui.select, content="Review status").click()
                user.find("Automatically labelled", kind=ui.select).click()
                await user.should_see("1 images · automatically labelled")
                self.assertEqual(
                    user.find("Smart filter").elements.pop().value,
                    "automatically labelled",
                )
                status = next(
                    element
                    for element in user.find(kind=ui.select).elements
                    if element.props.get("label") == "Review status"
                )
                self.assertIn("not automatically labelled", status.options)
                with user.client:
                    status.set_value("not automatically labelled")
                await user.should_see("1 images · not automatically labelled")

    async def test_gallery_viewer_navigates_filtered_images_and_preserves_aspect(self):
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class"],
            [
                {
                    "location_id": "camera1",
                    "image_file": "boar.jpg",
                    "timestamp_exif": "2025-01-03T00:00:00",
                    "class": "wild boar",
                },
                {
                    "location_id": "camera1",
                    "image_file": "fox.jpg",
                    "timestamp_exif": "2025-01-02T00:00:00",
                    "class": "fox",
                },
                {
                    "location_id": "camera1",
                    "image_file": "badger.jpg",
                    "timestamp_exif": "2025-01-01T00:00:00",
                    "class": "badger",
                },
            ],
        )
        base_url = "https://cdn.example.test/images"
        boar_url = f"{base_url}/2025/camera1/boar.jpg"
        badger_url = f"{base_url}/2025/camera1/badger.jpg"
        with patch.dict(os.environ, {"WILDL_ID_IMAGE_BASE_URL": base_url}):
            async with self.app_user("/gallery") as user:
                user.find(marker="gallery-boxes").click()
                user.find("Smart filter").type(
                    "Relevant species only not foxes"
                ).trigger("keydown.enter")
                await user.should_see("2 images · relevant species · excluding 🦊 fox")
                user.find(kind=ui.image, content=boar_url).click()
                await user.should_see("1 / 2")
                self.assertTrue(
                    any(
                        image.props.get("fit") == "contain"
                        for image in user.find(kind=ui.image, content=boar_url).elements
                    )
                )

                user.find("Previous image").click()
                await user.should_see("1 / 2")
                user.find("Next image").click()
                await user.should_see("2 / 2")
                self.assertTrue(user.find(kind=ui.image, content=badger_url).elements)
                user.find("Next image").click()
                await user.should_see("2 / 2")
                user.find("Previous image").click()
                await user.should_see("1 / 2")

                keyboard = user.find(kind=ui.keyboard)

                def press(key):
                    keyboard.trigger(
                        "key",
                        {
                            "action": "keydown",
                            "repeat": False,
                            "altKey": False,
                            "ctrlKey": False,
                            "metaKey": False,
                            "shiftKey": False,
                            "key": key,
                            "code": key,
                            "location": 0,
                        },
                    )

                press("ArrowRight")
                await user.should_see("2 / 2")
                press("ArrowLeft")
                await user.should_see("1 / 2")
                press("Escape")
                dialog = next(iter(user.find(kind=ui.dialog).elements))
                self.assertFalse(dialog.value)

                user.find(kind=ui.image, content=badger_url).click()
                await user.should_see("2 / 2")
                user.find("Close").click()
                self.assertFalse(dialog.value)
                press("ArrowLeft")
                self.assertFalse(dialog.value)

    async def test_focus_subject_is_shared_by_thumbnails_and_viewer(self):
        now = datetime.now(UTC) - timedelta(minutes=1)
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class", "box"],
            [
                {
                    "location_id": "camera1",
                    "image_file": "fox.jpg",
                    "timestamp_exif": now.isoformat(),
                    "class": "fox",
                    "box": "[0.25, 0.75, 0.2, 0.25]",
                },
                {
                    "location_id": "camera1",
                    "image_file": "no-box.jpg",
                    "timestamp_exif": (now - timedelta(minutes=1)).isoformat(),
                    "class": "fox",
                },
                {
                    "location_id": "camera1",
                    "image_file": "full.jpg",
                    "timestamp_exif": (now - timedelta(minutes=2)).isoformat(),
                    "class": "fox",
                    "box": "[0.2, 0.5, 1, 1]",
                },
            ],
        )
        with patch.dict(
            os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}
        ):
            for path, prefix in (("/", "recent"), ("/gallery", "gallery")):
                with self.subTest(path=path):
                    async with self.app_user(path) as user:
                        await user.should_see(marker=f"{prefix}-focus")
                        focus = next(iter(user.find(marker=f"{prefix}-focus").elements))
                        self.assertEqual(focus.props.get("aria-pressed"), "false")
                        user.find(marker=f"{prefix}-focus").click()
                        self.assertEqual(focus.props.get("aria-pressed"), "true")
                        images = user.find(kind=ui.interactive_image).elements
                        fox = next(
                            image for image in images if image.source.endswith("/fox.jpg")
                        )
                        no_box = next(
                            image for image in images if image.source.endswith("/no-box.jpg")
                        )
                        full = next(
                            image for image in images if image.source.endswith("/full.jpg")
                        )
                        self.assertEqual(
                            fox.style.get("transform"),
                            "scale(2.85714) translate(25%, -25%)",
                        )
                        user.find(kind=ui.interactive_image, content=fox.source).trigger(
                            "loaded", {"width": 1200, "height": 900}
                        )
                        self.assertIn('stroke-width="1.4"', fox.content)
                        self.assertFalse(no_box.style.get("transform"))
                        self.assertFalse(full.style.get("transform"))
                        user.find(marker=f"{prefix}-boxes").click()
                        plain_fox = next(
                            image for image in user.find(kind=ui.image).elements
                            if image.source.endswith("/fox.jpg")
                        )
                        self.assertIn("scale(", plain_fox.style.get("transform", ""))
                        user.find(marker=f"{prefix}-boxes").click()
                        user.find(kind=ui.interactive_image, content=fox.source).click()
                        viewer = next(
                            iter(user.find(marker=f"{prefix}-viewer-image").elements)
                        )
                        viewer_focus = next(
                            iter(user.find(marker=f"{prefix}-image-focus").elements)
                        )
                        self.assertEqual(viewer_focus.props.get("aria-pressed"), "true")
                        self.assertIn("scale(", viewer.style.get("transform", ""))
                        user.find(marker=f"{prefix}-viewer-image").trigger(
                            "loaded", {"width": 1200, "height": 900}
                        )
                        self.assertIn('stroke-width="1.4"', viewer.content)
                        user.find(marker=f"{prefix}-image-next").click()
                        self.assertFalse(viewer.style.get("transform"))
                        user.find(marker=f"{prefix}-image-previous").click()
                        self.assertIn("scale(", viewer.style.get("transform", ""))
                        user.find(marker=f"{prefix}-image-focus").click()
                        self.assertEqual(focus.props.get("aria-pressed"), "false")
                        self.assertIn(viewer.style.get("transform"), ("none", None))
                        self.assertIn('stroke-width="4"', viewer.content)

    async def test_home_and_gallery_prefer_cloud_with_local_fallback(self):
        taken = datetime.now() - timedelta(minutes=1)
        self.write_original_image("fox.jpg", taken)
        local_thumbnail = (
            self.root / "thumbnails" / str(taken.year) / "camera1" / "fox.jpg.webp"
        )
        local_thumbnail.parent.mkdir(parents=True)
        Image.new("RGB", (640, 480), "brown").save(
            local_thumbnail, format="WEBP"
        )
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class"],
            [{
                "location_id": "camera1",
                "image_file": "fox.jpg",
                "timestamp_exif": taken.isoformat(),
                "class": "fox",
            }],
        )
        cloud = f"https://cdn.example.test/images/{taken.year}/camera1/fox.jpg"
        cloud_thumbnail = (
            f"https://cdn.example.test/thumbnails/{taken.year}/camera1/fox.jpg.webp"
        )
        local = f"/local-images/{taken.year}/camera1/fox.jpg"
        local_preview = (
            f"/local-thumbnails/{taken.year}/camera1/fox.jpg.webp"
        )
        with patch.dict(
            os.environ,
            {
                "WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images",
                "WILDL_ID_THUMBNAIL_BASE_URL": (
                    "https://cdn.example.test/thumbnails"
                ),
            },
        ):
            for visitor, path, prefix in (
                (visitor, path, prefix)
                for visitor in (False, True)
                for path, prefix in (("/", "recent"), ("/gallery", "gallery"))
            ):
                with self.subTest(visitor=visitor, path=path), patch.object(
                    web_app, "VISITOR_MODE", visitor
                ):
                    async with self.app_user(path) as user:
                        await user.should_see(marker=f"{prefix}-boxes")
                        image = next(
                            image for image in user.find(kind=ui.interactive_image).elements
                            if image.source.endswith("/fox.jpg.webp")
                        )
                        self.assertEqual(image.source, cloud_thumbnail)
                        self.assertEqual(
                            image.props.get("data-local-image"), local_preview
                        )
                        user.find(kind=ui.interactive_image, content=cloud_thumbnail).click()
                        viewer = next(iter(user.find(marker=f"{prefix}-viewer-image").elements))
                        self.assertEqual(viewer.source, cloud)
                        self.assertEqual(viewer.props.get("data-local-image"), local)
                        user.find(marker=f"{prefix}-image-close").click()
                        user.find(marker=f"{prefix}-boxes").click()
                        plain = next(
                            image for image in user.find(kind=ui.image).elements
                            if image.source == cloud_thumbnail
                        )
                        user.find(kind=ui.image, content=cloud_thumbnail).trigger("error")
                        self.assertEqual(plain.source, local_preview)
                        user.find(kind=ui.image, content=local_preview).trigger("error")
                        self.assertEqual(plain.source, cloud)
                        user.find(kind=ui.image, content=cloud).trigger("error")
                        self.assertEqual(plain.source, local)

    async def test_gallery_and_viewer_toggle_bounding_boxes(self):
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class", "box"],
            [
                {
                    "location_id": "camera1",
                    "image_file": "fox.jpg",
                    "timestamp_exif": "2025-01-02T00:00:00",
                    "class": "fox",
                    "box": "[0.5, 0.5, 0.4, 0.2]",
                }
            ],
        )
        base_url = "https://cdn.example.test/images"
        with patch.dict(os.environ, {"WILDL_ID_IMAGE_BASE_URL": base_url}):
            async with self.app_user("/gallery") as user:
                await user.should_see("1 images")
                toggle = next(iter(user.find(marker="gallery-boxes").elements))
                self.assertEqual(toggle.props.get("aria-pressed"), "true")
                self.assertEqual(len(user.find(kind=ui.interactive_image).elements), 1)
                user.find(marker="gallery-boxes").click()
                self.assertEqual(toggle.props.get("aria-pressed"), "false")
                await user.should_not_see(kind=ui.interactive_image)
                user.find(marker="gallery-boxes").click()
                self.assertEqual(toggle.props.get("aria-pressed"), "true")

                user.find(kind=ui.interactive_image).click()
                await user.should_see("1 / 1")
                self.assertTrue(user.find(marker="gallery-viewer-image").elements)
                viewer_image = next(
                    iter(user.find(marker="gallery-viewer-image").elements)
                )
                user.find(marker="gallery-viewer-image").trigger(
                    "loaded", {"width": 1200, "height": 1600}
                )
                await asyncio.sleep(0)
                viewer_size = (1200, 1600)
                self.assertEqual(tuple(viewer_image.props["size"]), viewer_size)
                viewer_style = dict(viewer_image.style)
                self.assertEqual(viewer_style["aspect-ratio"], "1200/1600")
                viewer_toggle = next(
                    iter(user.find(marker="gallery-image-boxes").elements)
                )
                self.assertEqual(viewer_toggle.props.get("aria-pressed"), "true")
                user.find(marker="gallery-image-boxes").click()
                self.assertEqual(toggle.props.get("aria-pressed"), "false")
                retained_image = next(
                    iter(user.find(marker="gallery-viewer-image").elements)
                )
                self.assertEqual(retained_image.id, viewer_image.id)
                self.assertEqual(dict(retained_image.style), viewer_style)
                self.assertEqual(tuple(retained_image.props["size"]), viewer_size)
                self.assertEqual(retained_image.content, "")
                await user.should_see("1 / 1")
                user.find(marker="gallery-image-boxes").click()
                self.assertEqual(dict(viewer_image.style), viewer_style)
                self.assertEqual(tuple(viewer_image.props["size"]), viewer_size)
                self.assertTrue(viewer_image.content)

    async def test_gallery_box_colors_match_review_status(self):
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class", "manual_label", "box"],
            [
                {
                    "location_id": "camera1",
                    "image_file": f"{status}.jpg",
                    "timestamp_exif": "2025-01-02T00:00:00",
                    "class": predicted_label,
                    "manual_label": manual_label,
                    "box": "[0.5, 0.5, 0.4, 0.2]",
                }
                for status, predicted_label, manual_label in (
                    ("unchecked", "fox", ""),
                    ("correct", "fox", "fox"),
                    ("incorrect", "fox", "hare"),
                    ("human-only", "", "fox"),
                )
            ],
        )
        with patch.dict(
            os.environ,
            {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"},
        ):
            async with self.app_user("/gallery") as user:
                images = list(user.find(kind=ui.interactive_image).elements)
                self.assertEqual(len(images), 4)
                user.find(kind=ui.interactive_image).trigger(
                    "loaded", {"width": 100, "height": 100}
                )

                colors = {
                    image.content.split('stroke="')[1].split('"', maxsplit=1)[0]
                    for image in images
                }
                self.assertEqual(colors, {"#b9a565", "#1565c0", "#6c9b64", "#a84235"})
                self.assertTrue(all("<text" not in image.content for image in images))
                user.find(kind=ui.interactive_image).click()
                viewer_image = next(
                    iter(user.find(marker="gallery-viewer-image").elements)
                )
                user.find(marker="gallery-viewer-image").trigger(
                    "loaded", {"width": 100, "height": 100}
                )
                self.assertIn("<text", viewer_image.content)

    async def test_gallery_limits_page_navigation_for_large_datasets(self):
        rows = [
            {
                "location_id": "camera1",
                "image_file": f"fox-{index}.jpg",
                "timestamp_exif": "2025-01-02T00:00:00",
                "class": "fox",
            }
            for index in range(gallery.PAGE_SIZE * 8)
        ]
        rows[-1]["timestamp_exif"] = ""
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class"],
            rows,
        )
        with patch.dict(
            os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}
        ):
            async with self.app_user("/gallery") as user:
                user.find(marker="gallery-boxes").click()
                await user.should_see("383 images")
                await user.should_see("1 not available locally or in the cloud")
                pagination = next(iter(user.find(kind=ui.pagination).elements))
                self.assertEqual(pagination.max, 8)
                self.assertEqual(int(pagination.props.get("max-pages", 0)), 7)
                self.assertTrue(pagination.props.get("ellipses"))
                self.assertTrue(pagination.props.get("boundary-links"))

                def gallery_images():
                    return [
                        image
                        for image in user.find(kind=ui.image).elements
                        if image.source.startswith("https://cdn.example.test/images/")
                    ]

                pagination.set_value(2)
                for page, first_image, last_image in (
                    (1, "fox-0.jpg", "fox-47.jpg"),
                    (4, "fox-144.jpg", "fox-191.jpg"),
                    (8, "fox-336.jpg", "fox-382.jpg"),
                ):
                    pagination.set_value(page)
                    images = gallery_images()
                    self.assertEqual(
                        len(images),
                        min(gallery.PAGE_SIZE, 383 - (page - 1) * gallery.PAGE_SIZE),
                    )
                    self.assertTrue(
                        any(image.source.endswith(first_image) for image in images)
                    )
                    self.assertTrue(
                        any(image.source.endswith(last_image) for image in images)
                    )

                prompt = next(iter(user.find(kind=ui.input).elements))
                prompt.set_value("only foxes")
                user.find(kind=ui.button, content="Filter").click()
                await user.should_see("383 images")
                await user.should_see("1 not available locally or in the cloud")
                self.assertEqual(pagination.value, 1)
                self.assertTrue(
                    any(
                        image.source.endswith("fox-0.jpg") for image in gallery_images()
                    )
                )

    async def test_home_and_viewer_toggle_bounding_boxes(self):
        self.write_original_image("fox.jpg", datetime.now() - timedelta(minutes=1))
        self.write_csv(
            ["location_id", "image_file", "class"],
            [{"location_id": "camera1", "image_file": "fox.jpg", "class": "fox"}],
        )
        async with self.app_user("/") as user:
            toggle = next(iter(user.find(marker="recent-boxes").elements))
            self.assertEqual(toggle.props.get("aria-pressed"), "true")
            self.assertEqual(len(user.find(kind=ui.interactive_image).elements), 1)
            user.find(marker="recent-boxes").click()
            await user.should_not_see(kind=ui.interactive_image)
            user.find(kind=ui.image, content="fox.jpg").click()
            await user.should_see("1 / 1")
            user.find(marker="recent-image-boxes").click()
            self.assertEqual(toggle.props.get("aria-pressed"), "true")
            self.assertTrue(user.find(marker="recent-viewer-image").elements)

    async def test_gallery_page_reports_missing_csv(self):
        async with self.app_user("/gallery") as user:
            await user.should_see("Gallery data unavailable")

    async def test_german_gallery_error_and_map_accessibility(self):
        from web import camera_map

        with (
            patch.object(web_app, "LANGUAGE_UI_ENABLED", True),
            patch.object(camera_map, "read_camera_locations", return_value=[]),
            patch.object(camera_map, "fetch_wind", return_value={}),
            patch("nicegui.ui.timer"),
        ):
            async with self.http_client() as client:
                await client.post("/language/de")
                user = User(client)
                await user.open("/gallery")
                await user.should_see("Galeriedaten nicht verfügbar")
                await user.open("/map")
                slider = next(iter(user.find(marker="sighting-days").elements))
                self.assertEqual(slider.props["aria-label"], "Sichtungszeitraum in Tagen")

    async def test_german_gallery_animal_count_accessibility_and_footer(self):
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class", "box", "additional_boxes"],
            [{
                "location_id": "camera1", "image_file": "deer.jpg", "class": "roe deer",
                "timestamp_exif": "2026-03-20T14:30:00",
                "box": "[0.5, 0.5, 0.4, 0.2]",
                "additional_boxes": "[[0.2, 0.2, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]]",
            }],
        )
        with (
            patch.object(web_app, "LANGUAGE_UI_ENABLED", True),
            patch.dict(os.environ, {"WILDL_ID_IMAGE_BASE_URL": "https://cdn.example.test/images"}),
            patch("nicegui.ui.timer"),
        ):
            async with self.http_client() as client:
                await client.post("/language/de")
                user = User(client)
                await user.open("/gallery")
                count = next(iter(user.find(marker="animal-count").elements))
                self.assertEqual(count.props["aria-label"], "3 Tiere")
                await user.should_see("Dokumentation")

    async def test_homepage_shows_brand_logo(self):
        async with self.app_user("/") as user:
            await user.should_see(kind=ui.image)

    async def test_page_declares_brand_tab_title(self):
        for path in ("/", "/gallery", "/map"):
            with self.subTest(path=path):
                async with self.http_client() as client:
                    response = await client.get(path)
                self.assertIn(
                    "<title>wildl-id | Wildlife Identification</title>",
                    response.text,
                )

    async def test_page_declares_brand_tab_icon(self):
        async with self.http_client() as client:
            response = await client.get("/")
            favicon = await client.get("/favicon.ico")

        self.assertIn('href="/favicon.ico"', response.text)
        self.assertNotIn('href="/assets/wildl-id-icon.svg"', response.text)
        self.assertEqual(favicon.status_code, 200)
        self.assertIn("image/svg+xml", favicon.headers["content-type"])
        self.assertEqual(
            favicon.content,
            (web_app.ASSETS_DIRECTORY / "wildl-id-icon.svg").read_bytes(),
        )

    async def test_pages_declare_iphone_home_screen_icon(self):
        self.write_csv(["location_id", "image_file", "class"], [])
        for visitor in (False, True):
            with self.subTest(visitor=visitor), patch.object(web_app, "VISITOR_MODE", visitor):
                async with self.http_client() as client:
                    for path in ("/", "/gallery", "/chat"):
                        response = await client.get(path)
                        links = re.findall(r"<link\b[^>]*>", response.text)
                        self.assertTrue(any(
                            'rel="apple-touch-icon"' in link
                            and 'href="/apple-touch-icon.png"' in link
                            for link in links
                        ))
                    icon = await client.get("/apple-touch-icon.png")
                    with patch.dict(species.LABEL_EMOJIS, {"roe deer": "🐗"}):
                        changed_icon = await client.get("/apple-touch-icon.png")

                self.assertEqual(icon.status_code, 200)
                self.assertEqual(icon.headers["content-type"], "image/png")
                self.assertEqual(changed_icon.status_code, 200)
                self.assertEqual(changed_icon.headers["content-type"], "image/png")
                with Image.open(BytesIO(icon.content)) as image:
                    self.assertEqual(image.format, "PNG")
                    self.assertEqual(image.size, (180, 180))
                    self.assertEqual(image.convert("RGBA").getchannel("A").getextrema(), (255, 255))
                    self.assertGreater(len(image.getcolors(maxcolors=65536)), 3)
                self.assertNotEqual(icon.content, changed_icon.content)

    async def test_visualisations_page_generates_on_each_visit_without_button(self):
        output_dir = self.root / "automatic-results"
        output_dir.mkdir()
        (output_dir / "summary_statistics.txt").write_text(
            "WILDLIFE CAMERA ACTIVITY ANALYSIS\n"
            "Total Images: 24\n"
            "Images with Timestamps: 20\n"
            "Unique Species: 2\n"
            "Unique Locations: 2\n"
            "Date Range: 2024-01-01 to 2024-12-31\n"
            "Most Common Species: fox\n"
            "Most Active Location: North\n\n"
            "SPECIES COUNTS:\n"
            "class\nfox 18\nwild boar 6\n\n"
            "LOCATION COUNTS:\n"
            "location_id\nNorth 12\nSouth 12\n",
            encoding="utf-8",
        )
        (output_dir / "01_species_distribution.svg").write_text(
            "<svg xmlns='http://www.w3.org/2000/svg'></svg>", encoding="utf-8"
        )
        run_store = FakeVisualisationRunStore(result=output_dir)
        self.patch_run_store(run_store)

        async with self.app_user("/visualisations") as user:
            await user.should_see("Filter-based plots")
            await user.should_see(
                "Enter filter terms as in the gallery to select the images."
            )
            await user.should_see("Generate filtered plot")
            await user.should_not_see("Generate visualisations")
            await user.should_see("Visualisations ready")
            chart_picker = user.find("Chart")
            chart_picker.click()
            await user.should_see("01 species distribution")
            tables = {
                table.props["columns"][0]["name"]: table
                for table in user.find(kind=ui.table).elements
            }
            self.assertEqual(len(tables), 3)
            self.assertIn(
                {"metric": "Total Images", "value": "24"},
                tables["metric"].props["rows"],
            )
            self.assertIn(
                {"species": "fox", "count": "18"}, tables["species"].props["rows"]
            )
            self.assertIn(
                {"location": "North", "count": "12"},
                tables["location"].props["rows"],
            )

        self.assertEqual(run_store.generate_calls, 1)
        run_store.result = None
        run_store.error = RuntimeError("fixture generation failure")
        async with self.app_user("/visualisations") as user:
            await user.should_not_see("Generate visualisations")
            await user.should_see(
                "Visualisations failed; see container logs for details."
            )
            user.find("Chart").click()
            await user.should_see("01 species distribution")
            tables = {
                table.props["columns"][0]["name"]: table
                for table in user.find(kind=ui.table).elements
            }
            self.assertIn(
                {"metric": "Total Images", "value": "24"},
                tables["metric"].props["rows"],
            )
        self.assertEqual(run_store.generate_calls, 2)

    async def test_visualisation_overview_translates_labels_without_changing_keys(self):
        output_dir = self.root / "german-results"
        output_dir.mkdir()
        (output_dir / "summary_statistics.txt").write_text(
            "Total Images: 24\nMost Common Species: fox\n"
            "Date Range: 1. Mär 24 – 28. Mär 24\n\n"
            "SPECIES COUNTS:\nfox 18\n\nLOCATION COUNTS:\nNorth 18\n",
            encoding="utf-8",
        )
        (output_dir / "01_species_distribution.svg").write_text(
            "<svg/>", encoding="utf-8"
        )
        store = FakeVisualisationRunStore(result=output_dir)
        self.patch_run_store(store)
        with patch.object(web_app, "LANGUAGE_UI_ENABLED", True):
            async with self.http_client() as client:
                await client.post("/language/de")
                user = User(client)
                await user.open("/visualisations")
                await user.should_see("Aktivitätsdiagramme")
                await user.should_see("Visualisierungen bereit")
                chart = next(iter(user.find("Diagramm").elements))
                self.assertIn("01 Artenverteilung", chart.options.values())
                tables = {
                    table.props["columns"][0]["name"]: table
                    for table in user.find(kind=ui.table).elements
                }
                self.assertIn(
                    {"metric": "Total Images", "display": "Bilder insgesamt", "value": "24"},
                    tables["metric"].props["rows"],
                )
                self.assertIn(
                    {"species": "fox", "display": "Fuchs", "count": "18"},
                    tables["species"].props["rows"],
                )

    async def test_dynamic_plot_uses_filter_and_keeps_static_plot_action(self):
        self.write_csv(
            ["location_id", "image_file", "timestamp_exif", "class"],
            [
                {
                    "location_id": "camera1",
                    "image_file": "fox-2024.jpg",
                    "timestamp_exif": "2024-01-15T08:00:00",
                    "class": "fox",
                },
                {
                    "location_id": "camera1",
                    "image_file": "fox-2025.jpg",
                    "timestamp_exif": "2025-01-15T08:00:00",
                    "class": "fox",
                },
                {
                    "location_id": "camera2",
                    "image_file": "boar-2024.jpg",
                    "timestamp_exif": "2024-01-15T08:00:00",
                    "class": "wild boar",
                },
            ],
        )
        filtered_plot_store = FakeFilteredPlotRunStore(self.root / "filtered-run")
        self.patch_filtered_plot_store(filtered_plot_store)

        async with self.app_user("/visualisations") as user:
            user.find("Plot filter").type("foxes in 2024")
            user.find("Generate filtered plot").click()
            await user.should_see("1 filtered SVG ready")
            await user.should_see("14 fox daily yearly activity pattern")

            user.find("Plot type").click()
            user.find("Individual species timelines").click()
            user.find("Plot filter").clear().type("wild boar in 2025")
            user.find("Generate filtered plot").click()
            await user.should_see("1 filtered SVG ready; 2 runs retained")
            first_label = "foxes in 2024 · 14 fox daily yearly activity pattern"
            second_label = "wild boar in 2025 · 09 individual species timelines"
            filtered_svg_selector = user.find("Filtered SVGs")
            filtered_svg_selector.click()
            await user.should_see(first_label)
            await user.should_see(second_label)
            user.find(second_label).click()

            first_path = filtered_plot_store.runs[0].paths[0]
            second_path = filtered_plot_store.runs[1].paths[0]
            user.find("Remove selected SVG").click()
            await user.should_see("Filtered SVG removed")
            self.assertTrue(first_path.exists())
            self.assertFalse(second_path.exists())
            self.assertEqual(len(filtered_plot_store.runs), 1)

        self.assertEqual(
            [call[1:] for call in filtered_plot_store.calls],
            [
                ("foxes in 2024", "daily-yearly"),
                ("wild boar in 2025", "individual-timelines"),
            ],
        )

    async def test_successful_run_shows_summary_and_selected_chart(self):
        output_dir = self.root / "results"
        output_dir.mkdir()
        (output_dir / "summary_statistics.txt").write_text(
            "WILDLIFE CAMERA ACTIVITY ANALYSIS\n"
            "Total Images: 24\n"
            "Images with Timestamps: 20\n"
            "Unique Species: 2\n"
            "Unique Locations: 2\n"
            "Date Range: 2024-01-01 to 2024-12-31\n"
            "Most Common Species: fox\n"
            "Most Active Location: North\n\n"
            "SPECIES COUNTS:\n"
            "class\nfox 18\nwild boar 6\n\n"
            "LOCATION COUNTS:\n"
            "location_id\nNorth 12\nSouth 12\n",
            encoding="utf-8",
        )
        (output_dir / "01_species_distribution.svg").write_text(
            "<svg xmlns='http://www.w3.org/2000/svg'></svg>", encoding="utf-8"
        )
        run_store = FakeVisualisationRunStore(result=output_dir)
        self.patch_run_store(run_store)

        async with self.app_user("/visualisations") as user:
            await user.should_see("Summary statistics")
            user.find("Chart").click()
            await user.should_see("01 species distribution")
            await user.should_see(kind=ui.image)
            tables = {
                table.props["columns"][0]["name"]: table
                for table in user.find(kind=ui.table).elements
            }
            self.assertEqual(len(tables), 3)
            self.assertIn(
                {"metric": "Total Images", "value": "24"},
                tables["metric"].props["rows"],
            )
            self.assertIn(
                {"species": "fox", "count": "18"}, tables["species"].props["rows"]
            )
            self.assertIn(
                {"location": "North", "count": "12"},
                tables["location"].props["rows"],
            )

        self.assertEqual(run_store.generate_calls, 1)

    async def test_failed_run_shows_error_and_preserves_previous_chart(self):
        output_dir = self.root / "previous-results"
        output_dir.mkdir()
        (output_dir / "summary_statistics.txt").write_text(
            "WILDLIFE CAMERA ACTIVITY ANALYSIS\n"
            "Total Images: 24\n"
            "Images with Timestamps: 20\n"
            "Unique Species: 2\n"
            "Unique Locations: 2\n"
            "Date Range: 2024-01-01 to 2024-12-31\n"
            "Most Common Species: fox\n"
            "Most Active Location: North\n\n"
            "SPECIES COUNTS:\n"
            "class\nfox 18\nwild boar 6\n\n"
            "LOCATION COUNTS:\n"
            "location_id\nNorth 12\nSouth 12\n",
            encoding="utf-8",
        )
        (output_dir / "01_species_distribution.svg").write_text(
            "<svg xmlns='http://www.w3.org/2000/svg'></svg>", encoding="utf-8"
        )
        run_store = FakeVisualisationRunStore(
            current_directory=output_dir,
            error=RuntimeError("fixture generation failure"),
        )
        self.patch_run_store(run_store)

        async with self.app_user("/visualisations") as user:
            await user.should_see(
                "Visualisations failed; see container logs for details."
            )
            await user.should_not_see("fixture generation failure")
            user.find("Chart").click()
            await user.should_see("01 species distribution")
            self.assertEqual(len(user.find(kind=ui.table).elements), 3)

        self.assertEqual(run_store.generate_calls, 1)

    async def test_health_returns_ok_json(self):
        async with self.http_client() as client:
            response = await client.get("/health")

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"status": "ok"})

    async def test_home_page_loads_when_camera_data_takes_over_three_seconds(self):
        async def slow_camera_data(_csv_path, _language):
            await asyncio.sleep(3.2)

        with patch.object(web_app, "build_best_seats", slow_camera_data):
            async with self.http_client() as client:
                response = await client.get("/")

        self.assertEqual(response.status_code, 200)

    async def test_brand_logo_and_tab_icon_are_served(self):
        async with self.http_client() as client:
            logo = await client.get("/assets/wildl-id-logo.svg")
            icon = await client.get("/assets/wildl-id-icon.svg")
            fallback_logo = await client.get("/assets/wildl-id-logo-fallback.svg")
            fallback_icon = await client.get("/assets/wildl-id-icon-fallback.svg")

        self.assertEqual(logo.status_code, 200)
        self.assertEqual(icon.status_code, 200)
        self.assertIn("image/svg+xml", logo.headers["content-type"])
        self.assertIn("image/svg+xml", icon.headers["content-type"])
        self.assertIn("<svg", logo.text)
        self.assertIn("<svg", icon.text)
        self.assertIn('<title id="title">wildl-id</title>', logo.text)
        self.assertIn('<desc id="description">', logo.text)
        self.assertIn('<title id="title">wildl-id:', icon.text)
        for asset in (logo, icon):
            self.assertEqual(asset.text.count('href="data:image/png;base64,'), 3)
        for fallback in (fallback_logo, fallback_icon):
            self.assertEqual(fallback.status_code, 200)
            for animal in ("roe deer", "badger", "duck"):
                self.assertIn(f'data-species="{animal}"', fallback.text)

    def test_published_brand_logo_matches_default_website_logo(self):
        with (
            patch.dict(species.LABEL_EMOJIS, {"roe deer": "🦌", "badger": "🦡", "duck": "🦆"}),
            patch.object(species, "EMOJI_FONT", "noto"),
        ):
            expected = web_app.brand_svg("logo")
        self.assertEqual(
            (web_app.ASSETS_DIRECTORY / "wildl-id-logo.svg").read_text(encoding="utf-8"),
            expected,
        )
        with Image.open(web_app.ASSETS_DIRECTORY / "wildl-id-logo.png") as image:
            self.assertEqual(image.format, "PNG")
            self.assertEqual(image.size, (920, 420))
            for box in ((222, 72, 358, 200), (392, 72, 528, 200),
                        (562, 72, 698, 200), (0, 260, 920, 410)):
                self.assertIsNotNone(image.convert("RGBA").crop(box).getchannel("A").getbbox())

    async def test_brand_icons_follow_species_config_and_font_choice(self):
        async with self.http_client() as client:
            original = await client.get("/assets/wildl-id-logo.svg")
            with patch.dict(species.LABEL_EMOJIS, {"roe deer": "🐗"}):
                changed = await client.get("/assets/wildl-id-logo.svg")
                icon = await client.get("/assets/wildl-id-icon.svg")
            self.assertNotEqual(original.text, changed.text)
            self.assertIn('data-species="roe deer"', changed.text)
            self.assertIn('data-species="roe deer"', icon.text)
            with patch.object(species, "EMOJI_FONT", "system"):
                native = await client.get("/assets/wildl-id-logo.svg")
            self.assertIn("🦌", native.text)
            self.assertNotIn("data:image/png", native.text)

    async def test_font_choice_applies_to_labels_and_map_widgets(self):
        self.csv_path.write_text("location_id,image_file,class\n")
        for mode in ("noto", "system"):
            with self.subTest(mode=mode), patch.object(species, "EMOJI_FONT", mode):
                async with self.app_user("/") as user:
                    self.assertIn(".leaflet-tooltip", user.client.head_html)
                    self.assertIn(
                        "font-family: " + species.emoji_font_family(),
                        user.client.head_html,
                    )

    def test_old_notification_titles_use_current_config_for_display(self):
        with patch.dict(species.LABEL_EMOJIS, {"fox": "F"}):
            self.assertEqual(
                web_app.notification_display_title("🦊 Foxes at camera1"),
                "F Foxes at camera1",
            )
            self.assertEqual(
                web_app.notification_display_title("Daily summary"), "Daily summary"
            )
            self.assertEqual(
                web_app.notification_display_title("🦊 Fox at Badger at Oak"),
                "F Fox at Badger at Oak",
            )
        with patch.object(species, "DEFAULT_EMOJI", "🐾"):
            self.assertEqual(
                web_app.notification_display_title("🦫 Mystery animal at Oak"),
                "🐾 Mystery animal at Oak",
            )
            self.assertEqual(
                web_app.notification_display_title("Meeting at Oak"),
                "Meeting at Oak",
            )
            self.assertEqual(
                web_app.notification_display_title("📍 Meeting at Oak"),
                "📍 Meeting at Oak",
            )

    async def test_emoji_font_is_served_and_referenced(self):
        self.csv_path.write_text("location_id,image_file,class\n")
        async with self.http_client() as client:
            home = await client.get("/")
            font_url = re.search(r'url\("(/assets/NotoColorEmoji\.ttf\?[^"]+)"\)', home.text)
            self.assertIsNotNone(font_url)
            font = await client.get(font_url[1])
            license_file = await client.get("/assets/OFL.txt")

        self.assertEqual(home.status_code, 200)
        self.assertIn('font-family: "Noto Color Emoji"', home.text)
        self.assertIn("unicode-range:", home.text)
        self.assertIn("U+1F000-1FAFF", home.text)
        self.assertEqual(font.status_code, 200)
        self.assertTrue(font.headers["content-type"].startswith("font/"))
        self.assertGreater(len(font.content), 0)
        self.assertLess(len(font.content), 1024 * 1024)
        self.assertEqual(license_file.status_code, 200)
        self.assertIn("SIL OPEN FONT LICENSE", license_file.text)

    async def test_emoji_font_precedes_platform_fonts_in_both_site_modes(self):
        self.csv_path.write_text("location_id,image_file,class\n")
        for visitor in (False, True):
            with self.subTest(visitor=visitor), patch.object(
                web_app, "VISITOR_MODE", visitor
            ):
                async with self.app_user("/") as user:
                    self.assertIn(
                        'font-family: "Noto Color Emoji", Roboto',
                        user.client.head_html,
                    )

    async def test_brand_images_have_configured_fallbacks(self):
        self.csv_path.write_text("location_id,image_file,class\n")
        async with self.app_user("/") as user:
            images = user.find(kind=ui.image).elements
            fallbacks = {
                image.props["src"]: image
                for image in images
                if image.props.get("src", "").endswith("-fallback.svg")
            }
            self.assertEqual(
                set(fallbacks),
                {"/assets/wildl-id-logo-fallback.svg", "/assets/wildl-id-icon-fallback.svg"},
            )
            for image in fallbacks.values():
                self.assertEqual(image.parent_slot.name, "error")
            self.assertIn(".brand-image .q-img__content > div", user.client.head_html)
            logo = next(iter(user.find(marker="home-logo").elements))
            self.assertEqual(logo.props["href"], "/")

    async def test_unknown_route_returns_404(self):
        async with self.http_client() as client:
            response = await client.get("/missing")

            self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
