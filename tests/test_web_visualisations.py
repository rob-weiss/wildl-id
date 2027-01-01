import asyncio
import csv
import tempfile
import threading
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from src.labelling.label_data import DISPLAY_TIMEZONE
from web import visualisations
from web.visualisations import VisualisationRunStore


class VisualisationRunStoreTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.output_root = self.root / "runs"
        self.output_root.mkdir()
        self.csv_path = self.root / "labels.csv"
        self.csv_path.write_text("fixture", encoding="utf-8")
        self.store = VisualisationRunStore(self.output_root)
        self.previous_run = self.output_root / "previous"
        self.previous_run.mkdir()
        (self.previous_run / "summary_statistics.txt").write_text(
            "previous", encoding="utf-8"
        )
        self.store.current_directory = self.previous_run

    @staticmethod
    def write_results(output_dir):
        (output_dir / "summary_statistics.txt").write_text(
            "generated", encoding="utf-8"
        )
        (output_dir / "01_chart.svg").write_text("<svg/>", encoding="utf-8")

    async def test_success_replaces_previous_run(self):
        def generate(csv_path, output_dir, language):
            self.write_results(output_dir)
            return True

        with patch("web.visualisations.evaluate_labels.main", side_effect=generate):
            result = await self.store.generate(self.csv_path)

        self.assertIsNotNone(result)
        self.assertEqual(self.store.current_directory, result)
        self.assertTrue((result / "summary_statistics.txt").is_file())
        self.assertTrue((result / "01_chart.svg").is_file())
        self.assertFalse(self.previous_run.exists())
        self.assertFalse(self.store.is_running)

    async def test_false_result_removes_partial_output_and_keeps_previous(self):
        def generate(csv_path, output_dir, language):
            (output_dir / "partial.svg").write_text("partial", encoding="utf-8")
            return False

        with patch("web.visualisations.evaluate_labels.main", side_effect=generate):
            result = await self.store.generate(self.csv_path)

        self.assertIsNone(result)
        self.assertEqual(self.store.current_directory, self.previous_run)
        self.assertTrue(self.previous_run.exists())
        self.assertEqual(list(self.output_root.iterdir()), [self.previous_run])
        self.assertFalse(self.store.is_running)

    async def test_exception_removes_failed_output_and_keeps_previous(self):
        def generate(csv_path, output_dir, language):
            (output_dir / "partial.svg").write_text("partial", encoding="utf-8")
            raise RuntimeError("visualisation failed")

        with patch("web.visualisations.evaluate_labels.main", side_effect=generate):
            with self.assertRaisesRegex(RuntimeError, "visualisation failed"):
                await self.store.generate(self.csv_path)

        self.assertEqual(self.store.current_directory, self.previous_run)
        self.assertTrue(self.previous_run.exists())
        self.assertEqual(list(self.output_root.iterdir()), [self.previous_run])
        self.assertFalse(self.store.is_running)

    async def test_second_run_is_rejected_while_first_is_active(self):
        started = threading.Event()
        release = threading.Event()

        def generate(csv_path, output_dir, language):
            started.set()
            if not release.wait(timeout=5):
                raise TimeoutError("test did not release visualization worker")
            self.write_results(output_dir)
            return True

        with patch("web.visualisations.evaluate_labels.main", side_effect=generate):
            first_run = asyncio.create_task(self.store.generate(self.csv_path))
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            self.assertTrue(self.store.is_running)
            with self.assertRaisesRegex(RuntimeError, "already running"):
                await self.store.generate(self.csv_path)
            release.set()
            result = await first_run

        self.assertIsNotNone(result)
        self.assertFalse(self.store.is_running)

    async def test_run_directory_creation_failure_keeps_previous_run(self):
        with patch("web.visualisations.tempfile.mkdtemp", side_effect=OSError("full")):
            with self.assertRaisesRegex(OSError, "full"):
                await self.store.generate(self.csv_path)

        self.assertEqual(self.store.current_directory, self.previous_run)
        self.assertTrue(self.previous_run.exists())
        self.assertFalse(self.store.is_running)

    async def test_languages_keep_separate_cached_chart_runs(self):
        seen_languages = []

        def generate(csv_path, output_dir, language):
            seen_languages.append(language)
            self.write_results(output_dir)
            return True

        with patch("web.visualisations.evaluate_labels.main", side_effect=generate):
            german = await self.store.generate(self.csv_path, language="de")
            swabian = await self.store.generate(self.csv_path, language="swabian")
            replacement = await self.store.generate(self.csv_path, language="de")
        self.assertEqual(seen_languages, ["de", "swabian", "de"])
        self.assertFalse(german.exists())
        self.assertTrue(swabian.exists())
        self.assertTrue(replacement.exists())
        self.assertTrue(self.previous_run.exists())
        self.assertEqual(self.store.directory_for("de"), replacement)
        self.assertEqual(self.store.directory_for("swabian"), swabian)
        self.assertEqual(self.store.directory_for("en-GB"), self.previous_run)

    async def test_different_language_runs_wait_without_sharing_output(self):
        started = threading.Event()
        release = threading.Event()

        def generate(csv_path, output_dir, language):
            if language == "en-GB":
                started.set()
                if not release.wait(timeout=5):
                    raise TimeoutError("test did not release visualization worker")
            self.write_results(output_dir)
            return True

        with patch("web.visualisations.evaluate_labels.main", side_effect=generate):
            english = asyncio.create_task(self.store.generate(self.csv_path, language="en-GB"))
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            german = asyncio.create_task(self.store.generate(self.csv_path, language="de"))
            await asyncio.sleep(0.01)
            release.set()
            english_path, german_path = await asyncio.gather(english, german)
        self.assertNotEqual(english_path, german_path)
        self.assertTrue(english_path.is_dir())
        self.assertTrue(german_path.is_dir())

    async def test_filtered_and_overview_generators_do_not_run_matplotlib_together(self):
        started = threading.Event()
        release = threading.Event()
        filtered_started = threading.Event()
        filtered_store = visualisations.FilteredPlotRunStore(self.root / "filtered")

        def overview(csv_path, output_dir, language):
            started.set()
            if not release.wait(timeout=5):
                raise TimeoutError("test did not release overview worker")
            self.write_results(output_dir)
            return True

        def filtered(csv_path, prompt, plot_type, output_dir, language):
            filtered_started.set()
            path = output_dir / "filtered.svg"
            path.write_text("<svg/>", encoding="utf-8")
            return [path]

        with (
            patch("web.visualisations.evaluate_labels.main", side_effect=overview),
            patch("web.visualisations.generate_filtered_plot_svgs", side_effect=filtered),
        ):
            first = asyncio.create_task(self.store.generate(self.csv_path, language="de"))
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            second = asyncio.create_task(filtered_store.generate(
                self.csv_path, "fox", "daily-yearly", language="swabian"
            ))
            try:
                concurrent = await asyncio.to_thread(filtered_started.wait, 0.2)
            finally:
                release.set()
                await asyncio.gather(first, second)
        self.assertFalse(concurrent)
        self.assertTrue(filtered_started.is_set())


class FilteredPlotTests(unittest.TestCase):
    def test_summer_capture_at_sunset_has_zero_solar_offset(self):
        from astral.sun import sun

        sunset = (
            sun(visualisations.SUN_LOCATION.observer, date=date(2026, 7, 1))["sunset"]
            .astimezone(DISPLAY_TIMEZONE)
        )
        frame = visualisations.pd.DataFrame([{"timestamp": sunset, "species": "fox"}])

        solar = visualisations._add_solar_activity(frame)

        self.assertAlmostEqual(solar["hours_from_sunset"].iloc[0], 0)

    def test_solar_instants_are_continuous_across_both_clock_changes(self):
        for before, after in (
            (date(2026, 3, 28), date(2026, 3, 29)),
            (date(2026, 10, 24), date(2026, 10, 25)),
        ):
            for first, second in zip(
                visualisations._sunrise_sunset(before),
                visualisations._sunrise_sunset(after),
            ):
                difference = (second.astimezone(timezone.utc) - first.astimezone(timezone.utc)).total_seconds() - 24 * 3600
                self.assertLess(abs(difference), 10 * 60)

    def test_solar_offset_uses_elapsed_time_across_spring_clock_change(self):
        frame = visualisations.pd.DataFrame([{
            "timestamp": datetime(2026, 3, 29, 1, 30, tzinfo=timezone.utc)
                .astimezone(DISPLAY_TIMEZONE),
            "species": "fox",
        }])
        solar = visualisations._add_solar_activity(frame)
        expected = (
            frame["timestamp"].iloc[0].astimezone(timezone.utc)
            - visualisations._sunrise_sunset(date(2026, 3, 29))[0].astimezone(timezone.utc)
        ).total_seconds() / 3600
        self.assertAlmostEqual(solar["hours_from_sunrise"].iloc[0], expected)

    def setUp(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)
        self.csv_path = self.root / "labels.csv"
        self.output_directory = self.root / "plots"
        rows = [
            ("camera1", "fox-jan.jpg", "2024-01-15T08:00:00", "fox", ""),
            ("camera1", "fox-mar.jpg", "2024-03-15T20:00:00", "fox", ""),
            ("camera1", "fox-2025.jpg", "2025-01-15T08:00:00", "fox", ""),
            ("camera2", "boar.jpg", "2024-01-15T08:00:00", "wild boar", ""),
        ]
        with self.csv_path.open("w", newline="", encoding="utf-8") as target:
            writer = csv.writer(target)
            writer.writerow(
                [
                    "location_id",
                    "image_file",
                    "timestamp",
                    "timestamp_exif",
                    "class",
                    "manual_label",
                    "lighting",
                    "temperature_celsius",
                ]
            )
            for location, filename, timestamp, label, manual_label in rows:
                writer.writerow(
                    [
                        location,
                        filename,
                        timestamp,
                        timestamp,
                        label,
                        manual_label,
                        "bright",
                        8,
                    ]
                )

    def test_filtered_plot_uses_berlin_time_for_naive_and_offset_timestamps(self):
        with self.csv_path.open("a", newline="", encoding="utf-8") as target:
            writer = csv.writer(target)
            for name, stamp in (
                ("camera.jpg", "2026-07-01T20:24:16"),
                ("offset.jpg", "2026-07-01T21:24:16+02:00"),
            ):
                writer.writerow(["camera1", name, stamp, stamp, "fox", "", "bright", 8])

        frame = visualisations.filtered_activity_frame(self.csv_path, "foxes in 2026")

        self.assertEqual(
            frame["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist(),
            ["2026-07-01 21:24:16", "2026-07-01 21:24:16"],
        )

    def test_visit_timeline_groups_before_filters_and_exports_members(self):
        with self.csv_path.open("a", newline="", encoding="utf-8") as target:
            writer = csv.writer(target)
            for name, taken in (
                ("fox-before.jpg", "2023-12-31T23:50:00"),
                ("fox-crossing.jpg", "2024-01-01T00:10:00"),
                ("fox-burst.jpg", "2024-01-15T08:20:00"),
            ):
                writer.writerow(
                    [
                        "camera1",
                        name,
                        "1999-01-01T00:00:00",
                        taken,
                        "fox",
                        "",
                        "bright",
                        8,
                    ]
                )

        frame = visualisations.filtered_activity_frame(
            self.csv_path, "foxes in 2024 latest 1", independent_visits=True
        )

        self.assertEqual(len(frame), 2)
        self.assertEqual(frame.attrs["count_unit"], "visits")
        self.assertEqual(frame["timestamp"].dt.year.tolist(), [2024, 2024])
        figure = visualisations._create_individual_timelines_figure(frame)
        self.addCleanup(visualisations.plt.close, figure)
        self.assertEqual(figure.axes[0].get_ylabel(), "Visits")
        paths = visualisations.generate_filtered_plot_svgs(
            self.csv_path, "foxes in 2024", "visit-timelines", self.output_directory
        )
        self.assertEqual(paths[0].name, "09_independent_visit_timelines.svg")
        with (self.output_directory / "visits.csv").open(
            newline="", encoding="utf-8"
        ) as source:
            summary = list(csv.DictReader(source))
        with (self.output_directory / "visit_images.csv").open(
            newline="", encoding="utf-8"
        ) as source:
            members = list(csv.DictReader(source))
        self.assertEqual(len(summary), 2)
        self.assertEqual(len(members), 3)
        self.assertNotIn(
            "fox-crossing.jpg", {member["image_file"] for member in members}
        )

    def test_activity_frame_rejects_timestamp_only_rows(self):
        with self.csv_path.open(newline="", encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
        for row in rows:
            row["timestamp_exif"] = ""
        with self.csv_path.open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        with self.assertRaisesRegex(ValueError, "No timestamped rows match"):
            visualisations.filtered_activity_frame(self.csv_path, "foxes")

    def test_activity_frame_uses_filters_but_ignores_plot_order_and_limit(self):
        make_frame = getattr(visualisations, "filtered_activity_frame", None)
        self.assertTrue(callable(make_frame), "filtered_activity_frame is required")

        frame = make_frame(self.csv_path, "foxes in 2024 latest 1")

        self.assertEqual(len(frame), 2)
        self.assertEqual(set(frame["species"]), {"fox"})
        self.assertEqual(set(frame["year"]), {2024})

    def test_plot_date_coordinates_use_matplotlib_calendar_days(self):
        convert_dates = getattr(visualisations, "matplotlib_date_values", None)
        self.assertTrue(callable(convert_dates), "matplotlib_date_values is required")

        values = convert_dates([date(2025, 1, 1), date(2025, 1, 15)])

        self.assertAlmostEqual(values[1] - values[0], 14)
        self.assertGreater(values[0], 10_000)

    def test_daily_yearly_axes_use_calendar_dates_and_density_units(self):
        frame = visualisations._add_solar_activity(
            visualisations.filtered_activity_frame(self.csv_path, "foxes in 2024")
        )
        figure = visualisations._create_daily_yearly_figure(frame)
        self.addCleanup(visualisations.plt.close, figure)

        main_axis = figure.axes[1]
        self.assertGreater(min(main_axis.get_yticks()), 10_000)
        hourly_axis = figure.axes[0]
        histogram_area = sum(
            patch.get_height() * patch.get_width() for patch in hourly_axis.patches
        )
        self.assertAlmostEqual(histogram_area, 1.0, places=5)

    def test_daily_yearly_plot_writes_one_svg_for_every_filtered_species(self):
        generate = getattr(visualisations, "generate_filtered_plot_svgs", None)
        self.assertTrue(callable(generate), "generate_filtered_plot_svgs is required")

        paths = generate(
            self.csv_path, "in 2024", "daily-yearly", self.output_directory
        )

        self.assertEqual(
            [path.name for path in paths],
            [
                "14_fox_daily_yearly_activity_pattern.svg",
                "15_wild_boar_daily_yearly_activity_pattern.svg",
            ],
        )
        for path in paths:
            self.assertIn(b"<svg", path.read_bytes()[:500])

    def test_individual_timelines_include_every_species_in_filtered_interval(self):
        generate = getattr(visualisations, "generate_filtered_plot_svgs", None)
        self.assertTrue(callable(generate), "generate_filtered_plot_svgs is required")

        paths = generate(
            self.csv_path, "in 2024", "individual-timelines", self.output_directory
        )

        self.assertEqual(
            [path.name for path in paths], ["09_individual_species_timelines.svg"]
        )
        svg = paths[0].read_text(encoding="utf-8")
        self.assertIn("Fox Activity", svg)
        self.assertIn("Wild boar Activity", svg)

    def test_filtered_chart_uses_language_without_changing_species_identifiers(self):
        frame = visualisations.filtered_activity_frame(self.csv_path, "foxes in 2024")
        figure = visualisations._create_individual_timelines_figure(frame, language="de")
        self.addCleanup(visualisations.plt.close, figure)
        self.assertIn("Fuchs", figure.axes[0].get_title())
        self.assertEqual(figure.axes[0].get_ylabel(), "Bilder")
        self.assertEqual(set(frame["species"]), {"fox"})
        paths = visualisations.generate_filtered_plot_svgs(
            self.csv_path, "foxes in 2024", "individual-timelines",
            self.output_directory, language="de",
        )
        svg = paths[0].read_text(encoding="utf-8")
        self.assertIn("Fuchs", svg)
        self.assertIn("Mär", svg)

    def test_daily_yearly_chart_uses_swabian_labels_and_german_months(self):
        frame = visualisations._add_solar_activity(
            visualisations.filtered_activity_frame(self.csv_path, "foxes in 2024")
        )
        figure = visualisations._create_daily_yearly_figure(frame, language="swabian")
        self.addCleanup(visualisations.plt.close, figure)
        self.assertIn("Fuchs", figure._suptitle.get_text())
        self.assertIn("Mär", figure._suptitle.get_text())
        self.assertEqual(figure.axes[0].get_ylabel(), "Dicht")

    def test_plot_with_no_timestamped_matches_reports_empty_data(self):
        generate = getattr(visualisations, "generate_filtered_plot_svgs", None)
        self.assertTrue(callable(generate), "generate_filtered_plot_svgs is required")

        with self.assertRaisesRegex(ValueError, "No timestamped rows match"):
            generate(self.csv_path, "badgers", "daily-yearly", self.output_directory)


class SexVisitPlotTests(unittest.TestCase):
    def setUp(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)
        self.csv_path = self.root / "labels.csv"
        self.csv_path.write_text(
            "location_id,image_file,timestamp_exif,class,sex\n"
            # One visit with three images of both sexes, then a later one.
            "camera,a.jpg,2025-05-01T06:00:00,roe deer,female\n"
            "camera,b.jpg,2025-05-01T06:01:00,roe deer,female\n"
            "camera,c.jpg,2025-05-01T06:02:00,roe deer,male\n"
            "camera,d.jpg,2025-06-01T06:00:00,roe deer,female\n"
            "camera,e.jpg,2025-06-02T06:00:00,roe deer,unknown\n",
            encoding="utf-8",
        )

    def test_each_visit_counts_once_per_known_sex(self):
        counts = visualisations.sex_visit_counts(self.csv_path, "")
        self.assertEqual(
            counts.to_dict("index"),
            {"2025-05": {"female": 1, "male": 1}, "2025-06": {"female": 1, "male": 0}},
        )
        paths = visualisations.generate_filtered_plot_svgs(
            self.csv_path, "roe deer in 2025", "sex-visits", self.root / "plots"
        )
        self.assertTrue(paths[0].is_file())
        with self.assertRaisesRegex(ValueError, "known sex"):
            visualisations.sex_visit_counts(self.csv_path, "June 2nd 2025")


class FilteredPlotRunStoreTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)
        self.output_root = self.root / "filtered-runs"
        self.csv_path = self.root / "labels.csv"
        self.csv_path.write_text("fixture", encoding="utf-8")
        self.store = visualisations.FilteredPlotRunStore(self.output_root)

    @staticmethod
    def write_plot(csv_path, prompt, plot_type, output_dir, language="en-GB"):
        path = output_dir / f"{plot_type}.svg"
        path.write_text("<svg/>", encoding="utf-8")
        return [path]

    async def test_runs_remain_until_each_svg_is_explicitly_removed(self):
        with patch(
            "web.visualisations.generate_filtered_plot_svgs",
            side_effect=self.write_plot,
        ):
            first = await self.store.generate(
                self.csv_path, "foxes in 2024", "daily-yearly"
            )
            second = await self.store.generate(
                self.csv_path, "wild boar in 2025", "daily-yearly"
            )

        self.assertEqual(len(self.store.runs), 2)
        self.assertTrue(first.paths[0].is_file())
        self.assertTrue(second.paths[0].is_file())

        await self.store.remove_plot(first, first.paths[0])

        self.assertEqual(self.store.runs, [second])
        self.assertFalse(first.directory.exists())
        self.assertTrue(second.paths[0].is_file())

    async def test_filtered_runs_keep_their_generation_language(self):
        languages = []

        def generate(csv_path, prompt, plot_type, output_dir, language):
            languages.append(language)
            return self.write_plot(csv_path, prompt, plot_type, output_dir)

        with patch("web.visualisations.generate_filtered_plot_svgs", side_effect=generate):
            run = await self.store.generate(
                self.csv_path, "fox", "daily-yearly", language="de"
            )
        self.assertEqual(languages, ["de"])
        self.assertEqual(run.language, "de")
        self.assertTrue(run.paths[0].is_file())

if __name__ == "__main__":
    unittest.main()
