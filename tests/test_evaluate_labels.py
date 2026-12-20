import csv
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import matplotlib.dates as mdates
import pandas as pd
from src.labelling import label_data
from src.visualisation import evaluate_labels as evaluate_module
from src.visualisation.evaluate_labels import filter_visualization_classes


class VisualizationClassFilterTests(unittest.TestCase):
    def test_keeps_only_requested_wildlife_classes(self):
        classes = [
            "roe deer",
            "wild boar",
            "badger",
            "marten",
            "fox",
            "hare",
            "raccoon",
            "pigeon",
            "crow",
            "horse",
            "none",
            "unknown",
        ]
        dataframe = pd.DataFrame({"class": classes})

        filtered = filter_visualization_classes(dataframe)

        self.assertEqual(filtered["class"].tolist(), classes[:7])

    def test_uses_manual_labels_and_falls_back_to_class_when_blank(self):
        dataframe = pd.DataFrame(
            {
                "class": ["horse", "roe deer", "fox", "crow"],
                "manual_label": ["roe deer", "", None, "horse"],
            }
        )

        filtered = filter_visualization_classes(dataframe)

        self.assertEqual(filtered["class"].tolist(), ["roe deer", "roe deer", "fox"])


class VisualizationOutputSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.repo_dir = Path(self.temp_dir.name)
        self.script_path = (
            self.repo_dir / "src" / "visualisation" / "evaluate_labels.py"
        )
        self.output_dir = self.repo_dir / "docs" / "diagrams"
        self.output_dir.mkdir(parents=True)
        self.sentinel = self.output_dir / "keep.svg"
        self.sentinel.write_text("existing output", encoding="utf-8")
        model = "MegaDetectorV6_MDV6-yolov10-e_classified"
        self.csv_path = (
            self.repo_dir
            / "labels"
            / f"labels_{model}"
            / f"detection_results_{model}.csv"
        )

    def run_visualisation(self):
        with patch.object(evaluate_module, "__file__", self.script_path):
            return evaluate_module.main()

    def test_missing_csv_preserves_existing_visualisations(self):
        result = self.run_visualisation()

        self.assertIs(result, False)
        self.assertTrue(self.sentinel.exists())

    def test_invalid_csv_preserves_existing_visualisations(self):
        self.csv_path.parent.mkdir(parents=True)
        self.csv_path.write_text("class\nfox\n", encoding="utf-8")

        error = None
        result = None
        try:
            result = self.run_visualisation()
        except (KeyError, ValueError) as caught:
            error = caught

        self.assertIsNone(error)
        self.assertIs(result, False)
        self.assertTrue(self.sentinel.exists())


class VisualizationCustomPathTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.repo_dir = Path(self.temp_dir.name)
        self.script_path = (
            self.repo_dir / "src" / "visualisation" / "evaluate_labels.py"
        )
        self.csv_path = self.repo_dir / "fixture.csv"
        self.output_dir = self.repo_dir / "web-output"
        self.default_output = self.repo_dir / "docs" / "diagrams"
        self.default_output.mkdir(parents=True)
        self.sentinel = self.default_output / "keep.svg"
        self.sentinel.write_text("existing output", encoding="utf-8")

    def write_valid_csv(self, start=None):
        fieldnames = [
            "location_id",
            "timestamp",
            "timestamp_exif",
            "image_file",
            "class",
            "manual_label",
            "lighting",
            "temperature_celsius",
        ]
        classes = ["roe deer", "wild boar", "human", "horse"]
        start = start or datetime(2024, 4, 1)
        with self.csv_path.open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=fieldnames)
            writer.writeheader()
            for day in range(28):
                for index, label in enumerate(classes):
                    timestamp = start + timedelta(days=day, hours=index * 4 + 1)
                    writer.writerow(
                        {
                            "location_id": f"camera-{day % 2 + 1}",
                            "timestamp": timestamp.isoformat(),
                            "timestamp_exif": timestamp.isoformat(),
                            "image_file": f"image-{day:02d}-{index}.jpg",
                            "class": label,
                            "manual_label": "fox" if label == "horse" else "",
                            "lighting": "bright"
                            if 6 <= timestamp.hour < 19
                            else "dark",
                            "temperature_celsius": -5 + (day * 3 + index * 7) % 41,
                        }
                    )

    def run_visualisation(self, csv_path=None, output_dir=None):
        with patch.object(evaluate_module, "__file__", self.script_path):
            return evaluate_module.main(csv_path=csv_path, output_dir=output_dir)

    def test_timestamp_only_csv_is_rejected_before_removing_output(self):
        self.write_valid_csv()
        rows = label_data.read_records(self.csv_path)
        columns = tuple(column for column in rows[0] if column != "timestamp_exif")
        label_data.write_records(self.csv_path, rows, columns)
        self.output_dir.mkdir()
        sentinel = self.output_dir / "keep.svg"
        sentinel.write_text("previous results", encoding="utf-8")

        self.assertIs(self.run_visualisation(self.csv_path, self.output_dir), False)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "previous results")

    def test_main_uses_custom_paths_and_manual_labels(self):
        self.write_valid_csv()

        result = self.run_visualisation(self.csv_path, self.output_dir)

        self.assertIs(result, True)
        summary = self.output_dir / "summary_statistics.txt"
        self.assertTrue(summary.is_file())
        self.assertTrue(list(self.output_dir.glob("*.svg")))
        summary_text = summary.read_text(encoding="utf-8")
        self.assertIn("fox", summary_text)
        self.assertNotIn("horse", summary_text)
        for filename in ("06_roe_deer_sunset_activity_scatter.svg",
                         "07_roe_deer_sunrise_activity_scatter.svg"):
            self.assertIn("Apr 24", (self.output_dir / filename).read_text(encoding="utf-8"))
        self.assertEqual(self.sentinel.read_text(encoding="utf-8"), "existing output")

    def test_generated_charts_translate_species_labels_and_months(self):
        self.write_valid_csv(start=datetime(2024, 3, 1))
        with patch.object(evaluate_module, "__file__", self.script_path):
            self.assertTrue(evaluate_module.main(
                csv_path=self.csv_path, output_dir=self.output_dir, language="de"
            ))
        distribution = next(self.output_dir.glob("*_species_distribution.svg")).read_text(
            encoding="utf-8"
        )
        timeline = next(self.output_dir.glob("*_individual_species_timelines.svg")).read_text(
            encoding="utf-8"
        )
        sunset = next(self.output_dir.glob("*_sunset_activity_scatter.svg")).read_text(
            encoding="utf-8"
        )
        self.assertIn("Artenverteilung", distribution)
        self.assertIn("Reh", distribution)
        self.assertIn("Fuchs", timeline)
        self.assertIn("Mär 24", timeline)
        self.assertIn("Sonnenuntergang", sunset)
        self.assertIn("Mär 24", sunset)
        summary = (self.output_dir / "summary_statistics.txt").read_text(encoding="utf-8")
        self.assertIn("fox", summary)

    def test_recent_year_charts_use_swabian_labels(self):
        self.write_valid_csv(start=datetime.now() - timedelta(days=40))
        rows = label_data.read_records(self.csv_path)
        for index, row in enumerate(rows):
            stamp = datetime.fromisoformat(row["timestamp_exif"]).replace(hour=index % 24)
            row["timestamp"] = row["timestamp_exif"] = stamp.isoformat()
        label_data.write_records(self.csv_path, rows, tuple(rows[0]))
        with patch.object(evaluate_module, "__file__", self.script_path):
            self.assertTrue(evaluate_module.main(
                csv_path=self.csv_path, output_dir=self.output_dir, language="swabian"
            ))
        chart = next(self.output_dir.glob("*_roe_deer_daily_yearly_activity_pattern.svg"))
        svg = chart.read_text(encoding="utf-8")
        self.assertIn("Rehle", svg)
        self.assertIn("letscht 12 Monat", svg)
        self.assertIn("Sonnenuntergang", svg)
        self.assertNotIn("Sunset Time", svg)

    def test_human_labels_use_timestamps_from_separate_metadata(self):
        self.write_valid_csv()
        rows = label_data.read_records(self.csv_path)
        for row in rows:
            row["manual_label"] = row["manual_label"] or row["class"]
            row["box"] = ""
        label_data.write_records(
            self.repo_dir / label_data.LEGACY_RELATIVE_PATH,
            rows,
            tuple(rows[0]),
        )
        human_path = label_data.migrate_human_labels(self.repo_dir)

        self.assertIs(self.run_visualisation(human_path, self.output_dir), True)
        summary = (self.output_dir / "summary_statistics.txt").read_text(
            encoding="utf-8"
        )
        self.assertIn("1. Apr 24", summary)
        self.assertIn("fox", summary)

    def test_missing_custom_csv_preserves_existing_output(self):
        self.output_dir.mkdir()
        output_sentinel = self.output_dir / "keep.svg"
        output_sentinel.write_text("existing output", encoding="utf-8")

        result = self.run_visualisation(self.csv_path, self.output_dir)

        self.assertIs(result, False)
        self.assertEqual(output_sentinel.read_text(encoding="utf-8"), "existing output")
        self.assertEqual(self.sentinel.read_text(encoding="utf-8"), "existing output")

    def test_invalid_custom_csv_preserves_existing_output(self):
        self.csv_path.write_text("class\nfox\n", encoding="utf-8")
        self.output_dir.mkdir()
        output_sentinel = self.output_dir / "keep.svg"
        output_sentinel.write_text("existing output", encoding="utf-8")

        result = self.run_visualisation(self.csv_path, self.output_dir)

        self.assertIs(result, False)
        self.assertEqual(output_sentinel.read_text(encoding="utf-8"), "existing output")
        self.assertEqual(self.sentinel.read_text(encoding="utf-8"), "existing output")


class IndividualTimelineAxisTests(unittest.TestCase):
    def test_timeline_subplots_share_the_full_date_range(self):
        figure, axes = evaluate_module._create_individual_timeline_axes(
            n_rows=1, n_cols=2, figsize=(8, 4)
        )
        self.addCleanup(evaluate_module.plt.close, figure)
        axes[0].plot(pd.to_datetime(["2024-01-01", "2024-06-01"]), [1, 2])
        axes[1].plot(pd.to_datetime(["2025-01-01", "2025-06-01"]), [1, 2])

        self.assertTrue(axes[0].get_shared_x_axes().joined(axes[0], axes[1]))
        self.assertEqual(axes[0].get_xlim(), axes[1].get_xlim())


class VisualizationDateAxisTests(unittest.TestCase):
    def test_plot_dates_use_matplotlib_units_across_pandas_resolutions(self):
        dates = pd.Series(pd.to_datetime(["2025-10-28", "2026-08-23"]))

        actual = evaluate_module._matplotlib_date_values(dates)

        self.assertEqual(actual.tolist(), mdates.date2num(dates.to_numpy()).tolist())

    def test_daily_yearly_marginal_axis_does_not_overlap_hour_ticks(self):
        figure, _, main_axis, right_axis, _ = (
            evaluate_module._create_daily_yearly_axes()
        )
        self.addCleanup(evaluate_module.plt.close, figure)
        main_axis.set_xlim(0, 24)
        main_axis.set_xticks(range(0, 25, 2))
        main_axis.set_xticklabels([f"{hour:02d}:00" for hour in range(0, 25, 2)])
        right_axis.hist(
            [0.0, 0.005, 0.01, 0.015, 0.02], bins=5, orientation="horizontal"
        )
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()

        final_hour_label = main_axis.get_xticklabels()[-1].get_window_extent(renderer)
        first_density_label = right_axis.get_xticklabels()[0].get_window_extent(
            renderer
        )

        self.assertLess(final_hour_label.x1, first_density_label.x0)


if __name__ == "__main__":
    unittest.main()
