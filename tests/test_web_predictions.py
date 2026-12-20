import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from web import predictions
from web.gallery import RECENT_SPECIES


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.csv_path = self.root / "labels.csv"
        self.model_path = self.root / "metadata.json"
        self.now = pd.Timestamp("2026-10-31T06:20Z")
        self.species = sorted(RECENT_SPECIES | {"crow", "pigeon"})
        self.site = {
            "location_id": "camera",
            "latitude": 48.63969,
            "longitude": 9.01149,
            "local_timezone": "Europe/Berlin",
            "timestamp_timezone": "UTC+01:00",
            "ingestion_delay_hours": 1,
        }
        self.bundle = {
            "schema": 1,
            "kind": "poisson",
            "include_weather": False,
            "include_moon": False,
            "species": self.species,
            "sites": ["camera"],
            "supported": [True] * 9,
            "columns": [
                "horizon",
                "hour_sin",
                "hour_cos",
                "year_sin",
                "year_cos",
                "solar_elevation",
                "daylight_hours",
            ],
            "models": [
                {
                    "mean": [0.0] * 10,
                    "scale": [1.0] * 10,
                    "coef": [0.0] * 11,
                    "intercept": math.log(2),
                }
                for _ in self.species
            ],
            "references": {"camera": [4.0] * 9},
            "training_cutoff": "2026-08-01T00:00:00+00:00",
            "config": {"sites": [self.site]},
            "experiment_status": "exploratory_assumed_coverage",
        }
        self.model_path.write_text(json.dumps(self.bundle))
        self.write_rows()

    def write_rows(self, stale=False):
        self.rows = [
            {
                "location_id": "camera",
                "image_file": "start.jpg",
                "class": "fox",
                "timestamp_exif": "2026-10-22T00:00Z",
                "timestamp": "",
            },
            {
                "location_id": "camera",
                "image_file": "last.jpg",
                "class": "human",
                "timestamp_exif": "2026-10-29T06:10Z"
                if stale
                else "2026-10-31T06:10Z",
                "timestamp": "",
            },
        ]
        pd.DataFrame(self.rows).to_csv(self.csv_path, index=False)

    def test_next_24_hours_matches_home_species_and_numeric_model(self):
        result = predictions.forecast_next24(
            self.csv_path, self.model_path, "camera", now=self.now
        )
        self.assertEqual(set(result.frame.species), RECENT_SPECIES)
        self.assertEqual(len(result.frame), 24 * 7)
        self.assertEqual(result.origin, pd.Timestamp("2026-10-31T07:00Z"))
        self.assertEqual(
            result.frame.valid_time.max(), result.origin + pd.Timedelta(hours=23)
        )
        np.testing.assert_allclose(result.frame.expected_count, 2.0)
        fox = result.frame[result.frame.species == "fox"]
        np.testing.assert_allclose(fox.activity_index, 2.0)
        self.assertTrue(result.frame[result.frame.species != "fox"].activity_index.isna().all())
        self.assertFalse(result.assumed_gap)

    def test_unvalidated_camera_uses_recent_history_fallback(self):
        for model in self.bundle["models"]:
            model["enabled_sites"] = []
        self.model_path.write_text(json.dumps(self.bundle))
        result = predictions.forecast_next24(
            self.csv_path, self.model_path, "camera", now=self.now
        )
        self.assertEqual(set(result.frame.method), {"baseline"})

    def test_best_locations_match_species_relative_peaks_and_times(self):
        origin = pd.Timestamp("2026-10-31T07:00Z")
        frames = {
            "A": pd.DataFrame([
                {"species": "fox", "valid_time": origin, "expected_count": 4.0, "activity_index": 0.9},
                {"species": "wild boar", "valid_time": origin, "expected_count": 100.0, "activity_index": 0.05},
                {"species": "crow", "valid_time": origin, "expected_count": 100.0, "activity_index": 1.0},
            ]),
            "B": pd.DataFrame([
                {"species": "fox", "valid_time": origin, "expected_count": 2.0, "activity_index": 0.01},
                {"species": "wild boar", "valid_time": origin + pd.Timedelta(hours=1), "expected_count": 3.0, "activity_index": 0.2},
            ]),
        }

        def forecast(_csv, _model, location, **_kwargs):
            return predictions.ForecastResult(
                frames[location], origin, origin, origin, "Europe/Berlin", False
            )

        with patch.object(predictions, "forecast_next24", side_effect=forecast):
            result = predictions.best_location_forecast(
                self.csv_path, self.model_path, ["A", "B"], now=self.now
            )
        self.assertEqual(set(result.best_by_species), RECENT_SPECIES)
        self.assertEqual(result.best_by_species["fox"].location, "A")
        self.assertEqual(result.best_by_species["fox"].peak_time, origin)
        self.assertEqual(result.best_by_species["fox"].activity_index, 0.9)
        self.assertEqual(result.best_by_species["wild boar"].location, "B")
        self.assertEqual(result.best_by_species["wild boar"].peak_time, origin + pd.Timedelta(hours=1))
        self.assertEqual(result.best_by_species["wild boar"].activity_index, 0.2)
        self.assertIsNone(result.best_by_species["hare"])
        self.assertEqual(result.combined.location, "A")
        self.assertEqual(result.combined.peak_time, origin)
        self.assertEqual(result.unavailable, ())

    def test_best_location_reports_unavailable_cameras_and_zero_activity(self):
        origin = pd.Timestamp("2026-10-31T07:00Z")
        frame = pd.DataFrame([
            {"species": "fox", "valid_time": origin, "expected_count": 0.0, "activity_index": 0.0},
            {"species": "hare", "valid_time": origin, "expected_count": 1.0, "activity_index": np.nan},
        ])

        def forecast(_csv, _model, location, **_kwargs):
            if location == "offline":
                raise predictions.ForecastUnavailable("No recent camera records")
            return predictions.ForecastResult(
                frame, origin, origin, origin, "Europe/Berlin", False
            )

        with patch.object(predictions, "forecast_next24", side_effect=forecast):
            with self.assertLogs(level="WARNING"):
                result = predictions.best_location_forecast(
                    self.csv_path, self.model_path, ["online", "offline"], now=self.now
                )
        self.assertTrue(all(value is None for value in result.best_by_species.values()))
        self.assertEqual(result.combined.location, "online")
        self.assertEqual(result.unavailable, ("offline",))

    def test_environmental_model_uses_moon_and_weather_at_prediction(self):
        fox = self.species.index("fox")
        self.bundle["schema"] = 2
        self.bundle["include_moon"] = True
        self.bundle["include_weather"] = True
        self.bundle["models"] = [None] * len(self.species)
        coefficients = [0.0] * 19
        coefficients[10] = 0.5
        coefficients[12] = 0.1
        self.bundle["models"][fox] = {
            "mean": [0.0] * 18,
            "scale": [1.0] * 18,
            "coef": coefficients,
            "intercept": 0.0,
            "features": ["moon_illumination", "moon_altitude",
                         "temperature_2m", "relative_humidity_2m",
                         "precipitation", "cloud_cover", "wind_speed_10m",
                         "pressure_msl"],
        }
        self.model_path.write_text(json.dumps(self.bundle))
        weather_values = np.zeros((24, 6))
        weather_values[:, 0] = 10
        with (
            patch("src.forecasting.weather.fetch_weather", return_value=None),
            patch("src.forecasting.weather.select_forecast", return_value=weather_values),
        ):
            result = predictions.forecast_next24(
                self.csv_path, self.model_path, "camera", now=self.now
            )
        actual = result.frame[result.frame.species == "fox"]
        lunar = predictions.astronomy.features(
            result.origin, 24, self.site["latitude"], self.site["longitude"],
            self.site["local_timezone"],
        )[:, 6]
        np.testing.assert_allclose(actual.expected_count, np.exp(0.5 * lunar + 1))
        self.assertEqual(set(actual.environment), {"moon, weather"})

    def test_activity_is_relative_to_historical_camera_peak_without_clipping(self):
        fox = self.species.index("fox")
        self.bundle["models"][fox]["intercept"] = math.log(10)
        self.model_path.write_text(json.dumps(self.bundle))
        for index in range(4):
            self.rows.append(
                dict(self.rows[0], image_file=f"old-{index}.jpg",
                     timestamp_exif="2026-10-22T00:10Z")
            )
        pd.DataFrame(self.rows).to_csv(self.csv_path, index=False)
        result = predictions.forecast_next24(
            self.csv_path, self.model_path, "camera", now=self.now
        )
        fox_result = result.frame[result.frame.species == "fox"]
        np.testing.assert_allclose(fox_result.activity_index, 2.0)
        self.assertTrue(fox_result.above_peak.all())

    def test_weather_failure_falls_back_and_reports_it(self):
        fox = self.species.index("fox")
        self.bundle["schema"] = 2
        self.bundle["include_weather"] = True
        self.bundle["models"] = [None] * len(self.species)
        self.bundle["models"][fox] = {
            "mean": [0.0] * 16,
            "scale": [1.0] * 16,
            "coef": [0.0] * 17,
            "intercept": 0.0,
            "features": list(predictions.weather.VARIABLES),
        }
        self.model_path.write_text(json.dumps(self.bundle))
        with (
            patch.object(
                predictions.weather, "fetch_weather",
                side_effect=predictions.weather.WeatherUnavailable("service down"),
            ),
            self.assertLogs(level="WARNING"),
        ):
            result = predictions.forecast_next24(
                self.csv_path, self.model_path, "camera", now=self.now
            )
        self.assertEqual(set(result.frame[result.frame.species == "fox"].method), {"baseline"})
        self.assertIn("Weather unavailable", result.weather_status)

    def test_stale_context_requires_explicit_assumption(self):
        self.write_rows(stale=True)
        with self.assertRaisesRegex(predictions.ForecastUnavailable, "coverage"):
            predictions.forecast_next24(
                self.csv_path, self.model_path, "camera", now=self.now
            )
        result = predictions.forecast_next24(
            self.csv_path,
            self.model_path,
            "camera",
            assume_continuous=True,
            now=self.now,
        )
        self.assertTrue(result.assumed_gap)
        self.assertEqual(len(result.frame), 168)

    def test_fitted_model_rejects_context_with_no_recent_records(self):
        self.rows[-1]["timestamp_exif"] = "2026-10-22T01:00Z"
        pd.DataFrame(self.rows).to_csv(self.csv_path, index=False)
        with self.assertRaisesRegex(predictions.ForecastUnavailable, "No recent"):
            predictions.forecast_next24(
                self.csv_path,
                self.model_path,
                "camera",
                assume_continuous=True,
                now=self.now,
            )

    def test_manual_labels_deduplication_and_future_records(self):
        index = self.species.index("roe deer")
        self.bundle["models"][index]["coef"][8] = 1.0
        self.model_path.write_text(json.dumps(self.bundle))
        row = {
            "location_id": "camera",
            "image_file": "deer.jpg",
            "class": "human",
            "manual_label": "roe deer",
            "timestamp_exif": "2026-10-31T05:30Z",
            "timestamp": "",
        }
        self.rows += [
            row,
            row.copy(),
            dict(row, image_file="future.jpg", timestamp_exif="2026-11-02T00:00Z"),
        ]
        pd.DataFrame(self.rows).to_csv(self.csv_path, index=False)
        result = predictions.forecast_next24(
            self.csv_path, self.model_path, "camera", now=self.now
        )
        np.testing.assert_allclose(
            result.frame[result.frame.species == "roe deer"].expected_count,
            2 * math.exp(1 / 24),
        )
        self.assertEqual(result.latest_record, pd.Timestamp("2026-10-31T06:10Z"))

    def test_invalid_missing_models_and_references(self):
        with self.assertRaises(predictions.ForecastUnavailable) as missing:
            predictions.forecast_next24(
                self.csv_path, self.root / "missing.json", "camera", now=self.now
            )
        self.assertEqual(missing.exception.code, "poisson_model")
        self.bundle["models"][0]["coef"] = []
        self.model_path.write_text(json.dumps(self.bundle))
        with self.assertRaises(predictions.ForecastUnavailable):
            predictions.forecast_next24(
                self.csv_path, self.model_path, "camera", now=self.now
            )

    def test_dst_still_has_24_distinct_elapsed_hours(self):
        self.now = pd.Timestamp("2026-10-25T00:20Z")
        self.rows[-1]["timestamp_exif"] = "2026-10-25T00:10Z"
        self.rows[0]["timestamp_exif"] = "2026-10-10T00:00Z"
        pd.DataFrame(self.rows).to_csv(self.csv_path, index=False)
        result = predictions.forecast_next24(
            self.csv_path, self.model_path, "camera", now=self.now
        )
        self.assertEqual(result.frame.valid_time.nunique(), 24)

    def test_forecast_hour_uses_german_time_and_handles_clock_changes(self):
        examples = [
            ("2026-12-13T04:00Z", "🕒 13. Dec 26 05:00 CET – 🕒 13. Dec 26 06:00 CET"),
            ("2026-03-29T00:00Z", "🕒 29. Mar 26 01:00 CET – 🕒 29. Mar 26 03:00 CEST"),
            ("2026-10-25T00:00Z", "🕒 25. Oct 26 02:00 CEST – 🕒 25. Oct 26 02:00 CET"),
            ("2026-12-13T22:00Z", "🕒 13. Dec 26 23:00 CET – 🕒 14. Dec 26 00:00 CET"),
        ]
        for stamp, expected in examples:
            with self.subTest(stamp=stamp):
                self.assertEqual(
                    predictions.forecast_hour_label(pd.Timestamp(stamp)), expected
                )

    def test_chart_labels_distinguish_repeated_german_dst_hour(self):
        frame = pd.DataFrame([
            {"species": "fox", "valid_time": pd.Timestamp(stamp), "activity_index": 0.1}
            for stamp in ("2026-10-25T00:00Z", "2026-10-25T01:00Z")
        ])
        result = predictions.ForecastResult(
            frame, self.now, self.now, self.now, "UTC", False
        )
        labels = predictions.chart_options("fox", result)["xAxis"]["data"]
        self.assertEqual(labels, ["🕒 25. Oct 26 02:00 CEST", "🕒 25. Oct 26 02:00 CET"])

    def test_forecast_chart_and_window_follow_language_without_changing_time_layout(self):
        frame = pd.DataFrame([{
            "species": "fox", "valid_time": pd.Timestamp("2026-03-20T14:00Z"),
            "activity_index": 0.1,
        }])
        result = predictions.ForecastResult(
            frame, self.now, self.now, self.now, "UTC", False, window_hours=3
        )
        options = predictions.chart_options("fox", result, language="de")
        self.assertEqual(options["series"][0]["name"], "Fuchs")
        self.assertEqual(options["yAxis"]["name"], "Begegnungschance")
        self.assertEqual(options["xAxis"]["data"], ["🕒 20. Mär 26 15:00 CET"])
        self.assertEqual(
            predictions.forecast_hour_label(pd.Timestamp("2026-03-20T14:00Z"), 3, "de"),
            "🕒 20. Mär 26 15:00 CET – 🕒 20. Mär 26 18:00 CET",
        )
        self.assertEqual(
            predictions.chart_options("fox", language="swabian")["yAxis"]["name"],
            "Relative Aktivität",
        )

    def test_container_includes_prediction_module(self):
        dockerfile = Path(__file__).resolve().parents[1] / "web" / "Dockerfile"
        contents = dockerfile.read_text(encoding="utf-8")
        self.assertIn("web/predictions.py", contents)
        self.assertIn("src/forecasting/astronomy.py", contents)
        self.assertIn("src/forecasting/weather.py", contents)
        dockerignore = dockerfile.parents[1] / ".dockerignore"
        context = dockerignore.read_text(encoding="utf-8")
        self.assertIn("!src/forecasting/astronomy.py", context)
        self.assertIn("!src/forecasting/weather.py", context)

    def test_relative_chart_does_not_hide_values_above_the_historical_peak(self):
        options = predictions.chart_options("fox")
        self.assertIsNone(options["yAxis"]["max"])
        self.assertEqual(options["yAxis"]["axisLabel"]["formatter"], "{value}%")

    def test_record_in_last_complete_hour_is_fresh_enough(self):
        self.rows[-1]["timestamp_exif"] = "2026-10-31T05:55Z"
        pd.DataFrame(self.rows).to_csv(self.csv_path, index=False)
        result = predictions.forecast_next24(
            self.csv_path, self.model_path, "camera", now=self.now
        )
        self.assertFalse(result.assumed_gap)

    def test_legacy_timestamp_does_not_replace_missing_exif_time(self):
        self.rows[-1]["timestamp_exif"] = ""
        self.rows[-1]["timestamp"] = "2026-10-31T06:10Z"
        pd.DataFrame(self.rows).to_csv(self.csv_path, index=False)

        with self.assertRaises(predictions.ForecastUnavailable):
            predictions.forecast_next24(
                self.csv_path, self.model_path, "camera", now=self.now
            )

    def test_missing_default_model_uses_recent_history_for_future_hours(self):
        self.rows.extend(
            [
                {
                    "location_id": "camera",
                    "image_file": "fox.jpg",
                    "class": "fox",
                    "timestamp_exif": "2026-10-30T07:15Z",
                },
                {
                    "location_id": "camera",
                    "image_file": "fox.jpg",
                    "class": "fox",
                    "timestamp_exif": "2026-10-30T07:15Z",
                },
                {
                    "location_id": "camera",
                    "image_file": "future.jpg",
                    "class": "fox",
                    "timestamp_exif": "2026-11-02T07:15Z",
                },
            ]
        )
        pd.DataFrame(self.rows).fillna("").to_csv(self.csv_path, index=False)
        self.model_path.unlink()
        with (
            patch.object(predictions, "DEFAULT_MODEL", self.model_path),
            patch.dict("os.environ", {}, clear=True),
            patch(
                "web.camera_map.read_camera_locations",
                return_value=[type("Camera", (), {"location_id": "camera"})()],
            ),
        ):
            result = predictions.forecast_next24(
                self.csv_path, self.model_path, "camera", now=self.now
            )
        fox = result.frame[result.frame.species == "fox"]
        self.assertEqual(len(fox), 24)
        self.assertEqual(fox.iloc[0].valid_time, pd.Timestamp("2026-10-31T07:00Z"))
        self.assertAlmostEqual(fox.iloc[0].expected_count, 1 / 7)
        self.assertEqual(fox.expected_count.sum(), 1 / 7)
        self.assertEqual(set(fox.method), {"recent-history"})
        self.assertIsNone(result.training_cutoff)

    def test_recent_history_rejects_context_with_no_recent_records(self):
        self.write_rows(stale=True)
        self.rows[-1]["timestamp_exif"] = "2026-10-23T06:10Z"
        pd.DataFrame(self.rows).to_csv(self.csv_path, index=False)
        self.model_path.unlink()
        with (
            patch.object(predictions, "DEFAULT_MODEL", self.model_path),
            patch.dict("os.environ", {}, clear=True),
            patch(
                "web.camera_map.read_camera_locations",
                return_value=[type("Camera", (), {"location_id": "camera"})()],
            ),
        ):
            with self.assertRaisesRegex(predictions.ForecastUnavailable, "recent"):
                predictions.forecast_next24(
                    self.csv_path, self.model_path, "camera", now=self.now
                )

    def test_default_camera_uses_latest_nonfuture_record(self):
        self.rows.extend(
            [
                dict(
                    self.rows[-1],
                    location_id="newer",
                    timestamp_exif="2026-10-31T06:15Z",
                ),
                dict(self.rows[0], location_id="newer", image_file="newer-start.jpg"),
                dict(
                    self.rows[-1],
                    location_id="newer",
                    image_file="newer-recent.jpg",
                    timestamp_exif="2026-10-31T05:30Z",
                ),
                dict(
                    self.rows[-1],
                    location_id="future",
                    timestamp_exif="2026-11-01T06:15Z",
                ),
                dict(
                    self.rows[-1],
                    location_id="incomplete",
                    timestamp_exif="2026-10-31T06:19Z",
                ),
            ]
        )
        pd.DataFrame(self.rows).to_csv(self.csv_path, index=False)
        selected = predictions.most_recent_camera(
            self.csv_path, ["camera", "newer", "future", "incomplete"], now=self.now
        )
        self.assertEqual(selected, "newer")

    def test_incomplete_current_hour_is_not_recent_history(self):
        self.write_rows(stale=True)
        self.rows[-1]["timestamp_exif"] = "2026-10-23T06:10Z"
        self.rows.append(
            dict(
                self.rows[-1],
                image_file="current.jpg",
                timestamp_exif="2026-10-31T06:10Z",
            )
        )
        pd.DataFrame(self.rows).to_csv(self.csv_path, index=False)
        self.model_path.unlink()
        with (
            patch.object(predictions, "DEFAULT_MODEL", self.model_path),
            patch.dict("os.environ", {}, clear=True),
            patch(
                "web.camera_map.read_camera_locations",
                return_value=[type("Camera", (), {"location_id": "camera"})()],
            ),
        ):
            with self.assertRaisesRegex(predictions.ForecastUnavailable, "recent"):
                predictions.forecast_next24(
                    self.csv_path, self.model_path, "camera", now=self.now
                )
