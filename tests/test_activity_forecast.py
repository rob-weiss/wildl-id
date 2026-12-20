import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd


class ActivityFeatureTests(unittest.TestCase):
    def test_assumed_coverage_does_not_exclude_every_capture_hour(self):
        from src.forecasting import activity

        hours = pd.date_range("2026-01-01", periods=24, freq="h", tz="UTC")
        captures = [hours[2] + pd.Timedelta(minutes=10),
                    hours[8] + pd.Timedelta(minutes=20)]
        mask = activity.coverage_mask(hours, captures, [])
        self.assertTrue(mask[2])
        self.assertTrue(mask[8])
        self.assertFalse(mask[1])
        self.assertFalse(mask[9])

    def test_long_gaps_are_unknown_and_explicit_coverage_overrides(self):
        from src.forecasting import activity

        hours = pd.date_range("2026-01-01", periods=120, freq="h", tz="UTC")
        captures = hours[[0, 12, 119]]
        mask = activity.coverage_mask(hours, captures, [])
        self.assertTrue(mask[:12].all())
        self.assertFalse(mask[13:118].any())
        explicit = [{"start": hours[24], "end": hours[48], "status": "active"},
                    {"start": hours[4], "end": hours[8], "status": "offline"}]
        mask = activity.coverage_mask(hours, captures, explicit)
        self.assertTrue(mask[24:48].all())
        self.assertFalse(mask[4:8].any())

    def test_history_distinguishes_observed_zero_from_unknown_and_excludes_future(self):
        from src.forecasting import activity

        counts = np.zeros(240)
        counts[200:] = 100
        known = activity.history_features(counts, np.ones(240, dtype=bool))
        unknown = activity.history_features(counts, np.zeros(240, dtype=bool))
        np.testing.assert_array_equal(known[200, :3], [0, 0, 0])
        self.assertTrue(np.isnan(unknown[200]).all())
        self.assertGreater(known[203, 0], 0)

    def test_tree_export_matches_sklearn_probability(self):
        from sklearn.ensemble import GradientBoostingClassifier
        from src.forecasting import activity
        from src.forecasting import train_activity

        rng = np.random.default_rng(9)
        values = rng.normal(size=(300, 3))
        target = (values[:, 0] ** 2 + values[:, 1] > 1).astype(int)
        fitted = GradientBoostingClassifier(n_estimators=8, max_depth=2,
                                           random_state=9).fit(values, target)
        exported = train_activity.export_model(fitted, 3)
        activity.validate_model(exported, 3)
        actual = activity.predict(exported, values)
        np.testing.assert_allclose(actual, fitted.predict_proba(values)[:, 1],
                                   rtol=1e-6, atol=1e-8)

    def test_corrupt_tree_cycles_are_rejected(self):
        from src.forecasting import activity

        model = {"kind": "boosted", "dimensions": 1, "intercept": 0.,
                 "learning_rate": .1, "trees": [
                     {"left": [0], "right": [0], "feature": [0],
                      "threshold": [0.], "value": [0.]}]}
        with self.assertRaises(ValueError):
            activity.validate_model(model, 1)

    def test_archived_weather_never_uses_a_run_from_after_origin(self):
        from src.forecasting import weather

        hours = pd.date_range("2026-01-01", periods=27, freq="h", tz="UTC")
        frame = pd.DataFrame(index=hours)
        for name in weather.ACTIVITY_VARIABLES:
            frame[f"{name}_previous_day2"] = np.arange(27, dtype=float)
        values = weather.select_activity_weather(frame, hours[0], 26, archived=True)
        self.assertEqual(values.shape, (26, len(weather.ACTIVITY_VARIABLES)))
        rain = weather.ACTIVITY_VARIABLES.index("precipitation")
        self.assertEqual(values[0, rain], 1)
        self.assertEqual(values[25, rain], 26)


class ActivityTrainingTests(unittest.TestCase):
    def test_reserved_outcomes_cannot_change_model_selection_or_parameters(self):
        from src.forecasting import train_activity

        rng = np.random.default_rng(17)
        times = pd.date_range("2025-01-01", periods=1500, freq="6h", tz="UTC")
        values = rng.normal(size=(1500, 4))
        targets = (values[:, 0] + rng.normal(size=1500) > 1).astype(int)
        cutoff = times[1200]
        history = np.full((1500, 6), np.nan)
        first, _ = train_activity.select_species(values, values[:, :2], history,
                                                  targets, times, cutoff)
        targets[times >= cutoff] = 1 - targets[times >= cutoff]
        second, _ = train_activity.select_species(values, values[:, :2], history,
                                                   targets, times, cutoff)
        self.assertEqual(first, second)

    def test_training_fixture_retains_positive_encounter_windows(self):
        from types import SimpleNamespace
        from src.forecasting import train_activity, weather

        start = pd.Timestamp.now(tz="UTC").floor("D") - pd.Timedelta(days=200)
        rows = [{"location_id": "site", "image_file": f"{day}.jpg", "class": "fox",
                 "timestamp_exif": (start + pd.Timedelta(days=day, hours=12,
                                                        minutes=10)).isoformat()}
                for day in range(200)]
        hours = pd.date_range(start - pd.Timedelta(days=1), periods=203 * 24,
                              freq="h")
        weather_frame = pd.DataFrame(
            {f"{name}_previous_day2": np.zeros(len(hours))
             for name in weather.ACTIVITY_VARIABLES}, index=hours)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "metadata.json"
            with (patch.object(train_activity.label_data, "load_rows", return_value=rows),
                  patch.object(train_activity.camera_map, "read_camera_locations",
                               return_value=[SimpleNamespace(location_id="site",
                                                             latitude=48.6, longitude=9.)]),
                  patch.object(train_activity, "load_weather", return_value=weather_frame)):
                bundle = train_activity.train(Path("unused.csv"), output,
                                               Path(directory) / "coverage.csv", 30)
            report = bundle["evaluation"]["metrics"]["fox"]
            self.assertGreater(report["test"]["deployed"]["positive_windows"], 0)
            self.assertGreater(bundle["coverage"]["sites"]["site"]["training_windows"], 1000)

    def test_visit_starts_not_photos_define_three_hour_target(self):
        from src.forecasting import train_activity

        hours = pd.date_range("2026-01-01", periods=12, freq="h", tz="UTC")
        rows = [{"location_id": "site", "image_file": f"{i}.jpg",
                 "timestamp_exif": (hours[3] + pd.Timedelta(minutes=i)).isoformat(),
                 "class": "fox"} for i in range(10)]
        targets = train_activity.visit_targets(rows, hours, "site", "fox")
        np.testing.assert_array_equal(targets[:6], [0, 1, 1, 1, 0, 0])

    def test_split_purges_windows_crossing_boundary(self):
        from src.forecasting import train_activity

        hours = pd.date_range("2026-01-01", periods=30, freq="h", tz="UTC")
        before, after = train_activity.period_masks(hours, hours[12], hours[24])
        self.assertFalse(before[10])
        self.assertTrue(before[9])
        self.assertTrue(after[12])
        self.assertFalse(after[22])


class EncounterWebTests(unittest.TestCase):
    def setUp(self):
        from web import predictions

        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "model.json"
        self.now = pd.Timestamp("2026-12-18T12:30Z")
        self.site = {"location_id": "site", "latitude": 48.6, "longitude": 9.,
                     "local_timezone": "Europe/Berlin",
                     "timestamp_timezone": "UTC+01:00", "ingestion_delay_hours": 1}
        self.predictions = predictions
        if hasattr(predictions, "_forecast_input_rows"):
            predictions._forecast_input_rows.cache_clear()

    def write_model(self):
        from src.forecasting import activity
        from web.gallery import RECENT_SPECIES

        constant = {"kind": "constant", "dimensions": len(activity.feature_columns(["site"])),
                    "probability": .2}
        calendar = dict(constant, dimensions=len(activity.calendar_columns(["site"])))
        bundle = {"schema": 3, "kind": "encounter", "window_hours": 3,
                  "species": sorted(RECENT_SPECIES), "sites": ["site"],
                  "columns": activity.feature_columns(["site"]),
                  "models": [{"environment": constant, "calendar": calendar,
                              "history": None} for _ in RECENT_SPECIES],
                  "training_cutoff": "2026-12-01T00:00Z",
                  "config": {"sites": [self.site]},
                  "coverage": {"status": "assumed", "max_gap_hours": 48}}
        self.path.write_text(json.dumps(bundle))

    def test_window_timestamps_use_shared_format_across_midnight_and_dst(self):
        cases = [
            ("2026-12-18T17:00Z", 3,
             "🕒 18. Dec 26 18:00 CET – 🕒 18. Dec 26 21:00 CET"),
            ("2026-12-18T22:00Z", 3,
             "🕒 18. Dec 26 23:00 CET – 🕒 19. Dec 26 02:00 CET"),
            ("2026-03-29T00:00Z", 3,
             "🕒 29. Mar 26 01:00 CET – 🕒 29. Mar 26 05:00 CEST"),
            ("2026-10-25T00:00Z", 3,
             "🕒 25. Oct 26 02:00 CEST – 🕒 25. Oct 26 04:00 CET"),
        ]
        for stamp, hours, expected in cases:
            with self.subTest(stamp=stamp):
                self.assertEqual(
                    self.predictions.forecast_hour_label(pd.Timestamp(stamp), hours),
                    expected,
                )

    def test_quiet_camera_can_forecast_without_any_recent_records(self):
        from src.forecasting import weather

        self.write_model()
        with (patch.object(self.predictions.label_data, "load_rows", return_value=[]),
              patch.object(weather, "fetch_activity_weather",
                           return_value=pd.DataFrame()),
              patch.object(weather, "select_activity_weather",
                           return_value=np.zeros((29, len(weather.ACTIVITY_VARIABLES))))):
            result = self.predictions.forecast_next24(
                Path("labels/human_labels.csv"), self.path, "site", now=self.now)
        self.assertEqual(len(result.frame), 168)
        np.testing.assert_allclose(result.frame.encounter_probability, .2)
        self.assertTrue(result.frame.activity_index.between(0, 1).all())
        self.assertIn("model_name", result.frame)
        self.assertEqual(set(result.frame.model_name), {"Constant probability"})
        self.assertIsNone(result.latest_record)
        options = self.predictions.chart_options("fox", result)
        self.assertEqual(options["yAxis"]["max"], 100)
        self.assertEqual(options["yAxis"]["name"], "Encounter chance")
        self.assertEqual(options["xAxis"]["data"][0], "🕒 18. Dec 26 14:00 CET")

    def test_weather_failure_uses_calendar_not_recent_zero(self):
        from src.forecasting import weather

        self.write_model()
        with (patch.object(self.predictions.label_data, "load_rows", return_value=[]),
              patch.object(weather, "fetch_activity_weather",
                           side_effect=weather.WeatherUnavailable("network down")),
              self.assertLogs(level="WARNING")):
            result = self.predictions.forecast_next24(
                Path("labels/human_labels.csv"), self.path, "site", now=self.now)
        self.assertEqual(set(result.frame.method), {"calendar"})
        self.assertIn("model_name", result.frame)
        self.assertEqual(set(result.frame.model_name), {"Constant probability"})
        np.testing.assert_allclose(result.frame.encounter_probability, .2)
        self.assertIn("Weather unavailable", result.weather_status)
        self.assertEqual(result.weather_fallback, "calendar")
        self.assertFalse(result.history_used)
        self.assertTrue(result.coverage_assumed)

    def test_displayed_model_tracks_actual_history_and_environment_selection(self):
        from src.forecasting import activity, weather

        self.write_model()
        bundle = json.loads(self.path.read_text())
        dimensions = len(bundle["columns"])
        for model in bundle["models"]:
            model["environment"] = {
                "kind": "logistic", "dimensions": dimensions,
                "mean": [0.] * dimensions, "scale": [1.] * dimensions,
                "coef": [0.] * dimensions, "intercept": 0.,
            }
            model["history"] = {
                "kind": "boosted", "dimensions": dimensions + 6,
                "intercept": 0., "learning_rate": .1, "trees": [
                    {"left": [-1], "right": [-1], "feature": [-2],
                     "threshold": [-2.], "value": [1.]}],
            }
        self.path.write_text(json.dumps(bundle))
        active = [{"start": self.now - pd.Timedelta(days=10),
                   "end": self.now + pd.Timedelta(days=1), "status": "active"}]
        for intervals, method, name in (
            ([], "environment", "Logistic regression"),
            (active, "history", "Gradient-boosted trees"),
        ):
            with (
                self.subTest(method=method),
                patch.object(self.predictions.label_data, "load_rows", return_value=[]),
                patch.object(activity, "read_coverage", return_value={"site": intervals}),
                patch.object(weather, "fetch_activity_weather", return_value=pd.DataFrame()),
                patch.object(weather, "select_activity_weather",
                             return_value=np.zeros((29, len(weather.ACTIVITY_VARIABLES)))),
            ):
                result = self.predictions.forecast_next24(
                    Path("labels/human_labels.csv"), self.path, "site", now=self.now)
            self.assertEqual(set(result.frame.method), {method})
            self.assertIn("model_name", result.frame)
            self.assertEqual(set(result.frame.model_name), {name})
            self.assertEqual(result.history_used, method == "history")

    def test_confirmed_quiet_history_can_adjust_but_does_not_veto(self):
        from src.forecasting import activity, weather

        self.write_model()
        bundle = json.loads(self.path.read_text())
        for model in bundle["models"]:
            model["history"] = {"kind": "constant", "probability": .05,
                                "dimensions": len(bundle["columns"]) + 6}
        self.path.write_text(json.dumps(bundle))
        coverage = {"site": [{"start": self.now - pd.Timedelta(days=10),
                              "end": self.now + pd.Timedelta(days=1), "status": "active"}]}
        with (patch.object(self.predictions.label_data, "load_rows", return_value=[]),
              patch.object(activity, "read_coverage", return_value=coverage),
              patch.object(weather, "fetch_activity_weather", return_value=pd.DataFrame()),
              patch.object(weather, "select_activity_weather",
                           return_value=np.zeros((29, len(weather.ACTIVITY_VARIABLES))))):
            result = self.predictions.forecast_next24(
                Path("labels/human_labels.csv"), self.path, "site", now=self.now)
        self.assertEqual(set(result.frame.method), {"history"})
        np.testing.assert_allclose(result.frame.encounter_probability, .05)

    def test_observation_cache_refreshes_when_csv_changes(self):
        path = Path(self.temporary.name) / "observations.csv"
        pd.DataFrame([{"location_id": "site", "image_file": "one.jpg",
                       "class": "fox"}]).to_csv(path, index=False)
        first = self.predictions.forecast_input_rows(path)
        pd.DataFrame([{"location_id": "site", "image_file": "two.jpg",
                       "class": "roe deer"}]).to_csv(path, index=False)
        second = self.predictions.forecast_input_rows(path)
        self.assertEqual(first[0]["class"], "fox")
        self.assertEqual(second[0]["class"], "roe deer")

    def test_probability_summary_compares_cameras_on_same_scale(self):
        from web.gallery import RECENT_SPECIES

        def forecast(_csv, _model, location, **_kwargs):
            probability = .1 if location == "A" else .4
            frame = pd.DataFrame([{"species": species, "valid_time": self.now,
                                   "encounter_probability": probability,
                                   "activity_index": probability, "expected_count": np.nan}
                                  for species in RECENT_SPECIES])
            return self.predictions.ForecastResult(
                frame, self.now, None, self.now, "Europe/Berlin", True,
                window_hours=3)
        with patch.object(self.predictions, "forecast_next24", side_effect=forecast):
            result = self.predictions.best_location_forecast(
                Path("unused"), self.path, ["A", "B"], now=self.now)
        self.assertEqual(result.combined.location, "B")
        self.assertTrue(all(best.location == "B" for best in result.best_by_species.values()))

    def test_worse_held_out_results_are_visible_not_hidden(self):
        from src.forecasting import weather

        self.write_model()
        bundle = json.loads(self.path.read_text())
        bundle["evaluation"] = {"metrics": {"fox": {"test": {
            "deployed": {"brier": .12, "positive_windows": 12},
            "constant_baseline": {"brier": .1}}}}}
        self.path.write_text(json.dumps(bundle))
        with (patch.object(self.predictions.label_data, "load_rows", return_value=[]),
              patch.object(weather, "fetch_activity_weather", return_value=pd.DataFrame()),
              patch.object(weather, "select_activity_weather",
                           return_value=np.zeros((29, len(weather.ACTIVITY_VARIABLES))))):
            result = self.predictions.forecast_next24(
                Path("labels/human_labels.csv"), self.path, "site", now=self.now)
        fox = result.frame[result.frame.species == "fox"]
        self.assertIn("-20.0%", fox.evaluation_status.iloc[0])
        self.assertIn("12 positive", fox.evaluation_status.iloc[0])
        self.assertAlmostEqual(fox.evaluation_skill.iloc[0], -20.0)
        self.assertEqual(fox.evaluation_positive_windows.iloc[0], 12)


if __name__ == "__main__":
    unittest.main()
