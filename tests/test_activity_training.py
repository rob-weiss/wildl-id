import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.forecasting import train
from web.predictions import forecast_next24, read_model


class ActivityTrainingTests(unittest.TestCase):
    def test_short_camera_history_has_no_training_examples(self):
        hours = pd.DatetimeIndex([], tz="UTC")
        values, targets, origins = train.build_examples(
            hours,
            np.array([]),
            hours,
            {"latitude": 48.6, "longitude": 9.0, "local_timezone": "Europe/Berlin"},
        )
        self.assertEqual(values.shape, (0, 10))
        self.assertEqual(len(targets), 0)
        self.assertEqual(len(origins), 0)

    def test_corrected_labels_and_duplicate_detections_count_once(self):
        rows = [
            {
                "location_id": "site",
                "image_file": "one.jpg",
                "timestamp_exif": "2026-01-01 02:10:00",
                "class": "fox",
                "manual_label": "hare",
            },
            {
                "location_id": "site",
                "image_file": "one.jpg",
                "timestamp_exif": "2026-01-01 02:10:00",
                "class": "fox",
                "manual_label": "hare",
            },
            {
                "location_id": "site",
                "image_file": "two.jpg",
                "timestamp_exif": "2026-01-01 02:20:00",
                "class": "fox",
                "manual_label": "",
            },
        ]
        result = train.prepare_observations(rows, pd.Timestamp("2026-01-02", tz="UTC"))
        self.assertEqual(sorted(result.species.tolist()), ["fox", "hare"])
        self.assertEqual(
            result.timestamp.iloc[0], pd.Timestamp("2026-01-01 01:10", tz="UTC")
        )

    def test_examples_do_not_use_current_or_future_history(self):
        hours = pd.date_range("2026-01-01", periods=24 * 12, freq="h", tz="UTC")
        counts = np.zeros(len(hours))
        origin = hours[24 * 8]
        counts[24 * 8 - 1] = 100
        features, target, _ = train.build_examples(
            hours,
            counts,
            [origin],
            {"latitude": 48.6, "longitude": 9.0, "local_timezone": "Europe/Berlin"},
        )
        self.assertEqual(len(target), 24)
        self.assertEqual(features[0, 8], 0)
        self.assertEqual(features[0, 9], 0)

    def test_examples_include_lunar_and_issued_weather(self):
        hours = pd.date_range("2026-03-10", periods=24 * 12, freq="h", tz="UTC")
        origin = hours[24 * 8]
        supplied_weather = np.full((24, 6), 3.5)
        features, target, _ = train.build_examples(
            hours,
            np.zeros(len(hours)),
            [origin],
            {"latitude": 48.64, "longitude": 9.01, "local_timezone": "Europe/Berlin"},
            include_moon=True,
            weather_by_origin={origin: supplied_weather},
        )
        self.assertEqual(features.shape, (24, 18))
        self.assertEqual(len(target), 24)
        self.assertTrue(((features[:, 10] >= 0) & (features[:, 10] <= 1)).all())
        np.testing.assert_array_equal(features[:, 12:], supplied_weather)

    def test_split_excludes_targets_overlapping_validation(self):
        origins = pd.to_datetime(
            ["2026-01-01T00:00Z", "2026-01-02T00:00Z", "2026-01-03T00:00Z"]
        )
        training, validation = train.split_origins(
            origins, pd.Timestamp("2026-01-02T12:00Z")
        )
        self.assertEqual(training.tolist(), [True, False, False])
        self.assertEqual(validation.tolist(), [False, False, True])

    def test_validation_and_holdout_do_not_overlap(self):
        origins = pd.to_datetime(
            ["2026-01-01T00:00Z", "2026-02-01T00:00Z", "2026-03-01T00:00Z"]
        )
        training, validation, holdout = train.split_periods(
            origins, pd.Timestamp("2026-02-01T00:00Z"),
            pd.Timestamp("2026-03-01T00:00Z"),
        )
        self.assertEqual(training.tolist(), [True, False, False])
        self.assertEqual(validation.tolist(), [False, True, False])
        self.assertEqual(holdout.tolist(), [False, False, True])

    def test_feature_choice_uses_validation_error(self):
        targets = np.array([0, 0, 0, 4])
        variants = {
            "history": np.array([0.0, 0.0, 0.0, 0.0]),
            "moon_weather": np.array([1.0, 1.0, 1.0, 1.0]),
        }
        self.assertEqual(train.choose_variant(targets, variants), "moon_weather")

    def test_training_origins_cover_every_hour_of_day(self):
        origins = train.sample_origins(
            pd.Timestamp("2026-01-01", tz="UTC"),
            pd.Timestamp("2026-03-01", tz="UTC"),
        )
        self.assertEqual(set(origins.hour), set(range(24)))
        self.assertGreaterEqual(origins[0], pd.Timestamp("2026-01-08 01:00Z"))
        self.assertLessEqual(
            origins[-1] + pd.Timedelta(hours=24),
            pd.Timestamp("2026-03-01", tz="UTC"),
        )

    def test_model_roundtrip_matches_numeric_inference(self):
        rng = np.random.default_rng(42)
        values = rng.normal(size=(500, 10))
        counts = rng.poisson(np.exp(0.3 + values[:, 0] * 0.2))
        sites = np.ones((500, 1))
        model = train.fit_species(values, sites, counts)
        design = np.column_stack([(values - model["mean"]) / model["scale"], sites])
        predicted = np.exp(design @ model["coef"] + model["intercept"])
        self.assertTrue(np.isfinite(predicted).all())
        self.assertGreater(np.ptp(predicted), 0)

    def test_selects_mean_forecast_by_squared_error_not_median_error(self):
        metrics = train.evaluate_predictions(
            np.array([0, 0, 0, 4]),
            np.array([0, 0, 0, 0]),
            np.array([1, 1, 1, 1]),
        )
        self.assertGreater(metrics["poisson_mae"], metrics["baseline_mae"])
        self.assertLess(metrics["poisson_mse"], metrics["baseline_mse"])
        self.assertEqual(metrics["status"], "poisson")

    def test_site_without_validation_support_is_not_enabled(self):
        labels = np.repeat([0, 1], 400)
        targets = np.tile([0, 0, 0, 4], 200)
        baseline = np.zeros(800)
        prediction = np.ones(800)
        enabled, metrics = train.evaluate_sites(
            ["supported", "sparse"],
            labels,
            targets,
            baseline,
            prediction,
            [30, 2],
        )
        self.assertEqual(enabled, ["supported"])
        self.assertEqual(metrics["sparse"]["status"], "insufficient support")

    def test_training_saves_a_loadable_checkpoint_from_aware_examples(self):
        start = pd.Timestamp.now(tz="UTC").floor("D") - pd.Timedelta(days=100)
        rows = []
        for day in range(100):
            stamp = start + pd.Timedelta(days=day, hours=12)
            rows.append(
                {
                    "location_id": "Douglasien",
                    "image_file": f"{day}.jpg",
                    "timestamp_exif": stamp.isoformat(),
                    "class": "fox",
                    "manual_label": "",
                }
            )
        with TemporaryDirectory() as directory:
            output = Path(directory) / "model.json"
            labels = Path(directory) / "labels.csv"
            pd.DataFrame(rows).to_csv(labels, index=False)
            with (
                patch.object(train.label_data, "load_rows", return_value=rows),
                patch.object(train.weather, "fetch_weather", return_value=pd.DataFrame()),
                patch.object(train.weather, "select_forecast", return_value=np.zeros((24, 6))),
            ):
                train.train(Path("unused.csv"), output, validation_days=20)
                bundle = read_model(output)
                result = forecast_next24(
                    labels, output, "Douglasien", assume_continuous=True
                )
        self.assertEqual(bundle["schema"], 2)
        self.assertIn("fox", bundle["species"])
        self.assertIn("validation", bundle["evaluation"]["metrics"]["fox"])
        self.assertIn("holdout", bundle["evaluation"]["metrics"]["fox"])
        self.assertEqual(len(result.frame), 24 * len(bundle["species"]))
        self.assertTrue(np.isfinite(result.frame.expected_count).all())


if __name__ == "__main__":
    unittest.main()
