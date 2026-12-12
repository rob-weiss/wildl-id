import unittest

import numpy as np
import pandas as pd

from src.forecasting import weather


class ForecastWeatherTests(unittest.TestCase):
    def setUp(self):
        self.origin = pd.Timestamp("2026-01-02T00:00Z")
        hours = pd.date_range(self.origin, periods=25, freq="h")
        self.frame = pd.DataFrame(index=hours)
        for variable in weather.VARIABLES:
            self.frame[f"{variable}_previous_day1"] = np.arange(25, dtype=float)
            self.frame[f"{variable}_previous_day2"] = 100 + np.arange(25, dtype=float)

    def test_selects_only_runs_available_before_origin(self):
        result = weather.select_forecast(self.frame, self.origin)
        self.assertEqual(result.shape, (24, len(weather.VARIABLES)))
        self.assertEqual(result[20, 0], 20)
        self.assertEqual(result[21, 0], 121)

    def test_precipitation_uses_end_of_hour(self):
        result = weather.select_forecast(self.frame, self.origin)
        rain_column = weather.VARIABLES.index("precipitation")
        self.assertEqual(result[0, rain_column], 1)
        self.assertEqual(result[23, rain_column], 124)

    def test_forecast_includes_sea_level_pressure(self):
        self.frame["pressure_msl_previous_day1"] = 1013.0
        self.frame["pressure_msl_previous_day2"] = 1014.0
        result = weather.select_forecast(self.frame, self.origin)
        np.testing.assert_array_equal(result[:21, -1], np.full(21, 1013.0))
        np.testing.assert_array_equal(result[21:, -1], np.full(3, 1014.0))

    def test_missing_forecast_is_reported(self):
        self.frame.iloc[0, 0] = np.nan
        with self.assertRaisesRegex(weather.WeatherUnavailable, "missing"):
            weather.select_forecast(self.frame, self.origin)

    def test_api_response_requires_matching_values(self):
        with self.assertRaisesRegex(weather.WeatherUnavailable, "missing"):
            weather.parse_response({"hourly": {"time": ["2026-01-01T00:00"]}})

    def test_non_object_api_response_reports_weather_unavailable(self):
        with self.assertRaises(weather.WeatherUnavailable):
            weather.parse_response([])


if __name__ == "__main__":
    unittest.main()
