import unittest

import pandas as pd

from src.forecasting import astronomy


class ForecastAstronomyTests(unittest.TestCase):
    def test_moon_illumination_and_altitude_vary_with_time(self):
        new_moon = astronomy.features(
            pd.Timestamp("2026-03-19T01:00Z"), 1, 48.64, 9.01, "Europe/Berlin"
        )[0]
        full_moon = astronomy.features(
            pd.Timestamp("2026-04-02T02:00Z"), 1, 48.64, 9.01, "Europe/Berlin"
        )[0]
        self.assertLess(new_moon[6], 0.02)
        self.assertGreater(full_moon[6], 0.98)
        self.assertLess(new_moon[7], 0)
        self.assertGreater(full_moon[7], 0)


if __name__ == "__main__":
    unittest.main()
