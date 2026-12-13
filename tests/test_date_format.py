import unittest
from datetime import date, datetime, timezone

from src.labelling.label_data import format_date, format_datetime


class DateFormatTests(unittest.TestCase):
    def test_formats_dates_without_leading_zero(self):
        self.assertEqual(format_date(date(2026, 11, 2)), "2. Nov 26")

    def test_formats_datetime_with_clock_emoji(self):
        self.assertEqual(
            format_datetime(datetime(2026, 11, 2, 20, 10)),
            "🕒 2. Nov 26 20:10",
        )

    def test_aware_times_use_berlin_with_daylight_saving(self):
        examples = (
            (datetime(2026, 1, 1, 23, 30, tzinfo=timezone.utc), "🕒 2. Jan 26 00:30"),
            (datetime(2026, 7, 1, 23, 30, tzinfo=timezone.utc), "🕒 2. Jul 26 01:30"),
            (datetime(2026, 3, 29, 0, 30, tzinfo=timezone.utc), "🕒 29. Mar 26 01:30"),
            (datetime(2026, 3, 29, 1, 30, tzinfo=timezone.utc), "🕒 29. Mar 26 03:30"),
            (datetime(2026, 10, 25, 0, 30, tzinfo=timezone.utc), "🕒 25. Oct 26 02:30"),
            (datetime(2026, 10, 25, 1, 30, tzinfo=timezone.utc), "🕒 25. Oct 26 02:30"),
        )
        for value, expected in examples:
            with self.subTest(value=value):
                self.assertEqual(format_datetime(value), expected)


if __name__ == "__main__":
    unittest.main()
