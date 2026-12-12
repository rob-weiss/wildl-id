"""Causally available ICON Global forecasts for wildlife activity."""

import json
from functools import lru_cache
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

API_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
VARIABLES = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "cloud_cover",
    "wind_speed_10m",
    "pressure_msl",
)


class WeatherUnavailable(ValueError):
    pass


def parse_response(payload):
    hourly = payload.get("hourly") if isinstance(payload, dict) else None
    if not isinstance(hourly, dict) or not isinstance(hourly.get("time"), list):
        raise WeatherUnavailable("Weather response is missing hourly data")
    names = [f"{name}_previous_day{day}" for name in VARIABLES for day in (1, 2)]
    if any(not isinstance(hourly.get(name), list) for name in names):
        raise WeatherUnavailable("Weather response is missing forecast variables")
    if any(len(hourly[name]) != len(hourly["time"]) for name in names):
        raise WeatherUnavailable("Weather forecast arrays have inconsistent lengths")
    try:
        times = pd.to_datetime(hourly["time"], utc=True, errors="raise")
        frame = pd.DataFrame({name: hourly[name] for name in names}, index=times)
        frame = frame.astype(float)
    except (ValueError, TypeError) as error:
        raise WeatherUnavailable("Weather forecast contains invalid values") from error
    if times.has_duplicates or times.isna().any():
        raise WeatherUnavailable("Weather forecast has invalid timestamps")
    return frame


@lru_cache(maxsize=8)
def fetch_weather(start_date, end_date, cache_bucket=None):
    query = urlencode(
        {
            "latitude": 48.64,
            "longitude": 9.01,
            "models": "icon_global",
            "hourly": ",".join(
                f"{name}_previous_day{day}"
                for name in VARIABLES
                for day in (1, 2)
            ),
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "timezone": "UTC",
            "temperature_unit": "celsius",
            "wind_speed_unit": "kmh",
            "precipitation_unit": "mm",
        }
    )
    try:
        with urlopen(f"{API_URL}?{query}", timeout=30) as response:
            payload = json.load(response)
    except (OSError, URLError, ValueError) as error:
        raise WeatherUnavailable("Weather forecast could not be retrieved") from error
    return parse_response(payload)


def select_forecast(frame, origin):
    origin = pd.Timestamp(origin)
    if origin.tzinfo is None or origin != origin.floor("h"):
        raise WeatherUnavailable("Weather origin must be a timezone-aware hour")
    hours = pd.date_range(origin.tz_convert("UTC"), periods=24, freq="h")
    values = []
    for offset, hour in enumerate(hours):
        day = 1 if offset <= 20 else 2
        row = []
        for variable in VARIABLES:
            stamp = hour + pd.Timedelta(hours=1) if variable == "precipitation" else hour
            column = f"{variable}_previous_day{day}"
            if stamp not in frame.index or column not in frame.columns:
                raise WeatherUnavailable("Weather forecast is missing required hours")
            row.append(frame.at[stamp, column])
        values.append(row)
    result = np.asarray(values, dtype=float)
    if not np.isfinite(result).all():
        raise WeatherUnavailable("Weather forecast is missing required values")
    return result
