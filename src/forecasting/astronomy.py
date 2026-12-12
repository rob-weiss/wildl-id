"""Calendar, solar and lunar features shared by training and inference."""

from functools import lru_cache

import ephem
import numpy as np
import pandas as pd
from astral import Observer
from astral.sun import elevation, sun


@lru_cache(maxsize=8)
def features(start, periods, latitude, longitude, local_timezone):
    hours = pd.date_range(start, periods=periods, freq="h")
    local = hours.tz_convert(local_timezone)
    observer = Observer(latitude, longitude)
    lunar_observer = ephem.Observer()
    lunar_observer.lat = str(latitude)
    lunar_observer.lon = str(longitude)
    moon = ephem.Moon()
    daylight = {}
    rows = []
    for stamp, clock in zip(hours, local):
        if clock.date() not in daylight:
            solar = sun(observer, date=clock.date(), tzinfo=local_timezone)
            daylight[clock.date()] = (
                solar["sunset"] - solar["sunrise"]
            ).total_seconds() / 3600
        lunar_observer.date = stamp.tz_convert("UTC").tz_localize(None).to_pydatetime()
        moon.compute(lunar_observer)
        rows.append(
            [
                np.sin(2 * np.pi * clock.hour / 24),
                np.cos(2 * np.pi * clock.hour / 24),
                np.sin(2 * np.pi * (clock.day_of_year - 1) / 365.25),
                np.cos(2 * np.pi * (clock.day_of_year - 1) / 365.25),
                elevation(observer, stamp.to_pydatetime()),
                daylight[clock.date()],
                moon.phase / 100,
                np.degrees(float(moon.alt)),
            ]
        )
    return np.asarray(rows, dtype=float)
