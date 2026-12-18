"""Coverage-aware encounter features and portable, non-executable model inference."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from src.forecasting import astronomy, weather

WINDOW_HOURS = 3
MAX_GAP_HOURS = 48
CALENDAR_COLUMNS = (
    "hour_sin", "hour_cos", "year_sin", "year_cos", "solar_elevation",
    "daylight_hours", "moon_illumination", "moon_altitude",
    "hour2_sin", "hour2_cos", "hour3_sin", "hour3_cos",
    "year2_sin", "year2_cos", "moon_above_horizon", "moonlight",
)
WEATHER_COLUMNS = weather.ACTIVITY_VARIABLES + (
    "wind_sin", "wind_cos", "temperature_squared", "humidity_squared",
    "temperature_humidity", "moonlight_clear", "temperature_change_3h",
    "pressure_change_3h", "rain_next_3h",
)
HISTORY_COLUMNS = ("rate_24h", "rate_72h", "rate_168h",
                   "coverage_24h", "coverage_72h", "coverage_168h")


def calendar_columns(sites: list[str]) -> list[str]:
    return [*CALENDAR_COLUMNS, *(f"site:{site}" for site in sites)]


def feature_columns(sites: list[str]) -> list[str]:
    return [*CALENDAR_COLUMNS, *WEATHER_COLUMNS,
            *(f"site:{site}" for site in sites)]


def read_coverage(path: Path) -> dict[str, list[dict]]:
    if not path.exists():
        return {}
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"location_id", "start", "end", "status"}.issubset(frame.columns):
        raise ValueError("Coverage CSV requires location_id,start,end,status")
    result: dict[str, list[dict]] = {}
    for row in frame.to_dict("records"):
        start, end = pd.Timestamp(row["start"]), pd.Timestamp(row["end"])
        if (not row["location_id"] or start.tzinfo is None or end.tzinfo is None
                or pd.isna(start) or pd.isna(end) or start >= end
                or row["status"] not in {"active", "offline"}):
            raise ValueError("Invalid coverage interval")
        result.setdefault(row["location_id"], []).append(
            {"start": start.tz_convert("UTC"), "end": end.tz_convert("UTC"),
             "status": row["status"]})
    for intervals in result.values():
        intervals.sort(key=lambda row: row["start"])
        if any(a["end"] > b["start"] for a, b in zip(intervals, intervals[1:])):
            raise ValueError("Overlapping coverage intervals")
    return result


def coverage_mask(hours: pd.DatetimeIndex, captures, intervals: list[dict],
                  max_gap_hours: int = MAX_GAP_HOURS) -> np.ndarray:
    mask = np.zeros(len(hours), dtype=bool)
    if intervals:
        for interval in intervals:
            selected = (hours >= interval["start"]) & (
                hours + pd.Timedelta(hours=1) <= interval["end"])
            mask[selected] = interval["status"] == "active"
        return mask
    stamps = pd.DatetimeIndex(captures).drop_duplicates().sort_values()
    if hours.empty or stamps.empty:
        return mask
    margin = pd.Timedelta(hours=max_gap_hours)
    stamps = stamps[(stamps >= hours[0] - margin) & (stamps <= hours[-1] + margin)]
    for start, end in zip(stamps, stamps[1:]):
        if end - start <= pd.Timedelta(hours=max_gap_hours):
            mask |= (hours >= start.floor("h")) & (hours <= end.floor("h"))
    return mask


def history_features(counts: np.ndarray, covered: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=float)
    covered = np.asarray(covered, dtype=bool)
    if counts.shape != covered.shape or counts.ndim != 1:
        raise ValueError("History counts and coverage must be matching vectors")
    # One ingestion-delay hour plus the target hour never enter recent history.
    eligible = pd.Series(covered.astype(float)).shift(2)
    observed = pd.Series(np.where(covered, counts, 0.)).shift(2)
    rates, fractions = [], []
    for length in (24, 72, 168):
        exposure = eligible.rolling(length, min_periods=1).sum()
        total = observed.rolling(length, min_periods=1).sum()
        sufficient = exposure >= max(6, length // 4)
        rates.append((total / exposure.where(sufficient)).to_numpy())
        fractions.append((exposure / length).where(sufficient).to_numpy())
    return np.column_stack([*rates, *fractions])


def calendar_features(hours: pd.DatetimeIndex, site: dict,
                      sites: list[str]) -> np.ndarray:
    if hours.empty:
        return np.empty((0, len(calendar_columns(sites))))
    full = pd.date_range(hours.min(), hours.max(), freq="h")
    celestial = astronomy.features(full[0], len(full), site["latitude"],
                                   site["longitude"], site["local_timezone"])
    celestial = celestial[full.get_indexer(hours)]
    local = hours.tz_convert(site["local_timezone"])
    hour = 2 * np.pi * local.hour.to_numpy() / 24
    year = 2 * np.pi * (local.dayofyear.to_numpy() - 1) / 365.25
    moonlight = celestial[:, 6] * np.maximum(0, np.sin(np.radians(celestial[:, 7])))
    moonlight *= celestial[:, 4] < 0
    extra = np.column_stack([np.sin(2 * hour), np.cos(2 * hour),
                             np.sin(3 * hour), np.cos(3 * hour),
                             np.sin(2 * year), np.cos(2 * year),
                             celestial[:, 7] > 0, moonlight])
    encoded = np.tile([float(site["location_id"] == name) for name in sites],
                      (len(hours), 1))
    return np.column_stack([celestial, extra, encoded])


def environmental_features(calendar: np.ndarray, values: np.ndarray,
                           previous: np.ndarray | None = None) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.shape != (len(calendar), len(weather.ACTIVITY_VARIABLES)):
        raise ValueError("Invalid environmental feature dimensions")
    if previous is None:
        previous = np.vstack([values[:3], values[:-3]]) if len(values) >= 3 else values
    if previous.shape != values.shape:
        raise ValueError("Invalid prior weather dimensions")
    temperature = values[:, weather.ACTIVITY_VARIABLES.index("temperature_2m")]
    humidity = values[:, weather.ACTIVITY_VARIABLES.index("relative_humidity_2m")]
    wind = np.radians(values[:, weather.ACTIVITY_VARIABLES.index("wind_direction_10m")])
    cloud = values[:, weather.ACTIVITY_VARIABLES.index("cloud_cover")]
    rain = values[:, weather.ACTIVITY_VARIABLES.index("precipitation")]
    rain3 = np.convolve(np.append(rain, [rain[-1], rain[-1]]),
                        np.ones(3), mode="valid") if len(rain) else rain
    extras = np.column_stack([
        np.sin(wind), np.cos(wind), temperature ** 2, humidity ** 2,
        temperature * humidity, calendar[:, 15] * (1 - cloud / 100),
        temperature - previous[:, weather.ACTIVITY_VARIABLES.index("temperature_2m")],
        values[:, weather.ACTIVITY_VARIABLES.index("pressure_msl")]
        - previous[:, weather.ACTIVITY_VARIABLES.index("pressure_msl")], rain3])
    return np.column_stack([calendar[:, :len(CALENDAR_COLUMNS)], values, extras,
                            calendar[:, len(CALENDAR_COLUMNS):]])


def validate_model(model: dict, dimensions: int) -> None:
    if model["dimensions"] != dimensions:
        raise ValueError("Invalid model dimensions")
    kind = model["kind"]
    if kind == "constant":
        probability = model["probability"]
        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Invalid constant probability")
    elif kind == "logistic":
        for name in ("mean", "scale", "coef"):
            vector = np.asarray(model[name], dtype=float)
            if vector.shape != (dimensions,) or not np.isfinite(vector).all():
                raise ValueError("Invalid logistic parameters")
        if (np.asarray(model["scale"]) <= 0).any() or not np.isfinite(model["intercept"]):
            raise ValueError("Invalid logistic scale or intercept")
    elif kind == "boosted":
        if (not np.isfinite(model["intercept"])
                or not 0 < model["learning_rate"] <= 1
                or not 1 <= len(model["trees"]) <= 256):
            raise ValueError("Invalid boosted model")
        for tree in model["trees"]:
            arrays = {key: np.asarray(tree[key]) for key in
                      ("left", "right", "feature", "threshold", "value")}
            n = len(arrays["left"])
            if not 1 <= n <= 1024 or any(
                    array.shape != (n,) or not np.isfinite(array).all()
                    for array in arrays.values()):
                raise ValueError("Invalid tree arrays")
            for key in ("left", "right", "feature"):
                if arrays[key].dtype.kind not in "iu":
                    raise ValueError("Non-integer tree indices")
            for i in range(n):
                left, right, feature = (int(arrays[key][i])
                                        for key in ("left", "right", "feature"))
                if left == right == -1:
                    continue
                if not (i < left < n and i < right < n and 0 <= feature < dimensions):
                    raise ValueError("Invalid tree topology")
    else:
        raise ValueError("Unsupported encounter model")
    calibration = np.asarray(model.get("calibration", [1., 0.]), dtype=float)
    if calibration.shape != (2,) or not np.isfinite(calibration).all():
        raise ValueError("Invalid probability calibration")


def predict(model: dict, values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if (values.ndim != 2 or values.shape[1] != model["dimensions"]
            or not np.isfinite(values).all()):
        raise ValueError("Invalid prediction features")
    kind = model["kind"]
    if kind == "constant":
        probabilities = np.full(len(values), model["probability"], dtype=float)
        logits = np.log(np.clip(probabilities, 1e-12, 1 - 1e-12) /
                        np.clip(1 - probabilities, 1e-12, 1))
    elif kind == "logistic":
        logits = ((values - np.asarray(model["mean"])) / np.asarray(model["scale"])
                  @ np.asarray(model["coef"]) + model["intercept"])
    elif kind == "boosted":
        logits = np.full(len(values), model["intercept"], dtype=float)
        # sklearn tree prediction compares float32 inputs against float64 thresholds.
        tree_values = values.astype(np.float32)
        rows = np.arange(len(values))
        for tree in model["trees"]:
            left = np.asarray(tree["left"])
            right = np.asarray(tree["right"])
            features = np.asarray(tree["feature"])
            thresholds = np.asarray(tree["threshold"])
            nodes = np.zeros(len(values), dtype=int)
            for _ in range(len(left)):
                active = left[nodes] != -1
                if not active.any():
                    break
                current = nodes[active]
                take_left = tree_values[rows[active], features[current]] <= thresholds[current]
                nodes[active] = np.where(take_left, left[current], right[current])
            else:
                raise ValueError("Encounter tree did not terminate")
            logits += model["learning_rate"] * np.asarray(tree["value"])[nodes]
    else:
        raise ValueError("Unsupported encounter model")
    slope, intercept = model.get("calibration", [1., 0.])
    result = expit(slope * logits + intercept)
    if not np.isfinite(result).all():
        raise ValueError("Invalid encounter probabilities")
    return result
