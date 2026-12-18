"""Read-only wildlife activity forecasts and display."""

import json
import logging
import os
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from datetime import timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from src.forecasting import activity, astronomy, weather
from src.labelling import label_data
from src.labelling.species import species_emoji
from src.visits import group_visits
from web import camera_map
from web.gallery import RECENT_SPECIES, row_label

MODEL_COLUMNS = (
    "horizon",
    "hour_sin",
    "hour_cos",
    "year_sin",
    "year_cos",
    "solar_elevation",
    "daylight_hours",
)
MOON_FEATURES = ("moon_illumination", "moon_altitude")
ENVIRONMENT_FEATURES = MOON_FEATURES + weather.VARIABLES
DEFAULT_MODEL = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "activity_forecast"
    / "poisson"
    / "metadata.json"
)
ENCOUNTER_MODEL = DEFAULT_MODEL.parent.parent / "encounter" / "metadata.json"
MODEL_NAMES = {
    "boosted": "Gradient-boosted trees",
    "logistic": "Logistic regression",
    "constant": "Constant probability",
    "poisson": "Poisson regression",
    "baseline": "Seven-day same-hour average (fallback)",
    "recent-history": "Seven-day same-hour average",
}


class ForecastUnavailable(ValueError):
    pass


@dataclass(frozen=True)
class ForecastResult:
    frame: pd.DataFrame
    origin: pd.Timestamp
    latest_record: pd.Timestamp | None
    training_cutoff: pd.Timestamp | None
    local_timezone: str
    assumed_gap: bool
    weather_status: str | None = None
    window_hours: int = 1
    history_status: str | None = None


@dataclass(frozen=True)
class SpeciesLocation:
    location: str
    peak_time: pd.Timestamp
    activity_index: float


@dataclass(frozen=True)
class CombinedLocation:
    location: str
    peak_time: pd.Timestamp


@dataclass(frozen=True)
class BestLocationResult:
    best_by_species: dict[str, SpeciesLocation | None]
    unavailable: tuple[str, ...]
    weather_unavailable: bool
    combined: CombinedLocation | None = None


def configured_model_path() -> Path:
    default = ENCOUNTER_MODEL if ENCOUNTER_MODEL.exists() else DEFAULT_MODEL
    return Path(os.environ.get("WILDL_ID_FORECAST_MODEL", str(default)))


def most_recent_camera(csv_path: Path, locations, now=None):
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    options = set(locations)
    history_end = now.floor("h")
    history_start = history_end - pd.Timedelta(hours=168)
    first_records, latest_records = {}, {}
    for row in label_data.load_rows(csv_path):
        location = unicodedata.normalize("NFC", row.get("location_id", "").strip())
        taken = label_data.exif_datetime(row)
        if location not in options or taken is None or taken > now:
            continue
        if location not in first_records or taken < first_records[location]:
            first_records[location] = taken
        if history_start <= taken < history_end and (
            location not in latest_records or taken > latest_records[location]
        ):
            latest_records[location] = taken
    eligible = {
        location: latest
        for location, latest in latest_records.items()
        if pd.Timestamp(first_records[location]).floor("h") + pd.Timedelta(hours=1)
        <= history_start
    }
    return max(eligible, key=eligible.get) if eligible else None


def recent_history_config() -> dict:
    try:
        cameras = camera_map.read_camera_locations(camera_map.DEFAULT_LOCATIONS)
        if not cameras:
            raise ValueError("No cameras configured")
        return {
            "baseline_only": True,
            "species": sorted(RECENT_SPECIES),
            "sites": [camera.location_id for camera in cameras],
            "models": [None] * len(RECENT_SPECIES),
            "references": {},
            "config": {
                "sites": [
                    {
                        "location_id": camera.location_id,
                        "local_timezone": camera_map.LOCAL_TIMEZONE,
                        "timestamp_timezone": "UTC+01:00",
                        "ingestion_delay_hours": 1,
                    }
                    for camera in cameras
                ]
            },
        }
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ForecastUnavailable("Camera locations unavailable") from error


def read_model(path: Path) -> dict:
    try:
        bundle = json.loads(Path(path).read_text(encoding="utf-8"))
        if bundle.get("schema") == 3:
            validate_encounter_bundle(bundle)
            return bundle
        if (
            bundle["schema"] not in (1, 2)
            or bundle["kind"] != "poisson"
            or (
                bundle["schema"] == 1
                and (bundle.get("include_weather") or bundle.get("include_moon"))
            )
            or tuple(bundle["columns"]) != MODEL_COLUMNS
        ):
            raise ValueError("Unsupported fitted model")
        species, sites = bundle["species"], bundle["sites"]
        if (
            not RECENT_SPECIES.issubset(species)
            or len(set(species)) != len(species)
            or len(set(sites)) != len(sites)
            or not sites
            or len(bundle["models"]) != len(species)
        ):
            raise ValueError("Invalid model species or sites")
        for model in bundle["models"]:
            if model is not None:
                extra = model.get("features", []) if bundle["schema"] == 2 else []
                if (
                    not isinstance(extra, list)
                    or extra != [feature for feature in ENVIRONMENT_FEATURES if feature in extra]
                    or (any(name in extra for name in MOON_FEATURES) and
                        not all(name in extra for name in MOON_FEATURES))
                    or (any(name in extra for name in weather.VARIABLES) and
                        not all(name in extra for name in weather.VARIABLES))
                ):
                    raise ValueError("Invalid environmental features")
                dimensions = 10 + len(extra)
                for name, length in (
                    ("mean", dimensions),
                    ("scale", dimensions),
                    ("coef", dimensions + len(sites)),
                ):
                    values = np.asarray(model[name], dtype=float)
                    if values.shape != (length,) or not np.isfinite(values).all():
                        raise ValueError("Invalid model dimensions")
                if (np.asarray(model["scale"]) <= 0).any() or not np.isfinite(
                    model["intercept"]
                ):
                    raise ValueError("Invalid model parameters")
                if "enabled_sites" in model and (
                    not isinstance(model["enabled_sites"], list)
                    or not set(model["enabled_sites"]).issubset(sites)
                ):
                    raise ValueError("Invalid model site support")
        for site in bundle["config"]["sites"]:
            ZoneInfo(site["local_timezone"])
            if (
                not -90 <= site["latitude"] <= 90
                or not -180 <= site["longitude"] <= 180
            ):
                raise ValueError("Invalid site coordinates")
            if (
                type(site["ingestion_delay_hours"]) is not int
                or site["ingestion_delay_hours"] < 0
            ):
                raise ValueError("Invalid ingestion delay")
        cutoff = pd.Timestamp(bundle["training_cutoff"])
        if pd.isna(cutoff) or cutoff.tzinfo is None:
            raise ValueError("Invalid training cutoff")
        for values in bundle["references"].values():
            values = np.asarray(values, dtype=float)
            if (
                values.shape != (len(species),)
                or not np.isfinite(values).all()
                or (values < 0).any()
            ):
                raise ValueError("Invalid model reference")
        return bundle
    except FileNotFoundError as error:
        if Path(path) == DEFAULT_MODEL and "WILDL_ID_FORECAST_MODEL" not in os.environ:
            return recent_history_config()
        raise ForecastUnavailable(
            "Trained Poisson model unavailable or incompatible"
        ) from error
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ForecastUnavailable(
            "Trained activity model unavailable or incompatible"
        ) from error


def validate_encounter_bundle(bundle: dict) -> None:
    species, sites = bundle["species"], bundle["sites"]
    if (bundle["kind"] != "encounter" or bundle["window_hours"] != 3
            or not RECENT_SPECIES.issubset(species) or len(set(species)) != len(species)
            or not sites or len(set(sites)) != len(sites)
            or bundle["columns"] != activity.feature_columns(sites)
            or len(bundle["models"]) != len(species)):
        raise ValueError("Invalid encounter bundle")
    for models in bundle["models"]:
        if models["calendar"] is None:
            raise ValueError("Calendar fallback is required")
        for role, dimensions in (
            ("calendar", len(activity.calendar_columns(sites))),
            ("environment", len(bundle["columns"])),
            ("history", len(bundle["columns"]) + len(activity.HISTORY_COLUMNS)),
        ):
            if models[role] is not None:
                activity.validate_model(models[role], dimensions)
    config = bundle["config"]["sites"]
    if [site["location_id"] for site in config] != sites:
        raise ValueError("Invalid encounter sites")
    for site in config:
        ZoneInfo(site["local_timezone"])
        if (not -90 <= site["latitude"] <= 90 or not -180 <= site["longitude"] <= 180
                or site["ingestion_delay_hours"] != 1):
            raise ValueError("Invalid encounter site configuration")
    cutoff = pd.Timestamp(bundle["training_cutoff"])
    if pd.isna(cutoff) or cutoff.tzinfo is None:
        raise ValueError("Invalid encounter cutoff")
    if (bundle["coverage"]["status"] not in {"assumed", "explicit"}
            or bundle["coverage"]["max_gap_hours"] != activity.MAX_GAP_HOURS):
        raise ValueError("Invalid coverage policy")


@lru_cache(maxsize=4)
def _forecast_input_rows(csv_path: Path, signatures: tuple) -> tuple[dict, ...]:
    return tuple(label_data.load_rows(csv_path))


def forecast_input_rows(csv_path: Path) -> tuple[dict, ...]:
    paths = [Path(csv_path)]
    if Path(csv_path).name == "human_labels.csv":
        repo = Path(csv_path).parent.parent
        paths.extend([repo / "labels/image_metadata.csv",
                      label_data.predictions_path(repo), repo / "labels/deleted_images.csv"])
    signatures = []
    for path in paths:
        try:
            stat = path.stat()
            signatures.append((str(path), stat.st_mtime_ns, stat.st_size))
        except FileNotFoundError:
            signatures.append((str(path), None, None))
    return _forecast_input_rows(Path(csv_path), tuple(signatures))


def forecast_next24(
    csv_path: Path,
    model_path: Path,
    location_id: str,
    assume_continuous: bool = False,
    now=None,
) -> ForecastResult:
    bundle = read_model(model_path)
    now = (
        pd.Timestamp.now(tz="UTC")
        if now is None
        else pd.Timestamp(now).tz_convert("UTC")
    )
    origin = now.floor("h") + pd.Timedelta(hours=1)
    if bundle.get("kind") == "encounter":
        return encounter_forecast(csv_path, bundle, location_id, now)
    baseline_only = bundle.get("baseline_only", False)
    cutoff = (
        None
        if baseline_only
        else pd.Timestamp(bundle["training_cutoff"]).tz_convert("UTC")
    )
    if cutoff is not None and cutoff > origin:
        raise ForecastUnavailable("Model uses observations after the forecast origin")
    site = next(
        (
            site
            for site in bundle["config"]["sites"]
            if site["location_id"] == location_id
        ),
        None,
    )
    if site is None:
        raise ForecastUnavailable("Camera is not configured in the trained model")
    history_end = origin - pd.Timedelta(hours=site["ingestion_delay_hours"])
    if history_end > now.floor("h"):
        raise ForecastUnavailable(
            "Recent observation coverage includes an unfinished hour"
        )
    try:
        data = (
            pd.DataFrame(label_data.load_rows(csv_path))
            if Path(csv_path).name == "human_labels.csv"
            else pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        )
        if not {"location_id", "image_file", "class"}.issubset(data.columns):
            raise ValueError("Missing label columns")
        data["location_id"] = data.location_id.map(
            lambda value: unicodedata.normalize("NFC", value.strip())
        )
        data = data.loc[data.location_id == location_id].copy()
        clock = (
            timezone(timedelta(hours=1))
            if site["timestamp_timezone"] == "UTC+01:00"
            else ZoneInfo(site["timestamp_timezone"])
        )
        records = []
        for row in data.to_dict("records"):
            raw = row.get("timestamp_exif", "").strip()
            stamp = pd.Timestamp(raw)
            if pd.isna(stamp) or not row["image_file"].strip():
                raise ValueError("Missing capture time or image identity")
            if stamp.tzinfo is None:
                stamp = stamp.tz_localize(clock, ambiguous="raise", nonexistent="raise")
            stamp = stamp.tz_convert("UTC")
            if stamp <= now:
                records.append(
                    {
                        "timestamp": stamp,
                        "image_file": unicodedata.normalize(
                            "NFC", row["image_file"].strip()
                        ),
                        "species": row_label(row),
                    }
                )
        observations = pd.DataFrame(records)
        if observations.empty:
            raise ValueError("No camera observations")
        if (observations.groupby("image_file").timestamp.nunique() > 1).any():
            raise ValueError("Conflicting image timestamps")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ForecastUnavailable(
            "Camera observations are missing or invalid"
        ) from error
    latest = observations.timestamp.max()
    hours = pd.date_range(history_end - pd.Timedelta(hours=168), periods=168, freq="h")
    if observations.timestamp.min().floor("h") + pd.Timedelta(hours=1) > hours[0]:
        raise ForecastUnavailable(
            "Seven days of camera observation coverage are unavailable"
        )
    assumed_gap = latest.floor("h") < history_end - pd.Timedelta(hours=1)
    if latest < hours[0] or (
        baseline_only
        and not (
            (observations.timestamp >= hours[0])
            & (observations.timestamp < history_end)
        ).any()
    ):
        raise ForecastUnavailable("No recent camera records in the past seven days")
    if assumed_gap and not (assume_continuous or baseline_only):
        raise ForecastUnavailable("Recent observation coverage is incomplete")
    observations["hour"] = observations.timestamp.dt.floor("h")
    unique = observations.drop_duplicates(["image_file", "species"])
    historical_peaks = (
        unique.loc[unique.hour < now.floor("h")]
        .groupby(["species", "hour"])
        .size()
        .groupby("species")
        .max()
    )
    index = pd.MultiIndex.from_product(
        [hours, bundle["species"]], names=["hour", "species"]
    )
    counts = (
        unique.groupby(["hour", "species"])
        .size()
        .reindex(index, fill_value=0)
        .unstack()
        .reindex(columns=bundle["species"])
    )
    past = counts.to_numpy(dtype=float)
    future_hours = pd.date_range(origin, periods=24, freq="h")
    local_future = future_hours.tz_convert(site["local_timezone"])
    local_past = hours.tz_convert(site["local_timezone"])
    feature_matrix = None
    lunar = None
    if not baseline_only:
        celestial = astronomy.features(
            origin, 24, site["latitude"], site["longitude"], site["local_timezone"]
        )
        feature_matrix = np.column_stack([np.arange(1, 25), celestial[:, :6]])
        lunar = celestial[:, 6:]
    weather_values = None
    weather_status = None
    needs_weather = any(
        model is not None
        and location_id in model.get("enabled_sites", bundle["sites"])
        and any(name in model.get("features", []) for name in weather.VARIABLES)
        for model in bundle["models"]
    )
    if needs_weather:
        try:
            snapshot = weather.fetch_weather(
                origin.date(), (origin + pd.Timedelta(hours=24)).date(),
                int(now.timestamp()) // 900,
            )
            weather_values = weather.select_forecast(snapshot, origin)
        except weather.WeatherUnavailable as error:
            logging.warning("Weather forecast unavailable: %s", error)
            weather_status = "Weather unavailable; affected species use recent history"
    encoded_site = np.tile(
        [float(location_id == name) for name in bundle["sites"]], (24, 1)
    )
    rows = []
    for species in sorted(RECENT_SPECIES):
        species_index = bundle["species"].index(species)
        baseline = np.array(
            [
                past[local_past.hour == stamp.hour, species_index].mean()
                if (local_past.hour == stamp.hour).any()
                else past[:, species_index].mean()
                for stamp in local_future
            ]
        )
        model = bundle["models"][species_index]
        means = baseline
        method = "recent-history" if baseline_only else (
            "baseline"
            if model is None
            or location_id not in bundle["sites"]
            or location_id not in model.get("enabled_sites", bundle["sites"])
            else "poisson"
        )
        extra = model.get("features", []) if model is not None else []
        if method == "poisson" and any(name in extra for name in weather.VARIABLES):
            if weather_values is None:
                method = "baseline"
        if method == "poisson":
            columns = [
                feature_matrix,
                baseline,
                np.full(24, past[-24:, species_index].mean()),
                np.full(24, past[:, species_index].mean()),
            ]
            if any(name in extra for name in MOON_FEATURES):
                columns.append(lunar)
            if any(name in extra for name in weather.VARIABLES):
                columns.append(weather_values)
            values = np.column_stack(columns)
            design = np.column_stack(
                [
                    (values - np.asarray(model["mean"])) / np.asarray(model["scale"]),
                    encoded_site,
                ]
            )
            means = np.exp(design @ np.asarray(model["coef"]) + model["intercept"])
        if not np.isfinite(means).all():
            raise ForecastUnavailable("Model produced invalid activity values")
        environment = []
        if method == "poisson":
            if any(name in extra for name in MOON_FEATURES):
                environment.append("moon")
            if any(name in extra for name in weather.VARIABLES):
                environment.append("weather")
        reference = float(historical_peaks.get(species, 0))
        for stamp, value in zip(future_hours, means):
            rows.append(
                {
                    "species": species,
                    "valid_time": stamp,
                    "expected_count": value,
                    "activity_index": value / reference if reference > 0 else np.nan,
                    "above_peak": bool(reference > 0 and value > reference),
                    "method": method,
                    "environment": ", ".join(environment),
                }
            )
    return ForecastResult(
        pd.DataFrame(rows), origin, latest, cutoff, site["local_timezone"], assumed_gap,
        weather_status,
    )


def encounter_forecast(csv_path: Path, bundle: dict, location_id: str,
                       now: pd.Timestamp) -> ForecastResult:
    origin = now.floor("h") + pd.Timedelta(hours=1)
    cutoff = pd.Timestamp(bundle["training_cutoff"]).tz_convert("UTC")
    if cutoff > origin:
        raise ForecastUnavailable("Model uses observations after the forecast origin")
    site = next((site for site in bundle["config"]["sites"]
                 if site["location_id"] == location_id), None)
    if site is None:
        raise ForecastUnavailable("Camera is not configured in the trained model")
    try:
        rows = []
        captures = []
        for row in forecast_input_rows(csv_path):
            if unicodedata.normalize("NFC", row.get("location_id", "").strip()) != location_id:
                continue
            stamp = label_data.exif_datetime(row)
            if stamp is None or not row.get("image_file"):
                raise ValueError("Missing capture time or image identity")
            stamp = pd.Timestamp(stamp).tz_convert("UTC")
            if stamp <= now:
                rows.append(dict(row))
                captures.append(stamp)
        history_hours = pd.date_range(origin - pd.Timedelta(hours=170), periods=171, freq="h")
        intervals = activity.read_coverage(Path(csv_path).parent / "observation_coverage.csv")
        covered = activity.coverage_mask(history_hours, captures,
                                         intervals.get(location_id, []))
        visits = group_visits(rows).visits
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ForecastUnavailable("Camera observations are missing or invalid") from error
    future = pd.date_range(origin, periods=26, freq="h")
    calendar = activity.calendar_features(future, site, bundle["sites"])
    environment = None
    weather_status = None
    needs_weather = any(models["environment"] is not None or models["history"] is not None
                        for models in bundle["models"])
    if needs_weather:
        try:
            snapshot = weather.fetch_activity_weather(
                (origin - pd.Timedelta(days=1)).date(), (future[-1] + pd.Timedelta(hours=1)).date(),
                int(now.timestamp()) // 900)
            values = weather.select_activity_weather(snapshot, origin - pd.Timedelta(hours=3), 29)
            environment = activity.environmental_features(calendar, values[3:], values[:26])[:24]
        except weather.WeatherUnavailable as error:
            logging.warning("Weather forecast unavailable: %s", error)
            weather_status = "Weather unavailable; calendar, sun and moon fallback used"
    output = []
    history_used = False
    for species in sorted(RECENT_SPECIES):
        models = bundle["models"][bundle["species"].index(species)]
        starts = [pd.Timestamp(visit.started_at).floor("h") for visit in visits
                  if visit.species == species]
        counts = pd.Series(starts, dtype="datetime64[ns, UTC]").value_counts().reindex(
            history_hours, fill_value=0).to_numpy(dtype=float)
        recent = activity.history_features(counts, covered)[-1]
        method, design = "calendar", calendar[:24]
        if environment is not None and models["environment"] is not None:
            method, design = "environment", environment
        if (environment is not None and models["history"] is not None
                and np.isfinite(recent).all()):
            method = "history"
            design = np.column_stack([environment, np.tile(recent, (24, 1))])
            history_used = True
        probabilities = activity.predict(models[method], design)
        model_name = MODEL_NAMES[models[method]["kind"]]
        test_report = bundle.get("evaluation", {}).get("metrics", {}).get(
            species, {}).get("test", {})
        deployed = test_report.get("deployed", {})
        baseline_brier = test_report.get("constant_baseline", {}).get("brier")
        evaluation_status = "No held-out evaluation available"
        if baseline_brier is not None and baseline_brier > 0 and "brier" in deployed:
            skill = 100 * (1 - deployed["brier"] / baseline_brier)
            evaluation_status = (
                f"Held-out Brier skill {skill:+.1f}% versus constant baseline; "
                f"{deployed['positive_windows']} positive windows")
        for stamp, probability in zip(future[:24], probabilities):
            output.append({"species": species, "valid_time": stamp,
                           "encounter_probability": float(probability),
                           "activity_index": float(probability), "expected_count": np.nan,
                           "above_peak": False, "method": method, "model_name": model_name,
                           "evaluation_status": evaluation_status,
                           "environment": "sun, moon, season" if method == "calendar"
                           else "sun, moon, season, weather"})
    latest = max(captures) if captures else None
    history_status = (
        "Recent activity used where development tests supported it"
        if history_used else "Environmental/calendar model; no recent activity adjustment")
    if bundle["coverage"]["status"] == "assumed":
        history_status += "; historical camera uptime is unverified"
    return ForecastResult(pd.DataFrame(output), origin, latest, cutoff,
                          site["local_timezone"], not bool(covered[-25:-1].all()),
                          weather_status, 3, history_status)


def best_location_forecast(csv_path: Path, model_path: Path, locations, now=None):
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    best: dict[str, SpeciesLocation | None] = {
        species: None for species in sorted(RECENT_SPECIES)
    }
    combined = None
    combined_total = 0.0
    unavailable = []
    weather_unavailable = False
    for location in sorted(locations):
        try:
            result = forecast_next24(
                csv_path, model_path, location, assume_continuous=True, now=now
            )
        except ForecastUnavailable as error:
            logging.warning("Forecast unavailable for %s: %s", location, error)
            unavailable.append(location)
            continue
        weather_unavailable |= result.weather_status is not None
        relevant = result.frame[result.frame.species.isin(RECENT_SPECIES)]
        probability_mode = result.window_hours == 3
        total = (relevant.encounter_probability.mean() if probability_mode
                 else relevant.expected_count.sum())
        if total > combined_total:
            combined_total = total
            peak_time = (
                relevant.groupby("valid_time").encounter_probability.mean().idxmax()
                if probability_mode else relevant.groupby("valid_time").expected_count.sum().idxmax())
            combined = CombinedLocation(location, peak_time)
        for species in best:
            frame = result.frame.loc[
                (result.frame.species == species) & result.frame.activity_index.notna()
            ]
            if frame.empty:
                continue
            peak = frame.loc[frame.activity_index.idxmax()]
            previous = best[species]
            if peak.activity_index > 0 and (
                previous is None or peak.activity_index > previous.activity_index
            ):
                best[species] = SpeciesLocation(
                    location, peak.valid_time, float(peak.activity_index)
                )
    return BestLocationResult(best, tuple(unavailable), weather_unavailable, combined)


def forecast_hour_label(stamp: pd.Timestamp, window_hours: int = 1) -> str:
    start = stamp.tz_convert(camera_map.LOCAL_TIMEZONE)
    end = (stamp + pd.Timedelta(hours=window_hours)).tz_convert(camera_map.LOCAL_TIMEZONE)
    return (
        f"{label_data.format_datetime(start)} {start:%Z} – "
        f"{label_data.format_datetime(end)} {end:%Z}"
    )


def activity_colour(value: float) -> str:
    if value < .33:
        return "negative"
    if value < .67:
        return "warning"
    return "positive"


def chart_options(species, result=None):
    colours = {
        "roe deer": "#157f72",
        "wild boar": "#6d5b87",
        "badger": "#53657d",
        "marten": "#a0445e",
        "fox": "#b85c32",
        "hare": "#287b9a",
        "raccoon": "#8a741b",
    }
    labels, values = [], []
    if result is not None:
        frame = result.frame.loc[result.frame.species == species].sort_values(
            "valid_time"
        )
        labels = [
            f"{label_data.format_datetime(local)} {local:%Z}"
            for stamp in frame.valid_time
            for local in [stamp.tz_convert(camera_map.LOCAL_TIMEZONE)]
        ]
        values = [
            round(float(value) * 100, 2) if pd.notna(value) else None
            for value in frame.activity_index
        ]
    probability_mode = result is not None and result.window_hours == 3
    return {
        "animation": False,
        "color": [colours[species]],
        "grid": {"left": 58, "right": 12, "top": 32, "bottom": 70},
        "tooltip": {"trigger": "axis", "confine": True},
        "xAxis": {
            "type": "category",
            "data": labels,
            "boundaryGap": False,
            "axisLabel": {"interval": 6, "fontSize": 11, "rotate": 20},
        },
        "yAxis": {
            "type": "value",
            "name": "Encounter chance" if probability_mode else "Relative activity",
            "min": 0,
            "max": 100 if probability_mode else None,
            "axisLabel": {"formatter": "{value}%"},
            "nameTextStyle": {"fontSize": 11},
        },
        "series": [
            {
                "name": species.capitalize(),
                "type": "line",
                "showSymbol": False,
                "connectNulls": False,
                "data": values,
                "lineStyle": {"width": 2},
                "areaStyle": {"opacity": 0.06},
            }
        ],
    }


async def build_predictions_page(csv_path: Path) -> None:
    from nicegui import run, ui

    state = {"result": None, "loading": False, "summary_loading": False}
    with ui.column().classes("w-full max-w-6xl mx-auto p-4 sm:p-6 gap-5"):
        ui.label("Next 24 hours").props("role=heading aria-level=1").classes(
            "text-3xl font-semibold tracking-tight")
        method_label = ui.label().classes("text-base font-medium text-gray-600")
        description_label = ui.label(
            "Activity is relative to the busiest recorded hour for this camera and "
            "species. It is not a probability. Values may exceed 100%."
        ).classes("text-base leading-relaxed palette-warning")
        inputs_label = ui.label(
            "Models consider recent sightings, time, sun, moon and weather where "
            "supported. Camera operation and complete uploads are assumed."
        ).classes("text-sm leading-relaxed text-gray-600")
        ui.label("All times are German local time (CET/CEST).").classes(
            "text-sm text-gray-600"
        )
        explanation_labels = {}
        with ui.expansion("How predictions work", icon="info").classes(
            "w-full border rounded-lg"
        ).mark("forecast-info"):
            with ui.element("div").classes("grid grid-cols-1 md:grid-cols-2 gap-4 p-2"):
                for title in ("Model families", "Training", "Inputs",
                              "Fallbacks and output", "Reliability"):
                    with ui.column().classes("gap-1"):
                        ui.label(title).classes("text-base font-semibold")
                        explanation_labels[title] = ui.label().classes(
                            "text-sm leading-relaxed text-gray-600")
        with ui.column().classes("w-full min-w-0 gap-3 border rounded-lg p-4 sm:p-5"):
            ui.label("Best location by species in the next 24 hours").props(
                "role=heading aria-level=2").classes(
                "text-xl font-semibold"
            )
            summary_overall = ui.label().classes("text-base font-medium whitespace-pre-line")
            summary_title = ui.label("Comparing locations...").classes(
                "text-sm text-gray-600").mark("forecast-best-location")
            summary_table = ui.table(
                columns=[
                    {"name": field, "label": title, "field": field,
                     "align": "right" if field == "activity" else "left"}
                    for field, title in (
                        ("species", "Species"), ("location", "Best location"),
                        ("activity", "Relative peak"), ("window", "Busiest hour"))
                ],
                rows=[], row_key="species", pagination={"rowsPerPage": 0},
            ).props("flat hide-bottom wrap-cells").classes(
                "w-full max-w-full").mark("forecast-best-locations")
            summary_table.add_slot("body-cell-species", """
                <q-td :props="props">
                    <span aria-hidden="true" class="mr-2">{{ props.row.emoji }}</span>
                    {{ props.value }}
                </q-td>
            """)
            summary_table.add_slot("body-cell-activity", """
                <q-td :props="props">
                    <div class="flex items-center justify-end gap-2">
                        <span class="tabular-nums">{{ props.value }}</span>
                        <q-linear-progress v-if="props.row.activity_fraction !== null"
                            :value="props.row.activity_fraction"
                            :color="props.row.activity_colour" track-color="grey-3"
                            size="8px" rounded
                            style="width: 5rem; flex-shrink: 0" role="progressbar"
                            :aria-label="props.row.activity_label"
                            aria-valuemin="0" aria-valuemax="100"
                            :aria-valuenow="props.row.activity_fraction * 100"
                            :aria-valuetext="props.value" />
                    </div>
                </q-td>
            """)
            with ui.row().classes("items-center gap-x-4 gap-y-1"):
                for colour, text in (
                    ("negative", "Low <33%"), ("warning", "Medium 33–<67%"),
                    ("positive", "High ≥67%"),
                ):
                    with ui.row().classes("items-center gap-2"):
                        ui.element("span").props("aria-hidden=true").classes(
                            f"w-2 h-2 rounded-full bg-{colour}")
                        ui.label(text).classes("text-xs text-gray-600")
            bar_scale_note = ui.label().classes("text-xs text-gray-600")
            summary_warning = ui.label().classes("text-sm palette-warning")
            summary_ranking = ui.label(
                "Ranked by each location's predicted peak relative to its own "
                "recorded peak, matching the charts. Different baselines mean the "
                "ranking does not compare absolute animal activity."
            ).classes("text-sm leading-relaxed text-gray-600")
            summary_overall_note = ui.label(
                "The overall location uses total predicted camera activity across "
                "species, not the relative percentages or a count of animals. "
                "Camera placement, settings and multiple images per visit affect it."
            ).classes("text-sm leading-relaxed text-gray-600")
        ui.label("Selected camera forecast").props("role=heading aria-level=2").classes(
            "text-xl font-semibold")
        with ui.row().classes("w-full items-center gap-3"):
            camera = (
                ui.select({}, label="Camera")
                .classes("w-64 max-w-full")
                .mark("forecast-camera")
            )
            refresh_button = (
                ui.button(icon="refresh")
                .props('flat round aria-label="Refresh forecasts"')
                .mark("forecast-refresh")
            )
            refresh_button.tooltip("Refresh forecasts")
        status = ui.label().classes("text-sm font-medium").mark("forecast-status")
        dates = ui.label().classes("text-sm leading-relaxed whitespace-pre-line")
        provenance = ui.label().classes("text-sm text-gray-600")
        training = ui.label().classes("text-sm text-gray-600")
        training.tooltip(
            "The model's training boundary, not the forecast refresh time."
        )
        history = ui.label().classes("text-sm leading-relaxed text-gray-600")
        ui.label("Activity by species").props("role=heading aria-level=2").classes(
            "text-xl font-semibold")
        plots, model_labels, peaks, windows, captions = {}, {}, {}, {}, {}
        with ui.element("div").classes(
            "w-full grid grid-cols-1 md:grid-cols-2 gap-x-8 gap-y-5"
        ):
            for species in sorted(RECENT_SPECIES):
                with ui.column().classes(
                    "w-full min-w-0 gap-2 border rounded-lg p-4"
                ):
                    with ui.row().classes("items-center gap-2"):
                        ui.label(species_emoji(species)).props("aria-hidden=true").classes(
                            "text-xl")
                        ui.label(species.capitalize()).props("role=heading aria-level=3").classes(
                            "text-xl font-semibold")
                    model_labels[species] = ui.label().classes(
                        "text-sm font-medium").mark(
                            f"forecast-model-{species.replace(' ', '-')}")
                    peaks[species] = ui.label().classes("text-base font-medium tabular-nums")
                    windows[species] = ui.label().classes("text-sm leading-relaxed")
                    captions[species] = ui.label().classes(
                        "text-sm leading-relaxed whitespace-pre-line text-gray-600")
                    plots[species] = (
                        ui.echart(chart_options(species))
                        .classes("w-full h-64")
                        .mark(f"forecast-{species.replace(' ', '-')}")
                    )

    def render():
        result = state["result"]
        for species, chart in plots.items():
            chart.options.clear()
            chart.options.update(chart_options(species, result))
            chart.update()
            model_text, peak_text, window_text, caption = "", "", "", ""
            if result is not None:
                frame = result.frame.loc[result.frame.species == species]
                model_name = (frame.model_name.iloc[0] if "model_name" in frame
                              else MODEL_NAMES[frame.method.iloc[0]])
                model_text = f"Model: {model_name}"
                if result.window_hours == 3:
                    peak = frame.loc[frame.encounter_probability.idxmax()]
                    peak_text = f"Peak encounter chance {peak.encounter_probability * 100:.1f}%"
                    window_text = f"Best window: {forecast_hour_label(peak.valid_time, 3)}"
                    caption = {
                        "calendar": "Inputs: calendar, sun and moon",
                        "environment": "Inputs: calendar, sun, moon and weather",
                        "history": "Inputs: calendar, sun, moon, weather and recent activity",
                    }[peak.method]
                    if "evaluation_status" in frame:
                        caption += "\n" + frame.evaluation_status.iloc[0]
                elif frame.activity_index.notna().any():
                    highest = frame.activity_index.max()
                    peak_text = f"Peak {highest * 100:.1f}% of recorded maximum"
                else:
                    peak_text = "Activity unavailable: no recorded peak"
                if (result.window_hours != 3 and frame.activity_index.notna().any()
                        and frame.activity_index.max() > 0):
                    peak = frame.loc[frame.activity_index.idxmax(), "valid_time"]
                    window_text = f"Busiest hour: {forecast_hour_label(peak)}"
                if (frame.method == "recent-history").any():
                    caption += " | Seven-day same-hour average"
                    if frame.expected_count.sum() == 0:
                        caption += " | No recent sightings; not proof of absence"
                if (frame.method == "baseline").any():
                    caption += " | Recent-history fallback"
                if (frame.method == "poisson").any():
                    caption += " | Trained activity model"
                    if "environment" in frame and frame.environment.iloc[0]:
                        caption += f" | Inputs: {frame.environment.iloc[0]}"
                if frame.above_peak.any():
                    caption += " | Above the recorded peak"
            model_labels[species].set_text(model_text)
            peaks[species].set_text(peak_text)
            windows[species].set_text(window_text)
            captions[species].set_text(caption.removeprefix(" | "))

    async def refresh():
        if state["loading"]:
            return
        state["loading"] = True
        refresh_button.disable()
        camera.disable()
        submitted_inputs = None
        try:
            model_path = configured_model_path()
            bundle = read_model(model_path)
            baseline_only = bundle.get("baseline_only", False)
            probability_mode = bundle.get("schema") == 3
            method_label.set_text(
                "Exploratory encounter forecast (local CPU model)"
                if probability_mode else "Recent-history forecast (no trained model installed)"
                if baseline_only
                else "Exploratory forecast (trained model where supported)"
            )
            if probability_mode:
                explanations = {
                    "Model families": (
                        "Classical models, not a neural network. Gradient-boosted trees "
                        "combine small decision trees to learn nonlinear patterns; logistic "
                        "regression learns smoother patterns. Sparse species can use a "
                        "constant probability. Each chart names the model actually used, "
                        "including fallbacks. Inference runs locally on CPU, not the AI HAT."
                    ),
                    "Training": (
                        "Labelled historical photos are grouped into visits using a "
                        "30-minute gap. Models learn whether a visit starts in each "
                        "three-hour window. Rolling chronological development checks "
                        "select models per species. Calibration adjusts probabilities "
                        "when data support it. The final test period is reserved for "
                        "evaluation, not fitting or selection. Opening this page does "
                        "not retrain models."
                    ),
                    "Inputs": (
                        "Weather models use forecast temperature, humidity, rain, wind, "
                        "pressure and other available weather inputs alongside time, "
                        "season, sun and moon. Recent activity is used only where "
                        "development checks support it and camera coverage is sufficient; "
                        "unknown coverage is not treated as zero activity."
                    ),
                    "Fallbacks and output": (
                        "No recent detections does not force zero chance. Missing weather "
                        "switches to calendar, sun and moon models. Constant models give "
                        "a fixed chance rather than responding to weather. Predictions "
                        "assume an operating camera. Three-hour windows start hourly "
                        "and overlap; do not add their probabilities."
                    ),
                    "Reliability": (
                        "Held-out Brier skill compares the deployed policy with a "
                        "constant-probability baseline; negative skill means worse "
                        "performance. This comparison does not automatically replace "
                        "deployed models. Missing historical camera-uptime records and "
                        "sparse visits limit reliability. The best-location table "
                        "compares each species' peak probability across cameras."
                    ),
                }
                description_label.classes(remove="palette-warning")
                description_label.set_text(
                    "Chance of at least one grouped wildlife visit in each three-hour "
                    "window. Windows start hourly and overlap; do not add their probabilities."
                )
                inputs_label.set_text(
                    "Models learn time, season, sun, moon and weather; recent activity "
                    "adjusts predictions only where development tests support it. "
                    "Quiet cameras can still receive forecasts."
                )
            else:
                explanations = {
                    "Model families": (
                        "No fitted model is installed; forecasts use the seven-day "
                        "same-hour average."
                        if baseline_only else
                        "Legacy Poisson regression estimates hourly image activity where "
                        "supported. Unsupported species or cameras use the seven-day "
                        "same-hour average. Each chart names the actual method."
                    ),
                    "Training": (
                        "Recent-history averages use recorded hourly image counts from "
                        "the preceding seven days. Installed Poisson models use "
                        "historical counts, time and supported environmental features. "
                        "Opening this page does not retrain models."
                    ),
                    "Inputs": (
                        "Recent image activity and time of day determine averages. "
                        "Trained models also use season, sun, moon and weather where "
                        "supported. Complete uploads and camera operation are assumed."
                    ),
                    "Fallbacks and output": (
                        "Missing weather switches affected species to recent-history "
                        "averages. Percentages compare predicted activity with this "
                        "camera and species' busiest recorded hour; they are not "
                        "encounter probabilities and may exceed 100%."
                    ),
                    "Reliability": (
                        "Different camera baselines prevent absolute activity comparisons. "
                        "Camera placement, settings and multiple images per visit affect "
                        "these legacy forecasts. No recent sightings is not proof of "
                        "future absence."
                    ),
                }
            for title, text in explanations.items():
                explanation_labels[title].set_text(text)
            options = {
                site["location_id"]: site["location_id"]
                for site in bundle["config"]["sites"]
            }
            selected = camera.value if camera.value in options else None
            if selected is None and len(options) > 1:
                selected = await run.io_bound(most_recent_camera, csv_path, options)
            selected = selected or next(iter(options))
            camera.set_options(options, value=selected)
            submitted_inputs = selected
            state["result"] = None
            render()
            status.set_text("Updating forecasts...")
            result = await run.io_bound(
                forecast_next24,
                csv_path,
                model_path,
                selected,
                assume_continuous=True,
            )
            if camera.value != submitted_inputs:
                return
            state["result"] = result
            last = (result.origin + pd.Timedelta(hours=23 + result.window_hours)).tz_convert(
                camera_map.LOCAL_TIMEZONE
            )
            dates.set_text(
                f"24 hourly starts: {forecast_hour_label(result.origin, 23)}\n"
                f"Last window ends: {label_data.format_datetime(last)} {last:%Z}"
            )
            provenance_text = "No camera captures; environmental forecast remains available"
            if result.latest_record is not None:
                latest = result.latest_record.tz_convert(camera_map.LOCAL_TIMEZONE)
                provenance_text = f"Last record {label_data.format_datetime(latest)} {latest:%Z}"
            if result.training_cutoff is not None:
                cutoff = result.training_cutoff.tz_convert(camera_map.LOCAL_TIMEZONE)
                training.set_text(f"Model cutoff {label_data.format_datetime(cutoff)} {cutoff:%Z}")
            else:
                training.set_text("")
            history.set_text(result.history_status or "")
            provenance.set_text(provenance_text)
            status.set_text("Forecast ready")
            if (
                result.latest_record is not None
                and pd.Timestamp.now(tz="UTC") - result.latest_record
                > pd.Timedelta(days=1)
            ):
                status.set_text(
                    "Forecast ready: last record over 24 hours ago"
                )
            if result.weather_status:
                status.set_text(result.weather_status)
        except (ForecastUnavailable, OSError, ValueError, KeyError) as error:
            state["result"] = None
            status.set_text(str(error))
            dates.set_text("")
            provenance.set_text("")
            training.set_text("")
            history.set_text("")
        finally:
            render()
            refresh_button.enable()
            camera.enable()
            state["loading"] = False
            if (
                submitted_inputs is not None
                and camera.value != submitted_inputs
            ):
                await refresh()

    async def refresh_summary():
        if state["summary_loading"]:
            return
        state["summary_loading"] = True
        try:
            model_path = configured_model_path()
            bundle = read_model(model_path)
            probability_mode = bundle.get("schema") == 3
            window_hours = 3 if probability_mode else 1
            locations = [site["location_id"] for site in bundle["config"]["sites"]]
            summary = await run.io_bound(
                best_location_forecast, csv_path, model_path, locations
            )
            if probability_mode:
                summary_ranking.set_text(
                    "Ranked by the highest three-hour encounter chance for each species, "
                    "using the same probability scale across cameras."
                )
                summary_overall_note.set_text(
                    "Overall ranking uses mean predicted encounter chance across species "
                    "and hourly windows. It is not a joint probability or a visit count. "
                    "Historical camera coverage may be assumed; predictions remain exploratory."
                )
            if summary.combined is None:
                summary_overall.set_text("Overall predicted camera activity: unavailable")
            else:
                overall = ("Highest mean encounter chance" if probability_mode
                           else "Overall predicted camera activity")
                window_label = "Best combined window" if probability_mode else "Combined busiest hour"
                summary_overall.set_text(
                    f"{overall}: {summary.combined.location}\n"
                    f"{window_label}: {forecast_hour_label(summary.combined.peak_time, window_hours)}"
                )
            summary_title.set_text(
                "Highest encounter chance among locations" if probability_mode
                else "Highest relative peak among available locations")
            summary_table.columns[2]["label"] = (
                "Encounter chance" if probability_mode else "Relative peak")
            summary_table.columns[3]["label"] = (
                "Best three-hour window" if probability_mode else "Busiest hour")
            bar_scale_note.set_text(
                "" if probability_mode else
                "Bar fill stops at 100%; relative activity may exceed 100%.")
            rows = []
            for species in sorted(RECENT_SPECIES):
                best = summary.best_by_species[species]
                value = best.activity_index if best is not None else None
                rows.append({
                    "species": species.capitalize(),
                    "emoji": species_emoji(species),
                    "location": best.location if best is not None else "Unavailable",
                    "activity": f"{best.activity_index * 100:.1f}%"
                    if best is not None else "Not available",
                    "activity_fraction": min(value, 1.) if value is not None else None,
                    "activity_colour": activity_colour(value) if value is not None else None,
                    "activity_label": (
                        f"{'Encounter chance' if probability_mode else 'Relative activity'} "
                        f"for {species.capitalize()}"),
                    "window": forecast_hour_label(best.peak_time, window_hours)
                    if best is not None else "No positive forecast",
                })
            summary_table.rows = rows
            summary_table.update()
            warnings = []
            if summary.unavailable:
                warnings.append("Unavailable locations: " + ", ".join(summary.unavailable))
            if summary.weather_unavailable:
                warnings.append(
                    "Weather unavailable for some forecasts; calendar fallback used"
                    if probability_mode else
                    "Weather unavailable for some forecasts; recent-history fallback used")
            summary_warning.set_text(" | ".join(warnings))
        except (ForecastUnavailable, OSError, ValueError, KeyError) as error:
            logging.warning("Location summary unavailable: %s", error)
            summary_overall.set_text("")
            summary_title.set_text(f"Location summary unavailable: {error}")
            summary_table.rows = []
            summary_table.update()
            summary_warning.set_text("")
        finally:
            state["summary_loading"] = False

    camera.on_value_change(lambda _: refresh())
    refresh_button.on_click(refresh)
    refresh_button.on_click(refresh_summary)
    await refresh()
    ui.timer(0.1, refresh_summary, once=True)
    ui.timer(60, refresh_summary)
    ui.timer(60, refresh)
