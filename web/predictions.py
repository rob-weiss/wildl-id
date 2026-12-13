"""Read-only wildlife activity forecasts and display."""

import json
import logging
import os
import unicodedata
from dataclasses import dataclass
from datetime import timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from src.forecasting import astronomy, weather
from src.labelling import label_data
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


class ForecastUnavailable(ValueError):
    pass


@dataclass(frozen=True)
class ForecastResult:
    frame: pd.DataFrame
    origin: pd.Timestamp
    latest_record: pd.Timestamp
    training_cutoff: pd.Timestamp | None
    local_timezone: str
    assumed_gap: bool
    weather_status: str | None = None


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
    return Path(os.environ.get("WILDL_ID_FORECAST_MODEL", str(DEFAULT_MODEL)))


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
            "Trained Poisson model unavailable or incompatible"
        ) from error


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
        total = relevant.expected_count.sum()
        if total > combined_total:
            combined_total = total
            peak_time = relevant.groupby("valid_time").expected_count.sum().idxmax()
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


def forecast_hour_label(stamp: pd.Timestamp) -> str:
    start = stamp.tz_convert(camera_map.LOCAL_TIMEZONE)
    end = (stamp + pd.Timedelta(hours=1)).tz_convert(camera_map.LOCAL_TIMEZONE)
    start_date = label_data.format_date(start)
    end_date = label_data.format_date(end)
    if start.date() == end.date() and start.utcoffset() == end.utcoffset():
        return f"{start_date} {start:%H:%M} – {end:%H:%M %Z}"
    if start.date() == end.date():
        return f"{start_date} {start:%H:%M %Z} – {end:%H:%M %Z}"
    return f"{start_date} {start:%H:%M %Z} – {end_date} {end:%H:%M %Z}"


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
            f"{label_data.format_date(local)} {local:%H:%M %Z}"
            for stamp in frame.valid_time
            for local in [stamp.tz_convert(camera_map.LOCAL_TIMEZONE)]
        ]
        values = [
            round(float(value) * 100, 2) if pd.notna(value) else None
            for value in frame.activity_index
        ]
    return {
        "animation": False,
        "color": [colours[species]],
        "grid": {"left": 58, "right": 12, "top": 32, "bottom": 34},
        "tooltip": {"trigger": "axis", "confine": True},
        "xAxis": {
            "type": "category",
            "data": labels,
            "boundaryGap": False,
            "axisLabel": {"interval": 6, "fontSize": 10},
        },
        "yAxis": {
            "type": "value",
            "name": "Relative activity",
            "min": 0,
            "max": None,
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
    with ui.column().classes("w-full max-w-6xl mx-auto p-4 sm:p-6 gap-4"):
        ui.label("Next 24 hours").classes("text-2xl font-semibold")
        method_label = ui.label().classes("text-sm text-gray-600")
        ui.label(
            "Activity is relative to the busiest recorded hour for this camera and "
            "species. It is not a probability. Values may exceed 100%."
        ).classes("text-sm palette-warning")
        ui.label(
            "Models consider recent sightings, time, sun, moon and weather where "
            "supported. Camera operation and complete uploads are assumed."
        ).classes("text-sm text-gray-600")
        ui.label("All times are German local time (CET/CEST).").classes(
            "text-sm text-gray-600"
        )
        with ui.column().classes("w-full gap-1 border rounded p-3"):
            ui.label("Best location by species in the next 24 hours").classes(
                "text-lg font-medium"
            )
            summary_overall = ui.label().classes("text-sm font-medium")
            summary_title = ui.label("Comparing locations...").mark("forecast-best-location")
            summary_species = {
                species: ui.label().classes("text-sm").mark(
                    f"forecast-best-{species.replace(' ', '-')}"
                )
                for species in sorted(RECENT_SPECIES)
            }
            summary_warning = ui.label().classes("text-sm palette-warning")
            ui.label(
                "Ranked by each location's predicted peak relative to its own "
                "recorded peak, matching the charts. Different baselines mean the "
                "ranking does not compare absolute animal activity."
            ).classes("text-xs text-gray-600")
            ui.label(
                "The overall location uses total predicted camera activity across "
                "species, not the relative percentages or a count of animals. "
                "Camera placement, settings and multiple images per visit affect it."
            ).classes("text-xs text-gray-600")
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
        dates = ui.label().classes("text-sm text-gray-600")
        provenance = ui.label().classes("text-sm text-gray-600")
        plots, captions = {}, {}
        with ui.element("div").classes(
            "w-full grid grid-cols-1 md:grid-cols-2 gap-x-8 gap-y-5"
        ):
            for species in sorted(RECENT_SPECIES):
                with ui.column().classes(
                    "w-full min-w-0 gap-1 border-t border-gray-200 pt-4"
                ):
                    ui.label(species.capitalize()).classes("text-lg font-medium")
                    captions[species] = ui.label().classes("text-xs text-gray-600")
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
            caption = ""
            if result is not None:
                frame = result.frame.loc[result.frame.species == species]
                if frame.activity_index.notna().any():
                    highest = frame.activity_index.max()
                    caption = f"Peak {highest * 100:.1f}% of recorded maximum"
                else:
                    caption = "Activity unavailable: no recorded peak"
                if frame.activity_index.notna().any() and frame.activity_index.max() > 0:
                    peak = frame.loc[frame.activity_index.idxmax(), "valid_time"]
                    caption += f" | Busiest hour: {forecast_hour_label(peak)}"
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
            captions[species].set_text(caption)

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
            method_label.set_text(
                "Recent-history forecast (no trained model installed)"
                if baseline_only
                else "Exploratory forecast (trained model where supported)"
            )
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
            first = result.origin.tz_convert(camera_map.LOCAL_TIMEZONE)
            last = (result.origin + pd.Timedelta(hours=24)).tz_convert(
                camera_map.LOCAL_TIMEZONE
            )
            dates.set_text(
                f"{label_data.format_datetime(first)} {first:%Z} – "
                f"{label_data.format_datetime(last)} {last:%Z}"
            )
            latest = result.latest_record.tz_convert(camera_map.LOCAL_TIMEZONE)
            provenance_text = (
                f"Last record {label_data.format_datetime(latest)} {latest:%Z}"
            )
            if result.training_cutoff is not None:
                provenance_text += (
                    " | Model cutoff "
                    f"{label_data.format_date(result.training_cutoff.tz_convert(camera_map.LOCAL_TIMEZONE))}"
                )
            provenance.set_text(provenance_text)
            status.set_text("Forecast ready")
            if (
                pd.Timestamp.now(tz="UTC") - result.latest_record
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
            locations = [site["location_id"] for site in bundle["config"]["sites"]]
            summary = await run.io_bound(
                best_location_forecast, csv_path, model_path, locations
            )
            if summary.combined is None:
                summary_overall.set_text("Overall predicted camera activity: unavailable")
            else:
                summary_overall.set_text(
                    f"Overall predicted camera activity: {summary.combined.location} | "
                    f"Combined busiest hour: {forecast_hour_label(summary.combined.peak_time)}"
                )
            summary_title.set_text("Highest relative peak among available locations")
            for species, label in summary_species.items():
                best = summary.best_by_species[species]
                text = (
                    f"{species.capitalize()}: {best.location} | "
                    f"{best.activity_index * 100:.1f}% | "
                    f"Busiest hour: {forecast_hour_label(best.peak_time)}"
                    if best is not None
                    else f"{species.capitalize()}: unavailable (no positive relative forecast)"
                )
                label.set_text(text)
            warnings = []
            if summary.unavailable:
                warnings.append("Unavailable locations: " + ", ".join(summary.unavailable))
            if summary.weather_unavailable:
                warnings.append("Weather unavailable for some forecasts; recent-history fallback used")
            summary_warning.set_text(" | ".join(warnings))
        except (ForecastUnavailable, OSError, ValueError, KeyError) as error:
            logging.warning("Location summary unavailable: %s", error)
            summary_overall.set_text("")
            summary_title.set_text(f"Location summary unavailable: {error}")
            for label in summary_species.values():
                label.set_text("")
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
