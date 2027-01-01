import asyncio
import math
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from nicegui import run
from src import i18n
from src.labelling.label_data import effective_sex, format_date, image_key
from src.labelling.species import species_name
from src.visits import VisitGrouping, export_visits, group_visits
from src.visualisation import evaluate_labels
from web.gallery import (
    filter_rows,
    load_rows,
    parse_filter_prompt,
    row_datetime,
    row_label,
)

DEFAULT_OUTPUT_ROOT = Path("/tmp/wildl-id-visualisations")
FILTERED_PLOT_ROOT = Path("/tmp/wildl-id-filtered-plots")
FILTERED_PLOT_TYPES = {
    "daily-yearly": "Daily yearly activity by species",
    "individual-timelines": "Individual species timelines",
    "visit-timelines": "Individual species timelines (visits)",
    "sex-visits": "Female and male visits per month",
}
SUN_LOCATION = evaluate_labels.SUN_LOCATION
_sunrise_sunset = evaluate_labels.sunrise_sunset
_plot_lock = Lock()


def _run_plot_generator(function, *args, **kwargs):
    with _plot_lock:
        return function(*args, **kwargs)


def _prompt_matches(rows, prompt: str) -> list:
    labels = {
        str(value).strip()
        for row in rows
        for value in (row.get("class"), row.get("manual_label"))
        if str(value or "").strip()
    }
    locations = {row["location_id"] for row in rows}
    gallery_filter = parse_filter_prompt(prompt, labels, locations)
    if prompt.strip() and gallery_filter.is_empty():
        raise ValueError("No supported filter terms found")

    gallery_filter.oldest_first = False
    gallery_filter.limit = None
    return filter_rows(rows, gallery_filter)


def sex_visit_counts(csv_path: Path, prompt: str) -> pd.DataFrame:
    """Count visits with a female or male per month, for the matching images.

    A visit with both sexes counts once for each.
    """
    rows = load_rows(csv_path)
    grouping = group_visits(rows)
    visits = set()
    for row in _prompt_matches(rows, prompt):
        timestamp = row_datetime(row)
        sex = effective_sex(row)
        if timestamp is None or sex == "unknown":
            continue
        visit = grouping.image_visits[image_key(row)]
        visits.add((visit.visit_id, sex, f"{timestamp:%Y-%m}"))
    if not visits:
        raise ValueError("No images with a known sex match these filters")
    # A visit that runs past midnight at a month's end belongs to its first month.
    first_month = {}
    for visit_id, sex, month in visits:
        key = (visit_id, sex)
        first_month[key] = min(month, first_month.get(key, month))
    frame = pd.DataFrame(
        [(month, sex) for (_, sex), month in first_month.items()],
        columns=["month", "sex"],
    )
    return (
        frame.groupby(["month", "sex"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["female", "male"], fill_value=0)
        .sort_index()
    )


def _create_sex_visits_figure(counts: pd.DataFrame, language: str = "en-GB"):
    translate = i18n.default_catalogue().translate
    figure, axis = plt.subplots(figsize=(max(8, len(counts) * 0.6), 6))
    positions = np.arange(len(counts))
    for offset, sex, color in ((-0.2, "female", "#99685f"), (0.2, "male", "#57717a")):
        axis.bar(
            positions + offset,
            counts[sex],
            width=0.4,
            color=color,
            label=translate(language, f"sex.{sex}"),
        )
    axis.set_xticks(positions, counts.index, rotation=45, ha="right")
    axis.yaxis.get_major_locator().set_params(integer=True)
    axis.set_title(translate(language, "chart.sex_visits_title"))
    axis.set_ylabel(translate(language, "chart.visits"))
    axis.legend()
    return figure


def filtered_activity_frame(
    csv_path: Path, prompt: str, independent_visits: bool = False
) -> pd.DataFrame:
    """Return timestamped rows matching the gallery's local filter syntax."""
    rows = load_rows(csv_path)
    grouping = group_visits(rows) if independent_visits else None
    if grouping is not None:
        first_images = {visit.image_keys[0] for visit in grouping.visits}
        rows = [row for row in rows if image_key(row) in first_images]
    matches = _prompt_matches(rows, prompt)
    records = []
    seen = set()
    for row in matches:
        timestamp = row_datetime(row)
        if timestamp is not None:
            record = {
                "timestamp": timestamp,
                "species": row_label(row),
            }
            if grouping is not None:
                visit = grouping.image_visits[image_key(row)]
                if visit.visit_id in seen:
                    continue
                seen.add(visit.visit_id)
                record.update(visit_id=visit.visit_id, species=visit.species)
            records.append(record)
    if not records:
        raise ValueError("No timestamped rows match these filters")

    frame = pd.DataFrame(records)
    frame["year"] = frame["timestamp"].dt.year
    frame["month"] = frame["timestamp"].dt.month
    frame["hour"] = frame["timestamp"].dt.hour
    frame.attrs["count_unit"] = "visits" if independent_visits else "images"
    if grouping is not None:
        selected = [visit for visit in grouping.visits if visit.visit_id in seen]
        frame.attrs["visit_grouping"] = VisitGrouping(
            selected,
            {key: visit for visit in selected for key in visit.image_keys},
            grouping.excluded_count,
        )
    return frame


def _add_solar_activity(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["date"] = frame["timestamp"].dt.date
    solar_by_date = {day: _sunrise_sunset(day) for day in frame["date"].unique()}
    frame["sunrise"] = frame["date"].map(lambda day: solar_by_date[day][0])
    frame["sunset"] = frame["date"].map(lambda day: solar_by_date[day][1])
    frame = frame[frame["sunrise"].notna() & frame["sunset"].notna()].copy()
    frame["hours_from_sunrise"] = (
        frame["timestamp"] - frame["sunrise"]
    ).dt.total_seconds() / 3600
    frame["hours_from_sunset"] = (
        frame["timestamp"] - frame["sunset"]
    ).dt.total_seconds() / 3600
    return frame


def matplotlib_date_values(values) -> np.ndarray:
    dates = pd.DatetimeIndex(pd.to_datetime(values))
    return np.asarray(mdates.date2num(dates.to_pydatetime()))


def _create_daily_yearly_figure(frame: pd.DataFrame, language: str = "en-GB"):
    translate = i18n.default_catalogue().translate
    species = frame["species"].iloc[0]
    start_date = frame["date"].min()
    end_date = frame["date"].max()
    figure = plt.figure(figsize=(18, 10), constrained_layout=False)
    grid = figure.add_gridspec(
        2,
        3,
        width_ratios=[4, 1, 0.2],
        height_ratios=[1, 4],
        hspace=0.05,
        wspace=0.2,
    )
    ax_top = figure.add_subplot(grid[0, 0])
    ax_main = figure.add_subplot(grid[1, 0], sharex=ax_top)
    ax_right = figure.add_subplot(grid[1, 1], sharey=ax_main)
    ax_colorbar = figure.add_subplot(grid[1, 2])

    frame = frame.copy()
    frame["hour_decimal"] = (
        frame["timestamp"].dt.hour + frame["timestamp"].dt.minute / 60
    )
    date_values = matplotlib_date_values(frame["date"])
    scatter = ax_main.scatter(
        frame["hour_decimal"],
        date_values,
        c=frame["hours_from_sunset"],
        cmap="RdYlBu_r",
        alpha=0.6,
        s=30,
        edgecolors="black",
        linewidth=0.3,
        vmin=-3,
        vmax=3,
    )

    interval_dates = pd.date_range(start=start_date, end=end_date, freq="D")
    solar_rows = [(_sunrise_sunset(day.date()), day.date()) for day in interval_dates]
    valid_solar = [
        (sunrise, sunset, day)
        for (sunrise, sunset), day in solar_rows
        if sunrise is not None and sunset is not None
    ]
    if valid_solar:
        sunrise_hours = [value.hour + value.minute / 60 for value, _, _ in valid_solar]
        sunset_hours = [value.hour + value.minute / 60 for _, value, _ in valid_solar]
        solar_date_values = matplotlib_date_values([day for _, _, day in valid_solar])
        ax_main.fill_betweenx(
            solar_date_values,
            [value - 0.5 for value in sunrise_hours],
            sunrise_hours,
            alpha=0.3,
            color="gold",
            label=translate(language, "chart.before_sunrise"),
            zorder=5,
        )
        ax_main.fill_betweenx(
            solar_date_values,
            sunrise_hours,
            [value + 1.5 for value in sunrise_hours],
            alpha=0.2,
            color="gold",
            label=translate(language, "chart.after_sunrise"),
            zorder=5,
        )
        ax_main.fill_betweenx(
            solar_date_values,
            [value - 1.5 for value in sunset_hours],
            sunset_hours,
            alpha=0.2,
            color="orange",
            label=translate(language, "chart.before_sunset"),
            zorder=5,
        )
        ax_main.fill_betweenx(
            solar_date_values,
            sunset_hours,
            [value + 0.5 for value in sunset_hours],
            alpha=0.3,
            color="orange",
            label=translate(language, "chart.after_sunset"),
            zorder=5,
        )
        ax_main.plot(
            sunset_hours,
            solar_date_values,
            color="orange",
            linewidth=3,
            label=translate(language, "chart.sunset_time"),
            zorder=10,
        )
        ax_main.plot(
            sunrise_hours,
            solar_date_values,
            color="gold",
            linewidth=3,
            label=translate(language, "chart.sunrise_time"),
            zorder=10,
        )

    ax_top.hist(
        frame["hour_decimal"],
        bins=48,
        color="steelblue",
        alpha=0.5,
        density=True,
    )
    if frame["hour_decimal"].nunique() > 1:
        from scipy import stats

        kde = stats.gaussian_kde(frame["hour_decimal"])
        x_range = np.linspace(0, 24, 200)
        ax_top.plot(
            x_range, kde(x_range), "r-", linewidth=2,
            label=translate(language, "chart.density"),
        )
    ax_top.set_ylabel(translate(language, "chart.density"))
    ax_top.tick_params(labelbottom=False)
    ax_top.grid(True, alpha=0.3, axis="y")
    ax_top.set_xlim(0, 24)

    ax_right.hist(
        date_values,
        bins=min(52, max(1, len(np.unique(date_values)))),
        orientation="horizontal",
        color="steelblue",
        alpha=0.5,
        edgecolor="black",
        density=True,
    )
    if len(np.unique(date_values)) > 1:
        from scipy import stats

        kde = stats.gaussian_kde(date_values)
        y_range = np.linspace(date_values.min(), date_values.max(), 100)
        ax_right.plot(kde(y_range), y_range, "r-", linewidth=2)
    ax_right.set_xlabel(translate(language, "chart.density"))
    ax_right.tick_params(labelleft=False)
    ax_right.grid(True, alpha=0.3, axis="x")

    ax_main.set_xlabel(translate(language, "chart.hour_of_day"))
    ax_main.set_ylabel(translate(language, "chart.date"))
    ax_main.set_xlim(0, 24)
    ax_main.set_xticks(range(0, 25, 2), [f"{hour:02d}:00" for hour in range(0, 25, 2)])
    ax_main.yaxis_date()
    date_locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax_main.yaxis.set_major_locator(date_locator)
    ax_main.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: format_date(mdates.num2date(value), language))
    )
    ax_main.grid(True, alpha=0.3)
    ax_main.legend(loc="upper right", fontsize=8)
    ax_main.invert_yaxis()

    colorbar = figure.colorbar(scatter, cax=ax_colorbar)
    colorbar.set_label(
        translate(language, "chart.hours_from_sunset"), rotation=270, labelpad=20
    )
    sunset_hot_zone = frame["hours_from_sunset"].between(-1.5, 0.5).sum()
    sunrise_hot_zone = frame["hours_from_sunrise"].between(-0.5, 1.5).sum()
    sunset_hot_zone_pct = 100 * sunset_hot_zone / len(frame)
    sunrise_hot_zone_pct = 100 * sunrise_hot_zone / len(frame)
    ax_main.text(
        0.02,
        0.98,
        translate(
            language, "chart.sunset_hot_zone", count=sunset_hot_zone,
            percent=f"{sunset_hot_zone_pct:.1f}",
        )
        + "\n"
        + translate(
            language, "chart.sunrise_hot_zone", count=sunrise_hot_zone,
            percent=f"{sunrise_hot_zone_pct:.1f}",
        ),
        transform=ax_main.transAxes,
        verticalalignment="top",
        bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.8},
        fontsize=9,
        fontweight="bold",
    )
    figure.suptitle(
        translate(
            language, "chart.yearly_activity",
            species=species_name(species, language).capitalize(),
            start=format_date(start_date, language), end=format_date(end_date, language),
            count=len(frame),
        ),
        fontsize=14,
        fontweight="bold",
    )
    return figure


def _create_individual_timelines_figure(frame: pd.DataFrame, language: str = "en-GB"):
    translate = i18n.default_catalogue().translate
    species_names = sorted(frame["species"].unique())
    columns = 2
    rows = math.ceil(len(species_names) / columns)
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, max(4 * rows, 5)),
        sharex=True,
        squeeze=False,
    )
    colors = plt.get_cmap("tab20", max(len(species_names), 1))
    for index, species in enumerate(species_names):
        axis = axes.flat[index]
        daily = (
            frame.loc[frame["species"] == species]
            .groupby(frame.loc[frame["species"] == species]["timestamp"].dt.date)
            .size()
            .rename_axis("date")
            .reset_index(name="count")
            .sort_values("date")
        )
        daily["moving_avg"] = (
            daily["count"].rolling(7, center=True, min_periods=1).mean()
        )
        color = colors(index)
        axis.stem(
            pd.to_datetime(daily["date"]),
            daily["count"],
            linefmt=color,
            markerfmt="o",
            basefmt=" ",
        )
        axis.plot(
            pd.to_datetime(daily["date"]),
            daily["moving_avg"],
            color="darkred",
            linewidth=2,
            label=translate(language, "chart.moving_average"),
        )
        species_count = (frame["species"] == species).sum()
        axis.set_title(translate(
            language, "chart.species_activity",
            species=species_name(species, language).capitalize(), count=species_count,
        ))
        axis.set_ylabel(
            translate(language, f"chart.{frame.attrs.get('count_unit', 'images')}")
        )
        axis.grid(True, alpha=0.3)
        axis.legend(loc="upper right", fontsize=8)
        axis.tick_params(axis="x", rotation=45)
        axis.xaxis.set_major_locator(mdates.AutoDateLocator())
        axis.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _: format_date(mdates.num2date(value), language))
        )

    for axis in axes.flat[len(species_names) :]:
        axis.set_visible(False)
    for axis in axes[-1, :]:
        axis.set_xlabel(translate(language, "chart.date"))
    start_date = frame["timestamp"].min().date()
    end_date = frame["timestamp"].max().date()
    figure.suptitle(
        translate(
            language, "chart.individual_timelines",
            start=format_date(start_date, language), end=format_date(end_date, language),
        ),
        fontsize=16,
        fontweight="bold",
    )
    figure.tight_layout(rect=[0, 0, 1, 0.98])
    return figure


def _species_filename(species: str, index: int) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", species.casefold()).strip("_")
    return f"{14 + index:02d}_{slug}_daily_yearly_activity_pattern.svg"


def _save_svg(figure, path: Path) -> None:
    with plt.rc_context({"svg.fonttype": "none"}):
        figure.savefig(path, format="svg", bbox_inches="tight")


def generate_filtered_plot_svgs(
    csv_path: Path, prompt: str, plot_type: str, output_dir: Path,
    language: str = "en-GB",
) -> list[Path]:
    """Generate filter-scoped SVG files in a dedicated output directory."""
    if plot_type not in FILTERED_PLOT_TYPES:
        raise ValueError(f"Unknown filtered plot type: {plot_type}")
    independent_visits = plot_type == "visit-timelines"
    if plot_type == "sex-visits":
        counts = sex_visit_counts(csv_path, prompt)
    else:
        frame = filtered_activity_frame(
            csv_path, prompt, independent_visits=independent_visits
        )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_plot in output_dir.glob("*.svg"):
        old_plot.unlink()

    if plot_type == "daily-yearly":
        frame = _add_solar_activity(frame)
        if frame.empty:
            raise ValueError("No rows have valid sunrise and sunset times")
        paths = []
        for index, species in enumerate(sorted(frame["species"].unique())):
            species_frame = frame[frame["species"] == species]
            figure = _create_daily_yearly_figure(species_frame, language)
            path = output_dir / _species_filename(species, index)
            try:
                _save_svg(figure, path)
            finally:
                plt.close(figure)
            paths.append(path)
    elif plot_type == "sex-visits":
        figure = _create_sex_visits_figure(counts, language)
        path = output_dir / "10_male_female_visits.svg"
        try:
            _save_svg(figure, path)
        finally:
            plt.close(figure)
        paths = [path]
    else:
        figure = _create_individual_timelines_figure(frame, language)
        path = output_dir / (
            "09_independent_visit_timelines.svg"
            if independent_visits
            else "09_individual_species_timelines.svg"
        )
        try:
            _save_svg(figure, path)
        finally:
            plt.close(figure)
        paths = [path]
    if independent_visits:
        export_visits(frame.attrs["visit_grouping"], output_dir)
    return paths


class FilteredPlotRunStore:
    def __init__(self, output_root: Path = FILTERED_PLOT_ROOT):
        self.output_root = Path(output_root)
        self.runs: list[FilteredPlotRun] = []
        self._lock = asyncio.Lock()
        self._is_running = False

    @property
    def is_running(self) -> bool:
        return self._is_running

    async def generate(
        self, csv_path: Path, prompt: str, plot_type: str,
        language: str = i18n.DEFAULT_LANGUAGE,
    ) -> "FilteredPlotRun":
        language = i18n.language_or_default(language)
        if self._lock.locked():
            raise RuntimeError("A filtered plot run is already running")

        async with self._lock:
            self._is_running = True
            run_directory = None
            try:
                self.output_root.mkdir(parents=True, exist_ok=True)
                run_directory = Path(
                    tempfile.mkdtemp(prefix="run-", dir=self.output_root)
                )
                generated = await run.io_bound(
                    _run_plot_generator,
                    generate_filtered_plot_svgs,
                    Path(csv_path),
                    prompt,
                    plot_type,
                    run_directory,
                    language=language,
                )
                if not generated or not all(path.is_file() for path in generated):
                    raise RuntimeError("Filtered plot SVGs were not generated")

                plot_run = FilteredPlotRun(
                    run_directory, prompt, plot_type, generated, language
                )
                self.runs.append(plot_run)
                run_directory = None
                return plot_run
            finally:
                if run_directory is not None:
                    shutil.rmtree(run_directory, ignore_errors=True)
                self._is_running = False

    async def remove_plot(self, plot_run: "FilteredPlotRun", path: Path) -> None:
        async with self._lock:
            if plot_run not in self.runs or path not in plot_run.paths:
                raise ValueError("Filtered plot is no longer available")
            path.unlink(missing_ok=True)
            plot_run.paths.remove(path)
            if not plot_run.paths:
                shutil.rmtree(plot_run.directory, ignore_errors=True)
                self.runs.remove(plot_run)


@dataclass
class FilteredPlotRun:
    directory: Path
    prompt: str
    plot_type: str
    paths: list[Path]
    language: str = i18n.DEFAULT_LANGUAGE


class VisualisationRunStore:
    def __init__(self, output_root: Path = DEFAULT_OUTPUT_ROOT):
        self.output_root = Path(output_root)
        self._directories: dict[str, Path] = {}
        self._lock = asyncio.Lock()
        self._running_languages: set[str] = set()

    @property
    def current_directory(self) -> Path | None:
        return self.directory_for(i18n.DEFAULT_LANGUAGE)

    @current_directory.setter
    def current_directory(self, directory: Path | None) -> None:
        if directory is None:
            self._directories.pop(i18n.DEFAULT_LANGUAGE, None)
        else:
            self._directories[i18n.DEFAULT_LANGUAGE] = directory

    def directory_for(self, language: str) -> Path | None:
        return self._directories.get(i18n.language_or_default(language))

    @property
    def is_running(self) -> bool:
        return bool(self._running_languages)

    async def generate(
        self, csv_path: Path, language: str = i18n.DEFAULT_LANGUAGE
    ) -> Path | None:
        language = i18n.language_or_default(language)
        if language in self._running_languages:
            raise RuntimeError("A visualisation run is already running")

        self._running_languages.add(language)
        try:
            async with self._lock:
                run_directory = None
                try:
                    self.output_root.mkdir(parents=True, exist_ok=True)
                    run_directory = Path(
                        tempfile.mkdtemp(prefix="run-", dir=self.output_root)
                    )
                    generated = await run.io_bound(
                        _run_plot_generator,
                        evaluate_labels.main,
                        csv_path=Path(csv_path),
                        output_dir=run_directory,
                        language=language,
                    )
                    if not generated:
                        return None
                    if not (run_directory / "summary_statistics.txt").is_file():
                        raise RuntimeError("Visualisation summary was not generated")
                    if not list(run_directory.glob("*.svg")):
                        raise RuntimeError("No visualisation charts were generated")

                    previous_directory = self.directory_for(language)
                    self._directories[language] = run_directory
                    run_directory = None
                    if previous_directory is not None:
                        shutil.rmtree(previous_directory, ignore_errors=True)
                    return self.directory_for(language)
                finally:
                    if run_directory is not None:
                        shutil.rmtree(run_directory, ignore_errors=True)
        finally:
            self._running_languages.remove(language)
