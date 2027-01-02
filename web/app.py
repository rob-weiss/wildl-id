import csv
import html
import json
import logging
import os
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from nicegui import context, events, ui
from src import i18n
from src.alerting import notification_log, push_alerts, topic_settings
from src.alerting.push_alerts import CAMERA_TIME
from src.background import job_control
from src.labelling.colours import GOLD, GREEN, RED
from src.labelling.label_data import format_date, format_datetime, image_key
from src.labelling.review_app import IMAGES_DIR, ReviewApp
from src.labelling.review_labels import DEFAULT_CSV
from src.labelling import species as species_config
from src.labelling.species import HUNTABLE_SPECIES, pluralize_species, species_emoji
from web import background, gallery, sightings_chat
from web.ballistics import build_ballistics_page
from web.branding import brand_icon_png, brand_svg
from web.camera_map import MAX_SIGHTING_DAYS, build_best_seats, build_camera_map_page
from web.connection_recovery import connection_recovery_head_html
from web.page_loading import page_loading_head_html
from web.gallery import (
    LOCAL_IMAGE_ROUTE,
    LOCAL_THUMBNAIL_ROUTE,
    build_gallery_page,
    build_recent_gallery,
)
from web.predictions import build_predictions_page
from web.visualisations import (
    FILTERED_PLOT_TYPES,
    FilteredPlotRunStore,
    VisualisationRunStore,
)

_visitor_mode = os.environ.get("WILDL_ID_VISITOR_MODE", "0")
if _visitor_mode not in {"0", "1"}:
    raise RuntimeError("WILDL_ID_VISITOR_MODE must be 0 or 1")
VISITOR_MODE = _visitor_mode == "1"

app = FastAPI()
visualisation_runs = VisualisationRunStore()
filtered_plot_runs = FilteredPlotRunStore()
logger = logging.getLogger(__name__)
LOCAL_TIMEZONE = ZoneInfo("Europe/Berlin")
ASSETS_DIRECTORY = Path(__file__).resolve().parent.parent / "docs" / "assets"
THUMBNAILS_DIRECTORY = Path(__file__).resolve().parent.parent / "thumbnails"
NOTIFICATION_TOPIC_FILE = topic_settings.TOPIC_PATHS["en-GB"]
TRANSLATIONS = i18n.default_catalogue()
LANGUAGE_COOKIE = "wildl_language"
LANGUAGE_UI_ENABLED = True
LANGUAGE_FLAGS = {
    "en-GB": (
        '<svg viewBox="0 0 60 30" xmlns="http://www.w3.org/2000/svg">'
        '<path fill="#012169" d="M0 0h60v30H0z"/>'
        '<path stroke="#fff" stroke-width="6" d="M0 0l60 30M60 0L0 30"/>'
        '<path stroke="#c8102e" stroke-width="2" d="M0 0l60 30M60 0L0 30"/>'
        '<path stroke="#fff" stroke-width="10" d="M30 0v30M0 15h60"/>'
        '<path stroke="#c8102e" stroke-width="6" d="M30 0v30M0 15h60"/>'
        '</svg>'
    ),
    "de": (
        '<svg viewBox="0 0 60 30" xmlns="http://www.w3.org/2000/svg">'
        '<path fill="#000" d="M0 0h60v10H0z"/>'
        '<path fill="#d00" d="M0 10h60v10H0z"/>'
        '<path fill="#ffce00" d="M0 20h60v10H0z"/>'
        '</svg>'
    ),
    "swabian": (
        '<svg viewBox="0 0 60 30" xmlns="http://www.w3.org/2000/svg">'
        '<path fill="#000" d="M0 0h60v15H0z"/>'
        '<path fill="#d00" d="M0 15h60v15H0z"/>'
        '</svg>'
    ),
    "ravensberg": (
        '<svg viewBox="0 0 60 30" xmlns="http://www.w3.org/2000/svg">'
        '<path fill="#c8102e" d="M0 0h60v30H0z"/>'
        '<path fill="#fff" d="M9 10l4 4 2-1 1-4 3-3 3 2-2 5 5 2 11-2 4-4 '
        '3-1 1-4 3 2 4-1 2 3-3 2-4 1-2 5-2 2 3 6-2 2-3-1-3-6-4 1 '
        '-2 6-4 1-1-2 2-6-6-1-2 5-4 2-2-2 3-5-3-4-3-2-3 2-3-1-2-4z"/>'
        '</svg>'
    ),
}


@app.post("/language/{language}")
def set_language(language: str, request: Request) -> Response:
    if not LANGUAGE_UI_ENABLED:
        raise HTTPException(status_code=404)
    if language not in i18n.LANGUAGES:
        raise HTTPException(status_code=422, detail="Unsupported language")
    response = Response(status_code=204)
    response.set_cookie(
        LANGUAGE_COOKIE, language, max_age=365 * 24 * 60 * 60,
        httponly=True, samesite="lax", secure=request.url.scheme == "https",
    )
    return response


@app.get("/assets/wildl-id-logo.svg")
@app.get("/assets/wildl-id-logo-fallback.svg")
def brand_logo_asset() -> Response:
    return Response(brand_svg("logo"), media_type="image/svg+xml", headers={"Cache-Control": "no-store"})


@app.get("/assets/wildl-id-icon.svg")
@app.get("/assets/wildl-id-icon-fallback.svg")
def brand_icon_asset() -> Response:
    return Response(brand_svg("icon"), media_type="image/svg+xml", headers={"Cache-Control": "no-store"})


@app.get("/apple-touch-icon.png")
def apple_touch_icon() -> Response:
    return Response(brand_icon_png(), media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/assets/camera-map-labels.js")
def camera_map_labels_asset() -> FileResponse:
    return FileResponse(
        Path(__file__).with_name("camera_map_labels.js"),
        media_type="text/javascript",
        headers={"Cache-Control": "no-store"},
    )


app.mount("/assets", StaticFiles(directory=ASSETS_DIRECTORY), name="brand-assets")
app.mount(
    LOCAL_IMAGE_ROUTE,
    StaticFiles(directory=IMAGES_DIR, check_dir=False),
    name="local-images",
)
app.mount(
    LOCAL_THUMBNAIL_ROUTE,
    StaticFiles(directory=THUMBNAILS_DIRECTORY, check_dir=False),
    name="local-thumbnails",
)


def add_brand_image(name: str, alt: str, classes: str) -> None:
    image = ui.image(f"/assets/wildl-id-{name}.svg").props(f'alt="{alt}"').classes(
        f"{classes} brand-image"
    )
    with image.add_slot("error"):
        ui.image(f"/assets/wildl-id-{name}-fallback.svg").props(
            f'alt="{alt}"'
        ).classes("absolute-full")


def add_brand_logo() -> None:
    link = ui.link(target="/").classes("block w-64 max-w-full mx-auto").mark("home-logo")
    link.props["aria-label"] = "wildl-id home"
    with link:
        add_brand_image("logo", "wildl-id logo", "w-full")


def current_language() -> str:
    return (
        i18n.language_or_default(context.client.request.cookies.get(LANGUAGE_COOKIE))
        if LANGUAGE_UI_ENABLED else i18n.DEFAULT_LANGUAGE
    )


def add_navigation(current_path: str) -> None:
    language = current_language()
    ui.colors(primary="#214a3a", positive=GREEN, warning=GOLD, negative=RED)
    ui.add_head_html('<link rel="apple-touch-icon" sizes="180x180" href="/apple-touch-icon.png">')
    ui.add_head_html(
        f"<style>:root {{ --wildl-red: {RED}; --wildl-gold: {GOLD}; "
        f"--wildl-green: {GREEN}; }}</style>"
    )
    ui.add_head_html(
        """<style>
        body {
            background: #f4f6f4;
        }
        .brand-image .q-img__content > div { background: transparent; padding: 0; }
        .nicegui-content { padding-left: 1.5rem; padding-right: 1.5rem; }
        .mobile-navigation { display: none !important; }
        @media (min-width: 640px) {
            .nicegui-content { padding-left: 3rem; padding-right: 3rem; }
        }
        @media (max-width: 640px) {
            .q-drawer { display: none !important; }
            .q-page-container { padding-left: 0 !important; }
            .nicegui-content { padding-top: 4rem; }
            .mobile-navigation {
                display: inline-flex !important;
                position: fixed;
                top: 0.5rem;
                left: 0.5rem;
                z-index: 100;
                background: #f4f6f4;
            }
        }
        a:not(.q-item):not(.q-btn) { color: #53675d; }
        a:not(.q-item):not(.q-btn):hover { color: #214a3a; }
        .palette-warning, .status-warning {
            color: color-mix(in srgb, var(--wildl-gold) 55%, black);
        }
        .q-notification.bg-positive, .q-notification.bg-warning { color: #1f2937; }
        .status-panel { border: 1px solid #dfe7df; border-radius: 14px;
                        box-shadow: 0 2px 10px #214a3a0d; padding: 1.25rem; }
        .gallery-thumbnail:hover, .gallery-thumbnail:focus-within {
            box-shadow: 0 0 0 2px #52694b66, 0 6px 16px #214a3a33;
            filter: brightness(1.05);
        }
        .gallery-thumbnail.visit-highlighted {
            outline: 3px solid var(--thumbnail-frame-colour);
            outline-offset: 0;
        }
        .visit-summary { display: none; }
        @media (hover: none) { .visit-summary { display: block; } }
        .q-drawer--mini .navigation-header {
            flex-direction: column;
            justify-content: center;
        }
        .navigation-drawer { display: flex; flex-direction: column; }
        .navigation-language .q-btn__content { justify-content: flex-start; }
        .q-drawer--mini .navigation-language .q-btn__content { justify-content: center; }
        .q-drawer--mini .navigation-language-label { display: none; }
        .language-flag { width: 26px; height: 13px; flex: none; line-height: 0; }
        .language-flag svg { width: 100%; height: 100%; }
        /* Stops seams between map tiles at fractional display scaling. */
        .leaflet-container img.leaflet-tile { outline: 1px solid transparent; }
        </style>"""
    )
    ui.add_head_html(f"<style>{species_config.emoji_font_css()}</style>")
    ui.add_head_html(connection_recovery_head_html(language))
    ui.add_head_html(page_loading_head_html(language))
    with (
        ui.left_drawer(value=True, bordered=True)
        .props("mini mini-width=64 width=240 behavior=desktop")
        .classes("navigation-drawer bg-gray-50 p-0 gap-2") as drawer
    ):

        def toggle_navigation() -> None:
            collapsed = not drawer.props.get("mini", False)
            drawer.props["mini"] = collapsed
            drawer.update()
            label = TRANSLATIONS.translate(
                language, "navigation.expand" if collapsed else "navigation.collapse"
            )
            toggle.props["aria-label"] = label
            toggle.props(f"aria-expanded={str(not collapsed).lower()}")
            toggle.props(f"icon={'chevron_right' if collapsed else 'chevron_left'}")

        # Fixed height keeps the navigation items in place when toggling.
        with (
            ui.element("div")
            .classes(
                "navigation-header w-full h-24 shrink-0 flex flex-nowrap "
                "items-center justify-between gap-1 px-2"
            )
            .mark("navigation-header")
        ):
            with ui.link(target="/").classes("q-mini-drawer-only"):
                add_brand_image("icon", "wildl-id home", "w-8 h-8")
            with ui.link(target="/").classes("q-mini-drawer-hide"):
                add_brand_image("logo", "wildl-id home", "w-40")
            toggle = (
                ui.button(
                    icon="chevron_right",
                    on_click=toggle_navigation,
                )
                .props("flat round aria-expanded=false")
                .mark("navigation-toggle")
            )
            toggle.props["aria-label"] = TRANSLATIONS.translate(
                language, "navigation.expand"
            )
            toggle.tooltip(TRANSLATIONS.translate(language, "navigation.toggle"))

        def add_navigation_items() -> None:
            for target, icon in (
                ("/", "home"),
                ("/review", "fact_check"),
                ("/gallery", "photo_library"),
                ("/chat", "chat"),
                ("/visualisations", "bar_chart"),
                ("/predictions", "show_chart"),
                ("/map", "map"),
                ("/ballistics", "track_changes"),
                ("/status", "monitor_heart"),
            ):
                if VISITOR_MODE and target in {"/review", "/status"}:
                    continue
                key = target.removeprefix("/") or "home"
                title = TRANSLATIONS.translate(language, f"navigation.{key}")
                description = TRANSLATIONS.translate(
                    language, f"navigation.description.{key}"
                )
                with (
                    ui.item()
                    .props(f'href="{target}" clickable')
                    .classes("min-h-12") as item
                ):
                    item.props["aria-label"] = title
                    if current_path == target:
                        item.props('active aria-current="page"')
                    with ui.item_section().props("avatar"):
                        ui.icon(icon).classes("text-2xl")
                    with ui.item_section():
                        ui.item_label(title)
                    ui.tooltip(f"{title}: {description}")

        async def change_language(selected: str) -> None:
            if selected not in i18n.LANGUAGES:
                raise ValueError("Unsupported language")
            await ui.run_javascript(
                "(async () => {"
                f"const response = await fetch('/language/' + {json.dumps(selected)}, "
                "{method: 'POST'});"
                "if (!response.ok) throw new Error('Language change failed');"
                "window.location.reload();"
                "})()"
            )

        def add_language_selector() -> None:
            names = {
                "en-GB": "English", "de": "Deutsch", "swabian": "Schwäbisch",
                "ravensberg": "Ravensberger Platt",
            }
            with ui.button().props("flat no-caps").classes(
                "navigation-language w-full px-3"
            ).mark("language-selector") as button:
                button.props["aria-label"] = (
                    f"{TRANSLATIONS.translate(language, 'language.label')}: {names[language]}"
                )
                ui.html(LANGUAGE_FLAGS[language], sanitize=False).classes(
                    "language-flag"
                ).props("aria-hidden=true")
                ui.label(TRANSLATIONS.translate(language, "language.label")).classes(
                    "navigation-language-label ml-2"
                )
                with ui.menu().props("auto-close"):
                    for code, name in names.items():
                        with ui.item(
                            on_click=lambda code=code: change_language(code)
                        ).props("clickable"):
                            with ui.item_section().props("avatar"):
                                ui.html(LANGUAGE_FLAGS[code], sanitize=False).classes(
                                    "language-flag"
                                ).props("aria-hidden=true")
                            with ui.item_section():
                                ui.item_label(name)

        with ui.list().classes("w-full grow"):
            add_navigation_items()
        if LANGUAGE_UI_ENABLED:
            add_language_selector()

    with (
        ui.button(icon="menu")
        .props("flat round")
        .classes("mobile-navigation")
        .mark("mobile-navigation-button")
    ) as mobile_button:
        mobile_button.props["aria-label"] = TRANSLATIONS.translate(
            language, "navigation.open"
        )
        with ui.menu().mark("mobile-navigation-menu"):
            with ui.list().classes("w-full"):
                add_navigation_items()
            if LANGUAGE_UI_ENABLED:
                add_language_selector()

    with ui.footer(fixed=False, bordered=True).classes("bg-transparent px-6 py-3"):
        with ui.row().classes("w-full justify-center gap-6 text-sm"):
            ui.link(
                TRANSLATIONS.translate(language, "navigation.homepage"),
                "https://robinweiss.de", new_tab=True,
            ).props(
                "rel='noopener noreferrer'"
            )
            ui.link(
                TRANSLATIONS.translate(language, "navigation.docs"),
                "https://robinweiss.de/wildlife/", new_tab=True,
            ).props(
                "rel='noopener noreferrer'"
            )
            ui.link(
                "GitHub", "https://github.com/rob-weiss/wildl-id", new_tab=True
            ).props("rel='noopener noreferrer'")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/notification-images/{filename}")
def notification_image(filename: str):
    path = notification_log.notification_image_path(filename)
    if path is None:
        raise HTTPException(status_code=404, detail="Notification image unavailable")
    return FileResponse(path)


def build_review_page(csv_path: Path = DEFAULT_CSV) -> None:
    add_brand_logo()
    language = current_language()
    try:
        reviewer = ReviewApp(
            csv_path,
            image_base_url=os.environ.get("WILDL_ID_IMAGE_BASE_URL"),
            language=language,
        )
        reviewer.build()
    except (OSError, ValueError, csv.Error) as error:
        ui.label(i18n.default_catalogue().translate(
            language, "review.data_unavailable"
        )).classes("text-lg font-semibold")
        ui.label(str(error))
        return


def build_default_review_page() -> None:
    build_review_page(DEFAULT_CSV)


def parse_summary_statistics(
    summary_text: str,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    metrics = []
    species_counts = []
    location_counts = []
    section = "metrics"
    for line in summary_text.splitlines():
        value = line.strip()
        if value == "SPECIES COUNTS:":
            section = "species"
            continue
        if value == "LOCATION COUNTS:":
            section = "locations"
            continue
        if section == "metrics" and ":" in value:
            metric, result = value.split(":", 1)
            if metric.strip() and result.strip():
                metrics.append({"metric": metric.strip(), "value": result.strip()})
            continue
        if section in {"species", "locations"}:
            fields = value.rsplit(maxsplit=1)
            if len(fields) == 2 and fields[1].isdigit():
                row = {"count": fields[1]}
                row["species" if section == "species" else "location"] = fields[0]
                (species_counts if section == "species" else location_counts).append(
                    row
                )
    if not metrics:
        raise ValueError("Summary statistics contain no metric rows")
    return metrics, species_counts, location_counts


def plot_display_name(path: Path, language: str = i18n.DEFAULT_LANGUAGE) -> str:
    stem = Path(path).stem
    if language == i18n.DEFAULT_LANGUAGE:
        return stem.replace("_", " ")
    match = re.fullmatch(r"(\d+)_(.+)", stem)
    if not match:
        return stem.replace("_", " ")
    number, name = match.groups()
    fixed = {
        "species_distribution": "distribution",
        "species_activity_patterns": "activity",
        "location_comparison": "locations",
        "individual_species_timelines": "timelines",
    }
    if name in fixed:
        return f"{number} {TRANSLATIONS.translate(language, f'visualisations.choice.{fixed[name]}')}"
    for suffix, key in (
        ("_sunset_activity_scatter", "sunset"),
        ("_sunrise_activity_scatter", "sunrise"),
        ("_daily_yearly_activity_pattern", "yearly"),
    ):
        if name.endswith(suffix):
            species = name.removesuffix(suffix).replace("_", " ")
            label = TRANSLATIONS.translate(
                language, f"visualisations.choice.{key}",
                species=species_config.species_name(species, language).capitalize(),
            )
            return f"{number} {label}"
    return stem.replace("_", " ")


def translated_summary_rows(metrics, species_counts, language):
    if language == i18n.DEFAULT_LANGUAGE:
        return metrics, species_counts
    metric_keys = {
        "Total Images": "total_images",
        "Images with Timestamps": "timestamped",
        "Unique Species": "species",
        "Unique Locations": "locations",
        "Date Range": "date_range",
        "Most Common Species": "common_species",
        "Most Active Location": "active_location",
    }
    translated_metrics = []
    for row in metrics:
        name = row["metric"]
        display = (
            TRANSLATIONS.translate(language, f"visualisations.metric.{metric_keys[name]}")
            if name in metric_keys else name
        )
        value = row["value"]
        if name == "Most Common Species":
            value = species_config.species_name(value, language)
        translated_metrics.append({**row, "display": display, "value": value})
    translated_species = [
        {**row, "display": species_config.species_name(row["species"], language)}
        for row in species_counts
    ]
    return translated_metrics, translated_species


def build_home_job_progress(language: str = i18n.DEFAULT_LANGUAGE):
    @ui.refreshable
    def job_progress() -> None:
        status = background.mail_job_status()
        if status.running_pid is None:
            return
        if status.progress is None:
            ui.label(TRANSLATIONS.translate(language, "home.progress.downloading")).classes(
                "text-sm text-gray-700"
            )
            ui.linear_progress(show_value=False).props("indeterminate").mark(
                "home-job-progress"
            )
            return
        done, total, remaining = status.progress
        ui.label(
            TRANSLATIONS.translate(
                language, "home.progress.labelling",
                done=done, total=total, remaining=remaining,
            )
        ).classes("text-sm text-gray-700")
        ui.linear_progress(value=done / total, show_value=False).mark(
            "home-job-progress"
        )

    job_progress()
    return job_progress.refresh


@ui.page("/", response_timeout=60)
async def home_page() -> None:
    language = current_language()
    add_navigation("/")
    with ui.column().classes("w-full max-w-3xl mx-auto p-4 sm:p-6 gap-6"):
        with ui.column().classes("w-full items-center gap-2 text-center"):
            add_brand_logo()
            ui.label(TRANSLATIONS.translate(language, "home.title")).classes(
                "text-2xl font-semibold"
            )
            ui.label(TRANSLATIONS.translate(language, "home.description")).classes(
                "text-base text-gray-700 max-w-xl"
            )
        if not VISITOR_MODE:
            status_summary(language, red_only=True, link_to_status=True)
        progress_refresh = await build_recent_gallery(
            DEFAULT_CSV,
            image_base_url=os.environ.get("WILDL_ID_IMAGE_BASE_URL"),
            after_heading=lambda: build_home_job_progress(language),
            show_review=not VISITOR_MODE,
            editable_labels=not VISITOR_MODE,
            language=language,
            thumbnail_base_url=(
                os.environ.get("WILDL_ID_THUMBNAIL_BASE_URL") or None
            ),
        )
        ui.timer(5, progress_refresh, immediate=False)
        await build_best_seats(DEFAULT_CSV, language)
        build_hunting_seasons(language)
        build_recent_notifications(language)
        if not VISITOR_MODE:
            ui.timer(5, status_summary.refresh)


def build_hunting_seasons(language: str = i18n.DEFAULT_LANGUAGE) -> None:
    translate = TRANSLATIONS.translate
    plural = TRANSLATIONS.plural
    start = date(2026, 4, 1)
    end = date(2027, 4, 1)
    total_days = (end - start).days
    seasons = (
        (
            "roe deer", "hunting.roe_bucks", "1 May – 31 Jan",
            date(2026, 5, 1), date(2027, 2, 1),
        ),
        (
            "roe deer", "hunting.roe_does", "1 Sep – 31 Jan",
            date(2026, 9, 1), date(2027, 2, 1),
        ),
        ("wild boar", "hunting.boar", "Year-round", start, end),
        (
            "badger", "hunting.badger_adults", "1 Aug – 31 Dec",
            date(2026, 8, 1), date(2027, 1, 1),
        ),
        (
            "badger", "hunting.badger_young", "1 Jun – 31 Dec",
            date(2026, 6, 1), date(2027, 1, 1),
        ),
        (
            "marten", "hunting.marten", "1 Oct – 15 Feb",
            date(2026, 10, 1), date(2027, 2, 16),
        ),
        (
            "fox", "hunting.fox_adults", "1 Jul – 15 Feb",
            date(2026, 7, 1), date(2027, 2, 16),
        ),
        (
            "fox", "hunting.fox_young", "16 Apr – 15 Feb",
            date(2026, 4, 16), date(2027, 2, 16),
        ),
        (
            "hare", "hunting.hare", "1 Oct – 31 Dec",
            date(2026, 10, 1), date(2027, 1, 1),
        ),
        (
            "pigeon", "hunting.pigeon", "1 Oct – 10 Feb",
            date(2026, 10, 1), date(2027, 2, 11),
        ),
        (
            "crow", "hunting.crow", "1 Aug – 15 Jan",
            date(2026, 8, 1), date(2027, 1, 16),
        ),
        ("raccoon", "hunting.raccoon", "Year-round", start, end),
    )
    rows = []
    for species, label_key, dates, season_start, season_end in seasons:
        if species not in HUNTABLE_SPECIES:
            continue
        label = html.escape(translate(language, label_key), quote=True)
        if dates != "Year-round":
            dates = (
                f"{format_date(season_start, language)} – "
                f"{format_date(season_end - timedelta(days=1), language)}"
            )
        else:
            dates = translate(language, "hunting.year_round")
        dates = html.escape(dates, quote=True)
        left = (season_start - start).days / total_days * 100
        width = (season_end - season_start).days / total_days * 100
        extension = ""
        if species == "fox":
            extension_left = (date(2027, 2, 16) - start).days / total_days * 100
            extension_width = (
                (date(2027, 3, 1) - date(2027, 2, 16)).days / total_days * 100
            )
            extension_title = translate(
                language, "hunting.extension",
                start=format_date(date(2027, 2, 16), language),
                end=format_date(date(2027, 2, 28), language),
            )
            extension = (
                f'<span title="{html.escape(extension_title, quote=True)}" '
                f'style="position:absolute;left:{extension_left:.3f}%;width:{extension_width:.3f}%;'
                f'height:12px;background:{GOLD};border-radius:0 4px 4px 0"></span>'
            )
        rows.append(
            '<div style="display:grid;grid-template-columns:190px 1fr;'
            'align-items:center;min-height:44px">'
            f'<div style="line-height:1.2;padding-right:8px">{html.escape(species_emoji(species))} {label}'
            f'<br><small style="color:#53675d;padding-left:1.8em">{dates}</small></div>'
            '<div style="position:relative;height:12px;background:#e8ede8;border-radius:4px">'
            f'<span title="{label}: {dates}" style="position:absolute;left:{left:.3f}%;'
            f'width:{width:.3f}%;height:12px;background:{GREEN};border-radius:4px"></span>'
            f'{extension}</div></div>'
        )
    months = (
        ("Apr", date(2026, 4, 1)), ("May", date(2026, 5, 1)),
        ("Jun", date(2026, 6, 1)), ("Jul", date(2026, 7, 1)),
        ("Aug", date(2026, 8, 1)), ("Sep", date(2026, 9, 1)),
        ("Oct", date(2026, 10, 1)), ("Nov", date(2026, 11, 1)),
        ("Dec", date(2026, 12, 1)), ("Jan", date(2027, 1, 1)),
        ("Feb", date(2027, 2, 1)), ("Mar", date(2027, 3, 1)),
    )
    month_labels = "".join(
        f'<span style="position:absolute;left:{(month - start).days / total_days * 100:.3f}%">'
        f'{html.escape(translate(language, f"month.{month.month}"))}</span>'
        for _, month in months
    )

    def today_marker(today: date) -> str:
        if not start <= today < end:
            return ""
        position = (today - start).days / total_days * 100
        label = html.escape(
            translate(language, "hunting.today", date=format_date(today, language)),
            quote=True,
        )
        return (
            '<div style="position:absolute;left:190px;right:0;top:0;bottom:32px;'
            'pointer-events:none;z-index:1">'
            f'<span aria-label="{label}" style="position:absolute;left:{position:.3f}%;'
            f'top:0;bottom:0;border-left:2px solid {RED}"></span></div>'
        )

    def summary_icons(today: date) -> str:
        if not start <= today < end:
            return html.escape(translate(language, "hunting.outside_period"))
        active = []
        seen = set()
        for species, _, _, season_start, season_end in seasons:
            if (
                species in HUNTABLE_SPECIES
                and species not in seen
                and season_start <= today < season_end
            ):
                seen.add(species)
                active.append(
                    f'<span title="{html.escape(translate(language, f"species.{species}"), quote=True)}" '
                    'style="font-size: 2rem; line-height: 1">'
                    f'{html.escape(species_emoji(species))}</span>'
                )
        return " ".join(active)

    def summary_forecast(today: date) -> str:
        if not start <= today < end:
            return ""
        entries = {}
        for species, _, _, season_start, season_end in seasons:
            if species in HUNTABLE_SPECIES:
                entries.setdefault(species, []).append(
                    (season_start, season_end - timedelta(days=1))
                )

        active = {
            species: [
                last_day
                for season_start, last_day in species_entries
                if season_start <= today <= last_day
            ]
            for species, species_entries in entries.items()
        }
        active = {species: dates for species, dates in active.items() if dates}
        openings = {}
        for species, species_entries in entries.items():
            if species in active:
                continue
            upcoming = [
                season_start
                for season_start, _ in species_entries
                if 1 <= (season_start - today).days <= 28
            ]
            if upcoming:
                openings[species] = min(upcoming)

        opening_groups: dict[int, list[str]] = {}
        for species, season_start in sorted(openings.items()):
            opening_groups.setdefault((season_start - today).days, []).append(species)

        ending_groups: dict[int, list[str]] = {}
        for species, last_days in active.items():
            last_day = max(last_days)
            days_left = (last_day - today).days + 1
            if days_left <= 28:
                ending_groups.setdefault(days_left, []).append(species)

        def format_groups(groups: dict[int, list[str]], kind: str) -> list[str]:
            items = []
            for days, group in sorted(groups.items()):
                names = [
                    f"{species_emoji(species)} "
                    f"{translate(language, f'species.{species}').capitalize()}"
                    for species in sorted(group)
                ]
                if len(names) > 1:
                    names_text = translate(
                        language, "hunting.species_and",
                        first=", ".join(names[:-1]), last=names[-1],
                    )
                else:
                    names_text = names[0]
                key = f"hunting.{kind}" + ("_group" if len(names) > 1 else "")
                item = plural(language, key, days, species=names_text)
                if kind == "ending" and days == 1:
                    item += translate(language, "hunting.last_day")
                items.append(item)
            return items

        opening_items = format_groups(opening_groups, "opening")
        ending_items = format_groups(ending_groups, "ending")

        lines = []
        if opening_items:
            lines.append(translate(
                language, "hunting.opening_soon", items=", ".join(opening_items)
            ))
        if ending_items:
            lines.append(translate(
                language, "hunting.ending_soon",
                items=", ".join(ending_items),
            ))
        if not lines:
            lines.append(translate(language, "hunting.no_changes"))
        return "".join(f"<div>{html.escape(line)}</div>" for line in lines)

    current_day = datetime.now(LOCAL_TIMEZONE).date()
    marker = today_marker(current_day)
    ui.add_head_html(
        '<style>'
        'details.hunting-seasons > summary { list-style: none; }'
        'details.hunting-seasons > summary::-webkit-details-marker { display: none; }'
        'details.hunting-seasons[open] .hunting-summary-icons { display: none; }'
        'details.hunting-seasons:not([open]) .hunting-summary-forecast { margin-top: 12px; }'
        'details.hunting-seasons[open] .hunting-seasons-toggle { transform: rotate(180deg); }'
        '</style>'
    )
    with ui.element("details").classes("hunting-seasons w-full").mark(
        "hunting-seasons-section"
    ):
        with ui.element("summary").classes("cursor-pointer"):
            with ui.element("div").classes(
                "flex items-center justify-between gap-3"
            ).mark("hunting-summary-heading"):
                ui.label(translate(language, "hunting.title")).classes(
                    "text-xl font-semibold"
                )
                ui.icon("expand_more").props('aria-hidden="true"').classes(
                    "hunting-seasons-toggle text-2xl rounded-full border "
                    "border-gray-400 text-gray-700"
                ).mark("hunting-seasons-toggle")
            icons = (
                ui.html(summary_icons(current_day))
                .classes("hunting-summary-icons mt-6")
                .mark("hunting-summary-icons")
            )
            forecast = (
                ui.html(summary_forecast(current_day))
                .classes("hunting-summary-forecast mt-1 text-sm text-gray-600")
                .mark("hunting-summary-forecast")
            )
        legend = translate(
            language, "hunting.legend",
            start=format_date(start, language),
            end=format_date(end - timedelta(days=1), language),
        )
        source_period = translate(
            language, "hunting.source_period",
            start=format_date(start, language),
            end=format_date(end - timedelta(days=1), language),
            published=format_date(date(2026, 4, 14), language),
            extension_start=format_date(date(2027, 2, 16), language),
            extension_end=format_date(date(2027, 2, 28), language),
        )
        chart = ui.html(
            f'<p style="color:#53675d;margin:12px 0">{html.escape(legend)}</p>'
            '<div style="overflow-x:auto;width:100%">'
            '<div style="min-width:680px;position:relative">'
            + marker
            + "".join(rows)
            + '<div style="display:grid;grid-template-columns:190px 1fr;margin-top:8px">'
            '<span></span><div style="position:relative;height:24px;font-size:12px;color:#53675d">'
            + month_labels
            + '</div></div></div></div>'
            '<details style="margin-top:12px;padding:12px;background:#edf3ed;border-radius:8px">'
            f'<summary style="cursor:pointer;font-weight:600">{html.escape(translate(language, "hunting.source_heading"))}</summary>'
            f'<p>{html.escape(source_period)}</p>'
            f'<p>{html.escape(translate(language, "hunting.exceptions"))}</p>'
            f'<p>{html.escape(translate(language, "hunting.disclaimer"))} '
            '<a href="https://www.landesjagdverband.de/fileadmin/Medien/LJV/Bilder/3__Jagdpraxis/Jagdzeiten/20260414_Jagdzeiten_2026.pdf" '
            f'target="_blank" rel="noopener noreferrer">{html.escape(translate(language, "hunting.document"))}</a>.</p>'
            '</details>',
        ).classes("w-full").mark("hunting-seasons-chart")

    def refresh_today() -> None:
        nonlocal current_day, marker
        today = datetime.now(LOCAL_TIMEZONE).date()
        if today != current_day:
            new_marker = today_marker(today)
            if marker:
                content = chart.content.replace(marker, new_marker, 1)
            else:
                content = chart.content.replace(
                    '<div style="min-width:680px;position:relative">',
                    '<div style="min-width:680px;position:relative">' + new_marker,
                    1,
                )
            chart.set_content(content)
            icons.set_content(summary_icons(today))
            forecast.set_content(summary_forecast(today))
            marker = new_marker
            current_day = today

    ui.timer(60, refresh_today, immediate=False)


def notification_image_source(
    notification, rows=(), local_images=None, image_base_url=None
):
    if notification.get("image_file"):
        return f"/notification-images/{notification['image_file']}"
    if notification.get("attachment_recorded"):
        return None
    try:
        message_time = datetime.strptime(
            notification.get("message"), "🕒 %d. %b %y %H:%M"
        )
    except (ValueError, TypeError):
        try:
            message_time = datetime.strptime(
                notification.get("message"), "%H:%M (%d-%m-%Y)"
            )
        except (ValueError, TypeError):
            return None
    matches = {}
    for row in rows:
        try:
            taken = datetime.fromisoformat(str(row.get("timestamp_exif") or ""))
        except ValueError:
            continue
        if taken.tzinfo is None:
            taken = taken.replace(tzinfo=CAMERA_TIME)
        taken = taken.astimezone(LOCAL_TIMEZONE)
        if taken.strftime("%d-%m-%Y %H:%M") != message_time.strftime(
            "%d-%m-%Y %H:%M"
        ):
            continue
        species = gallery.row_label(row).strip().casefold()
        title_suffixes = {
            f" {pluralize_species(species, count).capitalize()} at {row['location_id']}"
            for count in (1, 2)
        }
        if any(notification["title"].endswith(suffix) for suffix in title_suffixes):
            matches[image_key(row)] = row
    if len(matches) != 1:
        return None
    return gallery.image_source(
        next(iter(matches.values())),
        local_images or {},
        gallery.IMAGES_DIR,
        image_base_url,
    )


def notification_display_title(title: str) -> str:
    heading, separator, location = title.partition(" at ")
    if not separator:
        return title
    for label in sorted(species_config.LABEL_EMOJIS, key=len, reverse=True):
        for count in (1, 2):
            name = pluralize_species(label, count).capitalize()
            if heading.endswith(f" {name}"):
                return f"{species_emoji(label)} {name} at {location}"
    match = re.fullmatch(
        r"[\U0001f400-\U0001f43f\U0001f980-\U0001f9ae\U0001f54a\U0001face]"
        r"[\U0001f000-\U0001faff\u2600-\u27bf\u200d\ufe0e\ufe0f]* (.+)",
        heading,
    )
    if match:
        return f"{species_emoji(match[1])} {match[1]} at {location}"
    return title


def notification_topic(language: str = i18n.DEFAULT_LANGUAGE) -> tuple[str, str]:
    language = i18n.language_or_default(language)
    path = (
        NOTIFICATION_TOPIC_FILE if language == i18n.DEFAULT_LANGUAGE
        else NOTIFICATION_TOPIC_FILE.with_name(topic_settings.TOPIC_PATHS[language].name)
    )
    try:
        topic = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return "", "not ready (notification topic missing)"
    except (OSError, UnicodeError):
        logger.exception("Could not read notification topic file")
        return "", "unavailable (notification topic unreadable)"
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", topic):
        logger.error("Notification topic file contains an invalid topic")
        return "", "not ready (notification topic invalid)"
    return topic, "ready"


def notification_config_status() -> str:
    try:
        config = push_alerts._read_config(push_alerts.CONFIG_PATH)
    except FileNotFoundError:
        return "not ready (notification configuration missing)"
    except (OSError, UnicodeError, ValueError, TypeError):
        return "not ready (notification configuration invalid)"
    return "ready" if config["enabled"] else "disabled"


def notification_topics_status() -> str:
    for language in i18n.LANGUAGES:
        _, status = notification_topic(language)
        if status != "ready":
            return status
    return "ready"


def build_recent_notifications(language: str = i18n.DEFAULT_LANGUAGE) -> None:
    translate = TRANSLATIONS.translate
    topic, _ = notification_topic(language)
    summary_species = ", ".join(
        f"{species_emoji(name)} {species_config.species_name(name, language)}"
        for name in sorted(species_config.RECENT_SPECIES)
    )
    live_species = ", ".join(
        f"{species_emoji(name)} {species_config.species_name(name, language)}"
        for name in ("badger", "raccoon", "wild boar")
    )

    topic_text = topic or translate(language, "notification.no_topic")
    instructions = translate(language, "notification.tooltip", topic=topic_text)

    def report_copy(event: events.GenericEventArguments) -> None:
        copied = event.args is True
        ui.notify(
            translate(language, "notification.topic_copied" if copied else "notification.copy_failed"),
            type="positive" if copied else "negative",
        )

    with ui.row().classes("items-center gap-1"):
        ui.label(translate(language, "notification.latest")).classes("text-xl font-semibold")
        button = ui.button(icon="info_outline").props("flat round dense")
        button.props["aria-label"] = translate(language, "notification.setup")
        with button:
            ui.tooltip(instructions).mark("notification-setup-tooltip")
            with ui.menu().mark("notification-setup-menu"):
                with ui.column().classes("max-w-xs p-3 gap-2"):
                    ui.label(translate(language, "notification.setup_iphone")).classes("font-semibold")
                    ui.link(
                        translate(language, "notification.get_app"),
                        "https://apps.apple.com/app/ntfy/id1625396347",
                        new_tab=True,
                    )
                    ui.label(translate(language, "notification.instructions"))
                    with ui.row().classes("w-full items-center no-wrap gap-1"):
                        ui.label(topic_text).classes("select-all break-all font-medium min-w-0")
                        if topic:
                            copy = ui.button(icon="content_copy").props(
                                "flat round dense"
                            ).mark("notification-copy-topic")
                            copy.props["data-topic"] = topic
                            copy.props["aria-label"] = translate(language, "notification.copy_topic")
                            copy.tooltip(translate(language, "notification.copy_topic"))
                            copy.on(
                                "click", report_copy,
                                js_handler="""async event => {
                                    try {
                                        await navigator.clipboard.writeText(event.currentTarget.dataset.topic);
                                        emit(true);
                                    } catch {
                                        emit(false);
                                    }
                                }""",
                            )
                    ui.label(translate(language, "notification.summary_species", species=summary_species))
                    ui.label(translate(language, "notification.live_species", species=live_species))
                    ui.label(translate(language, "notification.topic_warning")).classes("text-xs text-gray-600")

    @ui.refreshable
    def notification_list() -> None:
        notifications = notification_log.recent_notifications(None, hours=24, language=language)
        if not notifications:
            ui.label(translate(language, "notification.none_24h")).classes(
                "text-sm text-gray-600"
            )
            return
        rows, local_images = [], {}
        if any(not item.get("attachment_recorded") for item in notifications):
            try:
                rows = gallery.load_rows(DEFAULT_CSV)
                local_images = gallery.image_paths(gallery.IMAGES_DIR)
            except OSError, ValueError, csv.Error:
                pass
        with ui.column().classes("w-full gap-2"):
            for notification in notifications:
                sent = notification["sent"].astimezone(LOCAL_TIMEZONE)
                with ui.card().classes("w-full gap-1"):
                    ui.label(notification_display_title(notification["title"])).classes("font-medium")
                    ui.label(notification["message"]).classes(
                        "text-sm whitespace-pre-line"
                    )
                    source = notification_image_source(
                        notification,
                        rows,
                        local_images,
                        os.environ.get("WILDL_ID_IMAGE_BASE_URL"),
                    )
                    if source:
                        with ui.link(target=source, new_tab=True).classes(
                            "w-full max-w-xl"
                        ):
                            image = ui.image(source).props("fit=contain").classes(
                                "w-full max-h-80"
                            ).mark("notification-image")
                            image.props["alt"] = translate(language, "notification.image")
                    ui.label(format_datetime(sent, language)).classes(
                        "text-xs text-gray-600"
                    )

    notification_list()
    ui.timer(60, notification_list.refresh, immediate=False)


@ui.page("/review")
def review_page() -> None:
    if VISITOR_MODE:
        raise HTTPException(status_code=404)
    add_navigation("/review")
    build_default_review_page()


@ui.page("/gallery", response_timeout=60)
async def gallery_page(
    location: str | None = None, q: str | None = None,
    hours: int | None = Query(default=None, ge=1, le=MAX_SIGHTING_DAYS * 24),
) -> None:
    add_navigation("/gallery")
    add_brand_logo()
    await build_gallery_page(
        DEFAULT_CSV, image_base_url=os.environ.get("WILDL_ID_IMAGE_BASE_URL"),
        location=location, search=q, hours=hours, language=current_language(),
        editable_labels=not VISITOR_MODE,
        thumbnail_base_url=(
            os.environ.get("WILDL_ID_THUMBNAIL_BASE_URL") or None
        ),
    )


@ui.page("/predictions", response_timeout=60)
async def predictions_page() -> None:
    add_navigation("/predictions")
    add_brand_logo()
    await build_predictions_page(DEFAULT_CSV, current_language())


@ui.page("/sightings-chat")
@ui.page("/chat")
def sightings_chat_page() -> None:
    add_navigation("/chat")
    add_brand_logo()
    sightings_chat.build_sightings_chat(DEFAULT_CSV)


@ui.page("/map")
async def camera_map_page() -> None:
    add_navigation("/map")
    add_brand_logo()
    await build_camera_map_page(DEFAULT_CSV, current_language())


@ui.page("/ballistics", response_timeout=60)
async def ballistics_page() -> None:
    add_navigation("/ballistics")
    add_brand_logo()
    await build_ballistics_page(current_language())


@ui.page("/status")
def status_page() -> None:
    if VISITOR_MODE:
        raise HTTPException(status_code=404)
    language = current_language()
    translate = TRANSLATIONS.translate
    add_navigation("/status")
    add_brand_logo()
    ui.add_head_html("""
        <style>
        .status-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
                       gap: 1rem; width: 100%; }
        .status-grid-wide { grid-column: 1 / -1; }
        .status-row { display: grid; grid-template-columns: minmax(8rem, 0.9fr) minmax(0, 1.3fr);
                      gap: 0.75rem; width: 100%; padding: 0.55rem 0;
                      border-bottom: 1px solid #edf1ed; }
        .status-row:last-child { border-bottom: 0; }
        .status-value { overflow-wrap: anywhere; min-width: 0; }
        .status-findings { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
                           gap: 0.5rem; width: 100%; }
        .status-finding { background: #f5f8f5; border: 1px solid #e3ebe3;
                          border-radius: 8px; overflow-wrap: anywhere; }
        .status-finding-attention {
            background: color-mix(in srgb, var(--wildl-gold) 10%, white);
            border-color: color-mix(in srgb, var(--wildl-gold) 40%, white);
        }
        @media (max-width: 700px) {
            .status-grid, .status-findings { grid-template-columns: minmax(0, 1fr); }
            .status-grid-wide { grid-column: auto; }
            .status-row { grid-template-columns: minmax(0, 1fr); gap: 0.15rem; }
        }
        </style>
    """)
    expanded_findings: dict[str, bool] = {}
    with ui.column().classes("w-full max-w-6xl mx-auto p-4 gap-4"):
        with ui.column().classes("gap-1"):
            ui.label(translate(language, "status.heading")).classes("text-2xl font-semibold")
            ui.label(translate(language, "status.description")).classes(
                "text-sm text-gray-600"
            )
        status_summary(language)
        with ui.card().classes("status-panel w-full gap-3"):
            ui.label(translate(language, "status.mail_job")).classes("text-lg font-semibold")
            with ui.row().classes("w-full items-center gap-3"):
                ui.switch(
                    translate(language, "status.automatic_minute"),
                    value=not background.mail_job_status().paused,
                    on_change=lambda event: job_control.set_paused(not event.value),
                ).mark("automatic-runs")
                run_button = ui.button(
                    translate(language, "status.run_now"),
                    icon="play_arrow",
                    on_click=lambda: start_mail_job(language),
                ).props("no-caps").mark("run-now")
                relabel_button = ui.button(
                    translate(language, "status.label_pending"),
                    icon="model_training",
                    on_click=lambda: start_labelling_job(language),
                ).props("outline no-caps").mark("relabel-now")
            mail_job_details(language)
        service_details(expanded_findings, language)
        build_notification_status(language)

    def refresh_mail_controls() -> None:
        idle = all(background.job_state(job) == "idle" for job in ("mail-job", "labelling"))
        run_button.set_enabled(idle)
        relabel_button.set_enabled(idle)

    refresh_mail_controls()
    ui.timer(5, mail_job_details.refresh)
    ui.timer(5, refresh_mail_controls)
    ui.timer(5, service_details.refresh)
    ui.timer(5, status_summary.refresh)


def translated_job_result(message: str, language: str) -> str:
    if language == i18n.DEFAULT_LANGUAGE:
        return message
    for job, title in background.JOB_TITLES.items():
        if not message.startswith(title + " "):
            continue
        suffix = message.removeprefix(title + " ")
        key = {
            "is already running": "action_running",
            "is already requested": "action_requested_already",
            "requested": "action_requested",
            "started": "action_started",
            "is not installed on this machine": "action_not_installed",
        }.get(suffix)
        if key:
            job_key = "mail" if job == "mail-job" else job.replace("-", "_")
            label = TRANSLATIONS.translate(language, f"status.action_{job_key}")
            return TRANSLATIONS.translate(language, f"status.{key}", job=label)
    return message


def start_mail_job(language: str = i18n.DEFAULT_LANGUAGE) -> None:
    ui.notify(translated_job_result(background.run_now(), language))
    mail_job_details.refresh()


def start_labelling_job(language: str = i18n.DEFAULT_LANGUAGE) -> None:
    ui.notify(translated_job_result(background.run_labelling_now(), language))
    mail_job_details.refresh()


def request_host_job(job: str, language: str = i18n.DEFAULT_LANGUAGE) -> None:
    ui.notify(translated_job_result(background.request_job(job), language))
    service_details.refresh()


def job_controls(job: str, label: str, language: str = i18n.DEFAULT_LANGUAGE) -> str:
    """Show a job's automatic-run switch and Run now button; return its state."""
    state = background.job_state(job)
    pause_file = job_control.pause_path(job)
    with ui.row().classes("w-full items-center gap-3"):
        ui.switch(
            label,
            value=not job_control.is_paused(pause_file),
            on_change=lambda event: job_control.set_paused(not event.value, pause_file),
        ).mark(f"automatic-{job}")
        button = ui.button(
            TRANSLATIONS.translate(language, "status.run_now"),
            icon="play_arrow", on_click=lambda: request_host_job(job, language),
        ).props("no-caps").mark(f"run-{job}")
        button.set_enabled(state == "idle")
    return state


def translated_status_event(event: str, language: str) -> str:
    if language == i18n.DEFAULT_LANGUAGE:
        return event
    for pattern, key, fields in (
        (r"Downloaded (\d+) images; skipped (\d+) duplicates",
         "event_downloaded", ("images", "duplicates")),
        (r"Moving (\d+) images to (.+)",
         "event_moving", ("count", "destination")),
        (r"Automatically labelling (\d+) of (\d+) pending images \(newest first\)",
         "event_labelling", ("count", "total")),
    ):
        if match := re.fullmatch(pattern, event):
            return TRANSLATIONS.translate(
                language, f"status.{key}", **dict(zip(fields, match.groups()))
            )
    fixed = {
        "No new images require automatic labelling.": "event_no_images",
        "Current model backfill completed.": "event_backfill_complete",
    }
    key = fixed.get(event)
    return TRANSLATIONS.translate(language, f"status.{key}") if key else event


@ui.refreshable
def mail_job_details(language: str = i18n.DEFAULT_LANGUAGE) -> None:
    translate = TRANSLATIONS.translate
    status = background.mail_job_status()
    if status.shared_job_pid is not None:
        state = translate(language, "status.shared_lock", pid=status.shared_job_pid)
    elif status.running_pid is None:
        state = translate(language, "status.idle")
    else:
        state = translate(language, "status.running_pid", pid=status.running_pid)
    if status.paused:
        state += translate(language, "status.paused_suffix")
    requested = any(
        background.job_state(job) == "requested" for job in ("mail-job", "labelling")
    )
    with ui.element("div").classes("w-full"):
        status_row(translate(language, "status.current_job"), state)
        if requested:
            status_row(translate(language, "status.manual_run"), translate(language, "status.requested"))
        if status.service_state:
            status_row(
                translate(language, "status.last_service_result"),
                translated_status(status.service_state, language),
                warning=status_needs_attention(status.service_state),
            )
        if status.last_activity:
            activity = status.last_activity.astimezone(LOCAL_TIMEZONE)
            status_row(translate(language, "status.last_activity"), format_datetime(activity, language))
        if status.progress:
            done, total, remaining = status.progress
            with ui.column().classes("w-full gap-1 mt-2"):
                ui.label(translate(
                    language, "status.progress", done=done, total=total, remaining=remaining
                )).classes(
                    "text-sm"
                )
                ui.linear_progress(value=done / total, show_value=False)
        if status.events:
            with ui.column().classes("w-full gap-1 mt-3"):
                ui.label(translate(language, "status.latest_run")).classes("text-sm font-semibold")
                for event in status.events:
                    ui.label(translated_status_event(event, language)).classes(
                        "text-sm text-gray-700"
                    )


def status_row(label: str, value: str, *, warning: bool = False) -> None:
    with ui.element("div").classes("status-row"):
        ui.label(label).classes("text-sm text-gray-600")
        classes = "status-value text-sm font-medium"
        if warning:
            classes += " status-warning"
        ui.label(value).classes(classes)


def status_needs_attention(value: str) -> bool:
    value = value.casefold()
    return value.startswith((
        "failed", "unavailable", "not ", "inactive", "activating", "deactivating",
        "disabled", "unknown", "locked", "stale",
    )) or "last result: exit-code" in value or "unavailable" in value


def translated_status(value: str, language: str) -> str:
    if language == i18n.DEFAULT_LANGUAGE:
        return value
    keys = {
        "ready (required credentials present)": "ready_credentials",
        "ready": "value_ready",
        "running": "value_running",
        "idle": "value_idle",
        "active (running)": "value_active_running",
        "active (waiting)": "value_active_waiting",
        "complete": "value_complete",
        "stale": "value_stale",
        "not run yet": "value_not_run",
        "not connected": "value_not_connected",
        "active (exited)": "value_active_exited",
        "previous complete check": "value_previous",
        "previous complete check (stale)": "value_previous_stale",
        "unavailable": "value_unavailable",
        "not installed": "value_not_installed",
        "unlocked": "value_unlocked",
        "locked": "value_locked",
        "Disabled": "disabled",
        "Not configured": "not_configured",
    }
    key = keys.get(value)
    if key:
        return TRANSLATIONS.translate(language, f"status.{key}")
    if match := re.fullmatch(r"running \(pid (\d+)\)", value):
        return TRANSLATIONS.translate(language, "status.running_pid", pid=match[1])
    if match := re.fullmatch(r"(unavailable|not ready) \((.*)\)", value):
        state, reason = match.groups()
        reasons = {
            "host status stale": "reason_host_stale",
            "host status missing": "reason_host_missing",
            "host readiness not configured": "reason_host_unconfigured",
            "notification topic missing": "reason_topic_missing",
            "notification topic invalid": "reason_topic_invalid",
            "notification topic unreadable": "reason_topic_unreadable",
            "notification configuration missing": "reason_config_missing",
            "notification configuration invalid": "reason_config_invalid",
            "result missing": "reason_result_missing",
        }
        if reason_key := reasons.get(reason):
            reason = TRANSLATIONS.translate(language, f"status.{reason_key}")
        return TRANSLATIONS.translate(
            language,
            "status.unavailable_detail" if state == "unavailable" else "status.not_ready_detail",
            detail=reason,
        )
    months = {
        TRANSLATIONS.translate("en-GB", f"month.{number}"):
        TRANSLATIONS.translate(language, f"month.{number}")
        for number in range(1, 13)
    }
    value = re.sub(
        r"(\d{1,2}\. )([A-Za-z]{3})( \d{2}(?: \d{2}:\d{2})?)",
        lambda match: match[1] + months.get(match[2], match[2]) + match[3],
        value,
    )
    if "; finished " in value:
        before, after = value.split("; finished ", 1)
        return (
            translated_status(before, language) + "; "
            + translated_status("finished " + after, language)
        )
    if value.startswith("idle; "):
        return (
            translated_status("idle", language) + "; "
            + translated_status(value.removeprefix("idle; "), language)
        )
    if match := re.fullmatch(r"last result: success \(exit (\d+)\)", value):
        return TRANSLATIONS.translate(language, "status.last_success", code=match[1])
    if match := re.fullmatch(r"connected \((\d+) connections?\)", value):
        return TRANSLATIONS.plural(language, "status.connected_count", int(match[1]))
    if match := re.fullmatch(r"ready \((.+)\)", value):
        return f"{TRANSLATIONS.translate(language, 'status.value_ready')} ({match[1]})"
    for prefix, translation in (
        ("finished ", "finished_prefix"),
        ("failed: ", "failed_prefix"),
        ("failed; ", "failed_semicolon"),
    ):
        if value.startswith(prefix):
            return TRANSLATIONS.translate(
                language, f"status.{translation}", detail=value.removeprefix(prefix)
            )
    return value


def translated_status_label(label: str, language: str) -> str:
    keys = {
        "Mail readiness": "mail_readiness",
        "Keyring": "keyring",
        "Chat model": "chat_model",
        "Chat bridge": "chat_bridge",
        "Tunnel startup": "tunnel_startup",
        "Tunnel credential": "tunnel_credential",
        "Tunnel connector": "tunnel_connector",
        "Tunnel connection": "tunnel_connection",
        "Notification configuration": "notification_configuration",
        "Notification topic": "notification_topic",
        "Mail job scheduler": "mail_scheduler",
        "Web app": "web_app",
        "Mail download and labelling": "mail_job",
        "Labelling": "labelling",
        "Image publishing": "image_publishing",
        "Data consistency": "consistency",
        "Data consistency check": "consistency_check",
        "Notification status": "notifications",
        "Notification sends": "notification_sends",
    }
    key = keys.get(label)
    return TRANSLATIONS.translate(language, f"status.{key}") if key else label


def service_status_checks() -> list[tuple[str, str]]:
    checks = []
    if os.environ.get("WILDL_ID_HOST_STATUS"):
        checks.extend((
            ("Mail readiness", background.mail_readiness()),
            ("Keyring", background.keyring_status()),
        ))
    if chat := background.chat_service_status():
        checks.extend(zip(("Chat model", "Chat bridge"), chat))
    if tunnel := background.tunnel_status():
        checks.extend(zip(
            ("Tunnel startup", "Tunnel credential", "Tunnel connector", "Tunnel connection"),
            tunnel,
        ))
    checks.extend((
        ("Notification configuration", notification_config_status()),
        ("Notification topic", notification_topics_status()),
        ("Mail job scheduler", background.agent_status(background.MAIL_AGENT)),
        ("Web app", background.agent_status(background.WEB_AGENT)),
    ))
    return checks


@ui.refreshable
def status_summary(
    language: str = i18n.DEFAULT_LANGUAGE,
    *,
    red_only: bool = False,
    link_to_status: bool = False,
) -> None:
    translate = TRANSLATIONS.translate
    checks = service_status_checks()
    mail = background.mail_job_status()
    if mail.service_state:
        checks.append(("Mail download and labelling", mail.service_state))
    if labelling := background.job_service_status("labelling"):
        checks.append(("Labelling", labelling))
    if image := background.image_publish_status():
        checks.extend(("Image publishing", state) for state in image)
    finding_notes: list[str] = []
    if schedule := background.consistency_schedule():
        checks.extend(("Data consistency", state) for state in schedule)
        result = background.consistency_result()
        checks.append(("Data consistency check", result["status"]))
        finding_notes = [
            translate(language, f"status.finding_{key}", count=finding["count"])
            for key, finding in result.get("findings", {}).items()
            if finding["count"]
        ]
    notification = notification_log.latest_status()
    notification_failed = notification is not None and bool(notification["failures"])
    if notification is not None and not notification["enabled"]:
        state = "Disabled" if notification_config_status() == "disabled" else "Not configured"
        checks.append(("Notification status", state))

    affected = list(dict.fromkeys(
        title for title, state in checks if status_needs_attention(state)
    ))
    attention_items = [translated_status_label(title, language) for title in affected]
    attention_items.extend(finding_notes)
    if notification_failed:
        attention_items.append(translated_status_label("Notification sends", language))
    failed = notification_failed or any(
        state.casefold().startswith("failed") or "last result: exit-code" in state.casefold()
        for _, state in checks
    )
    if failed:
        message, color, icon = translate(language, "status.summary_failed"), "red", "error"
    elif attention_items:
        message, color, icon = translate(language, "status.summary_warning"), "yellow", "warning"
    else:
        message, color, icon = translate(language, "status.summary_healthy"), "green", "check_circle"
    if red_only and color != "red":
        return
    with ui.card().classes(
        f"w-full gap-2 bg-{color}-100 text-{color}-900"
    ).props('role="status" aria-live="polite"').mark("status-summary"):
        with ui.row().classes("items-center gap-2"):
            ui.icon(icon).classes("text-2xl")
            ui.label(message).classes("text-lg font-semibold")
        if attention_items:
            labels = ", ".join(attention_items)
            ui.label(translate(language, "status.needs_attention", items=labels)).classes("text-sm")
            ui.label(translate(language, "status.see_details")).classes("text-sm")
        if link_to_status:
            ui.link(translate(language, "status.open_page"), "/status").classes("text-sm")


@ui.refreshable
def service_details(
    expanded_findings: dict[str, bool], language: str = i18n.DEFAULT_LANGUAGE
) -> None:
    translate = TRANSLATIONS.translate
    image_status = background.image_publish_status()
    with ui.element("div").classes("status-grid"):
        service_classes = "status-panel w-full gap-1"
        if image_status is None:
            service_classes += " status-grid-wide"
        with ui.card().classes(service_classes):
            ui.label(translate(language, "status.services")).classes("text-lg font-semibold")
            for title, state in service_status_checks():
                status_row(
                    translated_status_label(title, language), translated_status(state, language),
                    warning=status_needs_attention(state),
                )
        if image_status:
            with ui.card().classes("status-panel w-full gap-1"):
                ui.label(translate(language, "status.image_publishing")).classes(
                    "text-lg font-semibold"
                )
                if job_controls(
                    "image-publish", translate(language, "status.daily_publish"), language
                ) == "requested":
                    status_row(
                        translate(language, "status.manual_run"),
                        translate(language, "status.requested"),
                    )
                scheduler, next_run, result = image_status
                for label, state in (
                    ("scheduler", scheduler), ("next_publish", next_run), ("last_result", result)
                ):
                    status_row(
                        translate(language, f"status.{label}"),
                        translated_status(state, language),
                        warning=status_needs_attention(state),
                    )
        if schedule := background.consistency_schedule():
            with ui.card().classes("status-panel status-grid-wide w-full gap-2"):
                ui.label(translate(language, "status.consistency")).classes("text-lg font-semibold")
                if job_controls(
                    "data-consistency", translate(language, "status.daily_check"), language
                ) == "requested":
                    status_row(
                        translate(language, "status.manual_run"),
                        translate(language, "status.requested"),
                    )
                scheduler, next_run, job = schedule
                result = background.consistency_result()
                for label, state in (
                    ("scheduler", scheduler), ("next_check", next_run), ("job", job)
                ):
                    status_row(
                        translate(language, f"status.{label}"),
                        translated_status(state, language),
                        warning=status_needs_attention(state),
                    )
                status_row(
                    translate(language, "status.check_result"),
                    translated_status(result["status"], language), warning=result["status"] != "complete",
                )
                if checked := result.get("checked"):
                    status_row(
                        translate(language, "status.checked"),
                        format_datetime(datetime.fromtimestamp(checked, LOCAL_TIMEZONE), language),
                    )
                if result.get("findings_status"):
                    previous = datetime.fromtimestamp(result["findings_checked"], LOCAL_TIMEZONE)
                    status_row(
                        translate(language, "status.findings"),
                        f"{translated_status(result['findings_status'], language)}: {format_datetime(previous, language)}",
                    )
                if findings := result.get("findings"):
                    ui.label(translate(language, "status.findings")).classes("font-semibold mt-2")
                    with ui.element("div").classes("status-findings"):
                        for key in (
                            "duplicate_annotations", "differing_annotations",
                            "missing_originals", "local_only", "cloud_only",
                        ):
                            finding = findings[key]
                            heading = f"{translate(language, f'status.{key}')}: {finding['count']}"
                            classes = "status-finding"
                            if finding["count"]:
                                classes += " status-finding-attention"
                            if finding["examples"]:
                                def set_expanded(event, finding_key=key):
                                    expanded_findings[finding_key] = event.value

                                with ui.expansion(
                                    heading,
                                    value=expanded_findings.get(key, False),
                                    on_value_change=set_expanded,
                                ).classes(f"{classes} w-full").mark(f"finding-{key}"):
                                    for example in finding["examples"]:
                                        ui.label(example).classes("status-value text-xs text-gray-700")
                            else:
                                ui.label(heading).classes(f"{classes} text-sm p-3")
                    ui.label(translate(language, "status.one_sided")).classes("text-xs text-gray-600")


def build_notification_status(language: str = i18n.DEFAULT_LANGUAGE) -> None:
    translate = TRANSLATIONS.translate
    @ui.refreshable
    def notification_status() -> None:
        status = notification_log.latest_status()
        with ui.card().classes("status-panel w-full gap-1"):
            ui.label(translate(language, "status.notifications")).classes("text-lg font-semibold")
            recent = notification_log.recent_notifications(None, hours=24, language=language)
            status_row(translate(language, "status.last_24h"), translate(language, "status.sent", count=len(recent)))
            if status is None:
                ui.label(translate(language, "status.no_runs")).classes("text-sm text-gray-600")
                return
            status_row(
                translate(language, "status.configuration"),
                translate(language, "status.configured") if status["enabled"] else (
                    translate(language, "status.disabled") if notification_config_status() == "disabled"
                    else translate(language, "status.not_configured")
                ),
                warning=not status["enabled"],
            )
            checked = status["checked"].astimezone(LOCAL_TIMEZONE)
            status_row(translate(language, "status.last_run"), format_datetime(checked, language))
            status_row(translate(language, "status.last_run_sent"), translate(language, "status.sent", count=status["sent"]))
            failures = status["failures"]
            if failures:
                count = len(failures)
                status_row(translate(language, "status.failures"), TRANSLATIONS.plural(language, "status.failure_count", count), warning=True)
                for failure in failures:
                    ui.label(failure).classes("text-sm text-gray-700")
            else:
                status_row(translate(language, "status.failures"), translate(language, "status.no_failures"))

    notification_status()
    ui.timer(60, notification_status.refresh, immediate=False)


@ui.page("/visualisations")
def visualisations_page() -> None:
    language = current_language()
    translate = TRANSLATIONS.translate
    add_navigation("/visualisations")
    add_brand_logo()
    ui.label(translate(language, "navigation.visualisations")).classes("text-xl font-semibold")
    ui.label("Filter-based plots").classes("text-lg font-semibold mt-4")
    ui.label(
        "Enter filter terms as in the gallery to select the images. Daily/yearly "
        "charts create one plot per matching species; individual timelines "
        "compare all matching species. The female and male chart counts visits "
        "with a known sex, including predictions you have not reviewed. "
        "Sort order and result limits are ignored."
    ).classes("text-sm text-gray-600")
    with ui.row().classes("w-full items-center gap-2"):
        plot_filter = (
            ui.input("Plot filter", placeholder='e.g. "foxes in 2024"')
            .props("clearable")
            .classes("flex-grow")
        )
        plot_type = ui.select(
            FILTERED_PLOT_TYPES,
            value="daily-yearly",
            label="Plot type",
        ).classes("min-w-64")
        dynamic_button = ui.button("Generate filtered plot", icon="show_chart").props(
            "no-caps"
        )
    dynamic_status = ui.label().classes("text-sm text-gray-600")
    dynamic_spinner = ui.spinner(size="sm")
    dynamic_spinner.set_visibility(False)
    filtered_results = ui.column().classes("w-full gap-3")
    selected_plot = {"path": None}

    def show_filtered_results(preferred_path: Path | None = None) -> None:
        filtered_results.clear()
        available_plots = [
            (path, f"{plot_run.prompt or 'All images'} · {plot_display_name(path)}")
            for plot_run in filtered_plot_runs.runs
            if plot_run.language == language
            for path in plot_run.paths
        ]
        if not available_plots:
            selected_plot["path"] = None
            return
        options = {str(path): label for path, label in available_plots}
        selected_path = str(preferred_path or selected_plot["path"] or "")
        if selected_path not in options:
            selected_path = str(available_plots[-1][0])
        selected_plot["path"] = selected_path
        with filtered_results:
            chart_image = {}
            export_controls = ui.row().classes("gap-2")
            ui.select(
                options,
                value=selected_path,
                label="Filtered SVGs",
                on_change=lambda event: show_selected_plot(
                    event, chart_image, export_controls
                ),
            ).classes("w-full")
            chart_image["element"] = ui.image(selected_path).classes("w-full max-w-6xl")
            ui.button(
                "Remove selected SVG",
                icon="delete",
                on_click=remove_selected_plot,
            ).props("outline no-caps")
            show_visit_exports(selected_path, export_controls)

    def show_visit_exports(selected_path, export_controls) -> None:
        export_controls.clear()
        with export_controls:
            for name, title, marker in (
                ("visits.csv", "Visits CSV", "download-visits"),
                ("visit_images.csv", "Member images CSV", "download-visit-images"),
            ):
                path = Path(selected_path).parent / name
                if path.is_file():
                    ui.button(
                        title,
                        icon="download",
                        on_click=lambda path=path: ui.download(path),
                    ).props("outline no-caps").mark(marker)

    def show_selected_plot(event, chart_image, export_controls) -> None:
        selected_plot["path"] = event.value
        chart_image["element"].set_source(event.value)
        show_visit_exports(event.value, export_controls)

    async def remove_selected_plot() -> None:
        selected_path = selected_plot["path"]
        if selected_path is None:
            return
        path = Path(selected_path)
        plot_run = next(
            (run for run in filtered_plot_runs.runs if path in run.paths), None
        )
        if plot_run is None:
            dynamic_status.set_text("Selected SVG is no longer available")
            show_filtered_results()
            return
        await filtered_plot_runs.remove_plot(plot_run, path)
        dynamic_status.set_text("Filtered SVG removed")
        show_filtered_results()

    if filtered_plot_runs.runs:
        show_filtered_results()

    async def generate_filtered_plot() -> None:
        dynamic_button.disable()
        dynamic_spinner.set_visibility(True)
        dynamic_status.set_text("Generating filtered plot...")
        try:
            plot_run = await filtered_plot_runs.generate(
                DEFAULT_CSV,
                plot_filter.value or "",
                plot_type.value,
                language=language,
            )
            show_filtered_results(plot_run.paths[-1])
            run_count = sum(run.language == language for run in filtered_plot_runs.runs)
            dynamic_status.set_text(
                f"{len(plot_run.paths)} filtered SVG ready; "
                f"{run_count} runs retained"
            )
        except ValueError as error:
            dynamic_status.set_text(str(error))
        except Exception:
            logger.exception("Filtered plot generation failed")
            dynamic_status.set_text(
                "Filtered plot generation failed; see container logs for details."
            )
        finally:
            dynamic_spinner.set_visibility(False)
            dynamic_button.enable()

    dynamic_button.on_click(generate_filtered_plot)
    plot_filter.on("keydown.enter", generate_filtered_plot)

    ui.separator()
    ui.label(translate(language, "visualisations.activity_charts")).classes("text-lg font-semibold")
    status = ui.label()
    spinner = ui.spinner(size="lg")
    spinner.set_visibility(False)
    results = ui.column().classes("w-full gap-3")

    def show_results(output_directory: Path) -> None:
        summary_path = output_directory / "summary_statistics.txt"
        chart_paths = sorted(output_directory.glob("*.svg"))
        if not summary_path.is_file() or not chart_paths:
            status.set_text(translate(language, "visualisations.no_results"))
            return

        summary_text = summary_path.read_text(encoding="utf-8")
        try:
            metrics, species_counts, location_counts = parse_summary_statistics(
                summary_text
            )
            metrics, species_counts = translated_summary_rows(
                metrics, species_counts, language
            )
        except ValueError:
            logger.exception("Could not parse visualisation summary statistics")
            status.set_text(translate(language, "visualisations.summary_unavailable"))
            metrics, species_counts, location_counts = [], [], []
        results.clear()
        with results:
            chart_image = {}
            ui.select(
                {str(path): plot_display_name(path, language) for path in chart_paths},
                value=str(chart_paths[0]),
                label=translate(language, "visualisations.chart"),
                on_change=lambda event: chart_image["element"].set_source(event.value),
            ).classes("w-full")
            chart_image["element"] = ui.image(chart_paths[0]).classes("w-full")
            with ui.expansion(translate(language, "visualisations.summary")).classes("w-full"):
                ui.table(
                    columns=[
                        {
                            "name": "metric",
                            "label": translate(language, "visualisations.statistic"),
                            "field": "metric" if language == i18n.DEFAULT_LANGUAGE else "display",
                            "align": "left",
                        },
                        {
                            "name": "value",
                            "label": translate(language, "visualisations.value"),
                            "field": "value",
                            "align": "left",
                        },
                    ],
                    rows=metrics,
                    row_key="metric",
                ).props("flat bordered").classes("w-full")
                ui.label(translate(language, "visualisations.species_counts")).classes("font-medium mt-3")
                ui.table(
                    columns=[
                        {
                            "name": "species",
                            "label": translate(language, "chart.species"),
                            "field": "species" if language == i18n.DEFAULT_LANGUAGE else "display",
                            "align": "left",
                        },
                        {
                            "name": "count",
                            "label": translate(language, "chart.images"),
                            "field": "count",
                            "align": "right",
                        },
                    ],
                    rows=species_counts,
                    row_key="species",
                ).props("flat bordered").classes("w-full")
                ui.label(translate(language, "visualisations.location_counts")).classes("font-medium mt-3")
                ui.table(
                    columns=[
                        {
                            "name": "location",
                            "label": translate(language, "visualisations.location"),
                            "field": "location",
                            "align": "left",
                        },
                        {
                            "name": "count",
                            "label": translate(language, "chart.images"),
                            "field": "count",
                            "align": "right",
                        },
                    ],
                    rows=location_counts,
                    row_key="location",
                ).props("flat bordered").classes("w-full")

    if output_directory := visualisation_runs.directory_for(language):
        show_results(output_directory)

    async def generate() -> None:
        spinner.set_visibility(True)
        status.set_text(translate(language, "visualisations.generating"))
        try:
            output_directory = await visualisation_runs.generate(DEFAULT_CSV, language=language)
            if output_directory is None:
                status.set_text(translate(language, "visualisations.failed"))
                return
            show_results(output_directory)
            status.set_text(translate(language, "visualisations.ready"))
        except Exception:
            logger.exception("Visualisation generation failed")
            status.set_text(translate(language, "visualisations.error"))
            ui.notify(
                translate(language, "visualisations.error"),
                type="negative",
            )
        finally:
            spinner.set_visibility(False)

    ui.timer(0.1, generate, once=True)


ui.run_with(
    app,
    title="wildl-id | Wildlife Identification",
    favicon=ASSETS_DIRECTORY / "wildl-id-icon.svg",
    mount_path="/",
    reconnect_timeout=30,
)
