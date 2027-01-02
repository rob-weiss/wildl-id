"""Browser-based wildlife image label reviewer."""

import argparse
import ast
import html
import math
import textwrap
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from nicegui import app, events, run, ui
from PIL import Image
from src import i18n

from .colours import GOLD, GREEN, RED
from .label_data import (
    SEXES,
    effective_sex,
    needs_model_review,
    needs_sex_review,
    sex_label,
)
from .remove_empty_images import (
    IRRELEVANT_KEEP_SPECIES,
    non_game_images,
    remove_empty_images,
)
from .review_labels import (
    DEFAULT_CSV,
    MODE_OPTIONS,
    LabelReview,
    bounding_box_color,
    box_from_drag,
)
from .species import GAME_SPECIES, LABEL_EMOJIS, emoji_font_css, species_emoji, species_name

IMAGES_DIR = Path(__file__).resolve().parents[2] / "images"
# Upcoming queue positions (relative to the current one) fetched in the background.
PREFETCH_AHEAD = (1, 2)
# Keys that never collide with the letter and digit species shortcuts.
SEX_KEYS = (",", ".", "-")


def display_label(label, language="en-GB"):
    label = str(label).strip()
    return f"{species_emoji(label)} {species_name(label, language)}"


def format_annotation(true_label, predicted_label, language="en-GB"):
    true_label = str(true_label or "").strip()
    predicted_label = str(predicted_label or "").strip()
    if true_label:
        if not predicted_label:
            heading = i18n.default_catalogue().translate(language, "annotation.true")
            return f"🏷️ {heading}: {display_label(true_label, language)}"
        if true_label.casefold() == predicted_label.casefold():
            return display_label(true_label, language)
        catalogue = i18n.default_catalogue()
        true_heading = catalogue.translate(language, "annotation.true")
        predicted_heading = catalogue.translate(language, "annotation.predicted")
        return (
            f"🏷️ {true_heading}: {display_label(true_label, language)} | "
            f"{predicted_heading}: {display_label(predicted_label, language)}"
        )
    if not predicted_label:
        return ""
    return f"🏷️ {display_label(predicted_label, language)}"


def with_sex(label, row, language="en-GB"):
    """Append the row's known sex to an annotation, marking the unreviewed or
    replaced automatic finding as predicted."""
    shown = effective_sex(row)
    if not label or shown == "unknown":
        return label
    automatic = effective_sex({**row, "manual_sex": ""})
    text = sex_label(shown, language)
    if automatic != "unknown":
        heading = i18n.default_catalogue().translate(language, "annotation.predicted")
        predicted = f"{heading}: {sex_label(automatic, language)}"
        if not str(row.get("manual_sex") or "").strip():
            text = predicted
        elif shown != automatic:
            text = f"{text} ({predicted})"
    return f"{label} · {text}"


def cloud_image_url(
    image_path: Path, images_root: Path, base_url: str | None
) -> str | None:
    if not base_url or not base_url.strip():
        return None
    try:
        relative_path = image_path.resolve().relative_to(images_root.resolve())
    except ValueError:
        return None
    return f"{base_url.rstrip('/')}/{quote(relative_path.as_posix(), safe='/')}"


def _valid_box(box):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    if not all(isinstance(item, (int, float)) and math.isfinite(item) for item in box):
        return None
    if not all(0 <= item <= 1 for item in box) or box[2] <= 0 or box[3] <= 0:
        return None
    return box


def parse_box(value):
    try:
        box = ast.literal_eval(value or "")
    except ValueError, SyntaxError, TypeError:
        return None
    return _valid_box(box)


def parse_boxes(value):
    try:
        boxes = ast.literal_eval(value or "")
    except ValueError, SyntaxError, TypeError:
        return []
    if not isinstance(boxes, (list, tuple)):
        return []
    return [box for box in boxes if _valid_box(box) is not None]


def row_boxes(row):
    """Labelled box first, then further detections of the same class."""
    box = parse_box(row.get("box", ""))
    if box is None:
        return []
    return [box, *parse_boxes(row.get("additional_boxes", ""))]


def box_overlay_svg(
    row, image_size, prediction=None, display_size=None, zoom_scale=1, show_label=True,
    language="en-GB",
):
    image_width, image_height = image_size
    display_width, display_height = display_size or image_size
    scale_x = image_width / display_width
    scale_y = image_height / display_height
    boxes = row_boxes(row)
    if not boxes:
        return ""
    x_center, y_center, width, height = boxes[0]
    left = (x_center - width / 2) * image_width
    top = (y_center - height / 2) * image_height
    manual_label = str(row.get("manual_label") or "").strip()
    if prediction:
        true_label = manual_label or prediction["true_label"]
        predicted_label = prediction["predicted_label"]
    else:
        true_label = manual_label
        predicted_label = row["class"]
    color = bounding_box_color(predicted_label, true_label, row)
    stroke_width = 4 / zoom_scale
    outline = "".join(
        f'<rect x="{(box_x - box_w / 2) * image_width:.1f}" '
        f'y="{(box_y - box_h / 2) * image_height:.1f}" '
        f'width="{box_w * image_width:.1f}" '
        f'height="{box_h * image_height:.1f}" fill="none" stroke="{color}" '
        f'stroke-width="{stroke_width:g}" vector-effect="non-scaling-stroke" />'
        for box_x, box_y, box_w, box_h in boxes
    )
    if not show_label:
        return outline
    label = with_sex(
        format_annotation(true_label, predicted_label, language), row, language
    )
    if not label:
        return outline
    font_size = 16
    padding_x = round(font_size * 0.45)
    line_height = round(font_size * 1.5)
    characters_per_line = max(
        1, int((display_width - padding_x * 2) / (font_size * 0.65))
    )
    lines = textwrap.wrap(label, width=characters_per_line)
    label_height = line_height * len(lines)
    label_width = min(
        display_width,
        max(
            width * display_width / 2,
            font_size * 6,
            max(map(len, lines)) * font_size * 0.65 + padding_x * 2,
        ),
    )
    label_left = min(
        max(0, left / scale_x - stroke_width * zoom_scale / 2),
        display_width - label_width,
    )
    label_top = max(0, top / scale_y - label_height - round(font_size * 0.25))
    escaped_label = "".join(
        f'<tspan x="{padding_x}" dy="{line_height if index else 0}">'
        f"{html.escape(line, quote=False)}</tspan>"
        for index, line in enumerate(lines)
    )
    return outline + (
        f'<g transform="translate({label_left * scale_x:.1f} '
        f'{label_top * scale_y:.1f}) scale({scale_x} {scale_y})">'
        '<rect x="0" y="0" '
        f'width="{label_width:.1f}" height="{label_height}" rx="2" '
        f'fill="{color}" />'
        f'<text x="{padding_x}" y="{round(font_size * 1.12)}" '
        f'fill="{"#1f2937" if color in (GOLD, GREEN) else "white"}" font-size="{font_size}" font-weight="bold">'
        f"{escaped_label}</text></g>"
    )


class ZoomViewer(
    ui.element,
    component="review_zoom.js",
    esm={"@panzoom/panzoom": "vendor"},
):
    pass


class ReviewApp:
    def __init__(self, csv_path, images_dir=None, image_base_url=None, language="en-GB"):
        self.review = LabelReview(csv_path, images_dir)
        self.image_base_url = image_base_url
        self.language = i18n.language_or_default(language)
        self.current_index = None
        self.current_image_path = None
        self.image_size = None
        self.display_size = None
        self.zoom_scale = 1
        self.overlay_inputs = None
        self.loaded_image_path = None
        self.prefetched_urls = {}
        self.drag_start = None
        self.box_history = []
        self.label_buttons = []
        self.sex_buttons = {}
        self.cleanup_dialog_open = False
        self.focus_subject = False
        self.image_mode = "box"

    def text(self, key, **values):
        return i18n.default_catalogue().translate(self.language, f"review.{key}", **values)

    def count_text(self, key, count, **values):
        return i18n.default_catalogue().plural(
            self.language, f"review.{key}", count, **values
        )

    def build(self):
        ui.add_head_html(f"<style>{emoji_font_css()}</style>")
        self.keyboard = ui.keyboard(on_key=self.on_key, repeating=True)
        ui.add_head_html(
            """<script>
            document.addEventListener('mousedown', event => {
                if (event.target instanceof Element && event.target.closest('.q-btn')) {
                    event.preventDefault();
                }
            }, true);
            document.addEventListener('keydown', event => {
                const button = document.getElementById('focus-subject-button');
                if (button && document.activeElement === button &&
                    event.key.toLowerCase() === 'z' && !event.repeat &&
                    !event.altKey && !event.ctrlKey && !event.metaKey) {
                    event.preventDefault();
                    button.click();
                }
            }, true);
            </script>"""
        )
        self.keyboard.on(
            "key",
            js_handler="""payload => {
                if (payload.action === 'keydown' && payload.code === 'Space' &&
                    !payload.altKey && !payload.ctrlKey && !payload.metaKey) {
                    payload.event.preventDefault();
                }
            }""",
        )
        ui.add_head_html(
            """<style>
            body { background: #f4f6f4; }
            .review-viewport { background: #e5e7e5; }
            </style>"""
        )
        with ui.column().classes("w-full min-h-screen p-4 gap-3"):
            with ui.row().classes("w-full items-center justify-between gap-4"):
                ui.label(self.text("title")).classes("text-xl font-semibold")
                run_name = self.review.latest_model_name or self.text("no_validation")
                self.run_label = ui.label(run_name).classes("text-sm text-gray-600")
                self.mode_select = (
                    ui.select(
                        {
                            MODE_OPTIONS[0]: self.text("mode_unseen"),
                            MODE_OPTIONS[1]: self.text("mode_incorrect"),
                            MODE_OPTIONS[5]: self.text("mode_unsexed"),
                        },
                        value=self.review.mode,
                        label=self.text("mode"),
                        on_change=lambda event: self.change_mode(event.value),
                    )
                    .props("outlined dense")
                    .classes("w-64")
                )
                self.exclude_true_labels_select = (
                    ui.select(
                        {},
                        value=sorted(self.review.excluded_true_labels),
                        label="Exclude true labels",
                        multiple=True,
                        clearable=True,
                        on_change=lambda event: self.change_excluded_true_labels(
                            event.value
                        ),
                    )
                    .props("outlined dense use-chips")
                    .classes("w-64 max-w-full")
                )

            with ui.row().classes("w-full items-start gap-4 flex-wrap"):
                with ui.column().classes("grow min-w-0").style("flex-basis: 600px"):
                    with ui.row().classes("w-full items-center gap-1"):
                        zoom_in = ui.button(
                            icon="zoom_in",
                            on_click=lambda: self.viewer.run_method("zoomIn"),
                        ).props("flat round dense")
                        zoom_in.props["aria-label"] = self.text("zoom_in")
                        zoom_in.tooltip(self.text("zoom_in"))
                        zoom_out = ui.button(
                            icon="zoom_out",
                            on_click=lambda: self.viewer.run_method("zoomOut"),
                        ).props("flat round dense")
                        zoom_out.props["aria-label"] = self.text("zoom_out")
                        zoom_out.tooltip(self.text("zoom_out"))
                        fit = ui.button(icon="fit_screen", on_click=self.fit_image).props(
                            "flat round dense"
                        )
                        fit.props["aria-label"] = self.text("fit")
                        fit.tooltip(self.text("fit"))
                        self.subject_zoom_button = (
                            ui.button(
                                self.text("focus"),
                                icon="center_focus_strong",
                                on_click=self.toggle_subject_focus,
                            )
                            .props(
                                "outline no-caps id=focus-subject-button aria-pressed=false"
                            )
                            .tooltip(self.text("focus_shortcut"))
                        )
                        self.subject_zoom_button.props["aria-label"] = self.text("focus_subject")
                        ui.toggle(
                            {"box": self.text("box"), "pan": self.text("pan")},
                            value="box",
                            on_change=lambda event: self.set_image_mode(event.value),
                        ).props("dense no-caps").classes("ml-auto")
                    self.viewer = (
                        ZoomViewer()
                        .classes("w-full")
                        .style("height: min(70vh, 680px); cursor: crosshair")
                    )
                    self.viewer.on("viewport", self.on_image_resize)
                    with self.viewer:
                        self.image = (
                            ui.interactive_image(
                                size=None,
                                events=["mousedown", "mouseup"],
                                on_mouse=self.on_image_mouse,
                            )
                            .classes("review-image")
                            .style("width: 100%; height: 100%; cursor: inherit")
                        )
                    self.empty_message = ui.label().classes("text-gray-700")
                    # Hidden holder for <link rel="prefetch"> hints to upcoming images.
                    self.prefetch_holder = ui.element("div").style("display: none")
                    self.metadata_heading = ui.label(self.text("metadata")).classes(
                        "font-medium mt-2"
                    )
                    self.metadata = ui.grid(columns="max-content 1fr").classes(
                        "w-full gap-x-4 gap-y-0 text-sm"
                    )
                with ui.column().classes("w-80 max-w-full shrink-0 gap-2"):
                    self.counter = ui.label()
                    self.image_name = ui.label().classes("font-medium break-all")
                    self.prediction = ui.label().classes("text-gray-700")
                    with ui.row().classes("w-full gap-1"):
                        for sex, key in zip(SEXES, SEX_KEYS):
                            self.sex_buttons[sex] = ui.button(
                                f"{sex_label(sex, self.language)} [{key}]",
                                on_click=lambda sex=sex: self.choose_sex(sex),
                            ).props("outline no-caps dense")
                    with ui.row().classes("w-full gap-2"):
                        self.accept_button = ui.button(
                            self.text("accept"), icon="check", on_click=self.accept
                        ).props("unelevated no-caps")
                        self.keep_manual_button = ui.button(
                            self.text("keep_manual"),
                            icon="push_pin",
                            on_click=self.keep_manual_label,
                        ).props("outline no-caps")
                        self.keep_manual_button.set_visibility(False)
                    with ui.row().classes("w-full gap-2"):
                        self.undo_button = ui.button(
                            self.text("undo_label"), icon="undo", on_click=self.undo_label
                        ).props("outline no-caps")
                        self.undo_box_button = ui.button(
                            self.text("undo_box"), icon="undo", on_click=self.undo_box
                        ).props("outline no-caps")
                    with ui.row().classes("w-full gap-2"):
                        self.remove_irrelevant_button = (
                            ui.button(
                                self.text("remove_irrelevant"),
                                icon="delete",
                                on_click=self.confirm_remove_irrelevant,
                            )
                            .props("outline no-caps")
                            .style(f"color: {RED}")
                        )
                    ui.label(self.text("labels")).classes("font-medium mt-2")
                    with ui.grid(columns=2).classes("w-full gap-2"):
                        labels = sorted(
                            (
                                label
                                for label in self.review.shortcuts.values()
                                if label != "vehicle"
                            ),
                            key=lambda label: (
                                label not in GAME_SPECIES,
                                {"unknown": 1, "none": 2}.get(label, 0),
                                label.casefold(),
                            ),
                        )
                        shortcuts = {
                            label: key for key, label in self.review.shortcuts.items()
                        }
                        for label in labels:
                            caption = f"{display_label(label, self.language)} [{shortcuts[label]}]"
                            button = ui.button(
                                caption,
                                on_click=lambda label=label: self.choose_label(label),
                            ).props("outline no-caps dense")
                            self.label_buttons.append(button)
                    self.custom_label = ui.input(label=self.text("other_label")).classes(
                        "w-full"
                    )
                    self.custom_label.on(
                        "keydown.enter", lambda event: self.save_custom_label()
                    )
                    self.save_label_button = ui.button(
                        self.text("save_label"), icon="save", on_click=self.save_custom_label
                    ).props("unelevated no-caps")
        self.undo_box_button.disable()
        self.refresh()

    def image_path_for(self, row):
        original = self.review.original_path(row)
        if original is not None:
            return original
        annotated = self.review.images_dir / f"{row['location_id']}_{row['image_file']}"
        return annotated if annotated.is_file() else None

    def refresh(self):
        self.run_label.set_visibility(self.review.mode.startswith("Latest model"))
        self.exclude_true_labels_select.set_visibility(
            self.review.mode == "Latest model incorrect"
        )
        self.exclude_true_labels_select.set_options(
            {
                label: display_label(label)
                for label in sorted(
                    set(self.review.true_labels) | self.review.excluded_true_labels
                )
            }
        )
        self.keep_manual_button.set_visibility(
            self.review.mode == "Latest model incorrect"
        )
        self.undo_button.set_enabled(bool(self.review.history))
        self.show_sex(None)
        self.show_metadata(None)
        if not self.review.pending:
            self.current_index = None
            self.current_image_path = None
            self.loaded_image_path = None
            self.image.set_visibility(False)
            self.viewer.set_visibility(False)
            self.empty_message.set_text(self.text("no_matching"))
            self.empty_message.set_visibility(True)
            self.counter.set_text(self.count_text("image_count", 0))
            self.image_name.set_text("")
            self.prediction.set_text("")
            self.accept_button.disable()
            self.keep_manual_button.disable()
            for button in self.label_buttons:
                button.disable()
            return
        if self.review.position >= len(self.review.pending):
            self.current_index = None
            self.current_image_path = None
            self.loaded_image_path = None
            self.image.set_visibility(False)
            self.viewer.set_visibility(False)
            self.empty_message.set_text(self.text("all_checked"))
            self.empty_message.set_visibility(True)
            self.counter.set_text(self.count_text("image_count", len(self.review.pending)))
            self.image_name.set_text("")
            self.prediction.set_text("")
            self.accept_button.disable()
            self.keep_manual_button.disable()
            for button in self.label_buttons:
                button.disable()
            return

        self.current_index = self.review.pending[self.review.position]
        row = self.review.rows[self.current_index]
        self.viewer._props.update(
            {
                "imageKey": f"{row['location_id']}/{row['image_file']}",
                "subject": parse_box(row.get("box", "")),
                "focusSubject": self.focus_subject,
                "interactionMode": self.image_mode,
            }
        )
        self.current_image_path = self.image_path_for(row)
        self.counter.set_text(self.count_text("image_count", len(self.review.pending)))
        self.image_name.set_text(f"{row['location_id']} / {row['image_file']}")
        prediction = (
            None if self.review.mode == "Unseen" else self.prediction_for_row(row)
        )
        if prediction:
            label = format_annotation(
                prediction["true_label"], prediction["predicted_label"], self.language
            )
        else:
            manual_label = str(row.get("manual_label") or "").strip()
            predicted_label = str(row.get("class") or "").strip()
            if (
                manual_label and not predicted_label
                or needs_sex_review(row)
                or self.review.mode == "Roe deer without sex"
            ):
                label = format_annotation(manual_label, predicted_label, self.language)
            elif manual_label:
                heading = i18n.default_catalogue().translate(
                    self.language, "annotation.predicted"
                )
                label = f"🏷️ {heading}: {display_label(predicted_label, self.language)}"
            else:
                label = format_annotation("", predicted_label, self.language)
        self.prediction.set_text(with_sex(label, row, self.language))
        self.show_metadata(row)
        self.empty_message.set_visibility(self.current_image_path is None)
        if self.current_image_path is None:
            self.empty_message.set_text(self.text("image_not_found"))
            self.image.set_visibility(False)
            self.viewer.set_visibility(False)
        else:
            try:
                with Image.open(self.current_image_path) as source:
                    self.image_size = source.size
                self.viewer._props["imageSize"] = list(self.image_size)
                if self.current_image_path != self.loaded_image_path:
                    self.image.set_source(self.current_image_path)
                    self.loaded_image_path = self.current_image_path
                self.overlay_inputs = (row, prediction)
                self.update_overlay()
                self.prefetch_upcoming()
                self.image.set_visibility(True)
                self.viewer.set_visibility(True)
            except (OSError, ValueError) as error:
                self.empty_message.set_text(self.text("cannot_open", error=str(error)))
                self.empty_message.set_visibility(True)
                self.image.set_visibility(False)
                self.viewer.set_visibility(False)
            self.viewer.update()
        self.accept_button.enable()
        self.keep_manual_button.set_enabled(
            self.review.mode == "Latest model incorrect"
            and bool(self.manual_label_for_row(row))
        )
        for button in self.label_buttons:
            button.enable()
        self.show_sex(effective_sex(row))

    def show_metadata(self, row):
        """List every non-empty CSV value of the shown image."""
        self.metadata.clear()
        with self.metadata:
            for column, value in (row or {}).items():
                if str(value or "").strip():
                    ui.label(column).classes("text-gray-600")
                    ui.label(str(value)).classes("break-all")
        self.metadata_heading.set_visibility(bool(row))

    def show_sex(self, selected):
        """Highlight the shown sex, or disable the buttons when there is no image."""
        for sex, button in self.sex_buttons.items():
            active = sex == selected
            button.props(
                "unelevated" if active else "outline",
                remove="outline" if active else "unelevated",
            ).props(f"aria-pressed={str(active).lower()}")
            button.set_enabled(selected is not None)

    def choose_sex(self, sex):
        try:
            self.review.choose_sex(sex)
        except (OSError, RuntimeError) as error:
            ui.notify(self.text("label_not_saved", error=str(error)), type="negative")
        self.refresh()

    def prediction_for_row(self, row):
        image_name = f"{row['location_id']}_{row['image_file']}"
        validation = self.review.latest_predictions.get(image_name)
        if (
            self.review.mode in {"Latest model incorrect", "Unseen + errors"}
            and needs_model_review(row)
            and not needs_model_review({**row, "class": ""}, validation)
        ):
            return {
                "true_label": row.get("manual_label", ""),
                "predicted_label": row.get("class", ""),
                "status": "incorrect",
            }
        return validation

    def on_image_resize(self, event):
        display_size = (event.args["width"], event.args["height"])
        zoom_scale = event.args.get("scale", 1)
        if min(display_size) <= 0 or zoom_scale <= 0:
            return
        if display_size == self.display_size and zoom_scale == self.zoom_scale:
            return
        self.display_size = display_size
        self.zoom_scale = zoom_scale
        # Only the overlay depends on the viewport; the image and queue do not.
        self.update_overlay()

    def update_overlay(self):
        """Redraw the box overlay for the shown image at the current viewport size."""
        if self.overlay_inputs is None or self.current_index is None:
            return
        row, prediction = self.overlay_inputs
        self.image.set_content(
            box_overlay_svg(
                row,
                self.image_size,
                prediction,
                self.display_size,
                self.zoom_scale,
                language=self.language,
            )
        )

    def prefetch_upcoming(self):
        """Hint the browser to cache the next images so the next review is instant."""
        self.prefetch_holder.clear()
        with self.prefetch_holder:
            for offset in PREFETCH_AHEAD:
                position = self.review.position + offset
                if position >= len(self.review.pending):
                    break
                row = self.review.rows[self.review.pending[position]]
                path = self.image_path_for(row)
                if path is None:
                    continue
                if path not in self.prefetched_urls:
                    self.prefetched_urls[path] = app.add_static_file(local_file=path)
                ui.element("link").props(
                    f'rel=prefetch as=image href="{self.prefetched_urls[path]}"'
                )

    def toggle_subject_focus(self):
        self.focus_subject = not self.focus_subject
        self.subject_zoom_button.props(
            "unelevated" if self.focus_subject else "outline",
            remove="outline" if self.focus_subject else "unelevated",
        ).props(f"aria-pressed={str(self.focus_subject).lower()}")
        self.viewer._props["focusSubject"] = self.focus_subject
        self.viewer.update()

    def fit_image(self):
        if self.focus_subject:
            self.toggle_subject_focus()
        self.viewer.run_method("fit")

    def set_image_mode(self, mode):
        if mode not in ("box", "pan"):
            raise ValueError(f"Unknown image mode: {mode}")
        self.image_mode = mode
        self.drag_start = None
        self.viewer._props["interactionMode"] = mode
        self.viewer.style(f"cursor: {'grab' if mode == 'pan' else 'crosshair'}")
        self.viewer.update()

    def on_image_mouse(self, event: events.MouseEventArguments):
        if self.image_mode != "box" or self.cleanup_dialog_open:
            return
        if self.current_index is None or self.image_size is None:
            return
        point = (event.image_x, event.image_y)
        if event.type == "mousedown":
            self.drag_start = point
            return
        if event.type != "mouseup" or self.drag_start is None:
            return
        box = box_from_drag(self.drag_start, point, self.image_size)
        self.drag_start = None
        if box is None:
            self.refresh()
            return
        row = self.review.rows[self.current_index]
        previous_box = row.get("box", "")
        row["box"] = repr(box)
        try:
            self.review.save()
        except (OSError, RuntimeError) as error:
            row["box"] = previous_box
            ui.notify(self.text("box_not_saved", error=str(error)), type="negative")
            self.refresh()
            return
        self.box_history.append((self.current_index, previous_box))
        self.undo_box_button.enable()
        self.refresh()

    def change_mode(self, mode):
        self.review.set_mode(mode)
        self.refresh()

    def change_excluded_true_labels(self, labels):
        self.review.set_excluded_true_labels(labels)
        self.refresh()

    def on_key(self, event: events.KeyEventArguments):
        if self.cleanup_dialog_open:
            return
        if not event.action.keydown or event.action.repeat:
            return
        if event.modifiers.alt or event.modifiers.ctrl or event.modifiers.meta:
            return
        if event.key.space:
            if self.review.mode == "Latest model incorrect":
                self.keep_manual_label()
            else:
                self.accept()
        elif event.key.backspace:
            self.undo_label()
        elif event.key.enter:
            self.custom_label.run_method("focus")
        elif event.key.name.lower() == "z":
            self.toggle_subject_focus()
        elif event.key.name in SEX_KEYS:
            if self.current_index is not None:
                self.choose_sex(SEXES[SEX_KEYS.index(event.key.name)])
        else:
            label = self.review.shortcuts.get(event.key.name.lower())
            if label:
                self.choose_label(label)

    def choose_label(self, label):
        try:
            self.review.choose(label)
        except (OSError, RuntimeError) as error:
            ui.notify(self.text("label_not_saved", error=str(error)), type="negative")
        self.refresh()

    def accept(self):
        if self.current_index is not None:
            row = self.review.rows[self.current_index]
            prediction = self.prediction_for_row(row)
            label = prediction["predicted_label"] if prediction else row["class"]
            # A sex-only review must not replace the human species label.
            if self.review.mode != "Latest model incorrect" and needs_sex_review(row):
                label = row["manual_label"] or label
            if not label.strip():
                ui.notify(self.text("no_prediction"), type="warning")
                return
            self.choose_label(label)

    def manual_label_for_row(self, row):
        manual_label = str(row.get("manual_label") or "").strip()
        if manual_label:
            return manual_label
        prediction = self.prediction_for_row(row)
        return str(prediction.get("true_label") or "").strip() if prediction else ""

    def keep_manual_label(self):
        if self.current_index is None:
            return
        label = self.manual_label_for_row(self.review.rows[self.current_index])
        if not label:
            ui.notify(self.text("no_manual"), type="warning")
            return
        self.choose_label(label)

    def save_custom_label(self):
        self.choose_label(self.custom_label.value or "")
        self.custom_label.value = ""

    def undo_label(self):
        try:
            self.review.undo()
        except (OSError, RuntimeError) as error:
            ui.notify(self.text("label_undo_failed", error=str(error)), type="negative")
        self.refresh()

    async def confirm_remove_irrelevant(self):
        if self.cleanup_dialog_open:
            return
        candidates = non_game_images(self.review.rows, IRRELEVANT_KEEP_SPECIES)
        if not candidates:
            ui.notify(self.text("no_irrelevant"))
            return
        counts = Counter(candidates.values())
        with (
            ui.dialog().props("persistent") as dialog,
            ui.card().classes("w-full max-w-xl"),
        ):
            ui.label(self.text("remove_question")).classes("text-lg font-semibold")
            ui.table(
                columns=[
                    {
                        "name": "class",
                        "label": self.text("class"),
                        "field": "display_class",
                        "align": "left",
                    },
                    {"name": "images", "label": self.text("images_to_delete"), "field": "images"},
                ],
                rows=[
                    {
                        "class": label,
                        "display_class": species_name(label, self.language),
                        "images": count,
                    }
                    for label, count in sorted(counts.items())
                ],
                row_key="class",
                pagination={"rowsPerPage": 0},
            ).props("dense flat hide-bottom").classes("w-full max-h-80 overflow-auto")
            ui.label(self.text("cleanup_explanation")).classes("max-w-md")
            ui.label(self.count_text("cleanup_warning", len(candidates))).classes("max-w-md")
            with ui.row().classes("w-full justify-end"):
                ui.button(
                    self.text("cancel"), icon="close", on_click=lambda: dialog.submit(False)
                ).props("flat no-caps")
                ui.button(
                    self.count_text("delete_images", len(candidates)),
                    icon="delete",
                    color="negative",
                    on_click=lambda: dialog.submit(True),
                ).props("no-caps")
        self.cleanup_dialog_open = True
        try:
            if await dialog:
                dialog.clear()
                with dialog, ui.card():
                    ui.spinner()
                    ui.label(self.text("removing"))
                dialog.open()
                await self.remove_empty(keep_species=IRRELEVANT_KEEP_SPECIES)
        finally:
            self.cleanup_dialog_open = False
            dialog.delete()

    async def remove_empty(
        self, include_false_detections=False, label="none", keep_species=None
    ):
        try:
            count = await run.io_bound(
                remove_empty_images,
                csv_path=self.review.csv_path,
                annotated_dir=self.review.images_dir,
                expected_bytes=self.review.original_bytes,
                include_false_detections=include_false_detections,
                label=label,
                keep_species=keep_species,
            )
            updated_review = LabelReview(self.review.csv_path, self.review.images_dir)
            updated_review.set_excluded_true_labels(self.review.excluded_true_labels)
            updated_review.set_mode(self.review.mode)
        except (OSError, RuntimeError, ValueError) as error:
            ui.notify(self.text("cleanup_failed", error=str(error)), type="negative")
            return
        self.review = updated_review
        self.box_history.clear()
        self.drag_start = None
        self.image_size = None
        self.undo_box_button.disable()
        self.refresh()
        key = "removed_outside" if keep_species is not None else "removed_labelled"
        values = {} if keep_species is not None else {
            "label": species_name(label, self.language)
        }
        ui.notify(self.count_text(key, count, **values), type="positive")

    def undo_box(self):
        if not self.box_history:
            return
        index, previous_box = self.box_history[-1]
        row = self.review.rows[index]
        current_box = row.get("box", "")
        row["box"] = previous_box
        try:
            self.review.save()
        except (OSError, RuntimeError) as error:
            row["box"] = current_box
            ui.notify(self.text("box_undo_failed", error=str(error)), type="negative")
            return
        self.box_history.pop()
        if not self.box_history:
            self.undo_box_button.disable()
        self.refresh()


def run_review_app(csv_path=DEFAULT_CSV, images_dir=None):
    app.add_static_file(
        "/assets/NotoColorEmoji.ttf",
        Path(__file__).resolve().parents[2] / "docs/assets/NotoColorEmoji.ttf",
    )
    reviewer = ReviewApp(csv_path, images_dir)
    reviewer.build()
    ui.run(
        host="127.0.0.1",
        port=8080,
        title="Wildlife label review",
        reload=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument(
        "--images", type=Path, help="Annotated images directory (default: beside CSV)"
    )
    arguments = parser.parse_args()
    run_review_app(arguments.csv, arguments.images)


if __name__ == "__main__":
    main()
