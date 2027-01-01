"""Image gallery with a smart filter that turns prompts into CSV row filters locally."""

import asyncio
import calendar
import csv
import json
import logging
import math
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

from nicegui import run, ui
from PIL import Image
from src import i18n
from src.labelling import label_data
from src.labelling.label_data import format_date, format_datetime
from src.labelling.organize_images import (
    capture_time_from_exif,
    image_paths,
    nfc,
)
from src.labelling.review_app import (
    IMAGES_DIR,
    LABEL_EMOJIS,
    box_overlay_svg,
    cloud_image_url,
    display_label,
    format_annotation,
    row_boxes,
)
from src.labelling.review_labels import SHORTCUTS, load_validation_predictions
from src.labelling.species import RECENT_SPECIES
from src.visits import (
    CAMERA_TIMEZONE,
    exif_datetime,
    group_visits,
    top_recent_visits,
)

LOCAL_IMAGE_ROUTE = "/local-images"
LOCAL_THUMBNAIL_ROUTE = "/local-thumbnails"
logger = logging.getLogger(__name__)
PAGE_SIZE = 48
VISIT_COLOURS = (
    "#52694b",
    "#9a6b45",
    "#6f8580",
    "#a0803f",
    "#7a6656",
    "#7e844c",
    "#57717a",
    "#99685f",
)
EXAMPLE_PROMPT = "Show only wild boar of the last two weeks"
FILTER_EXAMPLES = {
    "Dates": {
        "last 7 days": "Last 7 days",
        "last 30 days": "Last 30 days",
        "last 90 days": "Last 90 days",
        "yesterday": "Yesterday",
        "this month": "This month",
        "this year": "This year",
        "in winter": "Winter",
        "in spring": "Spring",
        "in summer": "Summer",
        "in autumn": "Autumn",
    },
    "Lighting": {
        "dark": "Dark",
        "bright": "Bright",
    },
    "Temperature": {
        "temperature below 0 °C": "Below 0 °C",
        "temperature above 10 C": "Above 10 °C",
    },
    "Review status": {
        "automatically labelled": "Automatically labelled",
        "not automatically labelled": "Not automatically labelled",
        "unlabelled": "Not yet labelled",
        "manually labelled": "Manually labelled",
        "misclassified": "Misclassified",
    },
    "Sex": {"female": "Female", "male": "Male"},
    "Order": {
        "latest 20": "Newest 20",
        "oldest 20": "Oldest 20",
        "oldest first": "Oldest first",
    },
}
FILTER_GUIDE = """### Species and locations

The effective species label is `manual_label` when set; otherwise it is `class`.
Matching ignores case and accepts simple English plurals. `deer` matches roe and
red deer; `bird` or `vogel` matches bird, pigeon, and crow. Other
aliases include `boar`, `pig`, and `wildschwein` for wild boar; `reh`/`rehe` for
roe deer; `fuchs`/`füchse`, `dachs`, `hase`/`hasen`, and `eichhörnchen`;
`songbird`; `person`/`persons`, `people`, and `mensch`/`menschen` for human;
`car`/`cars` for vehicle; and `empty` or `nothing` for none. Standard labels
include roe deer, red deer, wild boar, pigeon, badger, marten, dog, fox, hare,
squirrel, raccoon, crow, human, none, unknown, bird, cat, vehicle, horse, and
mouse. Labels present in the CSV can also be used directly.

Location names come from `location_id`. Matching ignores case and accents.
Using the first word selects every location that starts with it (for example,
`Sauloch` matches both Sauloch locations).

### Include and exclude

Use `not`, `no`, `except`, `excluding`, `exclude`, `without`, `other than`,
`apart from`, or `but not` before a species or location to exclude it. Multiple
species are alternatives; multiple locations are alternatives. Species,
location, date, lighting, temperature, and review conditions combine together.

### Sex

`female` or `weiblich` and `male` or `männlich` select images by sex. A human
decision counts over the automatic one. Only roe deer have automatic sex labels.
Images of unknown sex match neither term.

### Dates and seasons

Supported relative dates: `today`, `yesterday`, `this week`, `this month`,
`this year`, and `last`, `past`, `previous`, or `recent` followed by an optional
count and `hour`, `day`, `week`, `month`, or `year`. Hours also accept `h`
or `hr`, such as `last 24h` or `last 24 hours`. Hour filters use a rolling
timestamp window ending now, not a calendar-day range or image count.
Undated and future images are excluded; timestamps without an offset use
the server's local time zone. Counts accept digits, `a`/`an`,
`one` through `twelve`, `couple of`, `few`, and `several`.

Absolute dates accept `YYYY-MM-DD`, `D.M.YYYY`, `D Month YYYY`, `Month D YYYY`,
`Month YYYY`, or a year from 1900 to 2099. Day numbers may have `st`, `nd`,
`rd`, or `th`; English month names or abbreviations are accepted. `since`,
`from`, and `starting` include the given date; `after` starts the next day.
`before` ends the previous day; `until`, `till`, and `up to` include the given
date. `between DATE and DATE` and `from DATE to DATE` include both endpoints.
`in March` selects that month in any year; `in winter`, `spring`, `summer`,
`autumn`, or `fall` selects those calendar months in any year. Relative weeks
start on Monday. Date filters skip rows without a valid timestamp; undated rows
also sort after dated rows.

### Lighting and temperature

Lighting filters use the recorded `lighting` value from image metadata, not
the capture time. `dark` and `bright` select their respective values; rows
without a recorded condition are excluded from both.
Night terms: `at night`, `night`, `nighttime`, `nocturnal`, `in the dark`, and
`dark`. Day terms: `during the day`, `by day`, `daylight`, `daytime`, and
`bright`. `not at night` selects bright rows; `not during the day` selects dark
rows.

Temperature comparisons support `below`, `under`, `less than`, `lower than`,
`colder than`, `<`, `above`, `over`, `more than`, `higher than`, `warmer than`,
and `>`. Add a number and optional `C`, `°C`, `°`, `Celsius`, or `degrees` unit;
or say `temperature below 5`. Comparisons are strict. `freezing`, `frost`,
`frosty`, `below zero`, and `below freezing` mean below 0 °C. Temperature
filters skip rows without a valid temperature.

### Review status

Unreviewed terms include `unreviewed`, `unlabelled`/`unlabeled`, `unchecked`,
`not [yet] [been] reviewed/labelled/checked`, and `without [a] manual label(s)`.
Reviewed terms include `reviewed`, `manually labelled`,
`verified`, `checked`, and `with [a] manual label(s)`.

`labelled`/`labeled` and `automatically labelled` select images with an automatic
prediction from the latest model, including `none`. `Not automatically labelled`
selects images without that prediction, regardless of manual review status.

`misclassified`, `corrected`, or a `wrong`/`incorrect` prediction, classification,
or label selects pending errors for the latest model: current inference mismatches
and saved validation errors when no usable current prediction exists. A matching
current inference takes precedence over stale validation results. Images marked
reviewed for that model are excluded, matching **Latest model incorrect** in the
reviewer. A new model starts a fresh queue. Forms such as `wrongly predicted` and
`incorrectly classified` are also accepted.

### Order and result count

Results default to newest first. `oldest first`, `earliest first`,
`chronological`, or `sorted by oldest` reverses the order. `latest N`,
`last N` (when N is not followed by a time unit), `newest N`, `recent N`, or
`most recent N` keeps the newest N results. `first N`, `oldest N`, or
`earliest N` keeps the oldest N and sorts oldest first.

Unrecognized words are ignored. If no supported filter is found, the gallery
shows all images and reports that it could not understand the prompt. Prompts
are parsed locally with these rules; generated code is never executed."""

LABEL_ALIASES = {
    "boar": ("wild boar",),
    "boars": ("wild boar",),
    "pig": ("wild boar",),
    "pigs": ("wild boar",),
    "wildschwein": ("wild boar",),
    "wildschweine": ("wild boar",),
    "deer": ("roe deer", "red deer"),
    "reh": ("roe deer",),
    "rehe": ("roe deer",),
    "fuchs": ("fox",),
    "füchse": ("fox",),
    "dachs": ("badger",),
    "hase": ("hare",),
    "hasen": ("hare",),
    "eichhörnchen": ("squirrel",),
    "bird": ("bird", "pigeon", "crow"),
    "birds": ("bird", "pigeon", "crow"),
    "vogel": ("bird", "pigeon", "crow"),
    "vögel": ("bird", "pigeon", "crow"),
    "songbird": ("bird",),
    "songbirds": ("bird",),
    "person": ("human",),
    "persons": ("human",),
    "people": ("human",),
    "mensch": ("human",),
    "menschen": ("human",),
    "car": ("vehicle",),
    "cars": ("vehicle",),
    "empty": ("none",),
    "nothing": ("none",),
}
NUMBER_WORDS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "couple of": 2,
    "few": 3,
    "several": 3,
}
MONTHS = {
    name.casefold(): number
    for number in range(1, 13)
    for name in (calendar.month_name[number], calendar.month_abbr[number])
} | {"sept": 9}
SEASONS = {
    "winter": {12, 1, 2},
    "spring": {3, 4, 5},
    "summer": {6, 7, 8},
    "autumn": {9, 10, 11},
    "fall": {9, 10, 11},
}

_MONTH = "|".join(sorted(MONTHS, key=len, reverse=True))
_YEAR = r"(?:19|20)\d{2}"
_DATE = (
    r"(?:\d{4}-\d{1,2}-\d{1,2}"
    r"|\d{1,2}\.\d{1,2}\.\d{4}"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{_MONTH})\.?,?\s+\d{{4}}"
    rf"|(?:{_MONTH})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}"
    rf"|(?:{_MONTH})\.?\s+\d{{4}}"
    rf"|{_YEAR})"
)
_DATE_TOKEN = rf"(?<![\w.-]){_DATE}(?![\w-]|\.\d)"
DATE_RULES = (
    (
        rf"\bbetween\s+(?P<a>{_DATE_TOKEN})\s+(?:and|to|-)\s+(?P<b>{_DATE_TOKEN})",
        "range",
    ),
    (
        rf"\bfrom\s+(?P<a>{_DATE_TOKEN})\s+(?:to|until|till|-)\s+(?P<b>{_DATE_TOKEN})",
        "range",
    ),
    (rf"(?P<a>{_DATE_TOKEN})\s+(?:to|until|till|-|–)\s+(?P<b>{_DATE_TOKEN})", "range"),
    (rf"\b(?:since|from|starting)\s+(?P<a>{_DATE_TOKEN})", "since"),
    (rf"\bafter\s+(?P<a>{_DATE_TOKEN})", "after"),
    (rf"\bbefore\s+(?P<a>{_DATE_TOKEN})", "before"),
    (rf"\b(?:until|till|up\s+to)\s+(?P<a>{_DATE_TOKEN})", "until"),
    (rf"(?P<a>{_DATE_TOKEN})", "on"),
)
_NUMBER = "|".join(
    [r"\d+", *sorted(map(re.escape, NUMBER_WORDS), key=len, reverse=True)]
)
RELATIVE_PERIOD = re.compile(
    r"\b(?:(?:in|over|during|within|from)\s+)?(?:the\s+)?"
    r"(?:last|past|previous|recent)\s+"
    rf"(?:(?P<count>{_NUMBER})\s*)?(?P<unit>hour|hr|h|day|week|month|year)s?\b"
)
CURRENT_PERIOD = re.compile(
    r"\b(?:(?:in|during)\s+)?this\s+(?P<unit>week|month|year)\b"
)
NEGATION = re.compile(
    r"\b(?:but\s+not|not|no|except(?:\s+for)?|excluding|exclude|without"
    r"|other\s+than|apart\s+from)\b(?:\s+(?:at|in|during|from|on)\b)?"
)
NEGATION_END = re.compile(
    r"[.;!?]|\b(?:only|but|from|during|since|between|of|last|past|this|before"
    r"|after|until|on|in|at|taken|show|with|where|when)\b"
)
_TEMPERATURE_UNIT = r"°\s*c?\b|°|degrees?(?:\s+celsius)?\b|celsius\b|c\b"
TEMPERATURE = re.compile(
    r"(?P<subject>\btemperatures?\s+(?:is\s+|was\s+)?)?"
    r"(?P<op>\b(?:below|under|less\s+than|lower\s+than|colder\s+than|above|over"
    r"|more\s+than|higher\s+than|warmer\s+than)\b|[<>])\s*"
    r"(?P<value>-?\d+(?:\.\d+)?)\s*"
    rf"(?P<unit>{_TEMPERATURE_UNIT})?"
)
FREEZING = re.compile(r"\b(?:below\s+(?:zero|freezing)|freezing|frost(?:y)?)\b")
NOT_REVIEWED = re.compile(
    r"\b(?:unreviewed|unlabell?ed|unchecked"
    r"|not\s+(?:yet\s+)?(?:been\s+)?(?:reviewed|labell?ed|checked)"
    r"|without\s+(?:a\s+)?manual\s+labels?)\b"
)
MISCLASSIFIED = re.compile(
    r"\b(?:misclassified|misclassifications?|corrected"
    r"|(?:wrong|incorrect)(?:ly)?\s+(?:predicted|classified|predictions?"
    r"|classifications?|labels?))\b"
)
REVIEWED = re.compile(
    r"\b(?:reviewed|manually\s+labell?ed|verified|checked"
    r"|with\s+(?:a\s+)?manual\s+labels?)\b"
)
NOT_AUTOMATICALLY_LABELLED = re.compile(
    r"\b(?:not\s+(?:yet\s+)?(?:been\s+)?automatically\s+labell?ed"
    r"|automatically\s+unlabell?ed)\b"
)
AUTOMATICALLY_LABELLED = re.compile(r"\b(?:automatically\s+)?labell?ed\b")
NIGHT = re.compile(
    r"\b(?:at\s+night|night(?:s|time)?|nocturnal|in\s+the\s+dark|dark)\b"
)
DAY = re.compile(
    r"\b(?:during\s+the\s+day|by\s+day|in\s+daylight|daylight|daytime|bright)\b"
)
SEX_TERMS = {
    **dict.fromkeys(
        ("female", "females", "weiblich", "weibliche", "weibchen"), ("female",)
    ),
    **dict.fromkeys(("male", "males", "männlich", "männliche", "männchen"), ("male",)),
}
NEWEST_LIMIT = re.compile(r"\b(?:last|latest|newest|most\s+recent|recent)\s+(\d+)\b")
OLDEST_LIMIT = re.compile(r"\b(?:first|oldest|earliest)\s+(\d+)\b")
OLDEST_FIRST = re.compile(
    r"\b(?:oldest|earliest)\s+first\b|\bchronological(?:ly)?\b"
    r"|\bsorted\s+by\s+oldest\b"
)
NEWEST_FIRST = re.compile(r"\b(?:newest|latest|most\s+recent)\s+first\b")


@dataclass
class GalleryFilter:
    labels: set[str] = field(default_factory=set)
    relevant_only: bool = False
    excluded_labels: set[str] = field(default_factory=set)
    locations: set[str] = field(default_factory=set)
    excluded_locations: set[str] = field(default_factory=set)
    start: date | None = None
    end: date | None = None
    months: set[int] = field(default_factory=set)
    lighting: str | None = None
    min_temperature: float | None = None
    max_temperature: float | None = None
    reviewed: bool | None = None
    automatically_labelled: bool | None = None
    sexes: set[str] = field(default_factory=set)
    excluded_sexes: set[str] = field(default_factory=set)
    misclassified: bool = False
    oldest_first: bool = False
    limit: int | None = None
    hours: int | None = None

    def is_empty(self):
        return self == GalleryFilter()


def normalize_text(text):
    return unicodedata.normalize("NFC", text).casefold().replace("−", "-")


def ascii_variants(text):
    folded = normalize_text(text)
    expanded = folded.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue")
    stripped = "".join(
        character
        for character in unicodedata.normalize("NFKD", folded)
        if not unicodedata.combining(character)
    )
    return {folded, expanded, stripped}


def row_label(row):
    return (row.get("manual_label") or "").strip() or (row.get("class") or "").strip()


def row_datetime(row):
    taken = exif_datetime(row)
    return taken.astimezone(CAMERA_TIMEZONE) if taken is not None else None


def with_visit_groups(rows):
    grouping = group_visits(rows)
    colours = {
        visit.visit_id: VISIT_COLOURS[index % len(VISIT_COLOURS)]
        for index, visit in enumerate(grouping.visits)
    }
    annotated = []
    for row in rows:
        record = {
            key: value
            for key, value in row.items()
            if key not in {"_visit", "_visit_colour"}
        }
        visit = grouping.image_visits.get(label_data.image_key(row))
        if visit is not None:
            record.update(_visit=visit, _visit_colour=colours[visit.visit_id])
        annotated.append(record)
    return annotated


RECENT_WINDOW_HOURS = 24
RECENT_GROUPING_MARGIN_HOURS = 6


def recent_rows(rows, now=None):
    return filter_rows(
        rows,
        GalleryFilter(labels=set(RECENT_SPECIES), hours=RECENT_WINDOW_HOURS),
        now=now,
    )


def shift_months(day, months):
    year, month_index = divmod(day.year * 12 + day.month - 1 + months, 12)
    month = month_index + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def date_span(text):
    """Return the first and last day covered by a date expression."""
    text = text.strip().rstrip(".,")
    try:
        if match := re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", text):
            day = date(*map(int, match.groups()))
            return day, day
        if match := re.fullmatch(r"(\d{1,2})\.(\d{1,2})\.(\d{4})", text):
            day_number, month, year = map(int, match.groups())
            day = date(year, month, day_number)
            return day, day
        if match := re.fullmatch(
            rf"(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH})\.?,?\s+(\d{{4}})",
            text,
        ):
            day = date(int(match[3]), MONTHS[match[2]], int(match[1]))
            return day, day
        if match := re.fullmatch(
            rf"({_MONTH})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})", text
        ):
            day = date(int(match[3]), MONTHS[match[1]], int(match[2]))
            return day, day
        if match := re.fullmatch(rf"({_MONTH})\.?\s+(\d{{4}})", text):
            year, month = int(match[2]), MONTHS[match[1]]
            return date(year, month, 1), date(
                year, month, calendar.monthrange(year, month)[1]
            )
        if re.fullmatch(_YEAR, text):
            return date(int(text), 1, 1), date(int(text), 12, 31)
    except ValueError:
        return None
    return None


def label_terms(labels):
    canonical = {normalize_text(label) for label in labels if label.strip()}
    canonical |= {normalize_text(label) for label in SHORTCUTS.values()}
    canonical |= {normalize_text(label) for label in LABEL_EMOJIS}
    terms = {}
    for label in canonical:
        variants = {label, f"{label}s", f"{label}es"}
        if label.endswith("y"):
            variants.add(f"{label[:-1]}ies")
        for variant in variants:
            terms.setdefault(variant, set()).add(label)
    for alias, targets in LABEL_ALIASES.items():
        terms.setdefault(alias, set()).update(targets)
    return terms


def location_terms(locations):
    terms = {}
    for location in locations:
        name = nfc(location).strip()
        if not name:
            continue
        # "Sauloch" selects both "Sauloch vorne" and "Sauloch hinten".
        for text in {name, name.split()[0]}:
            for variant in ascii_variants(text):
                terms.setdefault(variant, set()).add(name)
    return terms


class _Prompt:
    def __init__(self, prompt, strict=False):
        self.text = normalize_text(prompt)
        self.original = self.text
        self.strict = strict
        self.negated_matches = set()
        self.consumed_starts = set()
        self.consumed_ends = set()
        self.consumed_spans = set()

    def take(self, pattern):
        matches = list(re.finditer(pattern, self.text))
        characters = list(self.text)
        for match in matches:
            start, end = match.span()
            self.consumed_starts.add(start)
            self.consumed_ends.add(end)
            self.consumed_spans.add((start, end))
            characters[start:end] = " " * (end - start)
        self.text = "".join(characters)
        return matches


def _negation_spans(text):
    spans = []
    for match in NEGATION.finditer(text):
        end = NEGATION_END.search(text, match.end())
        spans.append((match.start(), end.start() if end else len(text)))
    return spans


def _is_negated(position, spans):
    return any(start <= position < end for start, end in spans)


def _narrow_dates(result, start, end):
    if start is not None and (result.start is None or start > result.start):
        result.start = start
    if end is not None and (result.end is None or end < result.end):
        result.end = end


def _extract_dates(prompt, result, today):
    for pattern, kind in DATE_RULES:
        for match in prompt.take(pattern):
            first = date_span(match["a"])
            last = date_span(match["b"]) if kind == "range" else first
            if first is None or last is None:
                if prompt.strict:
                    raise ValueError("Invalid date")
                continue
            if kind == "range":
                _narrow_dates(result, first[0], last[1])
            elif kind == "since":
                _narrow_dates(result, first[0], None)
            elif kind == "after":
                _narrow_dates(result, first[1] + timedelta(days=1), None)
            elif kind == "before":
                _narrow_dates(result, None, first[0] - timedelta(days=1))
            elif kind == "until":
                _narrow_dates(result, None, first[1])
            else:
                _narrow_dates(result, first[0], first[1])

    for match in prompt.take(RELATIVE_PERIOD):
        count = match["count"] or "1"
        amount = int(count) if count.isdigit() else NUMBER_WORDS[count]
        unit = match["unit"]
        if unit in {"hour", "hr", "h"}:
            result.hours = (
                min(result.hours, amount) if result.hours is not None else amount
            )
            continue
        if unit == "day":
            start = today - timedelta(days=amount)
        elif unit == "week":
            start = today - timedelta(weeks=amount)
        else:
            start = shift_months(today, -amount * (12 if unit == "year" else 1))
        _narrow_dates(result, start, today)
    for match in prompt.take(CURRENT_PERIOD):
        unit = match["unit"]
        if unit == "week":
            start = today - timedelta(days=today.weekday())
        elif unit == "month":
            start = today.replace(day=1)
        else:
            start = today.replace(month=1, day=1)
        _narrow_dates(result, start, today)
    if prompt.take(r"\byesterday\b"):
        yesterday = today - timedelta(days=1)
        _narrow_dates(result, yesterday, yesterday)
    if prompt.take(r"\btoday\b"):
        _narrow_dates(result, today, today)

    month_names = "|".join(name for name in MONTHS if name != "may")
    for pattern in (
        rf"\b(?:in|during|of)\s+(?P<month>{_MONTH})\b",
        rf"\b(?P<month>{month_names})\b",
    ):
        for match in prompt.take(pattern):
            result.months.add(MONTHS[match["month"]])
    for match in prompt.take(rf"\b(?P<season>{'|'.join(SEASONS)})\b"):
        result.months.update(SEASONS[match["season"]])


def _extract_order(prompt, result):
    if prompt.take(OLDEST_FIRST):
        result.oldest_first = True
    prompt.take(NEWEST_FIRST)
    for match in prompt.take(OLDEST_LIMIT):
        result.oldest_first = True
        result.limit = int(match[1])
    for match in prompt.take(NEWEST_LIMIT):
        result.limit = int(match[1])


def _extract_temperature(prompt, result):
    if prompt.take(FREEZING):
        result.max_temperature = 0.0
    for match in prompt.take(TEMPERATURE):
        op = re.sub(r"\s+", " ", match["op"])
        if not (
            match["unit"] or match["subject"] or op in {"colder than", "warmer than"}
        ):
            if prompt.strict:
                raise ValueError("Specify a temperature unit")
            continue
        value = float(match["value"])
        if op in {"below", "under", "less than", "lower than", "colder than", "<"}:
            if result.max_temperature is None or value < result.max_temperature:
                result.max_temperature = value
        elif result.min_temperature is None or value > result.min_temperature:
            result.min_temperature = value


def _extract_terms(prompt, terms, included, excluded, negations):
    if not terms:
        return
    pattern = (
        r"(?<!\w)(?:"
        + "|".join(re.escape(term) for term in sorted(terms, key=len, reverse=True))
        + r")(?!\w)"
    )
    for match in prompt.take(pattern):
        negated = _is_negated(match.start(), negations)
        if negated:
            prompt.negated_matches.update(start for start, end in negations if start <= match.start() < end)
        target = excluded if negated else included
        target.update(terms[match.group()])


def parse_filter_prompt(prompt, labels=(), locations=(), today=None, *, strict=False):
    """Translate a natural-language prompt into a structured, validated filter."""
    today = today or date.today()
    result = GalleryFilter()
    prompt = _Prompt(prompt, strict=strict)

    if prompt.take(r"\brelevant\s+species(?:\s+only)?\b"):
        result.relevant_only = True
    if prompt.take(NOT_AUTOMATICALLY_LABELLED):
        result.automatically_labelled = False
    if prompt.take(NOT_REVIEWED):
        result.reviewed = False
    if prompt.take(MISCLASSIFIED):
        result.misclassified = True
    if prompt.take(REVIEWED):
        if strict and result.reviewed is False:
            raise ValueError("Conflicting review conditions")
        result.reviewed = True
    if prompt.take(AUTOMATICALLY_LABELLED):
        if strict and result.automatically_labelled is False:
            raise ValueError("Conflicting automatic-label conditions")
        result.automatically_labelled = True
    negations = _negation_spans(prompt.text)

    _extract_temperature(prompt, result)
    _extract_dates(prompt, result, today)
    _extract_order(prompt, result)
    for pattern, lighting in ((NIGHT, "dark"), (DAY, "bright")):
        for match in prompt.take(pattern):
            if _is_negated(match.start(), negations):
                lighting = "bright" if lighting == "dark" else "dark"
                prompt.negated_matches.update(start for start, end in negations if start <= match.start() < end)
            if strict and result.lighting is not None and result.lighting != lighting:
                raise ValueError("Conflicting lighting conditions")
            result.lighting = lighting
    _extract_terms(
        prompt, SEX_TERMS, result.sexes, result.excluded_sexes, negations
    )
    _extract_terms(
        prompt,
        location_terms(locations),
        result.locations,
        result.excluded_locations,
        negations,
    )
    _extract_terms(
        prompt, label_terms(labels), result.labels, result.excluded_labels, negations
    )
    if strict and (
        result.sexes & result.excluded_sexes
    ):
        raise ValueError("Conflicting sex conditions")
    result.sexes -= result.excluded_sexes
    if strict and (result.labels & result.excluded_labels or result.locations & result.excluded_locations):
        raise ValueError("Conflicting inclusion and exclusion conditions")
    result.labels -= result.excluded_labels
    result.locations -= result.excluded_locations
    if strict:
        remaining = list(prompt.text)
        for match in NEGATION.finditer(prompt.text):
            if match.start() in prompt.negated_matches:
                remaining[match.start():match.end()] = " " * (match.end() - match.start())
        remainder = "".join(remaining)
        for match in re.finditer(r"\b(?:at|in|on|during|of)\b", remainder):
            if any(start > match.end() and not prompt.original[match.end():start].strip()
                   for start in prompt.consumed_starts):
                remaining[match.start():match.end()] = " " * (match.end() - match.start())
        remainder = "".join(remaining)
        for match in re.finditer(r"\b(?:and|or)\b", remainder):
            before = any(end <= match.start() and not prompt.original[end:match.start()].strip(" ,")
                         for end in prompt.consumed_ends)
            after = any(start >= match.end() and not prompt.original[match.end():start].strip(" ,")
                        for start in prompt.consumed_starts)
            if before and after:
                if match.group() == "or":
                    left = {prompt.original[start:end] for start, end in prompt.consumed_spans
                            if end <= match.start() and not prompt.original[end:match.start()].strip(" ,")}
                    right = {prompt.original[start:end] for start, end in prompt.consumed_spans
                             if start >= match.end() and not prompt.original[match.end():start].strip(" ,")}
                    species_terms = label_terms(labels)
                    place_terms = location_terms(locations)
                    if not any(a in terms and b in terms for terms in (species_terms, place_terms, SEX_TERMS)
                               for a in left for b in right):
                        raise ValueError("Unsupported alternative conditions")
                remaining[match.start():match.end()] = " " * (match.end() - match.start())
        remainder = re.sub(r"\b(?:the|only)\b", " ", "".join(remaining))
        if re.search(r"[\w<>°-]", remainder):
            raise ValueError("Unsupported or unrecognized search condition")
        if result.start and result.end and result.start > result.end:
            raise ValueError("Start date must not be after end date")
        if result.is_empty():
            raise ValueError("Specify a supported search filter")
    return result


def filter_rows(rows, gallery_filter, now=None):
    """Return matching rows, newest first unless the filter asks otherwise."""
    f = gallery_filter
    has_date_filter = bool(f.start or f.end or f.months or f.hours is not None)
    if f.hours is not None:
        now = now or datetime.now(CAMERA_TIMEZONE)
        if now.tzinfo is None:
            now = now.replace(tzinfo=CAMERA_TIMEZONE)
        now = now.astimezone(UTC)
        cutoff = now - timedelta(hours=f.hours)
    locations = {normalize_text(location) for location in f.locations}
    excluded_locations = {normalize_text(location) for location in f.excluded_locations}
    dated, undated = [], []
    for row in rows:
        label = normalize_text(row_label(row))
        if f.relevant_only and label not in RECENT_SPECIES:
            continue
        if f.labels and label not in f.labels or label in f.excluded_labels:
            continue
        location = normalize_text(nfc(row.get("location_id") or ""))
        if locations and location not in locations or location in excluded_locations:
            continue
        manual_label = (row.get("manual_label") or "").strip()
        if f.reviewed is not None and bool(manual_label) != f.reviewed:
            continue
        if f.automatically_labelled is not None:
            automatic_label = str(row.get("class") or "").strip()
            if bool(automatic_label) != f.automatically_labelled:
                continue
        if f.sexes or f.excluded_sexes:
            sex = label_data.effective_sex(row)
            if f.sexes and sex not in f.sexes or sex in f.excluded_sexes:
                continue
        if f.misclassified:
            if not label_data.needs_model_review(
                row, row.get("_validation_prediction")
            ):
                continue
        if (
            f.lighting
            and normalize_text((row.get("lighting") or "").strip()) != f.lighting
        ):
            continue
        if f.min_temperature is not None or f.max_temperature is not None:
            try:
                temperature = float(row.get("temperature_celsius") or "")
            except ValueError:
                continue
            if f.min_temperature is not None and temperature <= f.min_temperature:
                continue
            if f.max_temperature is not None and temperature >= f.max_temperature:
                continue
        taken = row_datetime(row)
        if has_date_filter:
            if taken is None:
                continue
            if f.hours is not None:
                instant = taken.astimezone(UTC)
                if not cutoff <= instant <= now:
                    continue
            day = taken.date()
            if f.start and day < f.start or f.end and day > f.end:
                continue
            if f.months and day.month not in f.months:
                continue
        (dated if taken else undated).append((taken, row))
    dated.sort(key=lambda item: item[0].astimezone(UTC), reverse=not f.oldest_first)
    matches = [row for _, row in dated + undated]
    if f.misclassified:
        unique = {}
        for row in matches:
            unique.setdefault(label_data.image_key(row), row)
        matches = list(unique.values())
    return matches[: f.limit] if f.limit else matches


def describe_filter(gallery_filter):
    f = gallery_filter
    parts = []
    if f.relevant_only:
        parts.append("relevant species")
    if f.labels:
        parts.append("only " + ", ".join(map(display_label, sorted(f.labels))))
    if f.excluded_labels:
        parts.append(
            "excluding " + ", ".join(map(display_label, sorted(f.excluded_labels)))
        )
    for prefix, sexes in (("", f.sexes), ("excluding ", f.excluded_sexes)):
        if sexes:
            parts.append(
                prefix + ", ".join(map(label_data.sex_label, sorted(sexes)))
            )
    if f.locations:
        parts.append("at " + ", ".join(sorted(f.locations)))
    if f.excluded_locations:
        parts.append("not at " + ", ".join(sorted(f.excluded_locations)))
    if f.start or f.end:
        start = format_date(f.start) if f.start else "…"
        end = format_date(f.end) if f.end else "…"
        parts.append(f"📅 {start} – {end}")
    if f.hours is not None:
        parts.append(f"last {f.hours} hours")
    if f.months:
        parts.append(
            "in " + ", ".join(calendar.month_name[month] for month in sorted(f.months))
        )
    if f.lighting:
        parts.append("🌙 dark lighting" if f.lighting == "dark" else "☀️ bright lighting")
    if f.min_temperature is not None:
        parts.append(f"🌡️ > {f.min_temperature:g} °C")
    if f.max_temperature is not None:
        parts.append(f"🌡️ < {f.max_temperature:g} °C")
    if f.reviewed is not None:
        parts.append("manually labelled" if f.reviewed else "not yet labelled")
    if f.automatically_labelled is not None:
        parts.append(
            "automatically labelled"
            if f.automatically_labelled
            else "not automatically labelled"
        )
    if f.misclassified:
        parts.append("unreviewed model errors")
    if f.limit:
        parts.append(f"{'oldest' if f.oldest_first else 'newest'} {f.limit}")
    elif f.oldest_first:
        parts.append("oldest first")
    return " · ".join(parts) or "all images"


def image_source(row, local_images, images_dir, base_url):
    """Prefer the local photo; fall back to the cloud copy under images/<year>/."""
    local_path = local_images.get((nfc(row["location_id"]), row["image_file"]))
    if local_path is not None:
        relative_path = local_path.relative_to(images_dir).as_posix()
        return f"{LOCAL_IMAGE_ROUTE}/{quote(relative_path, safe='/')}"
    taken = row_datetime(row)
    if taken is None:
        return None
    return cloud_image_url(
        images_dir / str(taken.year) / row["location_id"] / row["image_file"],
        images_dir,
        base_url,
    )


def gallery_image_sources(row, local_images, images_dir, base_url):
    local_path = local_images.get((nfc(row["location_id"]), row["image_file"]))
    if local_path is not None:
        relative_path = local_path.relative_to(images_dir).as_posix()
        local_url = f"{LOCAL_IMAGE_ROUTE}/{quote(relative_path, safe='/')}"
        cloud_url = cloud_image_url(local_path, images_dir, base_url)
        return (cloud_url, local_url) if cloud_url else (local_url, None)
    return image_source(row, local_images, images_dir, base_url), None


def gallery_available_items(
    rows,
    local_images,
    images_dir,
    base_url,
    thumbnails_dir=None,
    thumbnail_base_url=None,
):
    images_dir = Path(images_dir)
    thumbnails_dir = (
        Path(thumbnails_dir)
        if thumbnails_dir is not None
        else images_dir.parent / "thumbnails"
    )

    items = []
    for row in rows:
        local_path = local_images.get((nfc(row["location_id"]), row["image_file"]))
        if local_path is not None:
            relative = local_path.relative_to(images_dir)
            local_original = (
                f"{LOCAL_IMAGE_ROUTE}/{quote(relative.as_posix(), safe='/')}"
            )
            cloud_original = cloud_image_url(local_path, images_dir, base_url)
        else:
            taken = row_datetime(row)
            if taken is None:
                continue
            relative = (
                Path(str(taken.year)) / row["location_id"] / row["image_file"]
            )
            original_path = images_dir / relative
            local_original = None
            cloud_original = cloud_image_url(
                original_path, images_dir, base_url
            )
        original_source = cloud_original or local_original
        if original_source is None:
            continue
        original_fallbacks = (
            (local_original,)
            if cloud_original and local_original
            else ()
        )

        thumbnail_relative = relative.parent / f"{relative.name}.webp"
        local_thumbnail_path = thumbnails_dir / thumbnail_relative
        local_thumbnail = (
            f"{LOCAL_THUMBNAIL_ROUTE}/"
            f"{quote(thumbnail_relative.as_posix(), safe='/')}"
            if local_thumbnail_path.is_file()
            else None
        )
        cloud_thumbnail = cloud_image_url(
            local_thumbnail_path,
            thumbnails_dir,
            thumbnail_base_url,
        )
        source = cloud_thumbnail or local_thumbnail or original_source
        fallbacks = tuple(
            dict.fromkeys(
                candidate
                for candidate in (
                    local_thumbnail if cloud_thumbnail else None,
                    original_source,
                    *original_fallbacks,
                )
                if candidate and candidate != source
            )
        )
        items.append(
            (
                {
                    **row,
                    "_thumbnail_fallbacks": fallbacks,
                    "_original_image_source": original_source,
                    "_original_image_fallbacks": original_fallbacks,
                },
                source,
            )
        )
    return items


def enable_interactive_image_fallback():
    ui.add_head_html("""
    <script>
    if (!window.wildlIdImageFallbackInstalled) {
        window.wildlIdImageFallbackInstalled = true;
        document.addEventListener('error', event => {
            const image = event.target;
            if (!(image instanceof HTMLImageElement)) return;
            const container = image.closest('[data-image-fallbacks]');
            if (!container) return;
            const fallbacks = JSON.parse(container.dataset.imageFallbacks);
            if (!Array.isArray(fallbacks) || !fallbacks.length) return;
            const next = fallbacks.shift();
            container.dataset.imageFallbacks = JSON.stringify(fallbacks);
            image.src = next.startsWith('http')
                ? next
                : (window.path_prefix || '') + next;
        }, true);
    }
    </script>
    """)


def set_image_fallback(image, fallbacks):
    if fallbacks:
        image.props["data-image-fallbacks"] = json.dumps(list(fallbacks))
        image.props["data-local-image"] = fallbacks[0]
    else:
        image.props.pop("data-image-fallbacks", None)
        image.props.pop("data-local-image", None)
    image.update()


def set_simple_image_fallback(image, source, fallbacks):
    remaining = list(fallbacks)
    current_source = [source]

    def use_next_fallback(_):
        if image.source != current_source[0] or not remaining:
            return
        current_source[0] = remaining.pop(0)
        image.set_source(current_source[0])

    if remaining:
        image.on("error", use_next_fallback)


_HUMAN_ROWS_CACHE: dict[Path, tuple[tuple, list[dict]]] = {}
_HUMAN_ROWS_CACHE_LOCK = threading.Lock()


def _file_signature(path):
    try:
        stat = Path(path).stat()
    except FileNotFoundError:
        return (None,)
    return (stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _read_human_rows(csv_path):
    rows = label_data.load_rows(csv_path)
    metadata_path = csv_path.with_name("image_metadata.csv")
    metadata = {
        label_data.image_key(row): row
        for row in label_data.read_records(metadata_path)
    }
    for row in rows:
        canonical = metadata.get(label_data.image_key(row))
        if canonical is None:
            row["lighting"] = ""
            continue
        for column in ("lighting", "temperature_celsius"):
            row[column] = canonical.get(column, "")
    return rows


def _cached_human_rows(csv_path):
    """Return parsed label rows, refreshing when any source file changes."""
    # Stat before reading so a concurrent write forces a reload on the next call.
    repo_dir = csv_path.parent.parent
    sources = (
        csv_path,
        csv_path.with_name("image_metadata.csv"),
        label_data.predictions_path(repo_dir),
        csv_path.with_name("deleted_images.csv"),
    )
    signature = tuple((path, _file_signature(path)) for path in sources)
    with _HUMAN_ROWS_CACHE_LOCK:
        cached = _HUMAN_ROWS_CACHE.get(csv_path)
    if cached is None or cached[0] != signature:
        cached = (signature, _read_human_rows(csv_path))
        with _HUMAN_ROWS_CACHE_LOCK:
            _HUMAN_ROWS_CACHE[csv_path] = cached
    return [dict(row) for row in cached[1]]


def load_rows(csv_path):
    csv_path = Path(csv_path)
    if csv_path.name == "human_labels.csv":
        repo_dir = csv_path.parent.parent
        run_name = label_data.predictions_path(repo_dir).parent.name.removeprefix(
            "labels_"
        )
        validation = load_validation_predictions(run_name, repo_dir / "models")
        rows = _cached_human_rows(csv_path)
        for row in rows:
            image_name = f"{row['location_id']}_{row['image_file']}"
            if image_name in validation:
                row["_validation_prediction"] = validation[image_name]
        return rows
    with csv_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if not {"location_id", "image_file", "class"}.issubset(
            reader.fieldnames or []
        ):
            raise ValueError("CSV needs location_id, image_file, and class columns")
        rows = list(reader)
    metadata = {
        label_data.image_key(row): row
        for row in label_data.read_records(
            csv_path.parent.parent / "image_metadata.csv"
        )
    }
    for row in rows:
        canonical = metadata.get(label_data.image_key(row))
        if canonical is None:
            row["lighting"] = ""
            continue
        for column in ("lighting", "temperature_celsius", "sex"):
            row[column] = canonical.get(column, "")
    return rows


def rows_with_originals(rows, local_images, deleted_images=()):
    merged = [dict(row) for row in rows]
    known = {(nfc(row["location_id"]), row["image_file"]) for row in rows}
    deleted_images = set(deleted_images)
    for location, image_file in local_images:
        key = label_data.image_key(
            {"location_id": location, "image_file": image_file}
        )
        if key not in known and key not in deleted_images:
            merged.append(
                {"location_id": location, "image_file": image_file, "class": ""}
            )
    for row in merged:
        if row_datetime(row) is not None:
            continue
        path = local_images.get((nfc(row["location_id"]), row["image_file"]))
        if path is None:
            continue
        try:
            with Image.open(path) as image:
                metadata = image.getexif()
                taken = capture_time_from_exif(metadata)
        except ValueError, SyntaxError:
            taken = None
        except OSError:
            continue
        if taken is not None:
            row["timestamp_exif"] = taken.isoformat()
    return merged


def deleted_image_keys(csv_path):
    csv_path = Path(csv_path)
    labels_dir = (
        csv_path.parent.parent
        if csv_path.parent.name.startswith("labels_")
        else csv_path.parent
    )
    return {
        label_data.image_key(row)
        for row in label_data.read_records(labels_dir / "deleted_images.csv")
    }


def _manual_and_automatic(row):
    manual = (row.get("manual_label") or "").strip()
    automatic = (row.get("class") or "").strip()
    if automatic.casefold() == "unknown":
        automatic = ""
    return manual, automatic


def preferred_label(row, language="en-GB"):
    manual, automatic = _manual_and_automatic(row)
    label = manual or automatic
    return (
        display_label(label, language) if label
        else i18n.default_catalogue().translate(language, "gallery.unlabelled")
    )


def annotation_labels(row, language="en-GB"):
    manual, automatic = _manual_and_automatic(row)
    return (
        format_annotation(manual, automatic, language)
        or i18n.default_catalogue().translate(language, "gallery.unlabelled")
    )


def animal_count(row):
    manual, automatic = _manual_and_automatic(row)
    if (manual or automatic).casefold() in {"", "none", "human", "vehicle"}:
        return 0
    return len(row_boxes(row))


def boxed_image(
    row, source, classes, display_size=(320, 180), fit_viewport=False, zoom_scale=1
):
    image = ui.interactive_image(source).classes(classes)

    def on_loaded(event):
        width, height = event.args["width"], event.args["height"]
        if fit_viewport:
            image.style(f"width: min(85vw, {60 * width / height:g}vh)")
        image.set_content(
            box_overlay_svg(
                row,
                (width, height),
                display_size=display_size,
                zoom_scale=zoom_scale,
                show_label=False,
            )
        )

    image.on("loaded", on_loaded)
    return image


def viewer_overlay_svg(row, image_size, frame_size, zoom_scale=1, language="en-GB"):
    display_size = tuple(size * zoom_scale for size in frame_size)
    return box_overlay_svg(
        row,
        image_size,
        display_size=display_size,
        zoom_scale=zoom_scale,
        show_label=any(_manual_and_automatic(row)),
        language=language,
    )


def format_temperature(row):
    try:
        temperature = float(row.get("temperature_celsius") or "")
    except (TypeError, ValueError):
        return None
    if not math.isfinite(temperature):
        return None
    return f"🌡️ {temperature:.0f} °C"


def format_observed_span(seconds, language="en-GB"):
    total_minutes = max(0, int(seconds // 60))
    hours, minutes = divmod(total_minutes, 60)
    parts = []
    catalogue = i18n.default_catalogue()
    if hours:
        parts.append(catalogue.plural(language, "duration.hours", hours))
    if minutes:
        parts.append(catalogue.plural(language, "duration.minutes", minutes))
    return " ".join(parts) or catalogue.plural(language, "duration.minutes", 0)


def image_details(row, language="en-GB"):
    taken = row_datetime(row)
    capture_time = format_datetime(taken, language) if taken else "unknown date"
    details = f"📍 {row['location_id']} · {capture_time}"
    if temperature := format_temperature(row):
        details += f" · {temperature}"
    return details


def image_caption(row, label=None, language="en-GB"):
    taken = row_datetime(row)
    capture_time = format_datetime(taken, language) if taken else "unknown date"
    species = label or display_label(row_label(row), language)
    sex = label_data.effective_sex(row)
    if sex != "unknown":
        species += f" · {label_data.sex_label(sex, language)}"
    first_line = f"{species}\u00a0\u00a0\u00a0📍 {row['location_id']}"
    second_line = capture_time
    if temperature := format_temperature(row):
        second_line += f"\u00a0\u00a0\u00a0{temperature}"
    return f"{first_line}\n{second_line}"

def focus_scale(row, enabled):
    boxes = row_boxes(row) if enabled else []
    if not boxes:
        return 1
    _, _, width, height = boxes[0]
    return min(12, max(1, min(1 / (width * 1.4), 1 / (height * 1.4))))


def focus_image(image, row, enabled):
    scale = focus_scale(row, enabled)
    if scale == 1:
        image.style(remove="transform: none; transform-origin: center")
        return
    center_x, center_y, _, _ = row_boxes(row)[0]
    image.style(
        f"transform: scale({scale:g}) translate({(0.5 - center_x) * 100:g}%, "
        f"{(0.5 - center_y) * 100:g}%); transform-origin: center"
    )


def gallery_card(
    row, source, on_click, show_boxes=False, detailed=False, focus=False, language="en-GB"
):
    taken = row_datetime(row)
    details = image_details(row, language)
    label = (
        preferred_label(row, language) if detailed
        else display_label(row_label(row), language)
    )
    visit = row.get("_visit")
    colour = row.get("_visit_colour", "transparent")
    with (
        ui.card()
        .tight()
        .classes("w-full gallery-thumbnail overflow-hidden")
        .style(
            f"--thumbnail-frame-colour: {colour if visit is not None else '#52694b'}; "
            f"border: 3px solid {colour}; border-radius: 6px"
        ) as card
    ):
        if visit is not None:
            card.mark("visit-frame")
            card.props["data-visit-id"] = visit.visit_id
            card.props["data-image-file"] = row["image_file"]
            card.on(
                "mouseenter",
                js_handler="""event => {
                    const visitId = event.currentTarget.dataset.visitId;
                    document.querySelectorAll('.gallery-thumbnail[data-visit-id]').forEach(card => {
                        card.classList.toggle('visit-highlighted', card.dataset.visitId === visitId);
                    });
                }""",
            )
            card.on(
                "mouseleave",
                js_handler="""() => {
                    document.querySelectorAll('.gallery-thumbnail.visit-highlighted').forEach(card => {
                        card.classList.remove('visit-highlighted');
                    });
                }""",
            )
            start = visit.started_at.astimezone(CAMERA_TIMEZONE)
            end = visit.ended_at.astimezone(CAMERA_TIMEZONE)
            visit_time = format_datetime(start, language)
            if visit.observed_span_seconds > 0:
                visit_time += (
                    f" – {format_datetime(end, language)} · "
                    f"{format_observed_span(visit.observed_span_seconds, language)}"
                )
            description = (
                f"{display_label(visit.species, language)} · {visit.location_id} · "
                f"{visit_time} · {visit.image_count} images"
            )
            if taken := row_datetime(row):
                if taken not in (start, end):
                    description += f" · capture {format_datetime(taken, language)}"
            if temperature := format_temperature(row):
                description += f" · {temperature}"
        else:
            description = f"{display_label(row_label(row), language)} · {details}"
        card.props["aria-label"] = description
        card.tooltip(description)
        # Quasar gives the first card child the card's outer radius; inside the 3px
        # border the inner corner radius is 3px, so the larger one shows white.
        with (
            ui.element("div")
            .classes("w-full relative overflow-hidden")
            .style("border-radius: 3px 3px 0 0")
        ):
            image = (
                boxed_image(
                    row, source, "w-full cursor-pointer", zoom_scale=focus_scale(row, focus)
                )
                if show_boxes
                else ui.image(source).props("fit=contain").classes(
                    "w-full cursor-pointer"
                )
            )
            fallback = row.get("_thumbnail_fallbacks", ())
            if show_boxes:
                set_image_fallback(image, fallback)
            else:
                set_simple_image_fallback(image, source, fallback)
            focus_image(image, row, focus)
            image.on("click", on_click)
            if count := animal_count(row):
                count_label = ui.label(str(count)).classes(
                    "absolute top-1 right-1 min-w-6 !py-0 px-1.5 rounded-full text-center "
                    "text-xs font-bold text-gray-900 bg-white/70 shadow "
                    "pointer-events-none"
                ).mark("animal-count")
                count_label.props["aria-label"] = i18n.default_catalogue().plural(
                    language, "gallery.animal_count", count
                )
        with ui.card_section().classes("p-2"):
            ui.label(image_caption(row, label, language)).classes(
                "text-xs text-gray-600 whitespace-pre-line"
            ).mark("thumbnail-info")
            if visit is not None and visit.image_count > 1:
                summary = i18n.default_catalogue().plural(
                    language, "gallery.image_count", visit.image_count
                )
                if visit.observed_span_seconds > 0:
                    summary += (
                        f" · {format_observed_span(visit.observed_span_seconds, language)}"
                    )
                ui.label(summary).classes("visit-summary text-xs text-gray-600").mark(
                    "visit-summary"
                )


class ImageToggle:
    """Display setting shared by a page's thumbnails and image viewer."""

    def __init__(
        self, visible, label="Boxes", icon="crop_free", tooltip="Toggle bounding boxes"
    ):
        self.visible = visible
        self.label = label
        self.icon = icon
        self.tooltip = tooltip
        self.buttons = []
        self.listeners = []

    def button(self, marker, compact=False):
        button = (
            ui.button(
                "" if compact else self.label, icon=self.icon, on_click=self.toggle
            )
            .props("round" if compact else "no-caps")
            .mark(marker)
        )
        button.props["aria-label"] = self.tooltip
        button.tooltip(self.tooltip)
        self.buttons.append(button)
        self._style(button)
        return button

    def toggle(self):
        self.visible = not self.visible
        for button in self.buttons:
            self._style(button)
        for listener in self.listeners:
            listener()

    def _style(self, button):
        button.props(
            "unelevated" if self.visible else "outline",
            remove="outline" if self.visible else "unelevated",
        ).props(f'aria-pressed="{str(self.visible).lower()}"')


def label_editor_for(csv_path, editable):
    """Return save(row, label, sex) for admin label edits, or None when not allowed."""
    if not editable or Path(csv_path).name != "human_labels.csv":
        return None

    def save(row, label, sex=None):
        label_data.set_manual_label(csv_path, row["location_id"], row["image_file"], label)
        if sex is not None:
            label_data.set_manual_sex(csv_path, row["location_id"], row["image_file"], sex)

    return save


def build_image_viewer(
    items, boxes, focus, compact=False, language="en-GB", edit_label=None
):
    translate = i18n.default_catalogue().translate
    visible_items = []
    current_index = None
    viewer_image = None
    viewer_frame = None
    frame_size = (960, 540)
    image_size = (960, 540)
    marker = "recent-image" if compact else "gallery-image"

    def close_image_viewer():
        nonlocal current_index
        current_index = None
        dialog.close()

    def move_image(offset):
        if current_index is not None:
            show_image(current_index + offset)

    def open_label_editor():
        if current_index is None:
            return
        row, _ = visible_items[current_index]
        manual, automatic = _manual_and_automatic(row)
        label_input.value = manual or automatic
        sex_input.value = label_data.effective_sex(row)
        label_dialog.open()

    def save_label():
        if current_index is None:
            return
        row, _ = visible_items[current_index]
        label = (label_input.value or "").strip()
        if not label:
            ui.notify(translate(language, "gallery.label_empty"), type="warning")
            return
        sex = sex_input.value
        # An unchanged default is not a human decision, unless it confirms a finding.
        if sex == label_data.effective_sex(row) and not label_data.needs_sex_review(
            {**row, "manual_label": label}
        ):
            sex = None
        try:
            edit_label(row, label, sex)
        except (OSError, ValueError, csv.Error) as error:
            ui.notify(
                translate(language, "gallery.label_not_saved", error=str(error)),
                type="negative",
            )
            return
        row["manual_label"] = label
        if sex is not None:
            row["manual_sex"] = sex
        label_dialog.close()
        ui.notify(translate(language, "gallery.label_saved"), type="positive")
        show_image(current_index)

    with ui.dialog() as dialog, ui.card().classes("max-w-[95vw] max-h-[95vh]"):
        viewer = ui.column().classes("w-full gap-0")
        caption = ui.label().mark(f"{marker}-caption")
        with ui.row().classes("w-full items-center justify-between gap-2"):
            previous_button = (
                ui.button(
                    "" if compact else translate(language, "gallery.previous_image"),
                    icon="chevron_left",
                    on_click=lambda: move_image(-1),
                )
                .props("flat round" if compact else "outline no-caps")
                .mark(f"{marker}-previous")
            )
            previous_button.props["aria-label"] = translate(
                language, "gallery.previous_image"
            )
            previous_button.tooltip(translate(language, "gallery.previous_image"))
            next_button = (
                ui.button(
                    "" if compact else translate(language, "gallery.next_image"),
                    icon="chevron_right",
                    on_click=lambda: move_image(1),
                )
                .props("flat round" if compact else "outline no-caps")
                .mark(f"{marker}-next")
            )
            next_button.props["aria-label"] = translate(language, "gallery.next_image")
            next_button.tooltip(translate(language, "gallery.next_image"))
            boxes.button(f"{marker}-boxes", compact=compact)
            focus.button(f"{marker}-focus", compact=compact)
            if edit_label is not None:
                edit_button = (
                    ui.button(
                        "" if compact else translate(language, "gallery.edit_label"),
                        icon="edit",
                        on_click=lambda: open_label_editor(),
                    )
                    .props("flat round" if compact else "outline no-caps")
                    .mark(f"{marker}-edit-label")
                )
                edit_label_text = translate(language, "gallery.edit_label")
                edit_button.props["aria-label"] = edit_label_text
                edit_button.tooltip(edit_label_text)
            close_button = (
                ui.button(
                    "" if compact else translate(language, "gallery.close"),
                    icon="close",
                    on_click=close_image_viewer,
                )
                .props("flat round" if compact else "flat no-caps")
                .mark(f"{marker}-close")
            )
            close_label = translate(
                language, "gallery.close_image" if compact else "gallery.close"
            )
            close_button.props["aria-label"] = close_label
            close_button.tooltip(close_label)

    if edit_label is not None:
        with ui.dialog() as label_dialog, ui.card().classes("w-96 max-w-[95vw]"):
            ui.label(translate(language, "gallery.edit_label")).classes("text-lg font-semibold")
            label_input = (
                ui.input(label=translate(language, "gallery.label_input"))
                .classes("w-full")
                .mark(f"{marker}-label-input")
            )
            label_input.on("keydown.enter", lambda event: save_label())
            sex_input = (
                ui.select(
                    {
                        sex: label_data.sex_label(sex, language)
                        for sex in label_data.SEXES
                    },
                    label=translate(language, "gallery.sex_input"),
                    value="unknown",
                )
                .classes("w-full")
                .mark(f"{marker}-sex-input")
            )
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button(
                    translate(language, "gallery.cancel"), on_click=label_dialog.close
                ).props("flat no-caps")
                ui.button(
                    translate(language, "gallery.save_label"), icon="save", on_click=save_label
                ).props("unelevated no-caps").mark(f"{marker}-label-save")

    def update_overlay():
        if viewer_image is None or current_index is None:
            return
        row, _ = visible_items[current_index]
        scale = focus_scale(row, focus.visible)
        viewer_image.set_content(
            viewer_overlay_svg(row, image_size, frame_size, scale, language)
            if boxes.visible
            else ""
        )

    async def measure_frame_size(wait_until_visible=False):
        nonlocal frame_size
        if viewer_frame is None:
            return False
        element_id = viewer_frame.id
        if wait_until_visible:
            size = await ui.run_javascript(
                "const element = getHtmlElement("
                f"{element_id}); "
                "return await new Promise(resolve => { "
                "let finished = false; "
                "const timeout = setTimeout(() => { "
                "finished = true; resolve([0, 0]); }, 1500); "
                "const measure = () => { "
                "if (finished) return; "
                "const rect = element.getBoundingClientRect(); "
                "if (rect.width > 0 && rect.height > 0) { "
                "finished = true; clearTimeout(timeout); "
                "resolve([rect.width, rect.height]); "
                "} else { requestAnimationFrame(measure); } "
                "}; measure(); });",
                timeout=2,
            )
        else:
            size = await ui.run_javascript(
                "const rect = getHtmlElement("
                f"{element_id}).getBoundingClientRect(); "
                "return [rect.width, rect.height];"
            )
        if size is None:
            return False
        if size == [0, 0]:
            return False
        if (
            len(size) != 2
            or not all(isinstance(value, (int, float)) and value > 0 for value in size)
        ):
            raise RuntimeError(f"Invalid gallery image display size: {size!r}")
        frame_size = tuple(size)
        return True

    async def on_image_loaded(event):
        nonlocal image_size
        width, height = event.args["width"], event.args["height"]
        image_size = (width, height)
        viewer_image.props["size"] = image_size
        viewer_image.update()
        dimensions = (
            f"width: min(85vw, {60 * width / height:g}vh); "
            f"aspect-ratio: {width}/{height}"
        )
        viewer_frame.style(dimensions)
        viewer_image.style(dimensions)
        if await measure_frame_size():
            update_overlay()

    def show_image(index):
        nonlocal current_index, viewer_image, viewer_frame
        if index < 0 or index >= len(visible_items):
            return
        current_index = index
        row, card_source = visible_items[index]
        source = row.get("_original_image_source", card_source)
        if viewer_image is None:
            with viewer:
                with ui.element("div").classes("max-w-full overflow-hidden").style(
                    "width: min(85vw, 106.667vh); aspect-ratio: 16/9"
                ) as viewer_frame:
                    viewer_image = (
                        ui.interactive_image(source, size=image_size)
                        .classes("max-w-full")
                        .style("width: min(85vw, 106.667vh); aspect-ratio: 16/9")
                        .mark("recent-viewer-image" if compact else "gallery-viewer-image")
                    )
                    viewer_image.on("loaded", on_image_loaded)
        elif viewer_image.source != source:
            viewer_image.set_source(source)
        set_image_fallback(
            viewer_image,
            row.get("_original_image_fallbacks", ()),
        )
        focus_image(viewer_image, row, focus.visible)
        update_overlay()
        labels = annotation_labels(row, language)
        caption_text = f"{index + 1} / {len(visible_items)} · "
        caption_text += (
            image_caption(row, labels, language)
            .replace("\n", "\u00a0\u00a0\u00a0")
        )
        caption_text = caption_text.replace(" · 🌡️ ", "\u00a0\u00a0\u00a0🌡️ ")
        caption.set_text(caption_text)
        previous_button.set_enabled(index > 0)
        next_button.set_enabled(index < len(visible_items) - 1)
        dialog.open()
        ui.timer(0.5, measure_after_open, once=True)

    def open_image(index):
        visible_items[:] = items
        show_image(index)

    def on_dialog_hide(_):
        nonlocal current_index
        if not dialog.value:
            current_index = None

    async def measure_after_open():
        if (
            current_index is not None
            and dialog.value
            and await measure_frame_size(wait_until_visible=True)
        ):
            update_overlay()

    def redraw():
        if current_index is not None:
            update_overlay()

    def refocus():
        if current_index is not None:
            focus_image(viewer_image, visible_items[current_index][0], focus.visible)
            update_overlay()

    async def on_viewport_resize(_event):
        if current_index is None:
            return
        if await measure_frame_size():
            update_overlay()

    def on_key(event):
        if current_index is None or not event.action.keydown:
            return
        if (
            event.action.repeat
            or event.modifiers.alt
            or event.modifiers.ctrl
            or event.modifiers.meta
        ):
            return
        if event.key.arrow_left:
            move_image(-1)
        elif event.key.arrow_right:
            move_image(1)
        elif event.key.escape:
            close_image_viewer()

    dialog.on("hide", on_dialog_hide)
    ui.on("resize", on_viewport_resize, throttle=0.2)
    boxes.listeners.append(redraw)
    focus.listeners.append(refocus)
    ui.keyboard(on_key=on_key, repeating=False, ignore=["input", "select", "textarea"])
    return open_image, close_image_viewer


async def build_recent_gallery(
    csv_path, images_dir=None, image_base_url=None, after_heading=None, show_review=True,
    language="en-GB", editable_labels=False, thumbnails_dir=None,
    thumbnail_base_url=None,
):
    translate = i18n.default_catalogue().translate
    enable_interactive_image_fallback()
    images_dir = Path(images_dir) if images_dir is not None else IMAGES_DIR
    all_items = []
    selected_species = set()
    missing_count = 0
    species_names = {
        species: display_label(species) for species in sorted(RECENT_SPECIES)
    }
    species_buttons = {}
    boxes = ImageToggle(
        True, translate(language, "gallery.boxes"), "crop_free",
        translate(language, "gallery.toggle_boxes"),
    )
    focus = ImageToggle(
        False, translate(language, "gallery.focus"), "center_focus_strong",
        translate(language, "gallery.focus_subject"),
    )
    with ui.column().classes("w-full gap-3"):
        with ui.row().classes(
            "w-full items-center justify-between flex-wrap"
        ).mark("recent-heading-row"):
            ui.label(translate(language, "gallery.recent.heading")).classes(
                "text-xl font-semibold"
            )
            with ui.row().classes("items-center gap-4 shrink-0").mark(
                "recent-heading-links"
            ):
                ui.link(
                    translate(language, "gallery.recent.view_all"), "/gallery"
                ).classes("text-sm").mark("recent-full-gallery")
                if show_review:
                    ui.link(
                        translate(language, "gallery.recent.review"), "/review"
                    ).classes("text-sm").mark("recent-review-labels")
        refresh_after_heading = after_heading() if after_heading else None
        with ui.row().classes("w-full items-center gap-2"):
            for species, title in {"all": "All", **species_names}.items():
                species_buttons[species] = (
                    ui.button(
                        title, on_click=lambda species=species: toggle_species(species)
                    )
                    .props("no-caps dense")
                    .mark(f"recent-species-{species.replace(' ', '-')}")
                )
            boxes.button("recent-boxes").props("dense")
            focus.button("recent-focus").props("dense")
        status = ui.label().classes("text-sm text-gray-600")
        grid = ui.grid(
            columns="repeat(auto-fit, minmax(min(100%, 220px), 1fr))"
        ).classes("w-full gap-3")
        pagination = (
            ui.pagination(1, 1, on_change=lambda: show_page())
            .props("direction-links max-pages=5")
            .classes("max-w-full overflow-x-auto")
        )
        longest_section = (
            ui.column()
            .classes("w-full min-w-0 gap-2 overflow-x-auto")
            .mark("longest-sightings")
        )
        longest_section.set_visibility(False)
    items = []
    show_image, close_image_viewer = build_image_viewer(
        items, boxes, focus, compact=True, language=language,
        edit_label=label_editor_for(csv_path, editable_labels),
    )

    def species_key(row):
        return normalize_text(row_label(row))

    def update_counts():
        photos = {species: set() for species in species_names}
        for row, _ in all_items:
            photos[species_key(row)].add((nfc(row["location_id"]), row["image_file"]))
        counts = {species: len(keys) for species, keys in photos.items()}
        counts["all"] = len(set().union(*photos.values()))
        for species, button in species_buttons.items():
            title = "All" if species == "all" else species_names[species]
            button.set_text(f"{title} ({counts[species]})")
            button.set_visibility(counts[species] > 0)
            active = (
                not selected_species
                if species == "all"
                else species in selected_species
            )
            button.props(
                "unelevated" if active else "outline",
                remove="outline" if active else "unelevated",
            ).props(f'aria-pressed="{str(active).lower()}"')

    def toggle_species(species):
        if species == "all":
            selected_species.clear()
        elif species in selected_species:
            selected_species.remove(species)
        else:
            selected_species.add(species)
        close_image_viewer()
        update_counts()
        apply_species(reset_page=True)

    def apply_species(reset_page=False):
        items[:] = [
            (row, source)
            for row, source in all_items
            if not selected_species or species_key(row) in selected_species
        ]
        if missing_count:
            message = translate(language, "gallery.recent.missing", count=missing_count)
        elif not items:
            message = translate(
                language,
                "gallery.recent.no_species" if selected_species else "gallery.recent.no_sightings",
            )
        else:
            message = ""
        status.set_text(message)
        status.set_visibility(bool(message))
        pagination.max = max(1, math.ceil(len(items) / PAGE_SIZE))
        pagination.set_visibility(pagination.max > 1)
        pagination.set_value(1 if reset_page else min(pagination.value, pagination.max))
        show_page()

    def show_page():
        grid.clear()
        first = (pagination.value - 1) * PAGE_SIZE
        with grid:
            for index, (row, source) in enumerate(
                items[first : first + PAGE_SIZE], start=first
            ):
                gallery_card(
                    row,
                    source,
                    lambda index=index: show_image(index),
                    show_boxes=boxes.visible,
                    detailed=True,
                    focus=focus.visible,
                    language=language,
                )

    def render_longest_sightings(visits, counts):
        longest_section.clear()
        longest_section.set_visibility(bool(visits))
        if not visits:
            return
        records = [
            {
                "visit_id": visit.visit_id,
                "species": visit.species,
                "label": display_label(visit.species, language),
                "image_count": visit.image_count,
                "animal_detections": counts[visit.visit_id],
                "duration": format_observed_span(visit.observed_span_seconds, language),
                "location": visit.location_id,
                "started": visit.started_at.astimezone(CAMERA_TIMEZONE).strftime(
                    "%H:%M"
                ),
                "ended": visit.ended_at.astimezone(CAMERA_TIMEZONE).strftime("%H:%M"),
            }
            for visit in visits
        ]
        with longest_section:
            ui.label(translate(language, "gallery.longest_visits")).classes(
                "text-xl font-semibold"
            )
            ui.label(translate(language, "gallery.detections_explanation")).classes(
                "text-xs text-gray-600"
            )
            ui.table(
                columns=[
                    {
                        "name": field, "label": translate(language, key),
                        "field": field, "align": "left",
                    }
                    for field, key in (
                        ("label", "gallery.column.species"),
                        ("image_count", "gallery.column.images"),
                        ("animal_detections", "gallery.column.detections"),
                        ("duration", "gallery.column.duration"),
                        ("location", "gallery.column.site"),
                        ("started", "gallery.column.first_seen"),
                        ("ended", "gallery.column.last_seen"),
                    )
                ],
                rows=records,
                row_key="visit_id",
                pagination={"rowsPerPage": 0},
            ).props("flat dense hide-bottom").classes("w-full max-w-full").mark(
                "longest-sightings-table"
            )

    def load_recent_data():
        local_images = image_paths(images_dir)
        try:
            rows = load_rows(csv_path)
        except FileNotFoundError:
            if not local_images:
                raise
            rows = []
        merged = rows_with_originals(
            rows, local_images, deleted_image_keys(csv_path)
        )
        # The landing page only shows the last 24 hours, so group only rows near that
        # window. The margin keeps visits that straddle the cutoff intact.
        now = datetime.now(UTC)
        window_start = now - timedelta(
            hours=RECENT_WINDOW_HOURS + RECENT_GROUPING_MARGIN_HOURS
        )
        recent = []
        for row in merged:
            taken = row_datetime(row)
            if taken is not None and taken >= window_start:
                recent.append(row)
        visits = top_recent_visits(recent, now=now)
        visit_keys = {key for visit in visits for key in visit.image_keys}
        detections = {}
        for row in recent:
            key = label_data.image_key(row)
            if key in visit_keys:
                detections[key] = max(detections.get(key, 0), animal_count(row))
        counts = {}
        for visit in visits:
            per_image = [detections.get(key, 0) for key in visit.image_keys]
            total = sum(per_image)
            counts[visit.visit_id] = (
                str(total) if all(per_image) else f"≥{total}" if total
                else translate(language, "gallery.unknown")
            )
        rows = recent_rows(with_visit_groups(recent), now=now)
        available = gallery_available_items(
            rows,
            local_images,
            images_dir,
            image_base_url,
            thumbnails_dir,
            thumbnail_base_url,
        )
        return visits, counts, rows, available

    def source_signature():
        path = Path(csv_path)
        paths = [path]
        if path.name == "human_labels.csv":
            repo_dir = path.parent.parent
            paths.extend(
                (
                    label_data.predictions_path(repo_dir),
                    path.with_name("image_metadata.csv"),
                    path.with_name("deleted_images.csv"),
                )
            )
        signature = []
        for path in paths:
            try:
                stat = path.stat()
            except FileNotFoundError:
                signature.append((path, None))
            else:
                signature.append((path, stat.st_ino, stat.st_size, stat.st_mtime_ns))
        return tuple(signature)

    last_signature = None
    refresh_lock = asyncio.Lock()

    async def refresh_data():
        nonlocal missing_count
        try:
            visits, counts, rows, available = await run.io_bound(load_recent_data)
        except OSError, ValueError, csv.Error:
            logger.exception("Could not load recent gallery data")
            status.set_text(translate(language, "gallery.recent.unavailable"))
            status.set_visibility(True)
            all_items.clear()
            items.clear()
            update_counts()
            pagination.set_visibility(False)
            grid.clear()
            longest_section.clear()
            longest_section.set_visibility(False)
            return False
        render_longest_sightings(visits, counts)
        all_items[:] = available
        missing_count = len(rows) - len(all_items)
        update_counts()
        apply_species()
        return True

    async def refresh():
        nonlocal last_signature
        async with refresh_lock:
            try:
                signature = source_signature()
            except OSError:
                logger.exception("Could not inspect recent gallery data sources")
                signature = None
            if await refresh_data():
                last_signature = signature

    async def refresh_if_changed():
        try:
            changed = source_signature() != last_signature
        except OSError:
            logger.exception("Could not inspect recent gallery data sources")
            changed = True
        if changed:
            await refresh()

    boxes.listeners.append(show_page)
    focus.listeners.append(show_page)
    await refresh()
    ui.timer(60, refresh, immediate=False)
    ui.timer(5, refresh_if_changed, immediate=False)
    return refresh_after_heading


async def build_gallery_page(
    csv_path, images_dir=None, image_base_url=None, today=None, location=None,
    search=None, hours=None, language="en-GB", editable_labels=False,
    thumbnails_dir=None, thumbnail_base_url=None,
):
    translate = i18n.default_catalogue().translate
    enable_interactive_image_fallback()
    ui.label(translate(language, "navigation.gallery")).classes("text-xl font-semibold")
    images_dir = Path(images_dir) if images_dir is not None else IMAGES_DIR

    def load_gallery_data():
        rows = load_rows(csv_path)
        distinct = []
        by_image = {}
        for row in rows:
            records = by_image.setdefault(label_data.image_key(row), [])
            if row not in records:
                records.append(row)
                distinct.append(row)
        local_images = image_paths(images_dir)
        rows = with_visit_groups(
            rows_with_originals(
                distinct, local_images, deleted_image_keys(csv_path)
            )
        )
        return rows, local_images

    try:
        rows, local_images = await run.io_bound(load_gallery_data)
    except (OSError, ValueError, csv.Error) as error:
        logger.exception("Could not load gallery data")
        ui.label(translate(language, "gallery.data_unavailable")).classes(
            "text-lg font-semibold"
        )
        ui.label(str(error))
        return

    labels = {
        str(value).strip()
        for row in rows
        for value in (row.get("class"), row.get("manual_label"))
        if str(value or "").strip()
    }
    locations = {nfc(row["location_id"]) for row in rows}
    gallery_species = RECENT_SPECIES | {"bird", "crow", "pigeon"}
    species_options = {
        f"only {species}": display_label(species)
        for species in (*sorted(gallery_species), "human", "none", "unknown")
    }
    location_options = {
        f"at {location}": location for location in sorted(locations, key=normalize_text)
    }
    if location is not None:
        location = nfc(location)
        location_options.setdefault(f"at {location}", location)
    date_options = dict(FILTER_EXAMPLES["Dates"])
    if hours is not None:
        date_options[f"last {hours} hours"] = f"Last {hours} hours"
    years = {taken.year for row in rows if (taken := row_datetime(row)) is not None}
    date_options.update({f"in {year}": str(year) for year in sorted(years)})
    date_options.update(
        {
            f"in {calendar.month_name[month]}": f"{calendar.month_name[month]} "
            "(any year)"
            for month in range(1, 13)
        }
    )
    items = []
    selected_species = set()
    species_names = {
        species: display_label(species) for species in sorted(RECENT_SPECIES)
    }
    species_buttons = {}
    boxes = ImageToggle(
        True, translate(language, "gallery.boxes"), "crop_free",
        translate(language, "gallery.toggle_boxes"),
    )
    focus = ImageToggle(
        False, translate(language, "gallery.focus"), "center_focus_strong",
        translate(language, "gallery.focus_subject"),
    )
    show_image, close_image_viewer = build_image_viewer(
        items, boxes, focus, language=language,
        edit_label=label_editor_for(csv_path, editable_labels),
    )

    with ui.row().classes("w-full items-center gap-2"):
        prompt = (
            ui.input("Smart filter", placeholder=f'e.g. "{EXAMPLE_PROMPT}"')
            .props("clearable")
            .classes("flex-grow")
        )
        ui.button("Filter", icon="search", on_click=lambda: apply()).props("no-caps")
        boxes.button("gallery-boxes")
        focus.button("gallery-focus")
    with ui.row().classes("w-full items-center gap-2"):
        ui.label("Quick species filters").classes("text-sm font-medium")
        for species, title in {"all": "All", **species_names}.items():
            species_buttons[species] = (
                ui.button(title, on_click=lambda species=species: toggle_species(species))
                .props("no-caps dense")
                .mark(f"gallery-species-{species.replace(' ', '-')}")
            )
    with ui.expansion("Filter guide", icon="info").classes("w-full"):
        ui.markdown(FILTER_GUIDE).classes("w-full")
    with ui.card().classes("status-panel w-full gap-2").mark("gallery-example-filters"):
        ui.label("Example filters").classes("font-medium")
        ui.label(
            "Selections combine across categories. Species and Locations allow "
            "multiple choices; clear a category to remove it. Quick examples "
            "remain below."
        ).classes("text-sm text-gray-600")
        selections = {"Locations": [f"at {location}"]} if location is not None else {}
        if hours is not None:
            selections["Dates"] = [f"last {hours} hours"]
        selection_prompt = " ".join(
            fragment for category in ("Locations", "Dates")
            for fragment in selections.get(category, [])
        ) or None
        if selection_prompt is not None:
            prompt.value = selection_prompt
        elif search is not None:
            prompt.value = search
        selectors = {}
        selection_order = (
            "Species",
            "Locations",
            "Dates",
            "Lighting",
            "Temperature",
            "Review status",
            "Sex",
            "Order",
        )

        def update_selection(category, value):
            nonlocal selection_prompt
            if value:
                selections[category] = value if isinstance(value, list) else [value]
            else:
                selections.pop(category, None)
            prompt.value = " ".join(
                fragment
                for selected_category in selection_order
                for fragment in selections.get(selected_category, [])
            )
            selection_prompt = prompt.value
            prompt.update()
            apply()

        with ui.grid(columns="repeat(auto-fit, minmax(min(100%, 190px), 1fr))").classes(
            "w-full gap-2"
        ):
            dropdowns = (
                ("Species", species_options, True),
                ("Locations", location_options, True),
                ("Dates", date_options, False),
                *(
                    (category, examples, False)
                    for category, examples in FILTER_EXAMPLES.items()
                    if category != "Dates"
                ),
            )
            for category, options, multiple in dropdowns:
                selectors[category] = ui.select(
                    options,
                    label=category,
                    multiple=multiple,
                    clearable=True,
                    value=(
                        selections.get(category, []) if multiple
                        else next(iter(selections.get(category, [])), None)
                    ),
                    on_change=lambda event, category=category: update_selection(
                        category, event.value
                    ),
                ).classes("w-full")
        with ui.row().classes("w-full flex-wrap gap-2"):
            for example in (
                "Relevant species only",
                "Show only wild boar of the last two weeks",
                "Only foxes",
                "Foxes in the dark in winter",
                "Badgers at Sauloch in March 2025",
                "Unlabelled images below 0 °C",
                "Latest 20 misclassified",
            ):
                ui.button(
                    example,
                    on_click=lambda example=example: select_example(example),
                ).props("flat no-caps dense")
    summary = ui.label().classes("text-sm text-gray-600")
    pagination = (
        ui.pagination(1, 1, direction_links=True, on_change=lambda: show_page())
        .props("max-pages=7 boundary-links ellipses")
        .classes("max-w-full overflow-x-auto")
    )
    grid = ui.grid(columns="repeat(auto-fill, minmax(min(100%, 220px), 1fr))").classes(
        "w-full gap-3"
    )

    def show_page():
        grid.clear()
        first = (pagination.value - 1) * PAGE_SIZE
        with grid:
            for index, (row, source) in enumerate(
                items[first : first + PAGE_SIZE], start=first
            ):
                gallery_card(
                    row,
                    source,
                    lambda index=index: show_image(index),
                    show_boxes=boxes.visible,
                    detailed=True,
                    focus=focus.visible,
                    language=language,
                )

    boxes.listeners.append(show_page)
    focus.listeners.append(show_page)

    def toggle_species(species):
        if species == "all":
            selected_species.clear()
        elif species in selected_species:
            selected_species.remove(species)
        else:
            selected_species.add(species)
        apply()

    def apply():
        close_image_viewer()
        text = prompt.value or ""
        selected_locations = selections.get("Locations", [])
        exact_selection = location is not None and selected_locations and text == selection_prompt
        if exact_selection:
            other_text = " ".join(
                fragment
                for category in selection_order if category != "Locations"
                for fragment in selections.get(category, [])
            )
            gallery_filter = parse_filter_prompt(other_text, labels, locations, today)
            gallery_filter.locations = {
                location_options[fragment] for fragment in selected_locations
            }
        else:
            gallery_filter = parse_filter_prompt(text, labels, locations, today)
        if text.strip() and gallery_filter.is_empty():
            ui.notify("Filter not understood; showing all images", type="warning")
        description = describe_filter(gallery_filter)
        matches = filter_rows(rows, gallery_filter)
        if exact_selection:
            matches = [
                row for row in matches
                if nfc(row["location_id"]) in gallery_filter.locations
            ]
        available = gallery_available_items(
            matches,
            local_images,
            images_dir,
            image_base_url,
            thumbnails_dir,
            thumbnail_base_url,
        )
        photos = {species: set() for species in species_buttons}
        for row, _ in available:
            key = label_data.image_key(row)
            photos["all"].add(key)
            species = normalize_text(row_label(row))
            if species in species_names:
                photos[species].add(key)
        for species, button in species_buttons.items():
            title = "All" if species == "all" else species_names[species]
            button.set_text(f"{title} ({len(photos[species])})")
            button.set_visibility(
                species == "all" or bool(photos[species]) or species in selected_species
            )
            active = not selected_species if species == "all" else species in selected_species
            button.props(
                "unelevated" if active else "outline",
                remove="outline" if active else "unelevated",
            ).props(f'aria-pressed="{str(active).lower()}"')
        if selected_species:
            matches = [
                row for row in matches
                if normalize_text(row_label(row)) in selected_species
            ]
            description += " · quick species: " + ", ".join(
                species_names[species] for species in sorted(selected_species)
            )
        items[:] = [
            (row, source) for row, source in available
            if not selected_species or normalize_text(row_label(row)) in selected_species
        ]
        item_keys = {label_data.image_key(row) for row, _ in items}
        missing = len({label_data.image_key(row) for row in matches} - item_keys)
        summary.set_text(
            f"{len(item_keys)} images · {description}"
            + (f" · {missing} not available locally or in the cloud" if missing else "")
        )
        pages = max(1, math.ceil(len(items) / PAGE_SIZE))
        pagination.max = pages
        pagination.set_visibility(pages > 1)
        if pagination.value != 1:
            pagination.set_value(1)
        else:
            show_page()

    def select_example(example):
        nonlocal selection_prompt
        selections.clear()
        selection_prompt = None
        for category, selector in selectors.items():
            selector.value = [] if category in {"Species", "Locations"} else None
            selector.update()
        prompt.value = example
        prompt.update()
        apply()

    prompt.on("keydown.enter", apply)
    apply()
