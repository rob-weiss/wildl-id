"""Read-only, validated queries over existing sighting labels."""

from collections import Counter
from pathlib import Path
import re
from urllib.parse import urlencode

from nicegui import run, ui
from src.labelling.label_data import format_datetime, image_key
from src.labelling.species import species_emoji
from web import hailo_bridge
from web.gallery import describe_filter, filter_rows, load_rows, normalize_text, parse_filter_prompt, row_datetime, row_label

MAX_QUESTION_LENGTH = 500


def parse_question(question):
    if not isinstance(question, str) or len(question) > MAX_QUESTION_LENGTH:
        raise ValueError("Questions must be at most 500 characters")
    text = question.strip().rstrip("?.!").strip()
    summary = re.fullmatch(
        r"(?:summari[sz]e|(?:a\s+)?summary\s+of)\s+"
        r"(?:(?:sightings|images|photos|pictures)\s+(?:for\s+)?)?(.+)",
        text, re.IGNORECASE,
    )
    latest = re.fullmatch(
        r"when was the last (.+?) (?:sighting|sighted)\b(.*)",
        text, re.IGNORECASE,
    )
    if not latest:
        latest = re.fullmatch(
            r"when (?:did|were|was) (.+?) last (?:seen|appear|spotted|sighted)\b(.*)",
            text, re.IGNORECASE,
        )
    count = re.fullmatch(
        r"how many (?:images|photos|pictures) (?:were|are) there of (.+)",
        text, re.IGNORECASE,
    )
    if not count:
        count = re.fullmatch(
            r"how many (?:images|photos|pictures) of (.+?) (?:were|are) there",
            text, re.IGNORECASE,
        )
    if not count:
        count = re.fullmatch(r"how many (?:(?:images|photos|pictures) of )?(.+)", text, re.IGNORECASE)
    if latest:
        return "latest", latest.group(1) + latest.group(2)
    if count:
        return "count", count.group(1)
    if summary:
        return "summary", summary.group(1)
    raise ValueError(
        "Try 'When was the last fox sighting?', 'How many images of fox?', "
        "or 'Summarise December at Eichelesgarten.'"
    )


def answer_query(rows, action, query):
    labels = {row_label(row) for row in rows if row_label(row)}
    locations = {row.get("location_id", "") for row in rows if row.get("location_id")}
    filters = parse_filter_prompt(query, labels, locations, strict=True)
    if filters.oldest_first or filters.limit is not None:
        raise ValueError("Ordering and result limits are not supported in chat")
    signatures = {}
    conflicts = set()
    complete_rows = [
        row for row in rows
        if all(isinstance(row.get(field), str) and row[field].strip()
               for field in ("location_id", "image_file"))
    ]
    for row in complete_rows:
        key = image_key(row)
        signature = (normalize_text(row_label(row)), row_datetime(row))
        if key in signatures and signatures[key] != signature:
            conflicts.add(key)
        signatures[key] = signature
    matching = filter_rows(complete_rows, filters)
    notice = (
        " Conflicting image records were excluded."
        if any(image_key(row) in conflicts for row in matching) else ""
    )
    matching = [row for row in matching if image_key(row) not in conflicts]
    if len(complete_rows) != len(rows):
        notice += " Incomplete image records were excluded."
    description = describe_filter(filters)
    if action == "count":
        count = len({image_key(row) for row in matching})
        return f"{description}: {count} image{'s' if count != 1 else ''}.{notice}"
    if action == "summary":
        if filters.months and not filters.start and not filters.end and filters.hours is None:
            description += " (all years)"
        unique = {}
        for row in matching:
            unique.setdefault(image_key(row), row)
        count = len(unique)
        result = f"{description}: {count} image{'s' if count != 1 else ''}."
        if unique:
            labels = Counter(normalize_text(row_label(row)) or "unlabelled" for row in unique.values())
            breakdown = ", ".join(
                f"{total} {species_emoji(label)} {label}"
                for label, total in sorted(labels.items(), key=lambda item: (-item[1], item[0]))
            )
            result += f" Images by label: {breakdown}."
            latest = next((row for row in unique.values() if row_datetime(row)), None)
            if latest:
                result += f" Latest image: {format_datetime(row_datetime(latest))} at {latest['location_id']}."
        return result + notice
    for row in matching:
        taken = row_datetime(row)
        if taken:
            return f"Latest {row_label(row)}: {format_datetime(taken)} at {row.get('location_id', 'unknown location')} (filters: {description}).{notice}"
    return f"No dated sightings found for {description}.{notice}"


def prepare_answer(rows, question, explain):
    action, query = parse_question(question)
    facts = answer_query(rows, action, query)
    instruction = (
        "Summarize the image total, counts by label and latest image when present. "
        if action == "summary" else "Use one short sentence. "
    )
    example_notice = (
        " Conflicting image records were excluded."
        if "Conflicting image records were excluded." in facts else ""
    )
    messages = [
        {"role": "system", "content": (
            "You summarize wildlife database results. "
            + instruction +
            "Never invent or change a date, time, place, species, number, condition, "
            "or unit. Dark and bright describe lighting, not time of day. "
            "Copy the date and time exactly as written. Images are photos, "
            "not animals. Include any notice about excluded records only if present. Do not add "
            "information. Do not explain your answer. Output only the summary."
        )},
        {"role": "user", "content": (
            f"Latest hare: 🕒 4. Mar 25 17:20 at Pine (filters: only {species_emoji('hare')} hare)."
        )},
        {"role": "assistant", "content": (
            "The latest hare sighting was on 4. Mar 25 at 17:20 at Pine."
        )},
        {"role": "user", "content": (
            f"only {species_emoji('fox')} fox · 📅 1. Jan 26 – 31. Dec 26 · 🌙 dark lighting: 741 images."
            + example_notice
        )},
        {"role": "assistant", "content": (
            "There are 741 fox images in dark lighting from 1. Jan 26 – 31. Dec 26."
            + example_notice
        )},
        {"role": "user", "content": (
            f"only {species_emoji('badger')} badger · 📅 1. Jan 24 – 31. Dec 24: 0 images."
        )},
        {"role": "assistant", "content": (
            "There are no badger images from 1. Jan 24 – 31. Dec 24."
        )},
        {"role": "user", "content": facts},
    ]
    return facts, explain(messages)


def build_sightings_chat(csv_path):
    ui.add_head_html("""
        <style>
        .sightings-chat-transcript .q-message-text--sent,
        .sightings-chat-prompt .q-message-text--received {
            min-height: 0;
            padding-block: 4px;
        }
        </style>
    """)
    with ui.column().classes("w-full max-w-3xl mx-auto gap-4"):
        ui.label("Chat").classes("text-2xl font-semibold")
        with ui.element("div").mark("chat-search-guidance"):
            ui.label("Use ").classes("inline")
            ui.link("gallery", "/gallery")
            ui.label(" search filters for species, locations, dates and more.").classes("inline")
        ui.markdown(
            "**Try:** “When was the last fox sighting?” · "
            "“How many raccoons in December?” · "
            "“Summarise December at Eichelesgarten.”"
        ).classes("text-sm text-gray-600 leading-relaxed").mark("chat-examples")
        ui.label(
            "The verified facts are authoritative. Model commentary may contain errors."
        ).classes("text-sm text-gray-700")
        transcript = ui.column().classes("w-full sightings-chat-transcript")
        question = ui.input("Ask about sightings").props("maxlength=500").classes("w-full")
        last_prompt = ""
        busy = False

        async def submit():
            nonlocal last_prompt, busy
            if busy:
                return
            text = (question.value or "").strip()
            if not text:
                return
            question.value = ""
            if len(text) > MAX_QUESTION_LENGTH:
                with transcript:
                    ui.chat_message(text="Questions must be at most 500 characters", name="Unable to answer")
                return
            last_prompt = text
            busy = True
            send.disable()
            with transcript:
                ui.chat_message(text=text, name="You", sent=False).classes(
                    "sightings-chat-prompt"
                ).props("bg-color=grey-4")
                with ui.row().classes("items-center") as progress:
                    ui.spinner(size="sm")
                    ui.label("Generating response")
            iterator = None
            try:
                rows = await run.io_bound(load_rows, csv_path)
                facts, messages = await run.io_bound(
                    prepare_answer,
                    rows,
                    text,
                    lambda messages: messages,
                )
                _, query = parse_question(text)
                iterator = hailo_bridge.stream_chat(
                    str(Path(csv_path).parent / ".sightings-bridge.sock"), messages
                )
                explanation = ""
                response_content = None
                commentary = None
                while True:
                    chunk = await run.io_bound(next, iterator, None)
                    if chunk is None:
                        break
                    if not chunk:
                        continue
                    if commentary is None:
                        with transcript:
                            with ui.chat_message(
                                name="Model commentary (unverified)", sent=True
                            ).classes("w-full").props("bg-color=green-2").mark(
                                "chat-assistant-response"
                            ):
                                with ui.column().classes("w-full gap-2") as response_content:
                                    commentary = ui.label("")
                    explanation += chunk
                    commentary.set_text(explanation)
                if response_content is None:
                    raise RuntimeError("Model returned an empty response")
                with response_content:
                    ui.link(
                        "View matching images in gallery",
                        f"/gallery?{urlencode({'q': query})}",
                    ).mark("chat-gallery-link")
                    with ui.expansion("Verified facts", value=False).classes(
                        "w-full"
                    ).mark("chat-verified-facts"):
                        ui.label(facts)
            except (ValueError, RuntimeError, OSError) as error:
                with transcript:
                    ui.chat_message(text=str(error), name="Unable to answer")
            finally:
                progress.delete()
                busy = False
                send.enable()

        def edit_last_prompt():
            if last_prompt:
                question.value = last_prompt

        send = ui.button("Send", on_click=submit).props("no-caps")
        question.on("keydown.enter", submit)
        question.on("keydown.up", edit_last_prompt)
