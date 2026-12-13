"""Read-only, validated queries over existing sighting labels."""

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
    text = question.strip().rstrip("?").strip()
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
    raise ValueError("Try 'When was the last fox sighting?' or 'How many images of fox?'")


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
    matching = filter_rows([row for row in complete_rows if image_key(row) not in conflicts], filters)
    notice = " Conflicting image records were excluded." if conflicts else ""
    if len(complete_rows) != len(rows):
        notice += " Incomplete image records were excluded."
    description = describe_filter(filters)
    if action == "count":
        count = len({image_key(row) for row in matching})
        return f"{description}: {count} image{'s' if count != 1 else ''}.{notice}"
    for row in matching:
        taken = row_datetime(row)
        if taken:
            return f"Latest {row_label(row)}: {format_datetime(taken)} at {row.get('location_id', 'unknown location')} (filters: {description}).{notice}"
    return f"No dated sightings found for {description}.{notice}"


def prepare_answer(rows, question, explain):
    action, query = parse_question(question)
    facts = answer_query(rows, action, query)
    messages = [
        {"role": "system", "content": (
            "You summarize wildlife database results. Use one short sentence. "
            "Never invent or change a date, time, place, species, number, condition, "
            "or unit. Copy the date and time exactly as written. Images are photos, "
            "not animals. Include any notice about excluded records. Do not add "
            "information. Do not explain your answer. Output only the summary."
        )},
        {"role": "user", "content": (
            f"Latest hare: 🕒 4. Mar 25 17:20 at Pine (filters: only {species_emoji('hare')} hare)."
        )},
        {"role": "assistant", "content": (
            "The latest hare sighting was on 4. Mar 25 at 17:20 at Pine."
        )},
        {"role": "user", "content": (
            f"only {species_emoji('fox')} fox · 📅 1. Jan 26 – 31. Dec 26 · 🌙 night: 741 images. "
            "Conflicting image records were excluded."
        )},
        {"role": "assistant", "content": (
            "There are 741 fox images at night from 1. Jan 26 – 31. Dec 26. "
            "Conflicting image records were excluded."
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
    with ui.column().classes("w-full max-w-3xl mx-auto gap-4"):
        ui.label("Chat").classes("text-2xl font-semibold")
        with ui.element("div"):
            ui.label(
                "Ask: When was the last fox sighting? Or: How many raccoons in December? "
                "Use "
            ).classes("inline")
            ui.link("gallery", "/gallery")
            ui.label(" search filters for species, locations, dates and more.").classes("inline")
        ui.label(
            "The verified facts are authoritative. Model commentary may contain errors."
        ).classes("text-sm text-gray-700")
        transcript = ui.column().classes("w-full")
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
                ui.chat_message(text=text, name="You", sent=True)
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
                with transcript:
                    with ui.expansion("Verified facts").classes("w-full"):
                        ui.label(facts)
                    with ui.chat_message(name="Model commentary (unverified)"):
                        commentary = ui.label("")
                        ui.link(
                            "View matching images in gallery",
                            f"/gallery?{urlencode({'q': query})}",
                        )
                iterator = hailo_bridge.stream_chat(
                    str(Path(csv_path).parent / ".sightings-bridge.sock"), messages
                )
                explanation = ""
                while True:
                    chunk = await run.io_bound(next, iterator, None)
                    if chunk is None:
                        break
                    explanation += chunk
                    commentary.set_text(explanation)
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
