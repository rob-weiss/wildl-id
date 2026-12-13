"""Read-only, validated queries over existing sighting labels."""

from datetime import date
from pathlib import Path
import re

from nicegui import run, ui
from src.labelling.label_data import image_key
from web import hailo_bridge
from web.gallery import GalleryFilter, filter_rows, label_terms, load_rows, normalize_text, row_datetime, row_label

MAX_QUESTION_LENGTH = 500


def parse_question(question):
    if not isinstance(question, str) or len(question) > MAX_QUESTION_LENGTH:
        raise ValueError("Questions must be at most 500 characters")
    text = question.strip().rstrip("?").strip()
    date_match = re.search(
        r"\s+from\s+(\d{4}-\d{2}-\d{2})\s+to\s+(\d{4}-\d{2}-\d{2})$",
        text, re.IGNORECASE,
    )
    dates = {}
    if date_match:
        dates = {"start": date_match.group(1), "end": date_match.group(2)}
        text = text[:date_match.start()]
    location_match = re.search(r"\s+at\s+(.+)$", text, re.IGNORECASE)
    location = {}
    if location_match:
        location = {"location": location_match.group(1).strip()}
        text = text[:location_match.start()]
    latest = re.fullmatch(r"when was the last (.+?) sighting", text, re.IGNORECASE)
    count = re.fullmatch(r"how many (?:images|photos) of (.+)", text, re.IGNORECASE)
    if latest:
        return {"action": "latest", "species": latest.group(1), **location, **dates}
    if count:
        return {"action": "count", "species": count.group(1), **location, **dates}
    raise ValueError("Try 'When was the last fox sighting?' or 'How many images of fox?'")


def answer_query(rows, intent):
    allowed = {"action", "species", "location", "start", "end"}
    if not isinstance(intent, dict) or set(intent) - allowed:
        raise ValueError("Unsupported query")
    action = intent.get("action")
    species = intent.get("species")
    if action not in {"latest", "count"} or not isinstance(species, str) or not species.strip():
        raise ValueError("Specify a species and ask for the latest sighting or a count")
    labels = {row_label(row) for row in rows if row_label(row)}
    selected_labels = label_terms(labels).get(normalize_text(species.strip()))
    if not selected_labels:
        raise ValueError("Unknown or ambiguous species")
    locations = {row.get("location_id", "") for row in rows if row.get("location_id")}
    location = intent.get("location")
    selected_locations = set()
    if location is not None:
        if not isinstance(location, str) or not location.strip():
            raise ValueError("Invalid location")
        selected_locations = {name for name in locations if normalize_text(name) == normalize_text(location)}
        if len(selected_locations) != 1:
            raise ValueError("Unknown or ambiguous location")
    try:
        start = date.fromisoformat(intent["start"]) if intent.get("start") else None
        end = date.fromisoformat(intent["end"]) if intent.get("end") else None
    except (ValueError, TypeError):
        raise ValueError("Invalid date") from None
    if start and end and start > end:
        raise ValueError("Start date must not be after end date")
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
    filters = GalleryFilter(labels=selected_labels, locations=selected_locations, start=start, end=end)
    matching = filter_rows([row for row in complete_rows if image_key(row) not in conflicts], filters)
    notice = " Conflicting image records were excluded." if conflicts else ""
    if len(complete_rows) != len(rows):
        notice += " Incomplete image records were excluded."
    description = ", ".join(sorted(selected_labels))
    if selected_locations:
        description += " at " + next(iter(selected_locations))
    if start or end:
        description += f" ({start or 'earliest'} to {end or 'latest'})"
    if action == "count":
        count = len({image_key(row) for row in matching})
        return f"{description}: {count} image{'s' if count != 1 else ''}.{notice}"
    for row in matching:
        taken = row_datetime(row)
        if taken:
            return f"Latest {row_label(row)}: {taken.isoformat(timespec='minutes')} at {row.get('location_id', 'unknown location')}.{notice}"
    return f"No dated sightings found for {description}.{notice}"


def prepare_answer(rows, question, explain):
    facts = answer_query(rows, parse_question(question))
    messages = [
        {"role": "system", "content": (
            "Explain the supplied wildlife sighting facts briefly. Do not invent "
            "new facts. A count is a count of images, not individual animals."
        )},
        {"role": "user", "content": facts},
    ]
    return facts, explain(messages)


def build_sightings_chat(csv_path):
    with ui.column().classes("w-full max-w-3xl mx-auto gap-4"):
        ui.label("Sightings chat").classes("text-2xl font-semibold")
        ui.label(
            "Ask: When was the last fox sighting? Or: How many images of fox? "
            "Optionally add 'at LOCATION' and 'from YYYY-MM-DD to YYYY-MM-DD'."
        )
        ui.label(
            "The verified facts are authoritative. Model commentary may contain errors."
        ).classes("text-sm text-gray-700")
        transcript = ui.column().classes("w-full")
        question = ui.input("Ask about sightings").props("maxlength=500").classes("w-full")

        async def submit():
            text = (question.value or "").strip()
            if not text:
                return
            question.value = ""
            if len(text) > MAX_QUESTION_LENGTH:
                with transcript:
                    ui.chat_message(text="Questions must be at most 500 characters", name="Unable to answer")
                return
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
                with transcript:
                    ui.chat_message(text=facts, name="Verified facts")
                    with ui.chat_message(name="Model commentary (unverified)"):
                        commentary = ui.label("")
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
                send.enable()

        send = ui.button("Send", on_click=submit).props("no-caps")
