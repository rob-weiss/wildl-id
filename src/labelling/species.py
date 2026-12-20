"""Shared species lists and configurable emoji for the application."""

import hashlib
import json
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "relevant_species.json"
RECENT_SPECIES = frozenset(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
HUNTABLE_SPECIES = frozenset(
    json.loads(
        CONFIG_PATH.with_name("huntable_species.json").read_text(encoding="utf-8")
    )
)
GAME_SPECIES = frozenset(
    json.loads(CONFIG_PATH.with_name("game_species.json").read_text(encoding="utf-8"))
)
EMOJI_CONFIG_PATH = CONFIG_PATH.with_name("species_emojis.json")
EMOJI_FONT_PATH = CONFIG_PATH.parents[1] / "docs/assets/NotoColorEmoji.ttf"


def load_species_emojis(path: Path) -> tuple[str, dict[str, str], str]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(config, dict)
        or not {"fallback", "species"} <= set(config) <= {"fallback", "species", "font"}
    ):
        raise ValueError(f"{path}: expected fallback, species, and optional font fields")
    font = config.get("font", "noto")
    if font not in ("noto", "system"):
        raise ValueError(f"{path}: font must be noto or system")
    fallback = config["fallback"]
    emojis = config["species"]
    if not isinstance(fallback, str) or not fallback.strip():
        raise ValueError(f"{path}: fallback must be a non-empty string")
    if not isinstance(emojis, dict) or not emojis:
        raise ValueError(f"{path}: species must be a non-empty mapping")
    for label, emoji in emojis.items():
        if not label or label != label.strip().lower():
            raise ValueError(f"{path}: species names must be lowercase and trimmed")
        if not isinstance(emoji, str) or not emoji.strip():
            raise ValueError(f"{path}: emoji for {label!r} must be a non-empty string")
    return fallback, emojis, font


DEFAULT_EMOJI, LABEL_EMOJIS, EMOJI_FONT = load_species_emojis(EMOJI_CONFIG_PATH)


def emoji_font_family():
    return (
        '"Noto Color Emoji", Roboto, -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif'
        if EMOJI_FONT == "noto"
        else 'Roboto, -apple-system, "Helvetica Neue", Helvetica, Arial, "Apple Color Emoji", "Segoe UI Emoji", sans-serif'
    )


def emoji_font_css():
    version = hashlib.sha256(EMOJI_FONT_PATH.read_bytes()).hexdigest()[:16]
    return """
        @font-face {
            font-family: "Noto Color Emoji";
            src: url("/assets/NotoColorEmoji.ttf?v=""" + version + """") format("truetype");
            font-style: normal;
            font-weight: 400;
            font-display: swap;
            unicode-range:
                U+00A9, U+00AE, U+203C, U+2049, U+2122, U+2139,
                U+2194-2199, U+21A9-21AA, U+231A-231B, U+2328,
                U+23CF, U+23E9-23F3, U+23F8-23FA, U+24C2,
                U+25AA-25AB, U+25B6, U+25C0, U+25FB-25FE,
                U+2600-27BF, U+2934-2935, U+2B05-2B07,
                U+2B1B-2B1C, U+2B50, U+2B55, U+3030, U+303D,
                U+3297, U+3299, U+1F000-1FAFF, U+1FC00-1FFFD,
                U+200D, U+20E3, U+FE0F;
        }
        body, body .leaflet-container, body .leaflet-tooltip,
        body .leaflet-popup-content, body .q-field__native {
            font-family: """ + emoji_font_family() + "; }"


def normalize_species(label):
    label = str(label).strip().lower()
    if label.replace("_", " ") in {
        "song bird",
        "songbird",
        "woodpecker",
        "buzzard",
        "falcon",
        "owl",
        "jay",
    }:
        return "bird"
    return {
        "equid": "horse",
        "lagomorph": "hare",
        "micromammal": "mouse",
        "mustelid": "marten",
    }.get(label, label)


def species_emoji(label):
    return LABEL_EMOJIS.get(normalize_species(label), DEFAULT_EMOJI)


def pluralize_species(label, count):
    label = str(label).strip()
    if count == 1 or label.casefold().endswith("deer"):
        return label
    last_word = label.rsplit(maxsplit=1)[-1]
    if last_word.endswith(("s", "x", "z", "ch", "sh")):
        return f"{label}es"
    if (
        last_word.endswith("y")
        and len(last_word) > 1
        and last_word[-2].casefold() not in "aeiou"
    ):
        return f"{label[:-1]}ies"
    return f"{label}s"


def species_name(label, language="en-GB"):
    from src import i18n

    label = str(label).strip()
    catalogue = i18n.default_catalogue()
    key = f"species.{label.casefold()}"
    if i18n.language_or_default(language) != "en-GB" and key in catalogue:
        return catalogue.translate(language, key)
    return label


def species_count(label, count, language="en-GB"):
    from src import i18n

    catalogue = i18n.default_catalogue()
    key = f"species_count.{str(label).strip().casefold()}"
    if key in catalogue:
        return catalogue.plural(language, key, count)
    return f"{count} {pluralize_species(label, count)}"
