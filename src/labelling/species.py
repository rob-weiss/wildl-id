"""Shared species lists and configurable emoji for the application."""

import json
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "relevant_species.json"
RECENT_SPECIES = frozenset(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
GAME_SPECIES = frozenset(
    json.loads(CONFIG_PATH.with_name("game_species.json").read_text(encoding="utf-8"))
)
EMOJI_CONFIG_PATH = CONFIG_PATH.with_name("species_emojis.json")


def load_species_emojis(path: Path) -> tuple[str, dict[str, str]]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != {"fallback", "species"}:
        raise ValueError(f"{path}: expected fallback and species fields")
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
    return fallback, emojis


DEFAULT_EMOJI, LABEL_EMOJIS = load_species_emojis(EMOJI_CONFIG_PATH)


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
