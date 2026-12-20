"""Translation catalogue with explicit, per-request language selection."""

import json
import string
from functools import lru_cache
from pathlib import Path

LANGUAGES = ("en-GB", "de", "swabian", "ravensberg")
DEFAULT_LANGUAGE = "en-GB"
CATALOGUE_PATH = Path(__file__).resolve().parents[1] / "config/translations.json"


def language_or_default(language: str | None) -> str:
    return language if isinstance(language, str) and language in LANGUAGES else DEFAULT_LANGUAGE


def _placeholders(message: str) -> set[str]:
    fields = set()
    for _, name, spec, conversion in string.Formatter().parse(message):
        if name is None:
            continue
        if not name.isidentifier() or spec or conversion:
            raise ValueError(f"Invalid translation placeholder: {name!r}")
        fields.add(name)
    return fields


class Catalogue:
    def __init__(self, entries):
        self._entries = entries

    def __contains__(self, key: str) -> bool:
        return key in self._entries

    def _value(self, language: str, key: str):
        entry = self._entries[key]
        language = language_or_default(language)
        if language in {"swabian", "ravensberg"} and language not in entry:
            language = "de"
        return entry[language]

    def translate(self, language: str, key: str, **values) -> str:
        message = self._value(language, key)
        if not isinstance(message, str):
            raise ValueError(f"Translation {key!r} requires a plural count")
        return message.format(**values)

    def plural(self, language: str, key: str, count: int, **values) -> str:
        message = self._value(language, key)
        if not isinstance(message, dict):
            raise ValueError(f"Translation {key!r} is not plural")
        return message["one" if count == 1 else "other"].format(count=count, **values)


def load_catalogue(path: Path = CATALOGUE_PATH) -> Catalogue:
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Translation catalogue must be a non-empty object")
    for key, entry in entries.items():
        if not isinstance(key, str) or not key or not isinstance(entry, dict):
            raise ValueError("Translation keys and entries must be valid")
        if not {"en-GB", "de"} <= entry.keys() or not entry.keys() <= set(LANGUAGES):
            raise ValueError(f"Translation {key!r} has invalid languages")
        expected = None
        plural = isinstance(entry["en-GB"], dict)
        for value in entry.values():
            if plural:
                if not isinstance(value, dict) or set(value) != {"one", "other"}:
                    raise ValueError(f"Translation {key!r} has incomplete plurals")
                messages = value.values()
            else:
                messages = (value,)
            for message in messages:
                if not isinstance(message, str) or not message:
                    raise ValueError(f"Translation {key!r} must contain text")
                fields = _placeholders(message)
                if expected is None:
                    expected = fields
                elif fields != expected:
                    raise ValueError(f"Translation {key!r} has mismatched placeholders")
    return Catalogue(entries)


@lru_cache(maxsize=1)
def default_catalogue() -> Catalogue:
    return load_catalogue()
