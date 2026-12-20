import json
import tempfile
import unittest
from pathlib import Path

from src import i18n


class CatalogueTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "translations.json"
        self.entries = {
            "gallery.title": {
                "en-GB": "Gallery",
                "de": "Galerie",
                "swabian": "Galerie",
            },
            "gallery.greeting": {
                "en-GB": "Hello {name}",
                "de": "Hallo {name}",
            },
            "gallery.images": {
                "en-GB": {"one": "{count} image", "other": "{count} images"},
                "de": {"one": "{count} Bild", "other": "{count} Bilder"},
                "swabian": {"one": "{count} Bild", "other": "{count} Bilder"},
            },
        }

    def catalogue(self):
        self.path.write_text(json.dumps(self.entries), encoding="utf-8")
        return i18n.load_catalogue(self.path)

    def test_explicit_locale_and_swabian_fallback(self):
        catalogue = self.catalogue()
        self.assertEqual(catalogue.translate("en-GB", "gallery.title"), "Gallery")
        self.assertEqual(catalogue.translate("de", "gallery.title"), "Galerie")
        self.assertEqual(
            catalogue.translate("swabian", "gallery.greeting", name="Robin"),
            "Hallo Robin",
        )
        self.assertEqual(catalogue.translate("unknown", "gallery.title"), "Gallery")

    def test_plural_messages_use_requested_language_and_count(self):
        catalogue = self.catalogue()
        self.assertEqual(catalogue.plural("en-GB", "gallery.images", 1), "1 image")
        self.assertEqual(catalogue.plural("en-GB", "gallery.images", 2), "2 images")
        self.assertEqual(catalogue.plural("de", "gallery.images", 2), "2 Bilder")

    def test_ravensberger_translation_and_german_fallback(self):
        self.entries["gallery.title"]["ravensberg"] = "Platt"
        catalogue = self.catalogue()
        self.assertEqual(catalogue.translate("ravensberg", "gallery.title"), "Platt")
        self.assertEqual(
            catalogue.translate("ravensberg", "gallery.greeting", name="Robin"),
            "Hallo Robin",
        )
        self.assertEqual(catalogue.plural("ravensberg", "gallery.images", 2), "2 Bilder")

    def test_ravensberger_catalogue_uses_attested_local_words(self):
        catalogue = i18n.default_catalogue()
        self.assertEqual(catalogue.translate("ravensberg", "language.label"), "Sproke")
        self.assertEqual(catalogue.translate("ravensberg", "species.fox"), "Foss")
        self.assertEqual(catalogue.plural("ravensberg", "notification.species.fox", 2), "Fösse")

    def test_missing_translation_and_incompatible_placeholders_are_rejected(self):
        self.entries["gallery.title"].pop("de")
        with self.assertRaises(ValueError):
            self.catalogue()
        self.entries["gallery.title"]["de"] = "Galerie {extra}"
        with self.assertRaises(ValueError):
            self.catalogue()

    def test_incomplete_plural_and_unknown_key_are_rejected(self):
        self.entries["gallery.images"]["de"].pop("other")
        with self.assertRaises(ValueError):
            self.catalogue()
        self.entries["gallery.images"]["de"]["other"] = "{count} Bilder"
        with self.assertRaises(KeyError):
            self.catalogue().translate("de", "not.a.key")
