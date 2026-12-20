import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

species = import_module("src.labelling.species")


class RelevantSpeciesTests(unittest.TestCase):
    def test_standalone_species_import_does_not_require_repo_on_pythonpath(self):
        subprocess.run(
            [
                sys.executable, "-I", "-c",
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "from species import normalize_species; "
                "assert normalize_species('FOX') == 'fox'",
                str(Path(species.__file__).parent),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    def test_emoji_config_supports_custom_species_and_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "species_emojis.json"
            path.write_text(
                json.dumps({"fallback": "?", "species": {"fox": "F", "hare": "H"}}),
                encoding="utf-8",
            )
            fallback, emojis, font = species.load_species_emojis(path)
            self.assertEqual(font, "noto")
        with (
            patch.object(species, "LABEL_EMOJIS", emojis),
            patch.object(species, "DEFAULT_EMOJI", fallback),
        ):
            self.assertEqual(species.species_emoji(" FOX "), "F")
            self.assertEqual(species.species_emoji("lagomorph"), "H")
            self.assertEqual(species.species_emoji("new species"), "?")

    def test_emoji_config_rejects_invalid_values(self):
        invalid_configs = (
            [],
            {"fallback": "", "species": {"fox": "F"}},
            {"fallback": "?", "species": []},
            {"fallback": "?", "species": {"fox": 1}},
            {"fallback": "?", "species": {"fox": ""}},
            {"fallback": "?", "species": {" FOX ": "F"}},
            {"fallback": "?", "species": {"fox": "F"}, "font": "invalid"},
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "species_emojis.json"
            for config in invalid_configs:
                with self.subTest(config=config):
                    path.write_text(json.dumps(config), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "species_emojis.json"):
                        species.load_species_emojis(path)

    def test_configured_emojis_reach_review_gallery_and_map(self):
        review = import_module("src.labelling.review_app")
        gallery = import_module("web.gallery")
        camera_map = import_module("web.camera_map")
        with (
            patch.dict(species.LABEL_EMOJIS, {"fox": "<F>", "hare": "H"}),
            patch.object(species, "DEFAULT_EMOJI", "?"),
        ):
            self.assertEqual(review.display_label(" FOX "), "<F> FOX")
            self.assertEqual(gallery.display_label("lagomorph"), "H lagomorph")
            self.assertEqual(review.display_label("new species"), "? new species")
            icons = camera_map.sighting_icons(("fox", "lagomorph", "new species"))
            self.assertIn("&lt;F&gt;</span>", icons)
            self.assertIn(">H</span>", icons)
            self.assertIn(">?</span>", icons)

    def test_default_emoji_mapping_is_loaded_from_config(self):
        configured = json.loads(
            species.EMOJI_CONFIG_PATH.read_text(encoding="utf-8")
        )
        self.assertEqual(species.LABEL_EMOJIS, configured["species"])
        self.assertEqual(species.DEFAULT_EMOJI, configured["fallback"])
        self.assertEqual(species.EMOJI_FONT, configured["font"])

    def test_system_font_can_be_selected_in_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "species_emojis.json"
            path.write_text(json.dumps({
                "fallback": "?", "species": {"fox": "F"}, "font": "system",
            }), encoding="utf-8")
            self.assertEqual(species.load_species_emojis(path)[2], "system")

    def test_font_url_changes_when_font_contents_change(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "emoji.ttf"
            path.write_bytes(b"first font")
            with patch.object(species, "EMOJI_FONT_PATH", path, create=True):
                first = re.search(r'url\("([^"]+)"\)', species.emoji_font_css())[1]
                path.write_bytes(b"second font")
                second = re.search(r'url\("([^"]+)"\)', species.emoji_font_css())[1]
        self.assertTrue(first.startswith("/assets/NotoColorEmoji.ttf?"))
        self.assertNotEqual(first, second)

    def test_apple_color_font_renders_same_emoji_artwork(self):
        font = TTFont(species.EMOJI_FONT_PATH)
        self.assertIn("sbix", font)
        self.assertIn("glyf", font)
        self.assertIn("loca", font)
        del font["CBDT"]
        del font["CBLC"]
        apple_font = io.BytesIO()
        font.save(apple_font)
        apple_font.seek(0)
        original = ImageFont.truetype(species.EMOJI_FONT_PATH, 109)
        apple = ImageFont.truetype(apple_font, 109)
        emojis = set(species.LABEL_EMOJIS.values()) | {
            species.DEFAULT_EMOJI, "📍", "🕒", "📅", "☀️", "🌙", "🌡️"
        }
        for emoji in emojis:
            with self.subTest(emoji=emoji):
                for character in emoji:
                    if character not in ("\u200d", "\ufe0f"):
                        self.assertIn(ord(character), font.getBestCmap())
                images = []
                for face in (original, apple):
                    image = Image.new("RGBA", (160, 160))
                    ImageDraw.Draw(image).text(
                        (0, 0), emoji, font=face, embedded_color=True
                    )
                    images.append(image)
                self.assertIsNotNone(images[0].getbbox())
                self.assertEqual(images[0].tobytes(), images[1].tobytes())

    def test_class_emojis_match_approved_list(self):
        expected = {
            "badger": "\N{BADGER}",
            "bear": "\N{BEAR FACE}",
            "beaver": "\N{BEAVER}",
            "bird": "\N{BIRD}",
            "bison": "\N{BISON}",
            "cat": "\N{CAT}",
            "chamois": "\N{GOAT}",
            "cow": "\N{COW}",
            "crow": "\N{BIRD}\N{ZERO WIDTH JOINER}\N{BLACK LARGE SQUARE}",
            "dog": "\N{DOG}",
            "duck": "\N{DUCK}",
            "fallow deer": "\N{DEER}",
            "fox": "\N{FOX FACE}",
            "genet": "\N{CAT}",
            "goat": "\N{GOAT}",
            "hare": "\N{RABBIT}",
            "hedgehog": "\N{HEDGEHOG}",
            "horse": "\N{HORSE}",
            "ibex": "\N{GOAT}",
            "lynx": "\N{CAT}",
            "marmot": "\N{BEAVER}",
            "marten": "\N{OTTER}",
            "moose": "\N{MOOSE}",
            "mouflon": "\N{RAM}",
            "mouse": "\N{MOUSE}",
            "nutria": "\N{BEAVER}",
            "otter": "\N{OTTER}",
            "pigeon": "\N{DOVE OF PEACE}\N{VARIATION SELECTOR-16}",
            "raccoon": "\N{RACCOON}",
            "red deer": "\N{DEER}",
            "reindeer": "\N{DEER}",
            "roe deer": "\N{DEER}",
            "sheep": "\N{SHEEP}",
            "squirrel": "\N{CHIPMUNK}\N{VARIATION SELECTOR-16}",
            "wild boar": "\N{BOAR}",
            "wolf": "\N{WOLF FACE}",
            "wolverine": "\N{BADGER}",
            "human": "\N{STANDING PERSON}",
            "vehicle": "\N{AUTOMOBILE}",
            "none": "\N{NO ENTRY SIGN}",
            "unknown": "\N{BLACK QUESTION MARK ORNAMENT}",
        }
        self.assertEqual(species.LABEL_EMOJIS, expected)
        for label, emoji in expected.items():
            with self.subTest(label=label):
                self.assertEqual(species.species_emoji(label), emoji)

    def test_unknown_class_emoji_keeps_generic_fallback(self):
        self.assertEqual(species.species_emoji("new species"), "\N{PAW PRINTS}")

    def test_game_species_come_from_the_approved_configurable_keep_list(self):
        configured = json.loads(
            species.CONFIG_PATH.with_name("game_species.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(species.GAME_SPECIES, frozenset(configured))
        self.assertEqual(
            species.GAME_SPECIES,
            {
                "roe deer",
                "red deer",
                "fallow deer",
                "wild boar",
                "fox",
                "badger",
                "bird",
                "hare",
                "marten",
                "raccoon",
                "mouflon",
                "chamois",
                "nutria",
                "crow",
                "pigeon",
            },
        )

    def test_huntable_species_are_relevant_species_plus_crow_and_pigeon(self):
        configured = json.loads(
            species.CONFIG_PATH.with_name("huntable_species.json").read_text(
                encoding="utf-8"
            )
        )
        expected = {
            "roe deer",
            "wild boar",
            "badger",
            "marten",
            "fox",
            "hare",
            "raccoon",
            "crow",
            "pigeon",
        }

        self.assertEqual(species.HUNTABLE_SPECIES, frozenset(configured))
        self.assertEqual(species.HUNTABLE_SPECIES, expected)
        self.assertEqual(
            species.HUNTABLE_SPECIES,
            species.RECENT_SPECIES | {"crow", "pigeon"},
        )

    def test_normalize_species_keeps_crows_and_pigeons_separate_from_birds(self):
        for label in (
            "bird",
            "jay",
            "owl",
            "song_bird",
            "song bird",
            "woodpecker",
            "buzzard",
            "falcon",
        ):
            with self.subTest(label=label):
                self.assertEqual(species.normalize_species(label), "bird")
        for label in ("crow", "pigeon", "squirrel"):
            with self.subTest(label=label):
                self.assertEqual(species.normalize_species(label), label)

    def test_relevant_species_come_from_config_file(self):
        configured = json.loads(species.CONFIG_PATH.read_text(encoding="utf-8"))

        self.assertEqual(species.CONFIG_PATH.name, "relevant_species.json")
        self.assertEqual(species.RECENT_SPECIES, frozenset(configured))
        self.assertEqual(
            species.RECENT_SPECIES,
            {"roe deer", "wild boar", "badger", "marten", "fox", "hare", "raccoon"},
        )


if __name__ == "__main__":
    unittest.main()
