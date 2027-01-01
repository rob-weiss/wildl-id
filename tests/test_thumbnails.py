import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageCms


def load_thumbnail_module():
    try:
        return importlib.import_module("src.labelling.thumbnails")
    except ModuleNotFoundError as error:
        if error.name == "src.labelling.thumbnails":
            return None
        raise


class ThumbnailGenerationTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.images = self.root / "images"
        self.thumbnails = self.root / "thumbnails"
        self.manifest = self.root / "logs" / "thumbnails-manifest.json"
        self.source = self.images / "2025" / "Camera A" / "fox 1.jpg"
        self.source.parent.mkdir(parents=True)

    def generate(self, **options):
        module = load_thumbnail_module()
        self.assertIsNotNone(module, "thumbnail generator module is missing")
        return module.generate_thumbnails(
            self.images,
            self.thumbnails,
            self.manifest,
            **options,
        )

    def test_generation_applies_orientation_and_640_pixel_bound_without_changing_original(self):
        image = Image.new("RGB", (1200, 800), "red")
        exif = image.getexif()
        exif[274] = 6
        image.save(self.source, exif=exif)
        original_bytes = self.source.read_bytes()

        report = self.generate()

        preview = self.thumbnails / "2025" / "Camera A" / "fox 1.jpg.webp"
        self.assertEqual(report.generated, 1)
        self.assertEqual(self.source.read_bytes(), original_bytes)
        with Image.open(preview) as result:
            self.assertEqual(result.format, "WEBP")
            self.assertEqual(result.size, (427, 640))
            self.assertEqual(result.getexif(), {})

    def test_generation_preserves_transparency_and_srgb_profile(self):
        image = Image.new("RGBA", (80, 40), (200, 30, 20, 96))
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        image.save(self.source.with_suffix(".png"), icc_profile=profile)

        report = load_thumbnail_module()
        self.assertIsNotNone(report, "thumbnail generator module is missing")
        report = report.generate_thumbnails(
            self.images,
            self.thumbnails,
            self.manifest,
        )

        self.assertEqual(report.generated, 1)
        with Image.open(self.thumbnails / "2025" / "Camera A" / "fox 1.png.webp") as result:
            self.assertEqual(result.mode, "RGBA")
            self.assertEqual(result.getchannel("A").getextrema(), (96, 96))
            self.assertEqual(result.info["icc_profile"], profile)

    def test_generation_preserves_palette_transparency(self):
        image = Image.new("P", (2, 1))
        image.putpalette([255, 0, 0, 0, 255, 0] + [0] * 762)
        image.putdata([0, 1])
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        image.save(
            self.source.with_suffix(".png"),
            transparency=0,
            icc_profile=profile,
        )

        report = self.generate()

        self.assertEqual(report.generated, 1)
        with Image.open(
            self.thumbnails / "2025" / "Camera A" / "fox 1.png.webp"
        ) as result:
            self.assertIn("A", result.getbands())
            alpha = result.getchannel("A")
            self.assertEqual(alpha.getpixel((0, 0)), 0)
            self.assertEqual(alpha.getpixel((1, 0)), 255)

    def test_generation_strips_xmp_metadata(self):
        xmp = b'<x:xmpmeta xmlns:x="adobe:ns:meta/">private metadata</x:xmpmeta>'
        Image.new("RGB", (20, 10), "green").save(
            self.source.with_suffix(".webp"),
            format="WEBP",
            xmp=xmp,
        )

        report = self.generate()

        self.assertEqual(report.generated, 1)
        with Image.open(
            self.thumbnails / "2025" / "Camera A" / "fox 1.webp.webp"
        ) as result:
            self.assertNotIn("xmp", result.info)

    def test_unchanged_preview_is_reused_without_rewriting_it(self):
        Image.new("RGB", (100, 60), "blue").save(self.source)
        first = self.generate()
        preview = self.thumbnails / "2025" / "Camera A" / "fox 1.jpg.webp"
        original_preview_mtime = preview.stat().st_mtime_ns
        entry = json.loads(self.manifest.read_text())["entries"][
            "2025/Camera A/fox 1.jpg"
        ]

        second = self.generate()

        self.assertEqual((first.generated, second.generated, second.reused), (1, 0, 1))
        self.assertEqual(preview.stat().st_mtime_ns, original_preview_mtime)
        self.assertEqual(
            entry.get("source_path"),
            "2025/Camera A/fox 1.jpg",
        )

    def test_deleted_source_removes_its_preview_and_manifest_entry(self):
        Image.new("RGB", (100, 60), "blue").save(self.source)
        self.generate()
        preview = self.thumbnails / "2025" / "Camera A" / "fox 1.jpg.webp"
        self.source.unlink()

        report = self.generate()

        manifest = json.loads(self.manifest.read_text())
        self.assertEqual(report.removed, 1)
        self.assertFalse(preview.exists())
        self.assertNotIn("2025/Camera A/fox 1.jpg", manifest["entries"])

    def test_dry_run_counts_an_excluded_preview_removal_once(self):
        Image.new("RGB", (100, 60), "blue").save(self.source)
        self.generate()
        preview = self.thumbnails / "2025" / "Camera A" / "fox 1.jpg.webp"

        report = self.generate(
            dry_run=True,
            excluded_paths={"2025/Camera A/fox 1.jpg"},
        )

        self.assertEqual(report.planned_removals, 1)
        self.assertTrue(preview.is_file())

    def test_dry_run_reports_work_without_writing_preview_or_manifest(self):
        Image.new("RGB", (100, 60), "green").save(self.source)

        report = self.generate(dry_run=True)

        self.assertEqual(report.planned, 1)
        self.assertFalse(self.thumbnails.exists())
        self.assertFalse(self.manifest.exists())

    def test_force_regeneration_replaces_a_current_preview(self):
        Image.new("RGB", (100, 60), "purple").save(self.source)
        self.generate()
        preview = self.thumbnails / "2025" / "Camera A" / "fox 1.jpg.webp"
        preview.write_bytes(b"stale")

        report = self.generate(force=True)

        self.assertEqual(report.generated, 1)
        with Image.open(preview) as result:
            self.assertEqual(result.format, "WEBP")

    def test_failed_regeneration_removes_stale_preview_and_preserves_original(self):
        Image.new("RGB", (100, 60), "orange").save(self.source)
        self.generate()
        preview = self.thumbnails / "2025" / "Camera A" / "fox 1.jpg.webp"
        self.source.write_bytes(b"not an image")
        failed_source = self.source.read_bytes()
        module = load_thumbnail_module()
        original_open = module.Image.open

        def image_open_with_optional_heif_fallback(*args, **kwargs):
            try:
                return original_open(*args, **kwargs)
            except Image.UnidentifiedImageError as error:
                raise ModuleNotFoundError(
                    "No module named 'pi_heif'", name="pi_heif"
                ) from error

        with patch.object(
            module.Image,
            "open",
            side_effect=image_open_with_optional_heif_fallback,
        ):
            report = self.generate()

        self.assertIn("2025/Camera A/fox 1.jpg", report.failed)
        self.assertEqual(self.source.read_bytes(), failed_source)
        self.assertFalse(preview.exists())


if __name__ == "__main__":
    unittest.main()
