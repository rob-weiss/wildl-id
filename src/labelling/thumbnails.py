import argparse
import json
import os
import tempfile
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

TRANSFORM_VERSION = 1
MAX_EDGE = 640
WEBP_QUALITY = 82
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
IMAGES_DIRECTORY = REPOSITORY_ROOT / "images"
THUMBNAILS_DIRECTORY = REPOSITORY_ROOT / "thumbnails"
MANIFEST_PATH = REPOSITORY_ROOT / "logs" / "thumbnails-manifest.json"


@dataclass
class GenerationReport:
    planned: int = 0
    generated: int = 0
    reused: int = 0
    removed: int = 0
    planned_removals: int = 0
    failed: dict[str, str] = field(default_factory=dict)


def _relative_key(path: Path) -> str:
    relative = Path(path)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError(f"image path must stay beneath its root: {path}")
    return relative.as_posix()


def _load_manifest(path: Path) -> dict[str, dict]:
    if path.is_symlink():
        raise ValueError(f"thumbnail manifest must not be a symlink: {path}")
    if not path.exists():
        return {}
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid thumbnail manifest: {path}") from error
    if not isinstance(document, dict) or document.get("version") != 1:
        raise ValueError(f"Unsupported thumbnail manifest: {path}")
    entries = document.get("entries")
    if not isinstance(entries, dict):
        raise ValueError(f"Invalid thumbnail manifest entries: {path}")
    for key, entry in entries.items():
        if (
            not isinstance(key, str)
            or not isinstance(entry, dict)
            or entry.get("source_path") != key
            or not isinstance(entry.get("source_size"), int)
            or not isinstance(entry.get("source_mtime_ns"), int)
            or not isinstance(entry.get("transform_version"), int)
        ):
            raise ValueError(f"Invalid thumbnail manifest entry: {key!r}")
    return entries


def _write_manifest(path: Path, entries: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(
                {"version": 1, "entries": entries},
                stream,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _render_preview(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        raise ValueError(f"thumbnail output must not be a symlink: {destination}")

    temporary_path = None
    try:
        with Image.open(source) as opened:
            opened.load()
            oriented = ImageOps.exif_transpose(opened)
            has_alpha = "A" in oriented.getbands() or "transparency" in opened.info
            output_mode = "RGBA" if has_alpha else "RGB"
            source_profile = opened.info.get("icc_profile")
            srgb = ImageCms.createProfile("sRGB")
            if source_profile:
                color_input = (
                    oriented.convert(output_mode)
                    if oriented.mode == "P"
                    else oriented
                )
                converted = ImageCms.profileToProfile(
                    color_input,
                    ImageCms.ImageCmsProfile(BytesIO(source_profile)),
                    srgb,
                    outputMode=output_mode,
                )
            else:
                converted = oriented.convert(output_mode)
            converted.thumbnail(
                (MAX_EDGE, MAX_EDGE),
                Image.Resampling.LANCZOS,
            )
            with tempfile.NamedTemporaryFile(
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".webp",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
            converted.save(
                temporary_path,
                format="WEBP",
                quality=WEBP_QUALITY,
                method=6,
                icc_profile=ImageCms.ImageCmsProfile(srgb).tobytes(),
                exif=b"",
                xmp=b"",
            )
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def generate_thumbnails(
    images_dir: Path,
    thumbnails_dir: Path,
    manifest_path: Path,
    *,
    dry_run: bool = False,
    force: bool = False,
    force_paths: set[str] | None = None,
    excluded_paths: set[str] | None = None,
) -> GenerationReport:
    images_dir = Path(images_dir)
    thumbnails_dir = Path(thumbnails_dir)
    manifest_path = Path(manifest_path)
    if images_dir.is_symlink():
        raise ValueError(f"image source must not be a symlink: {images_dir}")
    if not images_dir.is_dir():
        raise FileNotFoundError(images_dir)
    for directory in (thumbnails_dir, *thumbnails_dir.parents):
        if directory.exists() and directory.is_symlink():
            raise ValueError(f"thumbnail directory must not contain symlinks: {directory}")

    excluded = {_relative_key(Path(path)) for path in (excluded_paths or set())}
    forced = {_relative_key(Path(path)) for path in (force_paths or set())}
    entries = _load_manifest(manifest_path)
    updated_entries = dict(entries)
    report = GenerationReport()
    sources = sorted(
        path
        for path in images_dir.glob("*/*/*")
        if path.is_file()
    )
    source_keys = {
        _relative_key(path.relative_to(images_dir))
        for path in sources
    }
    for source in sources:
        if source.is_symlink():
            raise ValueError(f"image source must not be a symlink: {source}")
        relative = source.relative_to(images_dir)
        source_parent = images_dir
        thumbnail_parent = thumbnails_dir
        for component in relative.parent.parts:
            source_parent /= component
            thumbnail_parent /= component
            if source_parent.is_symlink():
                raise ValueError(f"image source path must not contain symlinks: {source}")
            if thumbnail_parent.is_symlink():
                raise ValueError(
                    f"thumbnail output path must not contain symlinks: {thumbnail_parent}"
                )
        key = _relative_key(relative)
        destination = thumbnails_dir / relative.parent / f"{relative.name}.webp"
        if key in excluded:
            if destination.exists():
                if dry_run:
                    report.planned_removals += 1
                else:
                    if destination.is_symlink():
                        raise ValueError(f"thumbnail output must not be a symlink: {destination}")
                    destination.unlink()
                    report.removed += 1
            if not dry_run:
                updated_entries.pop(key, None)
            continue

        stat = source.stat()
        signature = {
            "source_path": key,
            "source_size": stat.st_size,
            "source_mtime_ns": stat.st_mtime_ns,
            "transform_version": TRANSFORM_VERSION,
        }
        if (
            not force
            and key not in forced
            and entries.get(key) == signature
            and destination.is_file()
            and not destination.is_symlink()
        ):
            report.reused += 1
            continue

        report.planned += 1
        if dry_run:
            continue
        try:
            _render_preview(source, destination)
        except (
            Image.DecompressionBombError,
            ImageCms.PyCMSError,
            OSError,
            UnidentifiedImageError,
            ValueError,
            ModuleNotFoundError,
        ) as error:
            if isinstance(error, ModuleNotFoundError) and error.name != "pi_heif":
                raise
            if destination.exists():
                if destination.is_symlink():
                    raise ValueError(
                        f"thumbnail output must not be a symlink: {destination}"
                    ) from error
                destination.unlink()
                report.removed += 1
            updated_entries.pop(key, None)
            report.failed[key] = str(error) or type(error).__name__
            continue
        updated_entries[key] = signature
        report.generated += 1

    for key in set(updated_entries) - source_keys:
        _relative_key(Path(key))
        if not dry_run:
            updated_entries.pop(key)

    if thumbnails_dir.is_dir():
        for preview in thumbnails_dir.glob("*/*/*.webp"):
            relative = preview.relative_to(thumbnails_dir)
            source_key = _relative_key(relative).removesuffix(".webp")
            if source_key in source_keys:
                continue
            if preview.is_symlink():
                raise ValueError(f"thumbnail output must not be a symlink: {preview}")
            if dry_run:
                report.planned_removals += 1
            else:
                preview.unlink()
                report.removed += 1

    if not dry_run and updated_entries != entries:
        _write_manifest(manifest_path, updated_entries)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate persistent WebP previews for camera images."
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--force",
        action="store_true",
        help="regenerate previews even when their manifest entries are current",
    )
    arguments = parser.parse_args(argv)
    try:
        report = generate_thumbnails(
            IMAGES_DIRECTORY,
            THUMBNAILS_DIRECTORY,
            MANIFEST_PATH,
            dry_run=arguments.dry_run,
            force=arguments.force,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"thumbnails: {error}\n")

    mode = "dry run" if arguments.dry_run else "complete"
    print(
        f"Thumbnail generation {mode}: {report.generated} generated, "
        f"{report.reused} reused, {report.planned} planned, "
        f"{report.removed} removed."
    )
    for key, error in sorted(report.failed.items()):
        print(f"Thumbnail generation failed for {key}: {error}")
    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
