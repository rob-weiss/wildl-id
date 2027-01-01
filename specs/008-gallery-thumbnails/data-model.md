# Data Model: Gallery Thumbnail Derivatives

## OriginalImage

The existing full-resolution image remains the authoritative source.

- **identity**: Relative path under `images/`, including year, location, and
  complete source filename.
- **source_signature**: File size and nanosecond modification time.
- **eligibility**: Whether the image is allowed by current relevance and
  deletion rules.
- **lifecycle**: Existing → changed or eligible → deleted or ineligible.
- The feature never changes original bytes or metadata.

## ThumbnailDerivative

One reduced preview corresponds to one eligible original.

- **identity**: Same relative path components as the original, under
  `thumbnails/`, with `.webp` appended to the full source filename.
- **format_and_dimensions**: WebP, longest edge at most 640 pixels, aspect
  ratio preserved, no upscaling.
- **metadata_policy**: No EXIF or XMP; preserve transparency and use sRGB color
  representation.
- **lifecycle**:
  - Missing → generated.
  - Current → reused.
  - Source signature or transform version changed → regenerated.
  - Source deleted or ineligible → removed locally and from the cloud prefix.
  - Source unreadable → original remains untouched; remove any stale preview,
    exclude it from publication, and report failure.

## GenerationManifestEntry

`logs/thumbnails-manifest.json` records the transformation state for each
source:

- **source_path**: Relative source path (unique key).
- **source_size**: Source file size.
- **source_mtime_ns**: Source nanosecond modification time.
- **transform_version**: Version of output transformation policy.

Manifest updates are atomic. It is local operational state and is never
published to S3. It can be rebuilt by regenerating derivatives.
