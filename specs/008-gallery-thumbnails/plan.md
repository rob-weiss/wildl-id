# Implementation Plan: Gallery Thumbnail Derivatives

**Branch**: `main` | **Date**: 2027-01-01 | **Spec**: [spec.md](spec.md)

**Input**: Approved request to serve smaller card images in the landing page
and gallery while retaining originals for full-image viewing.

## Summary

Keep camera originals unchanged. Generate persistent 640-pixel-max WebP
derivatives for eligible images when the image publishing workflow runs.
Publish derivatives to a separate private S3 prefix served through the existing
CloudFront distribution. Cards request previews; viewers request originals.

## Technical Context

**Language/Version**: Python 3.14

**Primary Dependencies**: Pillow (already used), FastAPI `StaticFiles`,
NiceGUI, AWS CLI v2

**Storage**: Local `images/` originals; ignored local `thumbnails/` derivatives;
private S3 `images/` and `thumbnails/` prefixes

**Testing**: Existing `unittest` suite; focused thumbnail, publisher, gallery,
and web-app tests

**Target Platform**: Linux host with Docker Compose `web` and read-only
`visitor` containers; private S3 origin and CloudFront

**Project Type**: Python web application and image-publishing CLI

**Performance Goals**: Median preview transfer ≤10% of originals at ≥3 MP and
≤60% at 640×480; unchanged previews are not regenerated

**Constraints**: Preserve originals and current app behavior; keep the visitor
mount read-only; publish no thumbnails for ineligible images; preserve private
S3 access and scoped CloudFront OAC; do not add AWS credentials to app
containers; do not commit generated image files

**Scale/Scope**: 21,269 current originals; four resolution groups from
640×480 to 4032×3024; landing-page and gallery cards only

## Constitution Check

- **Preserve data and user changes**: Pass. Originals remain read-only inputs
  to generation and are never modified.
- **Validate focused behavior**: Pass. Add tests for transforms, stale reuse,
  deletion/eligibility, URL selection, and full-size viewer behavior.
- **Minimal dependencies**: Pass. Pillow, FastAPI, and AWS CLI already exist.
- **Forecasting assumptions**: Pass. No forecasting behavior changes.
- **Visitor and storage boundaries**: Pass. App containers read generated
  derivatives; only the host publisher writes them. S3 remains private and
  CloudFront access remains prefix-scoped.

## Design Decisions

- Use `ImageOps.exif_transpose`, preserve aspect ratio, and cap the longest
  edge at 640 pixels. Encode WebP at quality 82, retaining alpha and converting
  tagged inputs to sRGB while excluding EXIF/XMP GPS metadata.
- Store previews in the ignored `thumbnails/` directory, mirroring the
  `images/<year>/<location>/` layout and appending `.webp` to the full original
  filename to avoid basename collisions.
- Store source size, nanosecond mtime, and transform version in
  `logs/thumbnails-manifest.json`. A force option supports deliberate
  regeneration when source metadata is preserved.
- Generate missing or stale previews before upload. A dry-run reports local
  generation work without writing; operators generate previews before the
  publisher dry-run so its S3 inventory includes all derivatives.
- If generation fails for a changed source, remove its stale local preview
  and exclude that preview from cloud sync while reporting the failure.
- Sync to a separate `thumbnails/` S3 prefix. Add only that prefix to the
  CloudFront OAC read policy and expose a distinct thumbnail base URL.
- Use a read-only local static mount for both app modes. Use the CDN preview
  first, local preview on cloud failure, and the original if no preview exists.
  The full-image viewer always uses the original URL.
- Apply existing relevance and tombstone rules to previews. Remove matching
  local and S3 derivatives for deleted or newly ineligible images.

## Constitution Check After Design

Pass. The design keeps the app containers read-only for generated assets,
keeps cloud credentials in the host publishing process, limits CloudFront
reads to the derivative prefix, and leaves original image retention unchanged.

## Project Structure

### Documentation

```text
specs/008-gallery-thumbnails/
├── spec.md
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/
│   └── thumbnail-delivery.md
└── tasks.md

docs/superpowers/specs/
└── 2027-01-01-gallery-image-thumbnails-design.md
```

### Source Code

```text
src/labelling/
└── thumbnails.py                 # Derivative generation and manifest

src/labelling/publish_images.py   # Generate, sync, and clean preview objects
infra/images-stack.yaml           # Scoped CloudFront read permission/output
compose.yaml                      # Read-only thumbnail volume and URL setting
web/app.py                        # Local static preview route
web/gallery.py                    # Card preview versus original viewer URLs
.gitignore                        # Exclude generated thumbnails

tests/
├── test_thumbnails.py
├── test_publish_images.py
├── test_gallery.py
├── test_web_app.py
└── test_thumbnail_infra.py
```

**Structure Decision**: Reuse the current Python package, publisher, S3 stack,
and web app. Put transformation and persistent state in one focused
`src/labelling/thumbnails.py` module; keep the two app containers read-only.

## Complexity Tracking

No constitution violations.
