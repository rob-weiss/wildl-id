# Gallery Image Thumbnails — Design

## Intent

Reduce the bytes transferred while scanning image cards on the landing page
and gallery. Keep original photographs unchanged for full-image viewing,
review, and processing.

## Goals

- Display smaller previews in landing-page and gallery cards.
- Use the original when a user opens a card.
- Reuse generated previews across requests and publish them through the current
  image delivery path.
- Keep S3 private, local fallbacks available, and visitor containers read-only.
- Prevent deleted or ineligible images from acquiring publicly delivered
  previews.

## Non-goals

- Change image review, labels, notification images, or original-image
  retention.
- Add request-time image processing or AWS credentials to app containers.
- Publish generated preview files in Git.

## Constraints

- Existing originals are the source of truth.
- The main and visitor apps share source images; visitor mounts are read-only.
- The current CloudFront distribution reads from a private S3 bucket and
  currently allows only `images/*`.
- The host publisher already owns image sync, deletion handling, and cache
  invalidation.
- The local corpus has 21,269 images. Measured 640px WebP samples ranged from
  36 KiB for 640×480 inputs to 86 KiB for 4032×3024 inputs.

## Approaches

1. **Resize on every request**: Smallest storage footprint, but repeats CPU
   work and complicates public CDN delivery. Rejected.
2. **Generate on first view and cache locally**: Avoids an initial full
   backfill, but CloudFront reads S3 directly and the visitor container is
   read-only. This needs a writable generation service plus later AWS
   publication. Rejected for this version.
3. **Generate persistent derivatives during image publishing**: Adds storage
   and a one-time backfill, but serves static previews through CloudFront,
   avoids repeated transforms, and fits the existing private/visitor
   architecture. **Approved.**

## Approved Design

- Create WebP previews with a maximum edge of 640 pixels, preserving aspect
  ratio and not enlarging smaller images. Use quality 82, based on the local
  size sample.
- Apply EXIF orientation before resize; preserve alpha; normalize tagged color
  inputs to sRGB; exclude EXIF and XMP metadata from output.
- Store generated files under ignored local `thumbnails/`, mirroring original
  path components while appending `.webp` to the original filename.
- Keep `logs/thumbnails-manifest.json` with source size, `mtime_ns`, and
  transform version. Reuse matching previews; regenerate stale ones. Provide a
  force option.
- Generate only missing or stale previews for eligible images during upload
  publishing. A one-time backfill covers current originals.
- If a changed source cannot be transformed, remove its stale local preview,
  exclude it from sync, and report the failure.
- Sync previews to a separate S3 `thumbnails/` prefix. Extend the existing
  OAC read policy only to that prefix and expose a distinct CloudFront base
  URL.
- Mount local previews read-only in both app containers. Cards request the
  CloudFront preview, then local preview, then original as fallback. The full
  viewer always requests the original.
- Remove local and cloud previews for tombstoned or ineligible sources.
- Keep the actual initial AWS upload and CloudFormation deployment behind the
  existing review and approval process.

## Builder Calls

- Use Pillow's EXIF-transpose and LANCZOS resizing.
- Convert to sRGB when an input ICC profile exists; assume sRGB otherwise.
- Version the transform policy so future size, format, or quality changes
  invalidate the matching manifest entries.
- Keep transformation failures visible and return a non-zero result after
  processing the other eligible files; never modify the original.
