# Thumbnail Delivery Contract

## Browser behavior

- Landing-page and gallery cards request a reduced preview.
- The full-image viewer requests the original image, not the preview.
- On preview delivery failure, use the local preview if available; otherwise
  use the original.
- Label review and notification image behavior stay unchanged.

## Local delivery

- Original files remain available through `/local-images/<relative-path>`.
- Generated preview files are read-only to both app containers and served from
  `/local-thumbnails/<relative-path>`.
- Relative paths must remain beneath their respective roots; URL segments are
  encoded while preserving `/` separators.

## Cloud delivery

- Originals remain under the existing `images/` prefix and URL.
- Previews use the separate `thumbnails/` prefix and
  `WILDL_ID_THUMBNAIL_BASE_URL`.
- S3 remains private. CloudFront OAC can read only the original and thumbnail
  prefixes; direct anonymous S3 reads remain denied.
- The host publisher writes and deletes preview objects. App containers receive
  no AWS credentials.

## Publication behavior

- Upload publishing generates missing or stale previews before syncing the
  `thumbnails/` prefix.
- Dry-run generation reports work without writing files. After an intentional
  local backfill, the publisher dry run shows the exact cloud transfer plan.
- Tombstoned and currently ineligible images have no preview published.
- A failed transform is reported, and no stale preview for that source is
  synced.
- CloudFront invalidation follows successful uploads or derivative deletions.
