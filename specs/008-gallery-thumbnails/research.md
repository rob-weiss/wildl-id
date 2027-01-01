# Research: Gallery Thumbnail Derivatives

## Decisions

### Derivative generation

- Apply EXIF orientation before resizing.
- Resize within a 640×640 bound without enlarging smaller images; preserve aspect
  ratio and use high-quality downsampling.
- Encode WebP at quality 82, based on the local sample: 640×480 images changed
  from a 72 KiB median to 36 KiB; 4032×3024 images changed from 3,475 KiB to
  86 KiB.
- Preserve transparency. Convert tagged inputs to sRGB and embed the known
  sRGB profile to avoid color shifts; assume sRGB when no profile exists.
- Do not copy EXIF or XMP metadata into previews. This removes GPS metadata but
  does not hide sensitive content visible in image pixels.

### Incremental processing

- Store one manifest entry per original in
  `logs/thumbnails-manifest.json`, with its relative path, source size,
  nanosecond modification time, and transform version.
- Reuse a preview only when its manifest entry matches all current inputs.
- Provide a force-regenerate option for sources whose contents changed while
  their file metadata stayed constant.
- Generate on the host as part of upload publishing. Do not add a writable
  thumbnail-generation endpoint to either app container.

### Cloud delivery and privacy

- Keep the S3 bucket private and use the existing CloudFront OAC.
- Grant CloudFront read access only to `images/*` and `thumbnails/*`; do not
  grant public S3 reads or add AWS credentials to app containers.
- Sync the derivative directory to a separate `thumbnails/` prefix. Existing
  broad CloudFront invalidation covers updates and deletes in both prefixes.
- Generate and publish only previews for eligible source images. Explicitly
  remove derivatives for tombstoned or newly irrelevant images.
- If a changed source cannot be transformed, remove its stale derivative,
  exclude it from sync, and report the failure; never alter the source.

## Rationale

The current app has separate private and visitor containers. Both can mount
static derivatives read-only, while the host publisher owns writes and AWS
credentials. This preserves the visitor boundary and avoids repeated image
processing during page requests. The existing CloudFront distribution already
serves objects from a private S3 origin, so one additional scoped prefix is
sufficient.

The current image sample supports the chosen 640px bound and WebP quality 82.
The estimated savings are about 50% for existing 640×480 files and 97% for
4032×3024 files.

## Alternatives Considered

- **Resize every request**: Rejected because repeated requests repeat CPU work,
  and the visitor's read-only container cannot persist generated output safely.
- **Generate on first view with a local cache**: Rejected for this version
  because CloudFront reads S3 directly. Newly generated files would need a
  separate later publish path and would not reliably exist in the visitor
  container.
- **Store previews inside `images/`**: Rejected because it mixes derivatives
  with source files, complicates source scans and deletion eligibility, and
  makes it easier to publish previews for excluded originals.
- **Use CSS scaling or browser-only lazy loading**: Rejected as the sole fix;
  neither changes the bytes in each original image.

## References

- [Pillow image resizing](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.thumbnail)
- [Pillow EXIF orientation](https://pillow.readthedocs.io/en/stable/reference/ImageOps.html#PIL.ImageOps.exif_transpose)
- [Pillow WebP options](https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html#webp)
- [Pillow color management](https://pillow.readthedocs.io/en/stable/reference/ImageCms.html)
- [CloudFront OAC and private S3 origins](https://docs.aws.amazon.com/AmazonCloudFront/latest/DeveloperGuide/private-content-restricting-access-to-s3.html)
- [CloudFront cache invalidations](https://docs.aws.amazon.com/AmazonCloudFront/latest/DeveloperGuide/Invalidation.html)
