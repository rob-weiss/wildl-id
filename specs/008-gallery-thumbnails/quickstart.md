# Quickstart: Gallery Thumbnail Derivatives

Run commands from the repository root.

## Focused tests

```bash
PYTHONPATH=. .venv/bin/python -m unittest \
  tests.test_thumbnails \
  tests.test_publish_images \
  tests.test_gallery \
  tests.test_web_app \
  tests.test_thumbnail_infra
```

Confirm thumbnails meet the 640-pixel limit, preserve orientation and
transparency, omit EXIF/GPS/XMP, and reuse unchanged outputs. Confirm gallery
cards use preview URLs while the viewer still uses original URLs. Measure
representative 640×480 and ≥3 MP source samples to verify SC-001 and SC-002.

## Preview generation and publication

1. Preview the local backfill without writing:

   ```bash
   uv run --locked python -m src.labelling.thumbnails --dry-run
   ```

2. Generate missing or stale local previews:

   ```bash
   uv run --locked python -m src.labelling.thumbnails
   ```

3. Inspect the proposed original and thumbnail transfers:

   ```bash
   uv run --locked python src/labelling/publish_images.py --dry-run
   ```

   Review counts, bytes, excluded images, and deletions. The initial real AWS
   publish is not part of local verification; obtain approval before running
   it.

## Runtime verification

After application changes, rebuild both app containers using the repository
procedure:

```bash
python3 linux/start.py </dev/null
```

Verify `/health` on both local app ports. In private and visitor modes, open a
landing-page card and a gallery card; confirm each card loads a thumbnail and
the viewer loads the original. Confirm local fallback works with cloud delivery
disabled or unavailable.

## Infrastructure verification

Review the CloudFormation change before deployment. After explicit approval,
deploy the stack, set `WILDL_ID_THUMBNAIL_BASE_URL`, and confirm CloudFront can
read an eligible preview while anonymous direct S3 access remains denied.
