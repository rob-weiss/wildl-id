# Cloud Image Storage

The local `images/` directory remains the source of truth. AWS S3 stores its published copy; CloudFront serves browser images through public HTTPS URLs. The S3 bucket itself stays private.

**Privacy:** The CloudFront URLs are public and do not use the visitor app's
Cloudflare Access policy. Anyone with an image URL can view it without signing
in. Publish only images you are willing to expose; protecting the app does not
protect these URLs. Camera location configuration and dataset CSVs are also
tracked in this public repository.

## First-Time Setup

Install AWS CLI v2, then sign in with the IAM user profile:

```bash
aws login --profile wildl-id --region eu-central-1
aws sts get-caller-identity --profile wildl-id --no-cli-pager
```

The caller identity must be the intended IAM user, not root. Never put AWS
credentials in the repository or web container.

### Linux Secret Service Alternative

For an unlocked Linux Secret Service keyring, AWS CLI can retrieve a dedicated
IAM user's access key without repeated console logins. Long-lived access keys
carry greater risk than temporary credentials: grant only the required
CloudFormation, S3, and CloudFront permissions, rotate the key, and revoke it
if compromised. Do not use root credentials. The keyring must be unlocked and
the user D-Bus session available whenever AWS runs.

Create an access key for the IAM user in the AWS console. Store its two values
interactively; do not put them in commands, shell history, chat, or project
files:

```bash
secret-tool store --label="wildl-id AWS access key ID" \
  service wildl-id-aws account access-key-id
secret-tool store --label="wildl-id AWS secret access key" \
  service wildl-id-aws account secret-access-key
```

From the repository root, set up a separate profile without changing the
existing login:

```bash
aws configure set region eu-central-1 --profile wildl-id-keyring
aws configure set credential_process "/usr/bin/python3 \"$PWD/src/labelling/aws_keyring_credentials.py\"" --profile wildl-id-keyring
aws sts get-caller-identity --profile wildl-id-keyring --no-cli-pager
```

Check that the identity is the intended IAM user and verify access to the
image stack and bucket before switching any existing profile. Use
`--profile wildl-id-keyring` with `publish_images.py` to use this profile;
the existing `wildl-id` login profile remains available. Do not run the
credential helper directly: it outputs credentials for AWS CLI to consume.
The helper's absolute path must be updated if the repository moves.
If you make the keyring provider the `wildl-id` profile, first save the
original login profile under another name (for example `wildl-id-login`) so
you can still use `aws login --profile wildl-id-login`.

The IAM user needs CloudFormation permission to validate and deploy the `wildl-id-images` stack, in addition to the existing S3 and CloudFront permissions. Scope stack operations to this stack where AWS supports resource-level permissions. `cloudformation:ValidateTemplate` requires `Resource: "*"`.

Deploy the private bucket and CloudFront distribution:

```bash
aws cloudformation deploy \
  --template-file infra/images-stack.yaml \
  --stack-name wildl-id-images \
  --profile wildl-id \
  --region eu-central-1 \
  --no-cli-pager
```

Read the generated bucket name, distribution ID, and image URLs:

```bash
aws cloudformation describe-stacks \
  --stack-name wildl-id-images \
  --query 'Stacks[0].Outputs' \
  --output table \
  --profile wildl-id \
  --region eu-central-1 \
  --no-cli-pager
```

Set `WILDL_ID_IMAGE_BASE_URL` and `WILDL_ID_THUMBNAIL_BASE_URL` to the
`CloudFrontImageBaseUrl` and `CloudFrontThumbnailBaseUrl` outputs. For local
Compose use, store those public URLs in the ignored root `.env` file, not
credentials:

```dotenv
WILDL_ID_IMAGE_BASE_URL=https://YOUR_DISTRIBUTION.cloudfront.net/images
WILDL_ID_THUMBNAIL_BASE_URL=https://YOUR_DISTRIBUTION.cloudfront.net/thumbnails
```

With `WILDL_ID_THUMBNAIL_BASE_URL` set, Home and Gallery request CloudFront
thumbnails first, then local thumbnails, then originals. Without that setting,
they use local thumbnails without a failed CloudFront request. Opening a card
still loads the original. Both app containers mount local thumbnails read-only.

Rebuild and restart both app containers:

```bash
python3 linux/start.py </dev/null
```

New images can remain local-only until publication; the daily publish normally
runs at 03:00. Review continues to use local originals for display and
processing. CloudFront can serve stale cached images until a successful
publish invalidates them.

## Publish Changes

Preview the one-time local thumbnail backfill without writing files:

```bash
uv run --locked python -m src.labelling.thumbnails --dry-run
```

Generate missing and stale local previews. This writes only under the ignored
`thumbnails/` directory and does not change originals:

```bash
uv run --locked python -m src.labelling.thumbnails
```

Inspect the planned original and thumbnail transfers. The dry run performs no
S3 writes, deletions, or CloudFront invalidations:

```bash
uv run --locked python src/labelling/publish_images.py --dry-run
```

Review the counts, transfer sizes, exclusions, and deletions before the first
real publish. The publisher generates missing or stale previews during upload,
syncs originals to `images/` and previews to `thumbnails/`, and removes
previews for tombstoned or irrelevant images. It also removes local remnants
of tombstoned originals. Other S3-only objects remain untouched:

```bash
uv run --locked python src/labelling/publish_images.py
```

To also delete every other S3 object absent locally, review a dry-run with
`--delete-extraneous` first, then explicitly pass that option to the real
command. This broader option can remove intentionally retained S3-only
objects.

Add `--progress` to show AWS CLI transfer progress and wait for CloudFront invalidation:

```bash
uv run --locked python src/labelling/publish_images.py --progress
```

CloudFront reports invalidation status, not a percentage. Progress mode prints the status every 20 seconds until it reaches `Completed`, with a maximum of 30 checks.

Before the first upload, check the transfer size and file count, then review the dry-run:

```bash
du -sh images
find images -type f | wc -l
uv run --locked python src/labelling/publish_images.py --dry-run
```

Do not run the real publish until the initial size, file count, and planned
changes have been reviewed and approved.

Do not edit files during a publish. S3 writes each completed object atomically, but a directory sync is not an atomic snapshot; the web app may briefly see a mix of old and new images. If a command fails or is interrupted, rerun it after local edits stop. Completed objects remain valid; the next run retries remaining work. A successful publish invalidates CloudFront so overwritten and deleted images stop using cached responses.

### Daily Linux Publish

Install the systemd user timer to publish at 03:00 local time. It removes local
and S3 copies recorded in `labels/deleted_images.csv`, but leaves other
S3-only objects untouched and does not download from S3. A missed run starts
when the user service is next available.

```bash
mkdir -p ~/.config/systemd/user
mkdir -p logs/image-publish
cp linux/systemd/wildl-id-image-publish.* ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now wildl-id-image-publish.timer
```

The service uses the same lock as scheduled downloads and image processing.
If the lock is busy or publishing fails, the service retries twice at
five-minute intervals; failures are written to the logs. Each manual or
scheduled run has its own retry limit. Check the timer and logs with:

```bash
systemctl --user list-timers wildl-id-image-publish.timer
tail -f logs/image-publish/stdout.log logs/image-publish/stderr.log
```

The `wildl-id` AWS profile and an unlocked Secret Service keyring must be
available to the user service. After reboot, unlock the keyring before the
publish runs. If retries have already failed, unlock it and run
`systemctl --user start wildl-id-image-publish.service` to retry manually.
To run without an interactive login, enable user lingering for the account.
Pause the schedule with `systemctl --user stop wildl-id-image-publish.timer`.

### Daily Data Consistency Check

The Linux startup command also installs a read-only check at 05:00 local time.
It checks annotation and metadata records, missing local originals, and
current local and S3 image paths. It does not repair files, upload, download,
delete objects, compare image pixels, or inspect old S3 versions. Status
reports findings and failed, missing, or stale results. A cloud-only image may
be intentionally retained; a local-only image may be awaiting upload.
Two S3 inventories and repeated local scans detect changes during the check;
they cannot make external changes transactional.

The check uses the image-job lock and the same AWS profile as the publisher.
If the lock is busy or the check fails, systemd retries twice. Inspect the
timer and service with `systemctl --user status wildl-id-data-consistency.timer
wildl-id-data-consistency.service`. Run it manually with
`systemctl --user start wildl-id-data-consistency.service`.

AWS CLI sync compares file size and modification time. Its SHA-256 option validates transfer integrity, but does not detect content edits that preserve both values. Force-upload that specific file when needed, using a path relative to `images/`:

```bash
uv run --locked python src/labelling/publish_images.py \
  --force-upload 2026/Grenzweg/image_0000001.jpg
```

The force-upload path also regenerates and uploads that image's preview.

## Restore an Image Version

S3 versioning retains overwritten and deleted object versions for 30 days. List versions for the object and choose a previous object version, not a delete marker:

```bash
aws s3api list-object-versions \
  --bucket YOUR_BUCKET \
  --prefix images/2026/Grenzweg/image_0000001.jpg \
  --profile wildl-id \
  --region eu-central-1 \
  --no-cli-pager
```

Download that version, replace the local source file, then publish the restored local copy:

```bash
aws s3api get-object \
  --bucket YOUR_BUCKET \
  --key images/2026/Grenzweg/image_0000001.jpg \
  --version-id VERSION_ID \
  /tmp/image_0000001.jpg \
  --profile wildl-id \
  --region eu-central-1 \
  --no-cli-pager

cp /tmp/image_0000001.jpg images/2026/Grenzweg/image_0000001.jpg
uv run --locked python src/labelling/publish_images.py
```

Versions older than 30 days expire and cannot be restored. Do not delete the CloudFormation stack or empty the versioned bucket as routine cleanup; review image retention and backup needs first.

## Public Access and Costs

CloudFront URLs work for anyone who obtains them; they are public links, not
access control. CloudFront is public, while S3 blocks direct public access and
grants reads only to this distribution. Original photographs retain their
metadata. Preview derivatives strip EXIF and XMP metadata, but cannot hide
sensitive content visible in image pixels. Check images and camera locations
before the first publish.

Costs depend on stored image volume, retained versions, requests, data transfer, and CloudFront invalidations. The distribution uses `PriceClass_100`; no custom domain or DNS records are required. Review AWS billing after the first publish and as usage grows.
