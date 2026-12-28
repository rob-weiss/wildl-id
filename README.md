# Wildlife Identification and Analysis

Python tools for identifying wildlife in camera-trap images and analysing activity patterns from labelled detections.

The [documentation](https://robinweiss.de/wildlife/) includes screenshots of
the web interface, with no account required.

## Security notice

The locked `orjson` version has [unpatched security advisories](https://osv.dev/vulnerability/PYSEC-2026-4404).
Their impact on this application has not been established. Restrict access to
trusted users until a fixed release is available and tested. The root
environment also pins `setuptools` below versions that fix known advisories
because the current model stack requires `pkg_resources`.

## Quick Start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then create
a Python 3.14 environment from the lockfile:

```bash
uv sync --locked
```

The project requires Python 3.14; CI tests Python 3.14. Python 3.15 is not yet
supported because PyTorch has no compatible wheel.

Copy camera exports into `data/<location>/` before organising images.
Email downloads can be fetched manually or scheduled with a macOS LaunchAgent
or Linux systemd user timer after setup.

### Start all services on Linux

From the repository root, run:

```bash
python3 linux/start.py
```

The command checks prerequisites, securely prompts to unlock the login
keyring if needed, installs the user units, and starts or verifies the mail,
status, image-publish, and data-consistency timers, model, bridge, private and visitor apps, and
visitor tunnel. It can be rerun after a reboot without resetting the mail
pause setting or replacing custom units without approval. Before starting a
stopped tunnel, it asks you to confirm that Cloudflare Access is configured and
tested. Open <http://localhost:8080/status> for service details.

After startup checks pass, the script retries previously failed background
jobs one at a time. It waits for the shared job lock and each retry to finish,
printing the job and elapsed time every 30 seconds. This can take several
minutes. Active jobs are not interrupted, and the final status reflects the
latest retry results.

On a new Linux host, install systemd, Docker with Compose, AWS CLI v2,
`libsecret-tools`, `python3-gi` and `gir1.2-secret-1`. Install `uv` and run
`uv sync --locked`. Restore `images/`, `labels/` (including
`labels/image_metadata.csv`), the trained `models/` files, and `logs/state/`
from the existing installation. Restoring mail state prevents rescanning old
messages. Install the Hailo runtime and model using the
[Pi setup](https://github.com/rob-weiss/home/blob/main/pi/README.md), and
configure the model server for `127.0.0.1:8000`.

Configure the mailbox and push alerts below, the `wildl-id` AWS profile and
keyring credentials in [Cloud Image Storage](docs/image-storage.md), and the
Cloudflare tunnel token and Access policy in [Web setup](web/README.md). The
AWS helper path must match this checkout. Startup checks AWS identity, stack
outputs and bucket listing; it does not prove upload or invalidation
permissions. It reports missing requirements and lets you retry after fixing
them. Keep credentials and tunnel tokens out of Git and command history.

Rerun the same command after any code, configuration or unit change. It
rebuilds the app image and recreates the private and visitor containers,
restarts the sightings bridge and any changed timers, path units or model
server, and leaves running jobs and a running tunnel untouched. It then checks
both `/health` endpoints and prints the service status, marking items that need
attention with `!`. It exits with `0` when everything is healthy, `2` when
services run but a status item needs attention, and `1` when startup fails.

The easiest way to use this system is through the main interface:

```bash
uv run wildl_id.py
```

The menu provides these actions:

1. Organise images from `data/` into `images/<year>/<location>/`.
2. Label and classify images with MegaDetector and DeepFaune.
3. Generate visualisations and analysis reports.
4. Run all supported steps in sequence.
5. Download new images from email.
6. Exit.

## Features

### Image Labelling and Classification

- **Animal Detection**: Uses PyTorch Wildlife MegaDetector V6 for detecting animals, humans, and vehicles
- **Species Classification**: DeepFaune classifier identifies European wildlife species
- **Metadata Extraction**: Capture times come only from EXIF; hourly historical
  Open-Meteo estimates are interpolated to capture times, not camera-sensor readings
- **Lighting Analysis**: Classifies images as day/night using LAB colour space
- Supports incremental processing (only processes new images)
- Configurable to skip incomplete entries

### Visualisations and Analysis

- Activity patterns by hour of day
- Species distribution charts
- Calendar heatmaps
- Location-based statistics
- Day/night activity patterns
- Temperature correlations
- Moon phase analysis

Visualisations are saved to `docs/diagrams/`.

## Manual Usage

If you prefer to run individual components:

### Download Images From Email

The downloader scans read and unread messages in Inbox and the server's
Trash/Bin mailbox. It accepts messages from `info@supersim.camera` delivered to
`wildlife@robinweiss.de`, with subjects such as `Kamera: Jochen 06 Grenzweg`.
The camera number may vary. Image attachments are staged in
`data/<location>/`; new or pending images trigger the existing organiser, which
moves timestamped images into `images/<year>/<location>/`. The organiser also
deletes videos and corrupt images under `data/`.

JPEG duplicates are detected by decoded pixels, so filename and EXIF timestamp
changes during organisation do not cause repeated downloads. Distinct
attachments with the same filename are saved separately without overwriting
existing files.

Supersim filenames such as `Aufnahme_YYMMDD_HHMM_CAMERA.jpg` provide a fallback
when the downloaded JPEG has no EXIF time. The organiser writes that capture
time into EXIF before moving the image. Filename times are interpreted as
`Europe/Berlin` local time and converted to fixed CET (UTC+01:00), matching the
timezone-free EXIF convention used by direct camera downloads. Seconds are set
to `00`; image pixels are not recompressed. Filename times in Berlin's skipped
or repeated daylight-saving hour are ambiguous and remain staged for review.

Create `~/.config/wildl-id/mail-downloader.json` outside the repository:

```json
{
  "host": "imaps.udag.de",
  "port": 993,
  "username": "your-mailbox-login"
}
```

`inbox_mailbox` and `trash_mailbox` are optional when the provider exposes
standard mailbox names. The downloader discovers Trash/Bin through IMAP's
special-use flag when available; set `trash_mailbox` if discovery fails.

Save the mailbox password in Keychain Access:

1. Open **Keychain Access** and select the `login` keychain.
2. Choose **File > New Password Item**.
3. Enter `wildl-id-mail-downloader` as the item name.
4. Enter the exact `username` from the JSON config as the account name.
5. Type the mailbox password into the password field and save the item.

Or add/update the item from Terminal. Replace `your-mailbox-login` with the
exact `username` from the JSON config:

```bash
security add-generic-password -U \
  -s "wildl-id-mail-downloader" \
  -a "your-mailbox-login" \
  -w
```

Because `-w` is last and has no value, macOS prompts for the password. Do not
append the password to the command or put it in the config file. The downloader
reads the generic password matching service `wildl-id-mail-downloader` and
account `<username>` from Keychain.

On Linux, install `libsecret-tools` and unlock a Secret Service keyring in the
user session. On a headless Pi, initialise or unlock the login keyring from a
terminal before storing the password and after a reboot:

```bash
systemctl --user stop gnome-keyring-daemon.service gnome-keyring-daemon.socket
systemd-ask-password -n 'Keyring passphrase:' | gnome-keyring-daemon --login
gnome-keyring-daemon --start --components=secrets
```

Stopping the existing daemon can interrupt applications using the keyring and
discard session-only secrets. The first run creates a login keyring with the
entered passphrase; subsequent runs require that same passphrase.

The `-n` is required: otherwise a trailing newline becomes part of the keyring
passphrase. For subsequent unlocks, use the
[Pi unlock instructions](https://github.com/rob-weiss/home/blob/main/pi/README.md#unlock-after-reboot),
which contact the active Secret Service without starting conflicting daemons.

Store the mailbox password interactively, replacing `YOUR_MAILBOX_USERNAME`
with the username in the JSON config:

```bash
secret-tool store --label="wildl-id mail downloader" \
  service wildl-id-mail-downloader account YOUR_MAILBOX_USERNAME
```

Enter the password at the prompt, not in the command. The keyring must be
unlocked and its user D-Bus session available whenever the downloader runs.

Mail state lives in `logs/state/mail-downloader/state.json` on both macOS and
Linux. If this file is absent, the old
`~/Library/Application Support/wildl-id/mail-downloader/state.json` is copied
there automatically. When moving to another machine, copy the state directory
before the first run to preserve mailbox checkpoints and avoid rescanning old
messages and potentially reimporting deleted images. These files are ignored by
Git. Old image-hash entries move to a separate `.archive.json` cache after two
calendar months; mailbox checkpoints and undated entries are retained.
The LaunchAgent scheduler below is macOS-specific. On Linux, Status can pause
automatic mail runs but cannot directly start or stop host services.

On Linux, place the three language-specific ntfy topics in private files as
described below. Push notifications are enabled in `config/push-alerts.json`;
set `"enabled": false` to pause them. The sender does not read topics from
Secret Service.

`python3 linux/start.py` installs this timer and prompts to unlock the keyring
when necessary. Until the keyring is unlocked after a reboot, mail runs fail
quickly. To install the timer manually instead:

```bash
mkdir -p ~/.config/systemd/user
mkdir -p logs/mail-job
cp linux/systemd/wildl-id-mail-downloader.* ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now wildl-id-mail-downloader.timer
```

Pause with `systemctl --user stop wildl-id-mail-downloader.timer`; follow logs
with `tail -f logs/mail-job/stdout.log logs/mail-job/stderr.log`.
Systemd start/finish and failure messages are available with
`journalctl --user-unit wildl-id-mail-downloader.service`.
The timer waits one minute after each completed run, so long jobs do not overlap.
Interactive downloads also use the shared job lock and do not run concurrently
with scheduled downloads, organisation, labelling, or standalone push alerts.

The startup command also installs the read-only host status publisher and
supplies its Compose settings for that invocation. To configure it manually:

```bash
cp linux/systemd/wildl-id-service-status.* ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now wildl-id-service-status.timer
```

The publisher refreshes every 15 seconds. Status shows keyring lock state and
required credential presence separately from the last mail result and web
health. It queries only Secret Service metadata, never passwords or the ntfy
topic. Readiness does not prove remote authentication or successful delivery.

Add these non-secret settings to the repository-root `.env` file, then rebuild
with the usual Docker Compose command:

```dotenv
WILDL_ID_HOST_STATUS=/app/logs/state/service-status.json
WILDL_ID_MAIL_LOG_DIR=/app/logs/mail-job
```

The publisher refreshes systemd scheduler and job status every 15 seconds,
including the image-publish timer, next run, and latest result.
Snapshots older than 45 seconds show an explicit unavailable state. The web
entry reports the running process serving the page, not Docker's healthcheck.
No credentials, Docker socket, or systemd control socket are mounted.
The automatic-run pause switch uses the existing shared pause file. Run a
manual download and notification even while automatic runs are paused with:

```bash
.venv/bin/python wildl_id.py --download --notify --manual
```

Run manual labelling commands from the Pi terminal as well.

Run a one-time download with:

```bash
uv run --locked python wildl_id.py --download
```

After downloading and organising, this command automatically labels images
without a prediction from any model, saving predictions and bounding boxes for
the latest model. Human species labels are retained. Images with earlier model
predictions are not automatically re-labelled when a new model is trained.
An empty scan does not load the models. The same step runs in the scheduled
mail job before push alerts; labelling failures return a non-zero exit status
and pending images are retried on the next run. Existing manual labels are
preserved, including edits saved while inference is running.

To check automatically at login and every minute, and to keep the web app
running at <http://127.0.0.1:8000>, install the versioned LaunchAgents after
configuring IMAP and Keychain:

```bash
uv run --locked python macos/launchd/install.py install
```

The web app agent starts at login and launchd restarts it whenever it exits.
It reloads automatically when files under `web/` or `src/` change. Logs are in
`~/Library/Logs/wildl-id/web-stderr.log`.

The web app's **Status** page shows whether the mail job is running, its
labelling progress, the latest run's events, and the state of both agents.
its switch pauses or resumes the automatic runs (the setting persists across
reboots; a run in progress finishes normally), and **Run now** starts one run
even while paused. **Label all pending with latest model** manually generates
the latest model's missing predictions, including for previously labelled
images. This can take a long time and holds the mail job lock, so scheduled
downloads wait until it finishes. Runs never overlap.

An explicitly retained in-progress backfill is recorded in
`logs/automatic-label-backfill-model` until its model has no pending images.
Do not introduce a newer model before that backfill completes: automatic
labelling stops with an error rather than silently switching models.

Remove both agents with:

```bash
uv run --locked python macos/launchd/install.py uninstall
```

The LaunchAgent template and installer are versioned in this repository. The
installed plist, config, UID checkpoints, hash cache, and logs live under your
home directory and are not version-controlled. macOS does not run the job while
asleep; launchd runs a missed interval after the Mac wakes. Downloaded images
and camera data are ignored by Git, so back up those folders separately.

### Push Alerts

The LaunchAgent also runs `--notify`. It sends an [ntfy](https://ntfy.sh)
push notification for species selected in the project configuration.

1. Install the ntfy app. On the public server, anyone who knows a topic can
   read and send its notifications.
2. Save three independently generated long random topic names, one per line in
   each of `config/ntfy-topic-en-gb`, `config/ntfy-topic-de`, and
   `config/ntfy-topic-swabian`. Each must be a regular file owned by the
   application user with mode `0600`. The files are ignored by Git; do not
   print or commit their contents. Subscribe to the topic for your language.
   The sender does not read topics from Keychain or Secret Service.

3. Edit `config/push-alerts.json` to adjust the tracked project settings. Missing
   fields use the following built-in defaults:

   ```json
   {
     "enabled": true,
     "server": "https://ntfy.sh",
     "species": ["wild boar", "raccoon"],
     "min_confidence": 0.5,
     "cooldown_minutes": 30,
     "max_age_minutes": 180,
     "attach_image": true
   }
   ```

4. Reinstall the LaunchAgent so it passes `--notify`.

The first run marks all existing images as seen and sends nothing. Later runs
classify only unseen images captured within `max_age_minutes`, using the
labelling models. They send at most one alert per site and species per
cooldown. Failed destinations are retried on the next run; acknowledged
destinations are recorded before the next send. If ntfy accepts a send but its
acknowledgement is lost, a retry can still duplicate that notification.
Photos on public ntfy.sh
expire after 3 hours; later, the app shows the alert text only. State lives in
`logs/state/push-alerts/state.json` and migrates from the old Mac path when
needed. Seen photos older than two calendar months move to a separate
`.archive.json` cache; undated or missing photos remain in the state. Keep the
archive when transferring state so previously seen photos do not alert again.

Run once by hand with:

```bash
uv run --locked python wildl_id.py --notify
```

#### Daily Summary

Set `"daily_summary": true` in `config/push-alerts.json` to receive
one daily digest on each language topic at 07:00 `Europe/Berlin`, including
summer-time changes. The existing minute-by-minute LaunchAgent sends it;
no reinstall is needed if the job already passes `--notify`.

The digest covers the 24 elapsed hours ending at the scheduled 07:00, even
when the Mac wakes later. It reports total sightings, totals per species, and
species counts at each camera location for `summary_species`, which defaults
to the relevant species in `config/relevant_species.json`: roe deer, wild
boar, badger, marten, fox, hare, and raccoon.
It uses the active review CSV and prefers manual
labels. Each unique photo counts as one sighting, not one unique animal.
For example, `Total: 4 sightings`, `By species: 3 wild boar 1 roe deer`, and
`Grenzweg: 3 wild boar 1 roe deer`. Breakdowns show species with sightings,
ordered by decreasing count, then alphabetically for ties.
Empty days are reported too.
Undated images and invalid timestamps are excluded. A missed morning is sent
after waking that day; previous days are not backfilled. Failed sends retry
on the next run. Successful-send state is stored separately in
`logs/state/push-alerts/daily-summary.json`, with the same automatic migration.

Both notification species lists live in `config/push-alerts.json`:

```json
{
  "daily_summary": true,
  "species": ["wild boar", "raccoon"]
}
```

`species` controls immediate alerts; the daily digest uses
`config/relevant_species.json` unless `summary_species` overrides it.
Each must be a non-empty list of species names. Use lower-case names matching
the labels. Changes take effect on the next job run; no restart is needed.
Topics stay in the private files above, not in this tracked settings file.
Set `"enabled": false` to pause all push notifications. For rollback, pause
delivery first and restore compatible sender, configuration, and subscription
settings together. Do not reuse a topic known to have been exposed.

### Organise Images

Place camera exports in `data/<location>/`, then run:

```bash
uv run src/labelling/organize_images.py [--dry-run]
```

The script deletes videos and corrupt images, then moves images to
`images/<year>/<location>/image_XXXXXXX.jpg`, numbered by EXIF capture time.
Supersim `Aufnahme_YYMMDD_HHMM_CAMERA.jpg` files without EXIF are stamped from
their filenames; other images without a capture time stay in `data/` and are
ignored by the other tools.
The labels CSV and annotated images are renamed to match. A mapping of old to new
paths is written to `logs/`.

Camera/email version matching runs automatically, including after email
downloads. Keep using email copies until you obtain the camera originals, then
copy those originals into `data/<location>/` and organise normally. Matching
uses the same location, capture times at most one minute apart, aspect ratio,
and strict visual similarity of the scene (excluding the camera's bottom text
overlay). Email filenames carry the minute after the capture, so an original
taken at 15:31:13 arrives by email as `..._1532_...`. When both files have
non-zero capture seconds, their exact timestamps must agree; versions with
different timestamps must also differ in resolution.

A uniquely matched higher-resolution image replaces the existing image **under
the same filename**. Human species labels are preserved, but human boxes and
all model predictions for that image are cleared because the framing can differ.
CSV backups are retained, and the next automatic mail job re-labels it. Stored
capture timestamps are updated to the original's precise time. Lower-resolution
or equal-resolution matches are skipped, so later email
downloads never downgrade originals. Versions within the same import are
handled too. Superseded files and an action mapping are backed up under
`logs/image_versions_<timestamp>/`. Ambiguous matches, including multiple
similar burst images or already-labelled incoming versions, stay in `data/`
with a warning. New, unmatched photos are organised normally. `--dry-run`
previews these actions without modifying images, metadata, or logs.

The separate full exact-pixel duplicate scan is off by default because it
decodes all images. To preview
duplicates in both `data/` and `images/`, run:

```bash
uv run src/labelling/organize_images.py --check-duplicates --dry-run
```

Hashing runs in parallel with up to four workers by default. Use `--workers N`
to set concurrency for both duplicate hashing and image validation.

Hashes are cached in the Git-ignored `logs/image_hashes.csv`, including images
without labels. Each entry stores the image path, size, nanosecond modification
time, hash version, and a 64-character SHA-256 pixel hash. Unchanged images reuse
their hashes; new or changed files are decoded again. Invalid cache entries are
recomputed, and paths no longer present are dropped on the next cache update.
The mail downloader reuses these hashes too, avoiding a separate full-image
rehash when it starts with older mailbox state.

Build or refresh the cache without organising or deleting any images:

```bash
uv run src/labelling/organize_images.py --build-hash-cache --workers 4
```

Regular duplicate cleanup updates the cache automatically. A dry run reads an
existing cache but never creates or updates it. The labels CSV is unchanged by
cache-only builds. Deleting the cache is safe; the next build recomputes hashes.

Remove `--dry-run` to apply the cleanup and then organise staged images as usual.
For this additional scan, only exact decoded pixels at the same location count
as duplicates; filenames
and metadata (including EXIF timestamps) are ignored. Similar photos and photos
from different locations are kept. Human-reviewed copies are preferred, then
already organised copies, then labelled copies, then the lowest filename.
Groups with conflicting human labels are skipped. Removed originals, annotated
copies, a CSV backup, and the keeper mapping are saved under
`logs/duplicate_images_<timestamp>/`; duplicate CSV rows are removed.

### Label Images

```bash
uv run src/labelling/label_images.py
```

Labelling resumes from the latest model's saved predictions. Human annotations
do not prevent missing model predictions from being generated. Generic results
are retained too, because new predictions record their `classifier_model`.
Use `uv run wildl_id.py --label --reprocess-missing` to retry incomplete metadata,
or `uv run wildl_id.py --label --force` to repeat detection and classification.
Neither option rewrites human annotations. They also apply to `--all`;
`--force` takes precedence over `--reprocess-missing`. Species classification
uses `weights.pt` from the newest timestamped `models/deepfaune_finetuned_*` run;
incomplete runs without weights are ignored. If no fine-tuned model exists, it uses
pretrained DeepFaune. A checkpoint loading error stops the run instead of silently
falling back to a different model. Fine-tuned checkpoints load with PyTorch's
restricted weights-only deserialiser; use weights from a trusted source.

Infrared camera photos are usually nearly monochrome. Lighting detection treats
those images as dark regardless of their exposure; other images retain the
existing brightness test. Monochrome daylight images can also be classified as
dark. To correct historical infrared labels without rerunning animal detection:

```bash
uv run --locked python -m src.refresh_lighting --dry-run
uv run --locked python -m src.refresh_lighting
```

Only previously bright records with available originals that now test dark are
updated. Missing originals remain unchanged. The command reports unresolved
images and saves CSV backups under `logs/lighting-refresh-*`.

### Enrich Weather Temperatures

Replace the stored temperature values with hourly Open-Meteo historical
`temperature_2m` estimates interpolated to each EXIF capture time and camera
coordinates. Preview the changes first:

```bash
uv run --locked python -m src.enrich_weather --dry-run
uv run --locked python -m src.enrich_weather
```

The command reports updated and unresolved metadata rows. Unavailable weather
hours remain blank, and rerunning the command is safe. These are gridded
weather estimates, not camera-sensor readings. Existing estimates are not
recomputed automatically when timestamp interpretation changes; rerun the
command to refresh them.

Fine-tuning keeps all 34 native DeepFaune classes and adds `crow` and `pigeon`.
The native `bird` output covers birds that are neither crows nor pigeons.
Every native head row starts from its pretrained weights, and the crow and pigeon
rows start from the native bird row. Reviewed `bird` examples will participate in
training when available, providing negatives for crow and pigeon classification.
Classes without reviewed examples remain outputs, but their accuracy is not
guaranteed after fine-tuning. Include representative old-class and generic bird
examples, and compare held-out per-class metrics before deploying new weights.

The dataset is separated by ownership:

- `labels/human_labels.csv`: `location_id`, `image_file`, `box`, `manual_label`.
  These model-independent annotations are the source of truth. Duplicate human
  annotations are preserved, including conflicting labels.
- `labels/image_metadata.csv`: timestamps, lighting, and temperature. Training
  uses the retained timestamps to keep image bursts in the same split; the human
  CSV does not need timestamp columns.
- `labels/labels_<classifier-run>/predictions.csv`: automatic classes, detected
  boxes, confidence, model identity, and metadata for that model. A `reviewed`
  flag of `true` records resolved items in **Latest model incorrect** mode.
  Flags survive prediction regeneration for the same run; a new run starts a
  fresh review queue. The reviewer migrates any legacy `reviewed_model` values
  from human labels into the matching run's predictions, backing up affected
  CSVs before removing the old column.
- `models/<classifier-run>/training_data/labels.csv`: the training and
  validation split for that model; `predicted_label` holds its validation
  predictions. Training no longer renders validation images.

Readers join by location and filename, with human labels and reviewed boxes
taking precedence. The app, training, reports, and email workflow automatically
select the newest completed model with weights. If its predictions are missing,
readers leave the automatic fields empty rather than borrowing an older model's
output. Manual labelling generates and saves the missing predictions, including
for images already reviewed by a person. Images without a model prediction are
automatically labelled by `uv run wildl_id.py --download`, even when a human
species label already exists.

To migrate an older checkout, stop active labelling and review processes, then run:

```bash
uv run python -c 'from src.labelling.label_data import migrate_human_labels; migrate_human_labels()'
```

Migration projects the original manually labelled CSV into the four-column file
and preserves its metadata separately. The original and older model-specific CSVs
remain unchanged as rollback archives. Predictions with unknown model provenance
are not attributed to the latest model. Migration is safe to repeat.
The slim Docker web image does not include the inference libraries. Run automatic
labelling on the host; the container joins the same mounted datasets.

New predictions identify the classifier in `classifier_model`. All species
inference, including push alerts, selects the latest available fine-tuned weights.
A new model has its own resumable prediction file, never a copy of older predictions.

Before a labelling run changes an existing prediction CSV, the script snapshots it
as `*.csv.before-relabel-<timestamp>.bak`. Runs with nothing to process do not
create backups. Human annotations are never written by
inference. CSV updates are saved atomically in batches; completed results in
the pending batch are also saved if inference fails or is interrupted. Existing rows whose
original image is missing are retained unchanged. Inference failures stop the run
without deleting the original image. Explicit legacy CSV paths remain supported
for older tools, but are not the active dataset.

Organising, labelling, reviewer saves, and confirmed-empty cleanup share one backup
policy: keep the five newest byte-distinct snapshots per CSV. Repeated snapshots
of unchanged content are skipped, and duplicate or older managed backups are
removed automatically when backups are created. Organising and reviewer no-ops
do not rewrite their CSVs. Migration `*.before-separation-*.bak` files, unknown
backup names, and symbolic links are never automatically pruned. Original dataset
archives are not part of this cleanup.

### Review Machine Labels

Run the browser-based reviewer locally:

```bash
uv run src/labelling/review_labels.py
```

The reviewer opens at `http://127.0.0.1:8080`. It uses original photos when available
and saved annotated images otherwise. Choose a mode, accept a prediction, or select a
label. Drag on the image to add or replace its bounding box; changes save to the CSV.
Use **Undo label** or **Undo box** to revert the latest change of that type.

To publish originals to S3 and display them through CloudFront, see
[Cloud Image Storage](docs/image-storage.md).

Use the zoom icons, mouse wheel, or a pinch gesture to inspect the image. Choose
**Pan** to move the zoomed image or **Box** to edit its bounding box. **Focus subject**
toggles between the whole image and its saved bounding-box area, with padding.
This preference stays active across images; images without a valid box show in full.
Manual zoom resets for each new image. **Fit image** turns subject focus off.
Press **Z** to toggle subject focus.

Images are reviewed in capture order, oldest first; undated images come last.

In **Latest model incorrect**, use **Exclude true labels** to hide selected
classes from the review queue. Only classes with unresolved errors are offered;
selected exclusions remain available so they can be cleared.
The filter uses the current human label, falling
back to validation truth when no human label exists. Clear the selection to show
all classes again. Exclusions stay selected when switching modes but do not
filter other modes or change saved labels.

Press **Space** to accept the current prediction. In **Latest model incorrect**
mode the button and **Space** become **Keep manual label**, which confirms the
human label; press a label's shortcut to correct it instead. Press a displayed shortcut key to
choose a label. Press **Enter** to focus the custom-label field, then press **Enter**
again to save it. Press **Backspace** to undo the last label.

Shortcuts: `r` roe deer, `w` wild boar, `p` pigeon, `b` badger, `m` marten,
`g` bird,
`d` dog, `f` fox, `h` hare, `s` squirrel, `o` raccoon, `c` crow,
`a` human, `n` none, `u` unknown, `t` cat, `v` vehicle.
Additional labels receive their own displayed shortcut.

Each choice is saved immediately in a new `manual_label` column in the same CSV.
The original `class` column remains unchanged: an empty manual label means unchecked,
a matching label means confirmed, and a different label means corrected. By default,
the reviewer shows unchecked rows. The browser mode dropdown offers **Unseen**
and **Latest model incorrect**. The latter shares its pending-error rule with the
gallery's **Misclassified** filter: current inference mismatches and unresolved
saved validation errors for the newest completed model. Images marked `reviewed`
for that model are excluded from both views. Confirming a label hides the image
from both queues; undo restores its previous state. A new model starts fresh.
A `.csv.before-review.bak` backup is created before the first changed save;
subsequent changed states use timestamped snapshots, sharing the five-distinct-
backup limit above. Unchanged saves create no backup. Inference writes model
predictions separately and never overwrites human labels or reviewed boxes.

To review another dataset, use `--csv PATH` and optionally `--images DIRECTORY`.
By default, the reviewer uses the MegaDetector V6 yolov10-e and DeepFaune labels under
`labels/labels_MegaDetectorV6_MDV6-yolov10-e_classified/`.

### Remove Confirmed-Empty Images

Delete images confirmed as empty (`class` and `manual_label` both `none`). Add
`--include-false-detections` to also delete images a human labelled `none` when
the model predicted an animal or has not labelled them yet:

```bash
uv run src/labelling/remove_empty_images.py --dry-run
uv run src/labelling/remove_empty_images.py
uv run src/labelling/remove_empty_images.py --include-false-detections
```

The Review page's **Remove irrelevant** button previews human-labelled images
outside the game-species keep list and asks for confirmation before deleting.
Unlabelled images, birds, and squirrels are kept; `none` and `unknown` are
included. Images with any kept label are retained. The CLI can also delete
human-labelled `unknown` images with `--label unknown`.

The original photos, annotated images, and CSV rows are removed. The CSV is backed up
first; deleted paths are written to the ignored `logs/` directory.

Until then, image upload skips these irrelevant images, and the data consistency
check does not count them as missing uploads. Image download still fetches all images.

### Generate Visualisations

```bash
uv run src/visualisation/evaluate_labels.py
```

## Configuration

### Image Labelling Configuration

Edit [src/labelling/label_images.py](src/labelling/label_images.py) to configure:

- Model selection (MegaDetectorV5/V6 variants)
- Species classification on/off
- Reprocess incomplete entries

### Visualisation Configuration

Edit [src/visualisation/evaluate_labels.py](src/visualisation/evaluate_labels.py) to configure:

- Model to analyse
- Output directory
- Location coordinates for sunrise/sunset calculations

## Data and Licensing

The repository includes labels and camera metadata, but not original
photographs. See [dataset licence and provenance](DATA-LICENCE.md) for reuse
terms. The MIT licence applies to the code only; third-party model software and
weights have separate terms.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, tests, and data guidance.
