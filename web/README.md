# Local Web App

The private `/status` page starts with an automatically refreshed summary:
green **Everything is working**, yellow **Some checks need attention**, or
red **Failures need attention**. It lists affected items above the detailed
cards. Unavailable, stale, and unconfigured checks and consistency findings
show yellow; failed jobs and notification sends show red. Idle or running
jobs are not failures. Visitor access to this page remains disabled.

The home page at <http://127.0.0.1:8080> centres the logo and the summary
"Explore wildlife sightings, camera images, activity trends, forecasts, maps,
and ballistics." above recent sightings. Clicking the logo at the top of any page
opens the home page. The side navigation on
the other pages links to Review, Gallery, Chat, Visualisations,
Predictions, and Camera map. It starts collapsed to icons; hover for a page name and summary, or
expand it to show the navigation labels.

Every application page, including visitor pages, has a footer with
[Homepage](https://robinweiss.de), [Docs](https://robinweiss.de/wildlife/), and
[GitHub](https://github.com/rob-weiss/wildl-id) links. All open in a new tab.
The footer scrolls with the page rather than covering its content.

## Interface languages

The language selector at the bottom of the navigation stores the choice in a
browser cookie. English, German, Swabian and Ravensberger Platt are available
independently in each browser. Ravensberger Platt translations are provisional;
most phrases, including most notification text, fall back to German. The
translations need native-speaker review. Initial vocabulary follows the
[Brockhagen/Ravensberg word list](https://plattmakers.de/s/books/Brockhagen.pdf).
Chat and filter controls remain in English. Dates keep their existing order,
punctuation and time zone; month abbreviations follow the selected language.

Edit [`config/translations.json`](../config/translations.json) to revise GUI
and notification wording. Preserve placeholders such as `{count}` and both
`one` and `other` forms of plural entries. Missing Swabian entries fall back
to German. Swabian wording needs review by a native speaker. Adding another
language also requires code, validation and a separate notification topic; it
is not sufficient to edit the catalogue alone. Restart the app and host
notification process after changing translations.

The home page also shows a mini gallery of sightings captured in the last
24 hours, newest first. It shows only the relevant species listed in
`config/relevant_species.json` (roe deer, wild boar, badger, marten, fox, hare,
and raccoon), using manual labels when available to select species.
Below the full-gallery link, compact species buttons allow multiple selections;
**All** resets the filter. Button counts count each photo once per species, not
each bounding box. Selections persist through minute refreshes. There is no
search field, guide or examples on home.
Thumbnails and enlarged photos retain their original aspect ratios.
Toggling bounding boxes changes only the overlay, not the carousel frame. Boxes
are yellow before review, green when a human label agrees with the prediction,
and red when it disagrees. A predicted roe deer sex follows the same rule: the
box stays yellow until a human decides the sex, and turns red if the human
chooses another one. Gallery pagination uses bounded page links, ellipses,
and first/last controls for large datasets.
These status colours use the same muted red, gold, and green as the hunting
season chart and wind analysis throughout the app.
**Focus** zooms thumbnails and the enlarged viewer to the primary detection,
like Review. The control is shared between both views; images without a valid
detection stay fitted. Boxes can be shown or hidden independently.
Photos that are unlabelled, empty, unknown, or of other species stay off the
home page; browse them in the Gallery. Capture times come only from
`timestamp_exif`, or from the original image's EXIF metadata when that column
has no valid time. Camera filenames and file modification times are not used.
`temperature_celsius` is a historical Open-Meteo estimate interpolated from
hourly values to the capture time, not a camera sensor reading. Thumbnails show
the manual label, or the automatic label when there is none, with known sex and
location on the first line and capture time plus available temperature on the
second: `🦌 roe deer · ♀ female   📍 Location` then `🕒 2. Nov 26 14:25   🌡️ 5 °C`.
Temperatures round to whole degrees. Hover details include visit and capture
details. Boxes appear when present.

## Sex

Each image has one sex, for its highest-confidence animal: `male`, `female`, or
`unknown` (the default for all species). Thumbnails and the enlarged view show
`male` or `female`, and nothing for `unknown`. Agent findings are stored in the `sex` column of `labels/image_metadata.csv`
and apply only to roe deer. A human decision is stored in `manual_sex` of
`labels/human_labels.csv` and always wins.

An image whose `sex` is male or female without a human decision appears in
Review under **Unseen**. Use the ♂, ♀ and unknown buttons (keys `,`, `.` and
`-`) to set it. Confirming or choosing the species also confirms the shown sex.
The admin Gallery label editor can change the sex too.

The Review label shows a known sex after the species. An automatic finding reads
`Predicted: ♀ female` until a human decides, and stays in brackets if the human
chooses the other sex. Below the image, Review
lists every non-empty CSV value of that image under **Metadata**.

Filter by sex with the **Sex** dropdown or words such as `female roe deer` or
`männliche Rehe`. The filter-based plot **Female and male visits per month**
counts visits with a known sex, including unreviewed predictions.

A local sex model can be trained once at least 100 female and 100 male roe deer
images have a human decision:

```bash
uv run src/labelling/train_sex.py
```

`--min-per-sex N` (at least 5) trains on fewer images for a trial run; do not
trust such a model.

It trains a small head on the frozen species classifier, so species predictions
do not change. It prints cross-validated accuracy and saves the head to
`models/sex_roe_deer_<date>/`. New images are not yet labelled by it.

Click an image to
enlarge it. The viewer has previous/next controls and an image counter;
the caption stays on one line and uses extra spacing between species, location,
and capture time. The count separator and temperature separator remain. Left/right
arrow keys navigate and Escape closes it. Navigation covers all
matching images, including other thumbnail pages. An open viewer keeps its
image list stable during refresh; reopen it to browse the latest results.
The landing-page gallery checks label, prediction, metadata, and deletion files
every five seconds and recomputes visits when they change. Human corrections
take precedence over machine labels. It also reloads image availability every minute
without reloading the page; older sightings drop out automatically. Data
is prepared in a background thread, including initial home and gallery loads,
so dataset reads and visit grouping do not block live WebSocket heartbeats.
Connections allow a 30-second reconnection window for transient delays and
backgrounded browser tabs. If a visible page stays disconnected for 10 seconds,
for example after the computer sleeps, iOS suspends the tab, or the Cloudflare
Access session expires, it checks `/health` and reloads if Access redirects to
its login. Otherwise it keeps trying to reconnect without forcing a reload.
NiceGUI may reload if the server has discarded the disconnected session.
The connection-lost popup also has a **Reload page** button.
Gallery and Ballistics page loads allow up to 60 seconds for data preparation,
weather requests, and initial chart calculations.
Results are paginated when there are more than 48 images. Discovery is read-only and
never creates or changes labels.

Below the recent images, **Longest visits** lists the three longest positive
observed spans in the last 24 hours, with their sites and first/last detection
times shown as `HH:MM` in German local time. It uses the same independent visits and EXIF-only
times as the gallery. Only detections inside the rolling window contribute to
the span, even when a visit began earlier. Single-photo and zero-span visits,
people and vehicles are omitted; an empty summary stays hidden. Ties select
the most recent visit. The table refreshes with the gallery and does not change
when thumbnail species filters change. Observed span is not proven dwell time.
Visit spans display hours and minutes without seconds.
Animal detections sum the detected boxes across the visit's images, not unique
animals; an animal appearing in multiple images is counted multiple times.
When images lack boxes, the table shows a lower bound or `Unknown`.

Above notifications, the hunting-season timeline shows the relevant species
and age/sex categories from the Baden-Württemberg chart dated 14 April 2026,
for April 2026–March 2027. Gold marks the conditional fox-season extension;
the red line marks the current date in Berlin, updating after midnight while
the date falls within the chart. The section starts collapsed, showing an emoji
below its heading once per huntable species with at least one currently open
listed category. Huntable species are the relevant species plus crow and pigeon.
Use the heading's expand control to open the chart. It excludes
conditional-only fox extensions and makes no current-season claim outside the
chart period. These icons do not account for local or individual restrictions.
The information box links to the source and highlights important exceptions.
This historical snapshot is not legal advice; check current local rules.

Immediate species notifications show one emoji in the title and only the capture
time and date in the body. They omit ntfy emoji tags to avoid duplicate icons.
The landing page displays older species alerts in the same format without
rewriting notification history. Daily summaries retain their full text.
The notification feed shows every notification sent within the last 24 hours,
not only the latest five. Status shows the same 24-hour total separately from
the latest polling run, which can legitimately send zero notifications.
New image alerts retain a copy of the ntfy attachment under
`logs/notification_images/`; the landing card shows that image with the same
title and body. Text-only alerts and summaries have no image. Existing alerts
show an image only when site, species and capture minute identify one original
photo unambiguously. Missing or ambiguous historical images stay absent rather
than showing a guessed photo. The notification CSV keeps its original columns.

The notification heading has a hover and tap help button with iPhone setup
instructions and a button to copy the topic. Before starting the containers,
place independent random ntfy.sh topics in `config/ntfy-topic-en-gb`, `config/ntfy-topic-de`,
`config/ntfy-topic-swabian`, and `config/ntfy-topic-ravensberg`. Each file must
be a regular file with mode `0600`, readable by the app's host UID, and contain
one topic. The visitor container will not start if any file is absent. Git ignores these files, and both app
containers mount them read-only. The publisher reads the same files directly.
The visitor page displays the selected language's topic to users with app access.
Cloudflare Access must
protect that page; local processes can reach the localhost visitor port directly.
Anyone who learns a public ntfy.sh topic can read and send notifications,
independently of Cloudflare Access; changing the topic requires resubscribing.

### Independent Visits

Both galleries frame images from the same visit in the same colour, without
moving them out of capture-time order. Frames use muted woodland colours;
hovering over a thumbnail brightens that card and raises its shadow. Every
displayed image in the same visit also gains a 3 px outline matching its frame
colour, making those frames appear 6 px thick without moving or resizing cards.
Leaving the thumbnail clears the visit outlines. Ungrouped photos retain only
the individual hover effect. Matching uses visit IDs, not shared palette colours.
Each visit belongs to one site and one
effective species: the manual label when present, otherwise the prediction.
A gap of **at least 30 minutes** since the previous detection starts another
visit. Visits can span midnight and last longer than 30 minutes when detections
continue. Other species do not end a visit. Colours repeat across the dataset;
hover over a frame for the visit's species, site, interval and photo count.
Touch devices without hover, such as iPhones and iPads, show the visit's image
count and duration under each thumbnail of a multi-image visit instead.
Frames remain consistent across filters, pagination and bounding-box toggles.
Photo counts still count photos, not visits.

Grouping uses the full dataset before display filters and does not change or
sort the source CSVs. Missing sites, missing or invalid EXIF times, and empty or
unknown species have no visit frame. Humans and vehicles form their own groups,
separate from wildlife. Repeated rows for the same site and image count once
within a visit; separate photos at the same instant remain separate members.
Rows that disagree on species or capture time for the same image have no visit
until the conflict is resolved. This is a one-label-per-image view, not support
for multiple species detections in one photo.

Timezone-free camera EXIF times use fixed CET (UTC+01:00); explicit offsets
determine elapsed time. Displayed dates use `1. Jan 26`, and ranges use
`1. Jan 26 – 31. Dec 26`. Displayed times use `Europe/Berlin`, including
daylight saving time. Status timestamps use the same format, for example
`🕒 14. Dec 26 11:20`. Machine-readable timestamps retain their existing formats.
The observed span is the last detection minus the first, not proven dwell time.
A single-photo visit has an observed span of zero. New images and label changes
recompute visits; visit IDs identify the current derived dataset, not immutable
records. Predictions retain the existing acceptance rules, so incorrect labels
can still create false visits.

The app binds only to localhost; it is not available from the
LAN or internet. There is no login, so other local processes may access it.

## Sightings Chat

Both site modes include **Chat** at `/chat`. Each page load starts an empty
conversation; messages are not saved and are not shared between pages. Press
Enter to send or use **Send**. Press Up Arrow in the input to restore the most
recent prompt for corrections; it is forgotten when the page reloads. Open
**Verified facts** under an answer to see the query result.
Use **View matching images in gallery** to open the gallery with that answer's
filters applied. The gallery evaluates the filters again when opened; results
may change as data or relative dates change. Unlike chat counts, the gallery
can include conflicting records and original images without labels.
Ask `When was the last fox sighted?`,
`When were foxes last seen at Sauloch?`,
`How many images were there of foxes?`, or
`Summarise December at Eichelesgarten.` Summaries report unique images,
counts by effective label, and the latest dated image. A month without a year
includes that month in every year. Chat uses the same species, location,
date, lighting, temperature and review filters as gallery search. Filters
are shown with the answer. Unsupported wording, conflicting conditions and
result limits are rejected rather than silently dropped. Chat recognizes
specific question patterns, not arbitrary phrasing. Counts are images, not
animals. Gallery search itself still ignores unrecognized words.

Verified facts come from the existing labels, using manual labels where
available. Counts are photos, not individual animals or visits. Conflicting or
incomplete image records are excluded. A conflict means rows for the same
location and image file disagree on the effective label or capture time; the
warning appears when such records match the search. Camera times come from EXIF. Labels can be wrong,
and the separately marked model commentary can make mistakes. Do not enter
private information. The local model receives the resulting facts and fixed
example summaries, not the question or transcript. A deterministic parser and
search produce the verified facts; the model does not generate the search query.
It is asked to summarize those facts without adding information, but can still
make mistakes. A generating indicator appears while the answer is prepared, and
model commentary streams into the chat as it is generated.

The bridge shares one model request at a time between both sites; a busy or
unavailable model produces an error. This limit is not authentication or a
rate limit. Keep the visitor instance behind the access controls described
below; an authorized visitor can use model resources and see sighting facts.
Other processes running as the same host user can access the private socket.
The packaged model server normally logs its prompts. The supplied model
service discards its output to avoid retaining the facts sent to it; manually
started model servers may log them. Service failures remain visible in
systemd status.
The administrator Status page shows whether the configured chat model is
listed by the running model server and whether the bridge service is active.
These checks do not run inference or guarantee that a chat request will succeed.

On the Pi, install the Hailo server and `qwen2.5-coder:1.5b` as described in
the [Pi setup](https://github.com/rob-weiss/home/blob/main/pi/README.md).
Configure its unauthenticated API to listen on `127.0.0.1:8000`, never on a
public interface. For the complete Linux startup, including these services,
run `python3 linux/start.py` from the repository root; see the root README for
prerequisites. To start only these components manually from a checkout at
`~/repos/wildl-id`:

```bash
cd ~/repos/wildl-id
systemctl --user enable --now "$PWD/linux/systemd-user/wildl-id-model.service" \
  "$PWD/linux/systemd-user/wildl-id-sightings-bridge.service"
HOST_UID="$(id -u)" HOST_GID="$(id -g)" docker compose --profile visitor up --build -d web visitor
```

Stop any manually started `hailo-ollama` first, to avoid a port conflict.
The user service needs systemd lingering to start without a login. Adjust both
paths in `wildl-id-sightings-bridge.service` if the checkout is elsewhere.
The bridge socket lives in the existing labels mount; the visitor's read-only
mount can connect without changing the labels. No model port is published to
either container. Check service status and the loopback binding with:

```bash
systemctl --user status wildl-id-model.service wildl-id-sightings-bridge.service
ss -ltn '( sport = :8000 )'
journalctl --user -u wildl-id-model.service -u wildl-id-sightings-bridge.service
```

## Visitor Instance

The optional visitor instance runs the same application image without the
Review and Status pages. Dataset and log mounts are read-only, and it has a
separate Docker network from the administrator instance. Its generated plots
are stored in its temporary filesystem. Start it for local testing with:

```bash
HOST_UID="$(id -u)" HOST_GID="$(id -g)" docker compose --profile visitor up --build -d visitor
```

The visitor instance listens at <http://127.0.0.1:8081>; the administrator
instance remains at <http://127.0.0.1:8080>. Neither instance has its own
authentication. **Do not expose either port directly to the LAN or internet.**
The visitor instance is not ready for internet access until an authentication
gateway has been configured and tested.

The locked `orjson` dependency has [unpatched security advisories](https://osv.dev/vulnerability/PYSEC-2026-4404).
Their impact on this application has not been established. Restrict access to
trusted users until a fixed release is available and tested.

For the intended Cloudflare deployment, create an Access application covering
all paths on `wildlife.robinweiss.de` with a deny-by-default policy allowing
only approved identities. Connect a dedicated Cloudflare Tunnel to the visitor
instance only, enable **Protect with Access** for the tunnel route to validate
Access tokens, and keep the administrator instance out of the tunnel. Configure
the desired login methods, MFA, session duration and revocation in Cloudflare;
a tunnel alone does not provide authentication. Restrict access to the tunnel
credentials and the Cloudflare administration account. No router port forwarding
is needed.

The optional `tunnel` Compose service shares only the visitor network.
On Linux, store the tunnel token in Secret Service. For a migration from the
old private token file, enter:

```bash
secret-tool store --label="wildl-id Cloudflare tunnel" \
  service wildl-id-cloudflare account tunnel-token \
  < ~/.config/wildl-id/cloudflared-token
```

For a new installation, omit the input redirection and enter the token at the
prompt. Keep it out of Git, shell history and chat. The Linux startup script
retrieves it into a user-only file on the memory-backed runtime filesystem.
The installed user service retries after reboot until the keyring is unlocked;
it then starts the connector without reconfiguring the visitor container.
After verifying tunnel connectivity, remove the old persistent token file.
If the keyring cannot be unlocked, the tunnel cannot be restored.

Configure its only published application to reach `http://visitor:8080` and
enable **Protect with Access** for the application's Access audience. Do not
add private-network routes. The connector image is pinned; update and test it
regularly for security fixes.

Before enabling public DNS, test anonymous and unapproved access, token
validation, WebSocket connections, session expiry and revocation, direct origin
access, and access to Review, Status, other host ports and other devices.
Review the images and camera locations that approved visitors can see. Keep
backups: a read-only visitor container does not protect against a compromised
host, administrator account, or an exposed administrator service.

Cloudflare Access protects the visitor app, not the separate public CloudFront
image URLs. Anyone with an image URL can view it without signing in. See
[Cloud Image Storage](../docs/image-storage.md) before publishing photos.

## Requirements

- macOS with OrbStack or Docker Desktop and Docker Compose.
- Raspberry Pi 5 with 64-bit Raspberry Pi OS and Docker Compose for later Pi use.

The app serves an OFL-licensed subset of Noto Color Emoji 2.051 from its own
origin and prioritizes it over system emoji fonts. It includes both CBDT and
Apple sbix color glyphs for consistent artwork across browsers. Species icons
are defined in `config/species_emojis.json`:
change a value in `species` to switch that species' emoji, or change `fallback`
for unrecognized species. Reviews, gallery captions and filters, maps, hunting
seasons, forecasts, logos, and newly generated alerts all use
this shared mapping. The logo uses `roe deer`, `badger`, and `duck`.
Species aliases use the same icon as their canonical species.
The iPhone home-screen icon uses the website's configured animal emoji with
the bundled Noto artwork. Remove and add an existing bookmark again to pick
up a new icon.
Set `font` to `"noto"` (the default) for bundled Noto artwork throughout the
web app, or `"system"` to return to the browser device's native emoji artwork.
Notification clients select their own fonts; the configured characters still
apply to new alerts. The bundled font URL changes when the font file changes,
so browsers do not reuse an older version after an update.

The config loads at process startup. Both Compose app instances mount it from
the host; after editing it, apply changes with:

```bash
HOST_UID="$(id -u)" HOST_GID="$(id -g)" docker compose --profile visitor restart web visitor
```

Restart any host notification process too. Stored notification history retains
the original text; the web app displays species titles and daily-summary counts
with the current icons.
Invalid configuration stops startup rather than silently using another mapping.

The bundled font includes the alternative animal emoji. When adding emoji not
already included in the bundled font, update
`docs/assets/NotoColorEmoji.ttf`, include both CBDT and sbix glyphs and valid
`glyf`/`loca` tables, and retain the license in
`docs/assets/OFL.txt`. In Noto mode, logos embed images rendered from that same
font; in system mode, they use native emoji text. Brand assets are generated
from the current config, not fixed illustrations. The tracked
`docs/assets/wildl-id-logo.svg` and `docs/assets/wildl-id-logo.png` are public
snapshots of the default website logo; update them when that branding changes.

Build the image on each host's native architecture. Do not copy an image built
for one architecture to another host.
The image includes application modules and the five versioned JSON configuration
files. Compose mounts the host's `config/` directory over those defaults.

## Dataset Access

The app uses the default dataset:

- Human annotations: `labels/human_labels.csv` (location, filename, box, manual label, reviewed model)
- Image metadata: `labels/image_metadata.csv`
- Automatic predictions: `labels/labels_<latest-completed-run>/predictions.csv`
- Annotated images: `labels/labels_MegaDetectorV6_MDV6-yolov10-e_classified/images/`
- Original images: `images/`
- Validation predictions: `models/<run>/training_data/labels.csv` (`predicted_label`)

The container can write human annotations and their `.before-review.bak` backup.
Readers join human annotations with metadata and the latest completed model's
predictions; missing automatic predictions never fall back to an older model.
On the Status page, **Label all pending with latest model** starts a manual
host-side run for missing predictions, including previously labelled images.
Automatic mail jobs only label images without any model prediction, even when
they have a human species label. The manual run shares the mail job lock and
delays scheduled downloads until it finishes.
Original and annotated images are writable so the Review page's **Remove empty**
action can run after explicit confirmation. It asks whether to remove only
images with no detection (human and model both `none`) or also false detections
(human `none`, model an animal or no prediction yet), backs up the annotation CSV, logs deleted paths under the writable `logs/`
mount, and records removals in `labels/deleted_images.csv` so old predictions
do not reappear when inference refreshes image metadata. The organizer reserves
deleted image numbers so new photos cannot inherit those records.
Model files remain read-only. The app does not mount `data/`, credentials, or the
Docker socket. Browser review offers **Unseen**, **Latest model incorrect**, and
**Roe deer without sex**. The last lists every roe deer image that has no human
sex decision; choose ♂, ♀ or unknown to remove an image from it. A button next
to the mode list shows how many are left and opens this mode.

On the Pi, Status reads a host-published systemd snapshot and the mail job's
shared logs. The Linux startup command configures the publisher and Compose
settings; manual setup is described in the root README. It shows scheduler
state, the mail job's last result, the image-publish schedule and last result,
the daily data-consistency check, and the serving web process. The check
reports exact duplicate annotations, differing annotations for review, missing
originals, and local-only and S3-only paths. One-sided paths may be pending
uploads or intentionally retained cloud objects; they are not proof of data
loss. Deleted-image ledger entries are removed locally and from S3 on the next
publish.
Findings with examples can be expanded, and stay open during refresh.
A failed or stale check is marked explicitly, and the last completed
findings remain visible after a failure. A different image job holding the shared lock is
identified separately from the scheduled mail job. Missing or stale snapshots
are reported explicitly; the container cannot control host services directly.
Every 60 seconds, the host also publishes login-keyring lock state and mail
readiness. Readiness checks only Secret Service item metadata: the mailbox
password must be present and unlocked. When push alerts are enabled, readiness
also checks all three private topic files without exposing their contents. The status
publisher exposes no passwords, topics, usernames, or keyring access to
containers. The topic file described above is mounted separately. Missing
configuration, credentials, or an unavailable
keyring report "not ready". This does not test remote authentication or delivery;
the last mail result remains separate. Docker's web health check remains an
independent HTTP liveness check, so a locked host keyring does not mark a working
web container unhealthy.
Status also separates the Cloudflare startup helper, token metadata, connector
process, and the connector's local `/ready` connection count. An active startup
helper only means its last startup succeeded. Connected means the connector
reports connections to Cloudflare; it does not verify visitor access or delivery.
The notification configuration and topic file are validated separately without
displaying the topic. These checks do not compare the file with the keyring.
The mail, image-publishing, and data-consistency tiles each have an automatic-runs
switch and a **Run now** button. A switch creates or removes the job's pause
file, `logs/mail-job.paused`, `logs/image-publish.paused`, or
`logs/data-consistency.paused`; paused jobs skip scheduled runs. **Run now** and
**Label all pending** only write a request file, `logs/requests/<job>` for
`mail-job`, `labelling`, `image-publish`, or `data-consistency`. A systemd
`wildl-id-<job>-request.path` unit installed by `linux/start.py` starts the matching
service when the file appears, and the job deletes the file as it starts. A
requested run ignores the pause file. If another image job holds the shared lock,
the requested run is skipped or fails like a scheduled one, and the request is not
kept; request it again later. From the Pi terminal, use
`.venv/bin/python wildl_id.py --download --notify --manual` for a manual download
while paused.

## Run Locally

From the repository root, start the container with your Mac user IDs:

```bash
HOST_UID="$(id -u)" HOST_GID="$(id -g)" docker compose up --build -d
```

Open <http://127.0.0.1:8080>. Check app health at
<http://127.0.0.1:8080/health> and container status with:

```bash
HOST_UID="$(id -u)" HOST_GID="$(id -g)" docker compose ps
```

View logs with:

```bash
HOST_UID="$(id -u)" HOST_GID="$(id -g)" docker compose logs -f web
```

Stop and remove the container with:

```bash
HOST_UID="$(id -u)" HOST_GID="$(id -g)" docker compose down
```

Label edits remain in the host CSV after the container stops. To update the
app, pull the repository and rebuild it:

```bash
git pull --ff-only
HOST_UID="$(id -u)" HOST_GID="$(id -g)" docker compose up --build -d
```

## Visualisations

Choose **Visualisations** in the side navigation. Each visit generates a fresh
report automatically; a spinner remains visible while it runs. When it finishes,
read the summary and select one chart at a time. Filter-based plots remain
available for targeted comparisons.
Chart labels and month abbreviations follow the selected language; filter
controls remain in English. Results are retained separately by language, so
one browser's chart generation does not replace another language's results.

Under **Filter-based plots**, choose **Individual species timelines (visits)**
for independent visits instead of the existing image-count timeline. Each visit
counts once at its start time. Date and other filters apply to that first photo,
so a visit beginning before the selected interval does not become a new visit
inside it. Capture times throughout these reports use EXIF only.
Hourly plots show Berlin local time for detections and solar lines. Solar
offsets use elapsed time across daylight-saving transitions.

Visit charts offer **Visits CSV** and **Member images CSV** downloads. The first
contains site, species, UTC start/end, observed span in seconds, image count and
the 30-minute threshold. The second links visit IDs to all member image keys,
including members outside the chosen interval. Only selected visits are exported.
Neither visit counts nor observed spans estimate population size or camera uptime.

Charts and summaries live only in the container's 64 MiB `/tmp` filesystem.
They disappear when the container stops or restarts. A failed rerun keeps the
previous successful results. The visualiser never writes to host
`docs/diagrams/`.

## Camera Map

The home page places a compact map directly below **Best seats now**. Its species
emojis always cover the last 24 hours, and its wind arcs always cover the next
five forecast hours. This view has no day or wind-window controls. The map and
the top-three seat ranking use the same wind result. Sightings refresh every
minute and wind refreshes every 15 minutes. Click a camera marker or its label
on either map to open the gallery filtered to that exact location and rolling
sighting window. When sightings are off, the gallery filters only by location.
Seat labels are hidden by default. Use the label button beside the reset button
to show or hide them. Speech-bubble labels attach directly to their markers and
are arranged to reduce overlap, which can still occur when space is limited.
View and wind indicators keep their on-screen size when zooming.

Open `/map` for camera locations on Esri World Imagery satellite tiles.
Site labels include one emoji per relevant species seen within the
selected window. The **Sightings** slider selects 0–90 rolling days, starting at
7 days. At 0, all species emojis are hidden; camera markers remain.
Sightings use `timestamp_exif` only and prefer manual species labels;
empty, unknown and non-relevant species do not appear. Future times are excluded.
Changing days updates the icons without requesting wind again. Sightings refresh
every minute, independently of wind; missing label data or a wind outage does
not remove camera markers. Hover over each emoji for its species name.

The home best-seat list and the map's seat table repeat the same species icons.
Home uses the last 24 hours; the map table follows the days slider, including
zero to hide sightings. Both lists update with sighting refreshes without
requesting wind again.

Fill `latitude` and `longitude` (decimal degrees, WGS84) per camera in
`config/camera_locations.json`; cameras left `null` are listed as missing.
The read-only `config/` mount picks up edits on page reload, without a rebuild.
Direct Python launches may override the path with `WILDL_ID_CAMERA_LOCATIONS`.

The **Hours** dropdown (1–10, default 3) sets the window length, and the slider
selects its start within the next 24 hours. Each camera shows a dashed arc,
drawn like the view sector, covering every direction the wind blows towards
during the window (±10°) in grey; its radius reflects the maximum speed. The
list below gives each hour's speed, source direction and gusts.
Forecasts are cached for 15 minutes. The map needs internet access for tiles
and wind.

Optional `view_direction` (compass degrees) and `view_angle` (opening, degrees)
draw each camera's view sector; a zero-degree opening has no visible sector.
The sector is red when the wind arc overlaps it,
yellow when the smallest angular gap is up to 30°, and green when it is larger.
The list ranks cameras for the selected window by that gap, smallest first.

## Predictions

The default predictor now prefers
`models/activity_forecast/encounter/metadata.json` when installed. Open
`/predictions` for the seven home-gallery species at all configured cameras.
Each of the 24 hourly starting times forecasts the chance of at least one
grouped visit in the following **three hours**. Windows overlap; do not add
their probabilities or interpret them as counts of individual animals.
The charts use a shared 0-100% encounter-probability scale, not the largest
historical photo burst. Species rankings compare each camera's highest
three-hour chance. The overall ranking averages chances across species and
windows; it is not a joint probability of seeing any wildlife.
The best-location summary is a seven-species table. Peak chances, time windows,
model inputs and evaluation results appear separately in each chart section.
Species headings and table rows reuse the configured species emojis. Table
percentages include small bars on the same 0-100% scale, using the shared
red/gold/green palette: below 33%, 33% to below 67%, and 67% or higher.
Unavailable values have no bar. Legacy relative-activity bars stop at 100%
without changing displayed percentages above 100%.
All prediction timestamps use the same `format_datetime` helper as the gallery
and status pages, with German local time and explicit CET/CEST zone labels.
The page distinguishes the 24 hourly window starts from the end of the final
window. The model cutoff is the actual training boundary, not the refresh time.
Each species chart names the actual model used for the selected camera,
including calendar, weather and recent-activity fallback choices. The
**How predictions work** info box explains the model families, visit-based
training, feature inputs, coverage rules, calibration and evaluation limits.
It describes legacy Poisson or recent-history forecasts when those are loaded
instead of the encounter checkpoint.

The predictor works even when a camera has no recent images. Recent silence
does not veto promising environmental conditions. Models learn calendar,
solar and lunar features, temperature, humidity, dew point, rain, cloud cover,
wind speed/direction/gusts, pressure, snowfall and shortwave radiation, plus
nonlinear features, pressure/temperature changes and three-hour rainfall.
Moonlight includes altitude, darkness and cloud interactions. Snow depth is
excluded because ICON Global's previous-run archive returned no values.
Weather uses one approximate Holzgerlingen grid location for these nearby
cameras, not a forest-floor microclimate measurement.

Train locally on Raspberry Pi with the existing environment:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m src.forecasting.train_activity
python3 linux/start.py </dev/null
```

Training groups photos with `src.visits.group_visits` and counts visit starts,
using the existing 30-minute gap rule. It compares boosted trees and smooth
logistic models with a seasonal baseline in rolling chronological development
folds. Recent coverage-aware 24/72/168-hour visit rates are used only when
development predictions improve. With insufficient recent coverage, inference
uses the environmental or calendar model rather than substituting zero.
Weather outages visibly use the calendar, sun and moon model.

The final 60 days are reserved for reporting, never model selection. Models
are trained only before this test period; the page shows that cutoff.
`--test-days` changes its length. The checkpoint records Brier score, log loss,
calibration bins, average precision and top-decile lift for the deployed policy
and baselines. These are retrospective, exploratory results, not independent
proof of reliability. Sparse species and changing camera operation limit them.

Historical weather uses causally available fixed 48-hour-lead ICON Global
forecasts from the Open-Meteo Previous Runs API. Live inference uses latest
ICON Global forecasts, cached for 15 minutes. This weather-source difference
is recorded in the checkpoint and remains a validation limitation. The trainer
caches archived weather beside the model in `weather.csv.gz`, excludes incomplete
weather windows and reports how many were removed. Training sends only a fixed
weather grid coordinate, dates and variable names to Open-Meteo, never labels
or images. Model inference is local and uses portable JSON, not pickle.

### Camera coverage

Without uptime logs, training **assumes** coverage within inter-capture gaps of
at most 48 hours, including the bounding capture hours. Longer gaps are excluded.
This is provisional and can bias probabilities; it is not verified absence.
Future operation is never inferred from historical captures. A quiet camera's
forecast means "if the camera is operating", not a statement that it is online.

Where known, create `labels/observation_coverage.csv`:

```csv
location_id,start,end,status
Eichelesgarten,2026-03-23T00:00:00Z,2026-04-01T00:00:00Z,active
Eichelesgarten,2026-04-01T00:00:00Z,2026-04-03T00:00:00Z,offline
```

Use offset-aware, half-open intervals with status `active` or `offline`.
Intervals for a location must not overlap. For locations listed in this file,
only explicitly active intervals count as covered; all other times are unknown.
The trainer and both web modes read this file. `--coverage PATH` can select an
alternative training file; use the standard path for live history consistency.

### Raspberry Pi and AI HAT+ 2

Training and inference run on the Pi CPU with existing dependencies. Small
tabular tree models are not supported Hailo neural-network workloads; no
accelerator changes or compiler are required. The HAT remains available to
other applications. Cached inference for all eight cameras measured about
1.6-1.9 seconds on this Pi. Model artifacts and weather caches are ignored by
Git and served through the existing read-only model mount.

### Legacy models

If the encounter checkpoint is absent, the old Poisson checkpoint and
recent-history behavior remain available. `WILDL_ID_FORECAST_MODEL` explicitly
selects a checkpoint; invalid or missing explicit paths show an error.
Legacy checkpoints retain image-count forecasts, peak-relative percentages
and their seven-day recent-record requirement. Select a camera to see the peak hour and
activity as a percentage of the busiest complete hour ever recorded for that
camera and species. The index is not a probability or a measure of absolute
activity comparable between species or cameras. Values may exceed 100% when the
forecast exceeds the recorded peak. Without a recorded peak, the index is
unavailable.

The best-location summary lists each species from `config/relevant_species.json`
and selects the available camera with the highest hourly relative forecast
during the next 24 hours. Its percentage and hour match that camera's species
chart. Locations without a recorded peak or with no positive relative forecast
cannot win. Unavailable locations and weather fallbacks are reported.
The ranking compares each camera against its own historical peak, not against
an absolute activity standard, and is not a count of individual animals.
The separate overall location ranks the combined 24-hour predicted camera
activity across species and shows the busiest combined hour; it does not rank
relative percentages. The combined hour can differ from any species' peak.
Camera placement, trigger settings and multiple images per visit affect this
ranking; it is not a count of individual animals.
All prediction-page times use German local time (Europe/Berlin), including
daylight-saving changes. Busiest-hour labels show the start and end of the
one-hour forecast interval.

When the default model checkpoint is absent, the page uses a recent-history
baseline. For each future local hour, it averages the camera's image counts at
that local hour over the previous seven days of completed observations. The
initial camera is the one with the latest record in a usable history window.
This is a simple timing extrapolation, not a validated forecast. It assumes
the camera operated continuously and uploads were complete throughout
those seven days and the forecast period. Unknown gaps can make the estimate
too low; the last capture time is shown. Cameras with no records in the context
window cannot be forecast. A zero estimate means no recent sightings, not proof
that a species is absent. Multiple images from one visit count separately.

Train and evaluate legacy Poisson models with:

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m src.forecasting.train \
  --output models/activity_forecast/poisson/metadata.json
```

The trainer compares recent-history, calendar and sun inputs with additional
moon illumination/altitude and weather inputs. Weather includes temperature,
humidity, rain, cloud cover, wind speed and sea-level pressure. It assumes
cameras operated continuously between their first and last records and uploads
were complete.
It cannot identify outages or missing uploads. It excludes the first and last
partial hours and future-dated images, and does not infer operation outside
the observed span. Camera timestamps without offsets are interpreted as fixed
UTC+01:00 before conversion to the page's Berlin local time.

Forecast origins are sampled 25 hours apart to cover all hours of the day.
The last 60 days are a chronological holdout; the preceding 60 days select the
model inputs. `--validation-days` changes both lengths. For each camera and
species, a trained model is used only when both periods have at least 14 days
of forecast hours and five positive hours, training has at least 30 positive
hours, and mean squared error beats the seven-day same-hour baseline in both
periods. Otherwise the page labels the baseline fallback. Mean absolute error
and mean squared error are recorded in the checkpoint. These retrospective
results are not an independent reliability guarantee: historical labels and
uploads may have changed since the forecast dates.

[Open-Meteo](https://open-meteo.com/) ICON Global previous-run forecasts use
one approximate Holzgerlingen location for all cameras. Their 24- and 48-hour
lead forecasts ensure each input predates its forecast origin by at least three
hours, an assumed publication delay. Rain is aligned to the hour it covers.
The same archived-run inputs are used at prediction time, so weather can be
older than the latest live forecast. Results are cached in memory for 15 minutes.
Missing or unavailable weather causes an explicit recent-history fallback for
affected species. Structured release-event data is not available.

The existing read-only `models/` mount makes the checkpoint available inside
both containers; model artefacts are not committed or baked into the image.
Direct Python launches may override the path with `WILDL_ID_FORECAST_MODEL`.
A missing explicitly configured model or an incompatible model shows an
unavailable state.

Forecasts are exploratory, not presence probabilities. The model's recorded
camera-clock, location and ingestion-delay settings are honoured, and its
training cutoff is checked. The display reports the last record and, for the
fitted model, its cutoff. Future image timestamps are excluded, manual labels override
automatic labels, and repeated boxes do not increase an image/species count.

Seven days of context are required. The page assumes continuous observation
based on the stated 24/7 operation and treats a trailing gap as zero sightings.
The page refuses cameras without any records in the past seven days and warns
when the last record is over 24 hours old. Do not rely on either method during
known camera downtime or incomplete uploads.
Relative indices are missing rather than invented when a positive reference is
unavailable; model fallbacks and values above the recorded peak are identified
per species.

## Manual Review

Choose **Manual review** from the home page. The reviewer writes labels and a
backup to the default host CSV. Annotated and original images and models are
read-only inside the container.

## Gallery

Choose **Gallery** from the home page to browse the CSV's images, newest first.
Identical records for the same image are displayed once; distinct annotations
are preserved.
Quick species buttons refine the current filter and support multiple selections;
**All** clears the quick selection. Counts show available photos before applying
the quick selection. Quick filters cover relevant species; bird, crow, and
pigeon are available in the species selector. The smart filter's `birds` term
includes all three.
An empty smart filter shows all images. The first example, **Relevant species
only**, limits results to the species in `config/relevant_species.json`.
This phrase can be combined with dates, locations, and other filter conditions.
The lighting filter uses `dark` or `bright` from `labels/image_metadata.csv`,
independently of capture time; missing lighting matches neither. Older night/day
search terms remain aliases for dark/bright lighting.
Near-monochrome infrared images are classified as dark even when illuminated
by the camera. Monochrome daylight photos may also be classified as dark.
Bounding boxes are shown by default.
Home and Gallery request images from `WILDL_ID_IMAGE_BASE_URL` (the published
`images/` prefix) first. If an image request fails, they try its local original
when available, including for images awaiting publication. Without a configured
URL, they use local originals. Review continues to use local images.
Public CloudFront links are accessible to anyone who has the URL.
The **Smart filter**
turns a prompt such as “Show only wild boar of the last two weeks” into a CSV
filter inside the app; no prompt leaves the machine and no generated code is
executed. The line under the filter shows how the prompt was interpreted. It
understands labels and aliases (“boar”, “birds”, “deer”), locations, negation
(“except foxes”, “not at Douglasien”), relative and absolute dates (“last 3
months”, “last 24h”, “last 24 hours”, “this year”, “in March 2025”,
“since 2025-06-01”, “in winter”), dark or bright lighting, temperatures
(“below 0 °C”, “freezing”), labelling status
(“unlabelled”, “misclassified”), and order or count (“oldest first”, “latest
20”). **Misclassified** and the review page's **Latest model incorrect** use the
same pending-error rule: current inference mismatches and unresolved saved
validation errors for the latest model, excluding images marked reviewed for
that model. Confirming a label removes the image from both views after refresh;
undo restores it. A new model starts a fresh queue.

Hour filters use an exact rolling window ending now, shared with the home
gallery. They exclude undated and future images and do not limit the image
count. “Latest 24” still selects the newest 24 images regardless of age.

On a remote Pi, forward port 8080 to your local machine using the VS Code
Ports view, then open the forwarded local address in your browser. Keep the
forwarded port private: the app has no login.
