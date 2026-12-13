# Status page job controls

## Intent

The status page's Mail download and labelling tile has an automatic-runs
switch and a **Run now** button. The administrator wants the same controls on
the Image publishing and Data consistency tiles, so each scheduled job can be
paused and started on demand from the browser.

On the Linux deployment the web app runs in a hardened container and cannot
start host processes. The existing mail **Run now** and **Label all pending**
buttons therefore only show "Run on the Pi: …". This design makes all of these
buttons work.

## Goals

- Image publishing and Data consistency tiles gain an automatic-runs switch
  and a **Run now** button, matching the mail tile.
- **Run now** works on Linux for mail download, labelling, image publishing,
  and the consistency check.
- A manual run proceeds even while automatic runs are paused, as the mail job
  already does with `--manual`.
- Each tile shows when a run is requested or running and disables **Run now**
  meanwhile.

## Non-goals

- No controls on the Services or Notification status tiles.
- No change to the schedules themselves.
- No macOS launchd changes beyond keeping its existing behaviour working.

## Anti-goals

- The container must not gain control of the host: no Docker socket, no
  systemd bus, no new capabilities, no new network listeners.
- The visitor app stays read-only and keeps `/status` blocked.

## Approaches

1. **Request files watched by systemd path units (chosen).** The web app
   writes `logs/requests/<job>`. A `.path` unit per job starts the matching
   service when the file appears. The job deletes the file at start and
   treats its presence as a manual run. Only systemd starts anything, and the
   container only writes a file in its existing writable `logs/` mount.
2. Mount the Docker or systemd socket into the container. Rejected: it grants
   the container host control.
3. A small host control server the container calls. Rejected: another
   always-on service with its own authentication and attack surface.

## Design

- **Jobs and files.** Each job has a pause file
  `logs/<job>.paused` and a request file `logs/requests/<job>`:
  - `mail-job` (existing pause path `logs/mail-job.paused`), service
    `wildl-id-mail-downloader.service`.
  - `labelling`, new service `wildl-id-labelling.service` running
    `wildl_id.py --label`; request only, no switch or timer.
  - `image-publish`, service `wildl-id-image-publish.service`.
  - `data-consistency`, service `wildl-id-data-consistency.service`.
- **Path units.** `wildl-id-<job>-request.path` with
  `PathExists=…/logs/requests/<job>` and `Unit=` the job service. They are
  installed and enabled by `linux/start.py` with the other units, which also
  creates `logs/requests/`.
- **Job behaviour.** At start each job consumes its request file. If it
  existed, the run is manual. Scheduled runs exit cleanly while the job's
  pause file exists; manual runs ignore the pause file. Mail keeps its
  existing `--manual` flag as an alternative trigger.
- **Web app.** `job_control` gains per-job pause and request helpers. The
  mail tile's buttons write request files when `WILDL_ID_HOST_STATUS` is set
  (Linux) instead of returning "Run on the Pi". The macOS launchd path keeps
  starting processes directly. Image publishing and Data consistency tiles get
  the switch and **Run now** button in the same row style as the mail tile.
- **State shown.** A tile shows "Run requested" while its request file exists
  and "Running" when the host status reports the service active. **Run now**
  is disabled in either state. The host status already reports the image and
  consistency job states; labelling state is added the same way.
- **Shared lock.** Jobs keep using the existing image job lock. A manual run
  that cannot take the lock behaves like a scheduled one.

## Left to the builder

- Exact switch captions, for example "Automatic daily publishing".
- Whether a stale request file older than a timeout is shown as a warning.
- Test layout, following the existing tests for `web/background.py`,
  `job_control`, `linux/start.py`, and the status page.
