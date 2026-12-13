# Status Page Job Controls Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Pause switches and working **Run now** buttons for mail download, labelling, image publishing, and the consistency check on the status page.

**Architecture:** The web container writes `logs/requests/<job>`. A systemd user `.path` unit per job starts the job's service when that file exists. The job deletes the file at start and treats it as a manual run, which ignores the job's pause file.

**Tech Stack:** Python 3, NiceGUI, systemd user units, `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-13-status-job-controls-design.md`

## Global Constraints

- Job names, exactly: `mail-job`, `labelling`, `image-publish`, `data-consistency`.
- Request files: `logs/requests/<job>`. Pause files: `logs/<job>.paused` (mail keeps `logs/mail-job.paused`). `labelling` has no pause file.
- No Docker socket, systemd bus, capabilities, ports, or listeners are added to any container. The visitor stays read-only with `/status` blocked.
- macOS launchd behaviour of `run_now` and `run_labelling_now` is unchanged when `WILDL_ID_HOST_STATUS` is unset.
- Run tests with `.venv/bin/python -m unittest <module>`; web tests with `web/.venv/bin/python -m unittest tests.test_web_app`.
- Commits use Conventional Commits with the trailer `Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>`.

## Review Focus

- **Double click on Run now:** the second click must report "already requested" and must not fail. Covered in Task 1 (`request_run` returns False) and Task 4.
- **Run now while the job is running:** the button is disabled and the helper refuses. Covered in Task 4.
- **Manual run requested while paused:** the run proceeds and the pause stays. Covered in Task 2 for each job.
- **Request consumed but the shared lock is busy:** publish and consistency exit as today (non-zero; systemd retries as a scheduled run). Accepted; documented in the README in Task 3.
- **Container cannot create `logs/requests/`:** `request_run` creates it with `mkdir(parents=True, exist_ok=True)`, and `linux/start.py` creates it too. Covered in Tasks 1 and 3.

---

### Task 1: Per-job pause and request files

**Files:**
- Modify: `src/background/job_control.py`
- Test: `tests/test_job_control.py`

**Interfaces:**
- Produces:
  - `JOBS: tuple[str, ...] = ("mail-job", "labelling", "image-publish", "data-consistency")`
  - `REQUESTS_DIR = LOG_DIR / "requests"`
  - `pause_path(job: str, log_dir: Path = LOG_DIR) -> Path`: returns `log_dir / f"{job}.paused"`. `pause_path("mail-job") == PAUSE_PATH`.
  - `request_path(job: str, requests_dir: Path = REQUESTS_DIR) -> Path`
  - `request_run(job: str, requests_dir: Path = REQUESTS_DIR) -> bool`: creates the file atomically (`open(..., "x")`) and returns False if it already exists.
  - `consume_request(job: str, requests_dir: Path = REQUESTS_DIR) -> bool`: unlinks the file and returns True if it existed.
  - All four raise `ValueError` for a name not in `JOBS`.

- [ ] **Step 1: Write the failing tests** in `tests/test_job_control.py`:
  - `test_request_is_created_once_and_consumed_once`: in a temporary directory, `request_run("image-publish", d)` is True, a second call is False, `consume_request` is True and then False.
  - `test_request_creates_missing_directory`: `request_run("labelling", tmp / "missing")` is True and the file exists.
  - `test_unknown_job_is_rejected`: `request_run("../x", d)` and `pause_path("x")` raise `ValueError`.
  - `test_mail_pause_path_is_unchanged`: `pause_path("mail-job") == PAUSE_PATH`.
- [ ] **Step 2: Run them** with `.venv/bin/python -m unittest tests.test_job_control`. Expected: FAIL with an `AttributeError`.
- [ ] **Step 3: Implement the interfaces above** in `src/background/job_control.py`, and update the module docstring.
- [ ] **Step 4: Run them again.** Expected: OK.
- [ ] **Step 5: Commit**: `feat: add per-job pause and run request files`.

### Task 2: Jobs honour requests and pause files

**Files:**
- Modify: `wildl_id.py` (around line 461), `src/background/scheduled_image_publish.py`, `src/background/data_consistency.py` (`main`)
- Test: `tests/test_wildl_id.py`, `tests/test_scheduled_image_publish.py`, `tests/test_data_consistency.py`

**Interfaces:**
- Consumes: `consume_request`, `pause_path`, `is_paused`, `REQUESTS_DIR` from Task 1. `wildl_id.py` imports them via `background.job_control` and always passes its module-level `REQUESTS_DIR`, so tests patch `wildl_id.REQUESTS_DIR`.
- Behaviour:
  - `wildl_id.py`, when `args.download`: `manual = args.manual or consume_request("mail-job")`. A paused, non-manual run prints the existing skip message.
  - `wildl_id.py`, when `args.label` without `args.download`: calls `consume_request("labelling")` before taking the lock. There is no pause check.
  - `scheduled_image_publish.main()` and `data_consistency.main()`: `manual = consume_request(job)`. If `is_paused(pause_path(job))` and not `manual`, print `"Automatic <job> runs are paused; skipping this run."` and return 0 before taking the lock.
  - Testability: keep `scheduled_image_publish.main()` with no required arguments, and add keyword parameters `requests_dir=REQUESTS_DIR, log_dir=LOG_DIR` to it and to `data_consistency.main()`.

- [ ] **Step 1: Write the failing tests:**
  - `test_wildl_id.py`, `test_mail_request_runs_while_paused`: with the pause file present and `request_run("mail-job", requests_dir)` done in a temporary directory patched as `wildl_id.REQUESTS_DIR`, argv `--download --notify` calls `download_images` once, and the request file is gone.
  - `test_wildl_id.py`, `test_label_run_consumes_labelling_request`: argv `--label` with a labelling request removes the file.
  - `test_scheduled_image_publish.py`, `test_paused_scheduled_publish_skips` (returns 0, `publish_main` not called) and `test_requested_publish_runs_while_paused` (`publish_main` called once, request file gone).
  - `test_data_consistency.py`, `test_paused_scheduled_check_skips` and `test_requested_check_runs_while_paused`, with `run_check` patched.
- [ ] **Step 2: Run them** with `.venv/bin/python -m unittest tests.test_wildl_id tests.test_scheduled_image_publish tests.test_data_consistency`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement the behaviour above.**
- [ ] **Step 4: Run them again.** Expected: OK, with the existing tests still passing.
- [ ] **Step 5: Commit**: `feat: let jobs run on request while paused`.

### Task 3: systemd path units, labelling service, installer, host status

**Files:**
- Create:
  - `linux/systemd/wildl-id-labelling.service`
  - `linux/systemd/wildl-id-mail-job-request.path`
  - `linux/systemd/wildl-id-labelling-request.path`
  - `linux/systemd/wildl-id-image-publish-request.path`
  - `linux/systemd/wildl-id-data-consistency-request.path`
- Modify: `linux/start.py` (`start_user_services`), `src/background/service_status.py` (`collect_status`), `web/README.md`
- Test: `tests/test_linux_startup.py`, `tests/test_web_background.py` (host snapshot tests)

**Interfaces:**
- `wildl-id-labelling.service`: same shape as the mail service. `Type=oneshot`, `ExecStart=%h/repos/wildl-id/.venv/bin/python wildl_id.py --label`, logs appended to `logs/mail-job/stdout.log` and `stderr.log`, no timer.
- Each path unit:

  ```ini
  [Unit]
  Description=Run <job> when the status page requests it

  [Path]
  PathExists=%h/repos/wildl-id/logs/requests/<job>
  Unit=<service>

  [Install]
  WantedBy=default.target
  ```

  `<service>` per job: `mail-job` → `wildl-id-mail-downloader.service`, `labelling` → `wildl-id-labelling.service`, `image-publish` → `wildl-id-image-publish.service`, `data-consistency` → `wildl-id-data-consistency.service`.
- `start_user_services` installs the five new files, creates `logs/requests`, and enables and starts the four `.path` units with the existing `enable --now` and `is-active` checks.
- `collect_status` also queries `wildl-id-labelling.service` and returns `"labelling_job"`, formatted like `consistency_job` (`"running (pid N)"`, `"not installed"`, and so on).
- `web/README.md` documents the request files, the path units, and the busy-lock behaviour from Review Focus.

- [ ] **Step 1: Write the failing tests:**
  - Extend `test_install_starts_timers_and_model_services` to expect the four `.path` units in the `enable --now` call and `logs/requests` to exist.
  - Add `test_path_units_trigger_matching_services`: parse each `.path` template and assert its `PathExists` ends with `logs/requests/<job>` and its `Unit` matches the mapping above.
  - Add `test_host_snapshot_reports_labelling_job` in `tests/test_web_background.py`: a fake `systemctl show` output with the labelling service at `MainPID=77` gives `labelling_job == "running (pid 77)"`.
- [ ] **Step 2: Run them** with `.venv/bin/python -m unittest tests.test_linux_startup tests.test_web_background`. Expected: FAIL.
- [ ] **Step 3: Implement the units, installer change, status key, and README.**
- [ ] **Step 4: Run them again.** Expected: OK. Also confirm `test_rendered_unit_with_spaces_is_accepted_by_systemd` still passes for the new units.
- [ ] **Step 5: Commit**: `feat: start jobs from request files via systemd path units`.

### Task 4: Web helpers and status tiles

**Files:**
- Modify: `web/background.py`, `web/app.py` (status page and the `mail_job_details` and `service_details` area)
- Test: `tests/test_web_background.py`, `tests/test_web_app.py`

**Interfaces:**
- Consumes: Task 1 helpers, and the Task 3 host keys `mail_job`, `labelling_job`, `image_job`, `consistency_job`.
- Produces in `web/background.py`:
  - `JOB_TITLES = {"mail-job": "Mail job", "labelling": "Labelling", "image-publish": "Image publishing", "data-consistency": "Consistency check"}`
  - `job_state(job: str, requests_dir=job_control.REQUESTS_DIR) -> str`: `"requested"` if the request file exists; `"running"` if the host key starts with `"running"` (or, for `mail-job` and `labelling` without host status, if the lock is held); otherwise `"idle"`.
  - `request_job(job: str, requests_dir=job_control.REQUESTS_DIR) -> str`: returns `"<Title> is already running"` or `"<Title> is already requested"`, or calls `request_run` and returns `"<Title> requested"`.
  - With `WILDL_ID_HOST_STATUS` set, `run_now()` returns `request_job("mail-job")` and `run_labelling_now()` returns `request_job("labelling")`. Without it, both behave as today.
- UI in `web/app.py`:
  - Mail tile: unchanged controls. **Run now** and the relabel button are disabled when `job_state` is not `"idle"`.
  - Image publishing tile: a row with switch `"Automatic daily publishing"` (marker `automatic-image-publish`) bound to `job_control.set_paused(not value, job_control.pause_path("image-publish"))`, and a **Run now** button (`play_arrow`, `no-caps`, marker `run-image-publish`) that calls `request_job("image-publish")`.
  - Data consistency tile: the same, with `"Automatic daily check"`, `automatic-data-consistency` and `run-data-consistency`.
  - A tile whose job state is `"requested"` shows the status row `"Run requested"`. The buttons disable on the existing 5 s refresh.

- [ ] **Step 1: Write the failing tests:**
  - `tests/test_web_background.py`:
    - Replace `test_linux_manual_run_bypasses_automatic_pause` with `test_linux_run_now_writes_mail_request`: with host status set and a temporary requests directory, `run_now()` returns `"Mail job requested"` and the file exists.
    - `test_second_request_reports_already_requested`.
    - `test_running_job_is_not_requested`: host `image_job` is `"running (pid 5)"`, and `request_job("image-publish")` returns `"Image publishing is already running"` without creating a file.
  - `tests/test_web_app.py`:
    - `test_publish_switch_pauses_and_resumes`: `set_paused` is called with `(True, pause_path("image-publish"))` and then `(False, …)`.
    - `test_publish_run_now_requests_job`: patch `background.request_job` and assert it is called with `"image-publish"`.
    - The same two tests for `data-consistency`.
    - `test_run_now_disabled_while_requested`: `job_state` patched to `"requested"`, and the `run-image-publish` button has `enabled == False`.
- [ ] **Step 2: Run them** with `.venv/bin/python -m unittest tests.test_web_background` and `web/.venv/bin/python -m unittest tests.test_web_app`. Expected: FAIL.
- [ ] **Step 3: Implement the helpers and tiles.**
- [ ] **Step 4: Run both suites.** Expected: OK.
- [ ] **Step 5: Commit**: `feat: add pause switches and run buttons to job tiles`.

### Task 5: Deploy and verify end to end

- [ ] **Step 1:** Run `python3 linux/start.py` to install the new units. Expected: "App services are running". Then confirm `systemctl --user is-active wildl-id-*-request.path` prints four `active`.
- [ ] **Step 2:** Rebuild and recreate the web and visitor containers with the AGENTS.md command. Expected: both are healthy and `/health` returns 200 on 8080 and 8081.
- [ ] **Step 3:** On `http://127.0.0.1:8080/status`, click **Run now** on Data consistency. Expected: "Consistency check requested", the button is disabled, then the job shows as running and finally a new "Checked" time appears.
- [ ] **Step 4:** Turn off the switch for automatic daily publishing. Expected: `logs/image-publish.paused` exists. Then `systemctl --user start wildl-id-image-publish.service` logs the skip message. Turn the switch back on.
- [ ] **Step 5:** Confirm `http://127.0.0.1:8081/status` is still blocked.
- [ ] **Step 6:** Push the commits and report.
