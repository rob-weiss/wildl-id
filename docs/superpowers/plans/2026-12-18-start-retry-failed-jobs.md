# Retry failed jobs during startup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `linux/start.py` retry previously failed jobs, wait with visible progress, and report fresh status.

**Architecture:** After app health checks, inspect the four managed one-shot services. Retry only failed inactive services, wait for the shared job lock and each retry, refresh service status, then report current results.

**Tech Stack:** Python 3.14, systemd user services, `unittest`.

**Spec:** [docs/superpowers/specs/2026-12-18-start-retry-failed-jobs-design.md](../specs/2026-12-18-start-retry-failed-jobs-design.md)

## Global Constraints

- Retry only mail, labelling, image-publishing, and data-consistency services that failed before retry begins.
- Do not interrupt active jobs or change schedules.
- Preserve the shared image-job lock and run retries sequentially.
- Keep current startup prerequisites, health checks, and status exit-code behavior.
- Add no dependencies.

## Review Focus

- A healthy or never-run service must not be reset or started; test that only failed services retry.
- An active service must not be restarted; test active-state handling.
- A busy shared lock must not cause immediate retry failure; test lock waiting and progress output.
- A start-limit failure must be cleared before retry; test reset-before-start order.
- A retry that still fails must remain visible in the final report; test status refresh and failure reporting.

---

### Task 1: Retry failed services during startup

**Files:**
- Modify: `linux/start.py`
- Test: `tests/test_linux_startup.py`
- Modify: `README.md`
- Modify: `docs/superpowers/specs/2026-12-18-start-retry-failed-jobs-design.md`

**Interfaces:**
- Consumes: systemd service state, `src.background.job_control.running_pid`, and existing status reporting.
- Produces: `retry_failed_jobs(root: Path) -> list[str]`, returning status keys whose retries could not start or complete successfully.

- [x] **Step 1: Add failing startup retry tests**

Add focused tests to `tests/test_linux_startup.py` that assert:
- failed units are reset and started sequentially; healthy and active units are untouched;
- a held shared lock delays retries and prints progress with the waiting job and elapsed time;
- a retry prints its outcome, and failed retries are included in startup problems;
- service status is refreshed after retries and before `report_status`.

- [x] **Step 2: Run the targeted tests and confirm they fail**

Run: `uv run --locked --python 3.14 python -m unittest discover -s tests -p test_linux_startup.py`
Expected: new retry tests fail because startup has no failed-job retry flow.

- [x] **Step 3: Implement retry and progress reporting in `linux/start.py`**

Define the four managed unit-to-status-key mappings. Inspect `ActiveState` and
`Result`; skip active and nonfailed units. For each failed unit, wait until
`running_pid()` reports no holder, printing a progress line every 30 seconds.
Run `systemctl --user reset-failed` before `systemctl --user start`. Wait for
the start command to finish, print periodic elapsed-time progress every 30
seconds, and continue through all failed units if one retry fails. Refresh
`wildl-id-service-status.service` after retries, merge retry-launch errors with
the status report, and update the Linux startup documentation with retry and
progress behavior.

- [x] **Step 4: Re-run the targeted tests**

Run: `uv run --locked --python 3.14 python -m unittest discover -s tests -p test_linux_startup.py`
Expected: all startup tests pass.

- [x] **Step 5: Run the startup integration check**

Run: `python3 linux/start.py </dev/null`
Expected: app health checks pass; any pre-existing failed jobs retry with
progress output; final status reflects the latest attempts. Preserve existing
user changes in label and prediction data.

- [x] **Step 6: Commit only implementation files**

Inspect the staged diff, stage only `linux/start.py`,
`tests/test_linux_startup.py`, `README.md`, and the two design/plan documents,
then commit with a Conventional Commit message and the required Copilot
co-author trailer. Do not stage pre-existing data-file changes.
