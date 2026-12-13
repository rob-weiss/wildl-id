# Tasks: Linux Startup and Status

**Input**: [spec.md](spec.md), [plan.md](plan.md), and
[startup contract](contracts/startup.md).

## Phase 1: Setup

- [x] T001 Confirm existing unit, Compose, keyring, and status behavior in `linux/`, `compose.yaml`, and `web/background.py`.

## Phase 2: Foundational

- [x] T002 Add isolated setup and status test fixtures in `tests/test_linux_startup.py` and `tests/test_web_background.py`.

## Phase 3: User Story 1 - Start after reboot

**Independent test**: Run setup twice against a configured fake host; all
required services start without changing existing data or settings.

- [x] T003 [US1] Test current-checkout unit installation, conflict handling, timer startup, and Compose service selection in `tests/test_linux_startup.py`.
- [x] T004 [US1] Implement idempotent unit installation and service startup in `linux/start.py`.
- [x] T005 [US1] Test safe keyring unlock and locked or unavailable keyring failures in `tests/test_linux_startup.py`.
- [x] T006 [US1] Add secure interactive keyring support in `linux/start.py`.
- [x] T007 [US1] Test explicit access confirmation before starting a stopped tunnel in `tests/test_linux_startup.py`.
- [x] T008 [US1] Enforce tunnel confirmation and report startup failures in `linux/start.py`.

## Phase 4: User Story 2 - Set up another Linux host

**Independent test**: Simulate an incomplete host and verify explicit guidance,
secure prompts, custom-file preservation, and nonzero exit on unresolved
requirements.

- [x] T009 [US2] Test missing tools, configuration, credentials, data, model, and permission failures in `tests/test_linux_startup.py`.
- [x] T010 [US2] Add prerequisite checks, secure prompts, and actionable remediation in `linux/start.py`.
- [x] T011 [US2] Document one-command setup, external prerequisites, and recovery in `README.md` and `web/README.md`.

## Phase 5: User Story 3 - Understand service health

**Independent test**: Simulate fresh, stale, failed, missing and running
publisher states and inspect the private Status page.

- [x] T012 [P] [US3] Test publisher schedule, last result, missing units, and shared-lock ownership in `tests/test_web_background.py`.
- [x] T013 [US3] Extend the read-only status snapshot in `src/background/service_status.py`.
- [x] T014 [US3] Interpret publisher state and distinguish lock ownership in `web/background.py`.
- [x] T015 [US3] Test and render publisher state and accurate mail status in `tests/test_web_app.py` and `web/app.py`.
- [x] T016 [US3] Update status and host publisher guidance in `web/README.md`.

## Phase 6: Verification

- [x] T017 Run focused tests and systemd validation for `linux/start.py`, `src/background/service_status.py`, and `web/app.py`.
- [x] T018 Exercise the startup command and private/visitor Status behavior on the configured Linux host using `specs/002-linux-startup-status/quickstart.md`.
- [x] T019 Review and commit only feature changes, preserving generated label changes in `labels/`.

## Dependencies and Execution

- T003-T008 implement the configured-host startup path.
- T009-T011 extend that path for another Linux machine.
- T012-T016 are independent of T003-T011 and use the existing snapshot.
- T017-T019 follow all implementation tasks.
- TDD applies: write and run each relevant failing test before production code.
- The operator requested all three stories; none is deferred.
