# Tasks: Daily Data Consistency

**Input**: [spec.md](spec.md) and [plan.md](plan.md)

## Local records and cloud inventory

- [x] T001 [US1] Test duplicate, conflict, invalid-record, missing-original,
  deletion, and concurrent-change cases in `tests/test_data_consistency.py`.
- [x] T002 [US1] Implement local checks and bounded results in
  `src/background/data_consistency.py`, following `data-model.md`'s Image identity.
- [x] T003 [US2] Test cloud-only, local-only, inaccessible cloud, and bounded
  command execution in `tests/test_data_consistency.py`.
- [x] T004 [US2] Implement read-only S3 inventory comparison in
  `src/background/data_consistency.py`, following `data-model.md`'s Inventory path.

## Daily operation and Status

- [x] T005 [US3] Test failure reporting and job-lock behavior in
  `tests/test_data_consistency.py`.
- [x] T006 [US3] Implement atomic result publication and job locking in
  `src/background/data_consistency.py`, following `data-model.md`'s Check result.
- [x] T007 [US3] Test daily unit installation in `tests/test_linux_startup.py`.
- [x] T008 [US3] Add service and timer under `linux/systemd/` and integrate
  them with `linux/start.py`.
- [x] T009 [US3] Test schedule and fresh, stale, missing, malformed, failed,
  and findings states in `tests/test_web_background.py` and `tests/test_web_app.py`.
- [x] T010 [US3] Render check status and findings in
  `src/background/service_status.py`, `web/background.py`, and `web/app.py`.
- [x] T011 [US3] Document operation and limitations in `README.md` and
  `web/README.md`.

## Verification

- [x] T012 Run focused and full tests, verify `linux/systemd/` units, run the
  read-only check, and inspect private and visitor status.
- [x] T013 Review and commit `specs/003-data-consistency/` and feature changes
  while preserving existing label changes.

T001-T004 precede T005-T010. T007-T008 and T009-T010 use the result contract
from T005-T006. Run regression tests before each implementation step.
