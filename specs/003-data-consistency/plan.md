# Implementation Plan: Daily Data Consistency

**Branch**: `main` | **Spec**: [spec.md](spec.md)

## Summary

Add a read-only host check with a bounded JSON result, daily user timer, and
private Status display. Compare canonical local records and image paths with
the current S3 inventory; preserve intentional cloud-only objects.

## Technical Context

- Python 3.14, existing AWS CLI, systemd user services, and NiceGUI.
- Use the existing image job lock and atomic JSON state helper.
- Test isolated fixture directories, AWS command failures, systemd units,
  Status rendering, and an actual read-only host run.
- Do not alter source datasets, cloud objects, secrets, or pause settings.

## Constitution Check

Preserve all input data and current user changes; use existing host and web
service patterns; test failures and concurrency; add no dependencies.

## Project Structure

- `src/background/data_consistency.py`: check inputs, compare inventory, and
  write timestamped results.
- `linux/systemd/`: daily check service and timer.
- `linux/start.py`: install and verify the timer.
- `src/background/service_status.py`, `web/background.py`, `web/app.py`:
  report schedule, execution, findings, and invalid or stale states.
- `tests/`: focused data, scheduler, and Status tests.

## Design and Review Focus

1. Use existing normalized image identities for CSV comparisons. Distinguish exact
   duplicates from differing annotations; do not assume repeated keys are
   automatically incorrect.
2. Compare relative paths under `images/` and `images/` in S3. Treat each
   direction as a discrepancy, not an instruction to delete or upload.
3. Keep the existing shared image-job lock during the check. Limit cloud
   command runtime and report lock contention as failure so systemd can retry.
4. Validate required file schemas and identity values. Check file snapshots
   for modification during the scan; incomplete work must not appear clean.
5. Atomically store bounded examples and counts, including failed attempts.
   Surface missing, malformed, stale, and failed results without secrets.
6. Preserve private/visitor access boundaries and existing pause behavior.

## Validation

Run focused fixtures and the relevant existing tests, verify installed units,
execute one real read-only check, inspect Status and both app health checks,
then verify the entire test suite and commit only feature files.
