# Implementation Plan: Linux Startup and Status

**Branch**: `main` | **Date**: 2026-12-13 | **Spec**: [spec.md](spec.md)

## Summary

Provide a single interactive Linux command that checks prerequisites, securely
handles keyring access, installs per-user units for the current checkout, and
starts and verifies the existing systemd and Compose services. Extend the
read-only host snapshot and private Status page with accurate image-publish
state and prevent shared-lock ownership from being mistaken for mail activity.

## Technical Context

- **Language**: system Python 3 on Linux for setup; Python 3.14 and NiceGUI for
  app and host status.
- **Dependencies**: existing systemd user manager, Docker Compose, AWS CLI,
  Secret Service, Hailo runtime, and application environment.
- **Storage**: existing local configuration, keyring, units, logs, images and
  model files. Do not copy or print secret values.
- **Tests**: `unittest` with isolated temporary homes and mocked external
  commands; existing NiceGUI user tests; real configured-host integration.
- **Scope**: one Linux host and its existing app services. Cloud account,
  gateway policy, hardware drivers, and existing data require operator input.
- **Performance**: no rebuild of already-current containers is required merely
  to confirm service availability; status refresh retains the existing interval.

## Constitution Check

- Preserve datasets and user settings; protect existing custom unit files.
- Reuse existing systemd, Compose, keyring, and status mechanisms.
- Test external failure and stale data paths; never return success on a blocker.
- Keep cloud access and image deletion policies unchanged.

## Project Structure

```text
linux/                           # Linux setup entry point and keyring support
linux/systemd/                   # Existing timer and job unit templates
linux/systemd-user/              # Existing model and bridge templates
src/background/service_status.py # Read-only host service snapshot
web/background.py, web/app.py    # Snapshot interpretation and Status page
tests/                           # Setup, status, and lock regression tests
README.md, web/README.md         # Operator-facing setup and status guidance
```

## Design and Review Focus

1. Make startup idempotent and prevent `systemctl enable` or Compose from
   overwriting custom settings or silently starting a public tunnel.
2. Resolve unit paths against the actual checkout; quote systemd arguments and
   reject paths that cannot be represented safely.
3. Check all prerequisites and ask for remediation before reporting failure;
   never place credentials in shell history, arguments, or logs.
4. Require the operator's access-policy confirmation whenever starting a
   stopped tunnel. Never infer gateway protection from connector health.
5. Distinguish stale status, missing timers, a failed publish, no prior run,
   and a publisher currently holding the shared lock.
6. Preserve existing behavior for macOS and the visitor's private-page denial.
7. Verify a real no-op startup and status update on the configured host without
   disturbing its existing image or label changes.
