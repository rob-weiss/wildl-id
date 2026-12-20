# Interface and notification languages Implementation Plan

> **For agentic workers:** Execute these tasks inline with test-driven
> development. Preserve the approved design and this plan.

**Goal:** Translate the interface and future notifications into British
English, German and Swabian without changing chat or filter behaviour.

**Architecture:** A shared UTF-8 catalogue maps stable keys to translated
messages, plural forms and month names. Validated per-browser language choices
flow explicitly into page construction, callbacks and chart generation; they
never modify process-global locale. Notification events are translated from
structured data and track independent destination outcomes.

**Tech Stack:** Python 3.14, FastAPI, NiceGUI, JSON, pytest/unittest, ntfy.

**Spec:** [Specification](spec.md) and
[approved design](../../docs/superpowers/specs/2026-12-20-internationalisation-design.md).

## Global Constraints

- Work in the existing checkout and branch; preserve unrelated changes.
- Keep chat and filter prompts, examples, grammar and responses in English.
- Preserve date order, punctuation, time format and Berlin time zone.
- Keep visitor mode read-only and existing localhost bindings.
- Never commit, log or print real topic names.
- Keep `LANGUAGE_UI_ENABLED` false until interface translations are complete.
- Migrate the current sender to its private file before disabling notifications.
- Do not delete the old topic or secret until the replacement is verified.
- Do not send test messages to real ntfy topics.
- Run `python3 linux/start.py </dev/null` for runtime changes and report its exit.

## Constitution Check

Pass: preserve data and compatibility; use focused tests and existing Python
dependencies; no forecasting assumptions change. Recheck after implementation.

## Review Focus

1. Concurrent browsers and background callbacks never share a mutable locale.
2. Restart and partial send never mark unsent destinations as successful.
3. Missing topics and malformed catalogue entries fail visibly, not silently.
4. Historical notifications, attachments and existing label identifiers survive.
5. Visitor access, chart caches and reloads do not leak another user's language.

## Project Structure

- `src/` holds shared catalogue lookup and formatting usable by web and alerts.
- `web/` holds session language selection and translated page construction.
- `src/labelling/` holds the review UI, species display and date formatting.
- `src/alerting/` holds alert rendering, topic loading and delivery state.
- `config/` contains the tracked catalogue and ignored private topic files.
- `web/Dockerfile` and `compose.yaml` include required catalogue and topic files.
- Existing `tests/test_*.py` cover affected modules; add focused tests only.

## Tasks

### Task 1: Migrate topic lookup and pause delivery

**Files:** `src/alerting/push_alerts.py`, `tests/test_push_alerts.py`,
`config/push-alerts.json`, related setup documentation.

- [ ] Add failing tests for file-based single-topic reads, missing and malformed
  files, and a disabled configuration that sends no alerts or summaries.
- [ ] Implement file lookup without Secret Service fallback; preserve the
  existing topic and the current alert behaviour when enabled.
- [ ] Add and test an explicit disable switch for both alert paths. Disable
  delivery during the migration without deleting the old topic.
- [ ] Run focused alert tests and activate with the documented start script.
  Verify disabled status and report any nonzero startup status.

### Task 2: Shared catalogue and browser language

**Files:** shared translation module under `src/`, translation catalogue under
`config/`, `web/app.py`, `web/Dockerfile`, `compose.yaml`, focused tests.

- [ ] Test explicit locale lookup, fallback, named placeholders, singular and
  plural messages, malformed catalogue entries and independent users.
- [ ] Implement catalogue validation and lookups without process-global
  mutable state; ship the catalogue in both deployment modes.
- [ ] Add a validated browser language cookie and selector. Store only an
  allowlisted language value; preserve local paths safely on reload.
- [ ] Test page navigation, persistence and concurrent language isolation.
- [ ] Keep the selector gated; Task 3 enables it after translations are complete.

### Task 3: Translate interface and format dates

**Files:** `web/app.py`, `web/gallery.py`, `web/predictions.py`,
`web/visualisations.py`, `web/camera_map.py`, `web/ballistics.py`,
`web/connection_recovery.py`, `src/labelling/review_app.py`,
`src/labelling/label_data.py`, and existing relevant tests.

- [ ] Inventory all user-visible strings, dynamic and accessibility text,
  species labels, JS strings, chart titles, tooltips and controls.
- [ ] Add English, German and Swabian catalogue entries and focused tests.
  Keep the chat and filter UI and behaviour in English.
- [ ] Translate UI using the browser's locale explicitly in callbacks and
  background work. Keep internal identifiers unchanged.
- [ ] Translate month abbreviations while preserving each existing date layout.
- [ ] Scope generated charts and cached output by language where needed;
  test simultaneous clients and refreshes.
- [ ] Enable the selector only after the translated interface is verified.
- [ ] Run the related gallery, review, chart, map, ballistics and web tests.

### Task 4: Localised notification delivery

**Files:** `src/alerting/push_alerts.py`, `src/alerting/notification_log.py`,
`web/app.py`, `tests/test_push_alerts.py`, `tests/test_notification_log.py`,
`tests/test_web_app.py`, `compose.yaml`, documentation.

- [ ] Add failing tests using fake topics and publisher for three languages,
  attachments, daily summaries, partial failure, retries and restart.
- [ ] Persist delivery outcomes separately for each event and topic; never
  intentionally resend an acknowledged destination. Explicitly document
  uncertainty when ntfy accepts a send but acknowledgement is lost.
- [ ] Store one logical feed entry per event and preserve historical CSV
  compatibility and attachment lookup. Test counts and no duplicates.
- [ ] Show the current language's topic in subscription guidance; use three
  private file mounts and preserve visitor restrictions.
- [ ] Generate independent random topic names into mode-0600 ignored files
  without printing them. Never use derived suffixes of a shared secret.
- [ ] Run focused tests with fake publishers. Verify new configuration,
  re-enable delivery and retire the old topic only after verification.

### Task 5: End-to-end verification and handoff

**Files:** existing tests and directly related documentation.

- [ ] Check catalogue coverage and placeholder consistency.
- [ ] Run focused tests and build checks; run broader tests where needed.
- [ ] Run `python3 linux/start.py </dev/null`; inspect both health endpoints
  and exercise each language in private and visitor modes.
- [ ] Verify chat and filters remain English, visitor restrictions hold,
  notifications are enabled only after setup, and history still renders.
- [ ] Commit only verified changes with the required trailer; inspect outgoing
  commits, push if safe, and verify upstream. Report all blockers.

## Deployment and rollback

Keep the old topic and private file until new topics, delivery state and both
app modes have been verified. A failed migration leaves sending disabled and
reports the issue; never fall back silently to the old topic. Restore the
previous release and its existing topic file if rollback is required.
