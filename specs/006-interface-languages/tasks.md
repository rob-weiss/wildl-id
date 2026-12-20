# Tasks: Interface and notification languages

**Input**: [Specification](spec.md), [plan](plan.md), [data model](data-model.md),
[contracts](contracts/interface.md) and [research](research.md).

## Phase 1: Setup

- [x] T001 Confirm clean baseline and targeted test commands in `tests/test_push_alerts.py` and `tests/test_web_app.py`.
- [x] T002 Record and preserve the existing topic file and notification settings without revealing their contents in `config/push-alerts.json`.

## Phase 2: Foundational

- [x] T003 Add failing tests for file-based single-topic reads and disabled alert delivery in `tests/test_push_alerts.py`.
- [x] T004 Switch current topic lookup to the existing private file and add an explicit notification disable switch in `src/alerting/push_alerts.py`.
- [x] T005 Disable notifications during migration in `config/push-alerts.json`, then verify startup with `linux/start.py`.
- [x] T006 Add catalogue validation and fallback tests in `tests/test_i18n.py` for Catalogue entry constraints in `data-model.md`.
- [x] T007 Implement shared catalogue lookup and placeholder validation in `src/i18n.py` and `config/translations.json`.
- [x] T008 Package the shared catalogue and module in `web/Dockerfile` and `compose.yaml`.

## Phase 3: User Story 1 - Select an interface language

**Goal**: Render the interface in each browser's selected language.

**Independent test**: Two browsers select different languages in both app modes,
reload and navigate; each retains the right interface language and date layout.

- [x] T009 [US1] Test language persistence, independent clients and invalid language handling in `tests/test_web_app.py`.
- [x] T010 [US1] Complete per-browser allowlisted Language handling from `data-model.md` and enable the selector in `web/app.py` after translations are complete.
- [x] T011 [US1] Test translated month abbreviations with unchanged date layouts in `tests/test_label_data.py`.
- [x] T012 [US1] Add locale-aware month names without changing stored timestamps in `src/labelling/label_data.py`.
- [x] T013 [US1] Translate navigation, home, status and accessibility text in `web/app.py` and `config/translations.json`.
- [x] T014 [US1] Translate gallery display and review controls while retaining English filters in `web/gallery.py` and `src/labelling/review_app.py`.
- [x] T015 [US1] Translate predictions and visualisation UI and chart text in `web/predictions.py` and `web/visualisations.py`.
- [x] T016 [US1] Translate map, ballistics and connection UI in `web/camera_map.py`, `web/camera_map_labels.js`, `web/ballistics.py` and `web/connection_recovery.py`.
- [x] T017 [US1] Test callbacks, charts, accessibility labels and visitor restrictions in existing `tests/test_web_*.py`, `tests/test_gallery.py`, `tests/test_camera_map.py` and `tests/test_ballistics.py`.

## Phase 4: User Story 2 - Receive translated notifications

**Goal**: Deliver each event in the three languages without hiding failures.

**Independent test**: Fake publishers receive translated sightings and daily
summaries; injected partial failures retry only unconfirmed destinations.

- [x] T018 [US2] Add tests for three destinations, partial failures and restarts in `tests/test_push_alerts.py`.
- [x] T019 [US2] Implement topic-file validation for Topic constraints in `data-model.md` in `src/alerting/push_alerts.py`.
- [x] T020 [US2] Implement per-destination Notification event state from `data-model.md` and translated sends in `src/alerting/push_alerts.py`.
- [x] T021 [US2] Test one feed entry, attachment preservation and old history in `tests/test_notification_log.py`.
- [x] T022 [US2] Implement event-aware notification history without breaking existing CSV rows in `src/alerting/notification_log.py`.
- [x] T023 [US2] Expose only the chosen language's topic in subscription guidance in `web/app.py` and mount private topic files in `compose.yaml`.
- [x] T024 [US2] Create three independent random private topic files, verify the migration and retire the old topic under `config/`. The unused old file remains for rollback.
- [x] T025 [US2] Re-enable delivery after verification in `config/push-alerts.json`; update setup instructions in `README.md` and `web/README.md`.

## Phase 5: User Story 3 - Maintain translations

**Goal**: Allow a native speaker to maintain all wording in one catalogue.

**Independent test**: Change an isolated catalogue and verify corresponding UI
and notification text, fallback, plural forms and placeholder validation.

- [x] T026 [US3] Test catalogue editing, German fallback and placeholder mismatch in `tests/test_i18n.py`.
- [x] T027 [US3] Complete and validate GUI and notification translations in `config/translations.json`, using intentional German fallback for Swabian entries pending review.
- [x] T028 [US3] Document catalogue editing and Swabian review in `web/README.md`.

## Final Phase: Verification

- [x] T029 Run focused tests and address regressions in `tests/`.
- [x] T030 Run `python3 linux/start.py </dev/null` and verify both modes against `quickstart.md`.
- [ ] T031 Review, commit and push only verified feature files, including `specs/006-interface-languages/`.

## Dependencies and execution order

- Phase 1 precedes Phase 2. T003–T005 must complete before notification
  migration; T006–T008 precede both language user stories.
- User stories 1 and 2 can be tested independently after the foundation, but
  share the catalogue and `web/app.py`; coordinate edits rather than concurrent
  writes. User story 3 follows the catalogue and message inventory.
- Translation tests for independent modules may be developed in parallel once
  catalogue interfaces are fixed. Notification delivery tests are independent
  of chart work.
- The smallest useful increment is User Story 1, but notifications remain
  intentionally disabled until User Story 2 is verified.
