# Tasks: Weather-led wildlife activity

**Input**: [plan.md](plan.md), [spec.md](spec.md), [data-model.md](data-model.md).

## Phase 1: Setup
- [x] T001 Resolve approved specification and inline plan in specs/005-weather-led-activity/.

## Phase 2: Foundation
- [ ] T002 Write and run failing coverage, tree and feature tests in tests/test_activity_forecast.py.
- [ ] T003 Implement src/forecasting/activity.py using Coverage interval.status/start/end and Model parameters from data-model.md.
- [ ] T004 Extend src/forecasting/weather.py with archived/live environmental inputs and explicit failures.

## Phase 3: US1 - Promising conditions
Goal: All cameras can receive environmental probabilities without recent captures.
Independent test: Quiet history and weather outage return valid, explicitly labelled forecasts.
- [ ] T005 [US1] Test schema 3 quiet-camera and weather-outage dispatch in tests/test_activity_forecast.py.
- [ ] T006 [US1] Implement probability dispatch and charts in web/predictions.py using Prediction frame and rolling-window constraints from data-model.md.

## Phase 4: US2 - Reliability
Goal: Train encounter models and report honest chronological comparison.
Independent test: Reserved outcomes cannot affect selection; grouped visits define targets.
- [ ] T007 [US2] Add split, target and round-trip tests in tests/test_activity_forecast.py.
- [ ] T008 [US2] Implement src/forecasting/train_activity.py with JSON model export and chronological selection.
- [ ] T009 [US2] Train and inspect local models/activity_forecast/encounter/metadata.json and evaluation.

## Phase 5: US3 - Raspberry Pi
Goal: Both existing services serve CPU forecasts without extra dependencies.
Independent test: Both health endpoints respond and cached eight-site forecasts take under five seconds.
- [ ] T010 [US3] Update web/Dockerfile and .dockerignore for src/forecasting/activity.py.
- [ ] T011 [US3] Update web/README.md with training, coverage, probabilities and Hailo limits.
- [ ] T012 [US3] Run focused tests and linux/start.py, then verify both web modes.

## Final Phase
- [ ] T013 Review changes and run integration tests in tests/.
- [ ] T014 Commit only verified feature paths; leave generated models untracked.

## Dependencies & Execution Order

T001 -> T002 -> T003/T004 -> T005/T006 and T007/T008 -> T009 ->
T010/T011 -> T012 -> T013 -> T014. Execute inline; no delegated implementation.

## Parallel Opportunities

US1 chart tests and US2 split tests touch the same test file, so stay sequential.
US3 documentation and packaging are independent after the shared runtime exists.

## Implementation Strategy

Use red/green tests per coherent component; preserve legacy schema behavior.
Activate only after training and integration checks succeed.
