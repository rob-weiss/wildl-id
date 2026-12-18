# Weather-led Activity Implementation Plan

> Execute inline with Superpowers executing-plans and test-driven-development.

**Goal:** Serve local, weather-led encounter probabilities after quiet periods.
**Architecture:** Reuse visit grouping and astronomy. Train environmental-only,
environment-plus-history, and calendar fallback candidates with chronological
selection; export small, validated JSON models for NumPy-only CPU inference.
**Tech Stack:** Python 3.14, existing NumPy/pandas/scikit-learn, NiceGUI.
**Spec:** [spec.md](spec.md)

## Technical Context

- Platform: Raspberry Pi, aarch64, Hailo device present.
- Scope: eight locations, seven species, about 21,000 labelled images.
- Storage: ignored model JSON and weather cache; existing CSV labels unchanged.
- Performance: all-site cached inference under five seconds.
- No new runtime dependencies, accelerator compilation, branches or worktrees.

## Constitution Check

Preserve labels and changes; explicitly identify assumed coverage; use focused
tests; hand Spec Kit tasks to Superpowers. All gates pass.

## Global Constraints

- Three-hour windows, 24 hourly start times, seven configured species.
- Unknown gaps must not be reported as verified absences.
- No recent-record gate; missing history uses environmental-only inference.
- Reserved test outcomes never select models.
- Both web modes remain read-only for forecasts.

## Project Structure

- `src/forecasting/activity.py`: coverage, common features, JSON inference.
- `src/forecasting/train_activity.py`: visit targets, model comparison, evaluation.
- `src/forecasting/weather.py`: extended archived/live weather, shared parsing.
- `web/predictions.py`: schema dispatch, probability charts and rankings.
- Existing tests plus `tests/test_activity_forecast.py`.
- Existing Docker allowlist and directly related web documentation.

## Review Focus

- No captures versus known downtime: separate missing and zero history.
- Rare species and unseen sites: finite fallback, explicit support status.
- Forecast and observation timestamps: no future history or target overlap.
- Corrupt serialized trees: bounded traversal, valid nodes and finite parameters.
- Weather outage: calendar fallback, visible warning and no network per species.

## Tasks

### 1. Shared data and inference
- [x] Write failing tests for coverage overrides, visit targets, quiet history,
  tree round-trip, corrupt trees and live weather window alignment.
- [x] Run `python -m unittest tests.test_activity_forecast`.
- [x] Implement coverage masks, common features and validated JSON inference.
- [x] Re-run focused tests.

### 2. Training and honest evaluation
- [x] Test chronological splits, selection independence, baseline metrics and
  environmental fallback after absent history.
- [x] Implement CLI, disk weather cache, boosted trees and smooth logistic
  challenger; select on rolling development folds, report a reserved test.
- [x] Train locally with one CPU thread and inspect measured results.

### 3. Web integration and activation
- [x] Test probability charts, quiet cameras, weather failure, location ranking
  and preserved legacy checkpoint behavior.
- [x] Update schema dispatch, default checkpoint preference, shared observation cache
  and chart/summary copy. Update Docker packaging and documentation.
- [x] Run focused tests and complete suite if integration warrants escalation.
- [x] Run `python3 linux/start.py </dev/null`; verify both applications and
  actual probability forecasting, then measure cached eight-site inference.
- [x] Inspect and commit only feature changes. Do not push.
