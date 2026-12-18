# Feature Specification: Weather-led wildlife activity

**Feature Branch**: Existing branch (no new branch)
**Created**: 2026-12-18
**Status**: Approved direction; implementation authorized
**Input**: Replace the unreliable history-led predictor with an encounter forecast
that learns weather, moon, season and optional recent activity, running locally
on Raspberry Pi with AI HAT+ 2 acceleration only if suitable.

## User Scenarios & Testing

### User Story 1 - Predict promising conditions (Priority: P1)

An owner sees the next 24 hours of species-specific encounter chances at each
camera, including after quiet periods.

**Why this priority**: Recent silence must not veto promising conditions.
**Independent Test**: Forecast with no recent species detections and obtain
finite probabilities from environmental inputs.

**Acceptance Scenarios**:
1. Given a fitted environmental model and no recent records, forecasting still
   returns all configured species and 24 future hourly starting times.
2. Given missing recent observation coverage, no artificial zero activity is
   substituted; the environmental prediction remains available.
3. Given unavailable weather, an explicit calendar-only fallback and warning
   appear instead of a success-shaped weather prediction.

### User Story 2 - Assess reliability (Priority: P2)

The owner can inspect chronological evaluation, competing models and assumptions.

**Independent Test**: Train on fixture data and inspect selection and test metrics.
**Acceptance Scenarios**:
1. Model selection uses development periods only; the final test period never
   controls model selection or deployment.
2. Multiple photos from a grouped visit produce one encounter start.
3. Known offline periods and long unknown gaps are not treated as verified
   observed absences. Assumed coverage remains explicitly provisional.

### User Story 3 - Run locally (Priority: P2)

Both existing web modes serve the same forecasts on the Raspberry Pi.

**Independent Test**: Check forecast parity, runtime cost and both health endpoints.
**Acceptance Scenarios**:
1. Forecast inference does not require cloud inference or accelerator access.
2. No image, label or private record is sent to a weather service.
3. The visitor retains read-only data access.

### Edge Cases

- New or quiet camera; rare species; unavailable recent history.
- Explicit offline intervals, incomplete uploads and unknown historical coverage.
- Missing weather, missing optional weather variables, corrupt checkpoints.
- DST transitions and forecast precipitation interval boundaries.

## Requirements

### Functional Requirements

- **FR-001**: Forecast the chance of at least one grouped visit in a three-hour
  window, for 24 hourly starting times, with clearly labelled overlapping windows.
- **FR-002**: Environmental predictions must not depend on seven recent days
  containing a detection.
- **FR-003**: Learn optional recent activity influence; compare it against an
  environmental-only predictor and use it only when development evaluation wins.
- **FR-004**: Consider temperature, humidity, rain, wind, pressure, cloud, solar,
  seasonal and lunar inputs, plus available weather changes.
- **FR-005**: Record historical weather lead-time and coverage assumptions;
  never use future observations as forecast inputs.
- **FR-006**: Compare a smooth statistical challenger and boosted trees against
  seasonal and recent-history baselines using chronological evaluation.
- **FR-007**: Record probability calibration metrics, top-window encounter lift
  and final untouched test results; do not claim guaranteed reliability.
- **FR-008**: Replace historical-photo-peak percentages with encounter
  probabilities and comparable camera rankings.
- **FR-009**: Validate checkpoint dimensions, finite parameters and probabilities.
- **FR-010**: Preserve legacy checkpoint compatibility and both web modes.
- **FR-011**: Persist trained artifacts locally without committing generated data.

### Key Entities

- **Encounter**: Existing site/species visit grouping with capture-time start.
- **Coverage interval**: Site, UTC start/end, active or offline status.
- **Forecast**: Species, location, three-hour window, probability, method and warnings.
- **Evaluation**: Chronological folds, selected model and reserved test results.

## Success Criteria

### Measurable Outcomes

- **SC-001**: Quiet-camera tests return 168 finite probabilities in [0, 1].
- **SC-002**: No test outcome participates in selection; fixtures verify boundaries.
- **SC-003**: Local inference for all eight cameras completes within five seconds
  with cached weather on the target Pi.
- **SC-004**: Both existing application health endpoints respond after activation.
- **SC-005**: Each trained species reports baseline and model probability scores,
  rather than asserting that every model improves.

## Assumptions

- The previous review's proposed direction is approved by the implementation request.
- Capture times retain the existing fixed UTC+01:00 interpretation where offset-free.
- Historical operation logs are absent. Short inter-capture spans may be used
  under an explicit assumed-coverage policy; longer gaps are excluded. Explicit
  operation intervals supersede that policy.
- CPU inference is appropriate for small tabular models. Hailo acceleration
  requires a supported compiled neural network and is not a tree-model backend.
- The scope does not include changing image classification, collecting new
  hardware telemetry, or guaranteeing ecological activity beyond camera detections.
