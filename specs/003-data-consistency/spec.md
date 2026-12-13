# Feature Specification: Daily Data Consistency

**Feature Branch**: `main`

**Created**: 2026-12-13

**Status**: Draft

**Input**: Check local wildlife data and S3 daily, without changing either,
and report findings and failures on the private Status page.

## User Scenarios & Testing

### User Story 1 - Find inconsistent records (Priority: P1)

The operator can identify duplicate annotations, conflicting records, invalid
data, and references to missing originals before they distort the app.

**Independent Test**: Check a fixture containing each issue and a clean
fixture; verify that issues and clean results are distinguishable.

**Acceptance Scenarios**:

1. **Given** identical annotation records, **When** a check runs, **Then**
   it reports their count and representative image identities.
2. **Given** different annotations for the same image, **When** a check runs,
   **Then** it flags them for review without assuming all are erroneous.
3. **Given** malformed or incomplete required records, **When** a check runs,
   **Then** it identifies the affected dataset and reports the failure.
4. **Given** annotations or metadata whose originals are absent locally,
   **When** a check runs, **Then** it reports them separately from duplicates.

### User Story 2 - Compare local and cloud images (Priority: P1)

The operator can see which locally stored images are not published and which
cloud images have no local counterpart.

**Independent Test**: Compare known local and cloud inventories, including
objects present on one side only and an inaccessible cloud account.

**Acceptance Scenarios**:

1. **Given** differing local and cloud inventories, **When** a check runs,
   **Then** it separately reports local-only and cloud-only counts and examples.
2. **Given** the cloud inventory cannot be read, **When** a check runs,
   **Then** it reports an incomplete or failed check, never a clean result.
3. **Given** normal pending uploads or intentionally retained cloud objects,
   **When** discrepancies are shown, **Then** they are not described as
   confirmed data loss.

### User Story 3 - Monitor checks on Status (Priority: P1)

The operator sees the schedule, most recent run, and actionable summary on
the private Status page without opening host logs.

**Independent Test**: Display clean, findings, failed, missing and stale
results, then verify the visitor cannot access Status.

**Acceptance Scenarios**:

1. **Given** a working installation, **When** a day passes, **Then** the check
   runs automatically and reports its completion time and findings.
2. **Given** a failed, interrupted, missing or stale run, **When** Status is
   opened, **Then** it explains that the check is not current or complete.
3. **Given** the existing one-command startup, **When** it is run, **Then** it
   installs and verifies the daily check alongside existing services.

### Edge Cases

- Multiple distinct detections or annotations can legitimately describe one
  image; repeated image identities alone do not prove an error.
- A recorded deletion can explain an absent original or retained cloud object.
- Publishing or image processing may overlap a check; changing data must not be
  silently presented as a reliable completed comparison.
- Keyring, cloud access, missing files, unreadable files, invalid data, and
  partial results must produce explicit non-success states.
- Existing historical discrepancies must remain visible; no baseline silently
  suppresses them.
- Results must not include passwords, tokens, or credential values.

## Requirements

### Functional Requirements

- **FR-001**: The system MUST perform a read-only consistency check daily.
- **FR-002**: The check MUST identify exact duplicate annotations and flag
  potentially conflicting annotations without changing or removing them.
- **FR-003**: The check MUST validate required datasets and report malformed
  records or invalid identities rather than silently treating them as empty.
- **FR-004**: The check MUST report missing local originals referenced by
  current annotation and metadata records, accounting for recorded deletions.
- **FR-005**: The check MUST compare local and cloud image inventories and
  separately count and provide examples of local-only and cloud-only images.
- **FR-006**: The check MUST NOT modify images, labels, cloud objects, or
  existing configuration; its own results and logs may be written locally.
- **FR-007**: The private Status page MUST show schedule, completion time,
  findings, and explicit unavailable, failed, incomplete, or stale states.
- **FR-008**: Cloud access failure or an unstable input MUST NOT be reported
  as a clean complete check.
- **FR-009**: The Linux startup command MUST install, enable, and verify the
  new daily check without disturbing existing services and settings.
- **FR-010**: The visitor app MUST NOT expose the private Status page or
  credentials.
- **FR-011**: The check MUST retain enough examples to locate issues without
  putting a full dataset or secrets in the Status page.

### Key Entities

- **Image identity**: A location and image filename used by local records.
- **Inventory difference**: A relative image path present on only one side.
- **Check result**: A timestamped completeness state with counts and examples.

## Success Criteria

### Measurable Outcomes

- **SC-001**: One daily check is scheduled and the latest run is visible on
  Status, including if it failed or has not yet run.
- **SC-002**: All injected exact duplicates, conflicting annotation identities,
  missing originals, and one-sided inventory entries are counted in fixtures.
- **SC-003**: A cloud access failure or changing input never yields a clean
  complete result.
- **SC-004**: Running the check leaves all input datasets and cloud objects
  unchanged.

## Assumptions

- The existing host and cloud profile remain the source of image inventories.
- A daily run after the existing image-publish schedule is appropriate.
- The check compares image paths, not image contents or historical cloud
  object versions; identical-pixel scanning remains a separate operation.
- Findings prompt human review; no automatic repair or cloud synchronization
  is part of this feature.
