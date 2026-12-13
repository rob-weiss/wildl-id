# Feature Specification: Linux Startup and Status

**Feature Branch**: `main`

**Created**: 2026-12-13

**Status**: Draft

**Input**: Provide one Linux command to set up and start all app services,
report missing prerequisites interactively, and improve the status page to show
the daily image publisher accurately.

## User Scenarios & Testing

### User Story 1 - Start the app after reboot (Priority: P1)

An operator runs one command to make configured services available, including
the private and visitor apps, visitor tunnel, model bridge, mail timer, status
publisher, and daily image publisher.

**Independent Test**: Run the command on a configured installation, including
when services already run, and verify all requested services are active.

**Acceptance Scenarios**:

1. **Given** a configured Linux installation, **When** the operator runs the
   command after a reboot, **Then** required services are installed or updated,
   enabled, and started, and failures are clearly reported.
2. **Given** running services, **When** the command is repeated, **Then** it
   does not discard configuration, credentials, data, or unrelated services.
3. **Given** an unavailable or locked keyring, **When** startup needs secrets,
   **Then** it guides the operator through a secure unlock or setup and does
   not report full success while credentials remain unavailable.

### User Story 2 - Set up another Linux machine (Priority: P1)

An operator uses the same command on another Linux machine to discover and
address missing software, credentials, configuration, and hardware.

**Independent Test**: Run setup against an isolated, incomplete installation
and check that each missing requirement is identified with a safe recovery path.

**Acceptance Scenarios**:

1. **Given** missing prerequisites, **When** the operator runs setup, **Then**
   it prompts or provides specific instructions, checks the result, and clearly
   identifies anything still blocking startup.
2. **Given** a configured visitor tunnel, **When** setup would start a stopped
   connector, **Then** the operator confirms the access gateway is configured
   and tested before the connector is started.
3. **Given** an existing custom configuration or unit, **When** setup detects
   a conflict, **Then** it does not overwrite that file without approval.

### User Story 3 - Understand service health (Priority: P1)

An operator uses the private status page to see the image publisher's schedule
and last result and to distinguish publishing from mail processing.

**Independent Test**: Display fresh, stale, failed, running, and missing service
snapshots and verify the page reports each accurately.

**Acceptance Scenarios**:

1. **Given** the image-publish timer and service, **When** the operator opens
   Status, **Then** the page shows its scheduling state, next run, and last
   execution result.
2. **Given** the image publisher holds the shared image-job lock, **When** the
   operator opens Status, **Then** it does not claim that mail is processing.
3. **Given** a missing, stale, malformed, or unavailable host snapshot,
   **When** the operator opens Status, **Then** it reports unavailability.

### Edge Cases

- Missing or incompatible Hailo hardware or model software blocks model service
  readiness with actionable instructions.
- Missing credentials or denied permissions must not be presented as success.
- A failed or interrupted sync must retain S3 objects and surface the result.
- Paused automatic mail processing remains paused after startup.
- Checkout paths can differ from the original machine.
- Cloud accounts, service permissions, access policies, and secrets are never
  silently created, replaced, printed, or committed.
- A missing dataset or models cannot be recreated from source code; the operator
  is told what must be restored.

## Requirements

### Functional Requirements

- **FR-001**: One command MUST set up, enable, and start the required Linux
  services when prerequisites are satisfied.
- **FR-002**: The command MUST be safe to rerun and preserve existing data,
  secrets, unrelated services, and custom settings.
- **FR-003**: The command MUST identify missing prerequisites and prompt or
  guide the operator through remediation, reporting unresolved blockers.
- **FR-004**: The command MUST require confirmation before starting a stopped
  visitor tunnel and MUST explain the Cloudflare Access prerequisite.
- **FR-005**: The command MUST securely handle secrets and never include their
  values in logs, command arguments, or repository files.
- **FR-006**: Setup MUST work from a checkout outside the original home path.
- **FR-007**: Status MUST show the image-publish scheduler, next execution,
  current or last execution result, and stale or missing host data.
- **FR-008**: Status MUST distinguish the shared lock's image publisher from
  the mail job and preserve existing mail and notification controls.
- **FR-009**: Status MUST remain unavailable to visitor mode and MUST NOT
  expose host control sockets or credential values to web containers.
- **FR-010**: Setup MUST leave manual cloud account creation, access-policy
  configuration, and hardware-specific driver installation under operator
  control and identify them when required.

### Key Entities

- **Service**: A required application component with installation, runtime,
  and failure state.
- **Host status**: A timestamped, non-secret snapshot of host services.
- **Prerequisite**: Software, hardware, configuration, data, or credentials
  needed by one or more services.

## Success Criteria

### Measurable Outcomes

- **SC-001**: On a configured Linux installation, one command starts all seven
  app component groups and returns a nonzero result if any required group fails.
- **SC-002**: Repeating the command preserves existing files and secrets and
  leaves all required services available.
- **SC-003**: The status page displays the image-publisher schedule and last
  result, and never reports a publisher lock as a running mail job.
- **SC-004**: Missing setup requirements are identified without exposing secret
  values; stale status is not shown as current.

## Assumptions

- The application runs on Linux with a systemd user session; macOS is not a
  target for this command.
- The operator supplies required access credentials and existing wildlife data.
- A visitor tunnel is started only after the access gateway is confirmed.
