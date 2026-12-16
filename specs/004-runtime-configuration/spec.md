# Feature Specification: Runtime Configuration and Secret Storage

**Feature Branch**: Current branch

**Created**: 2026-12-16

**Status**: Approved

**Input**: Move push-alert defaults into the project, expose notification setup to
authorized visitors, improve tunnel-token storage, and track selected host configuration.

## User Scenarios & Testing

### User Story 1 - Configure notifications (Priority: P1)

The project supplies the owner's current push-alert settings. Admin and visitor
pages show notification setup from the existing ignored topic file.

**Independent Test**: Exercise both page modes and a notification run with the
project configuration.

**Acceptance Scenarios**:

1. **Given** a fresh checkout with configured credentials, **When** alerts run,
   **Then** they use the tracked defaults.
2. **Given** a configured topic, **When** an authorized visitor opens setup,
   **Then** the topic and instructions are visible.

### User Story 2 - Protect tunnel credentials (Priority: P1)

The owner stores the tunnel credential in Secret Service rather than a persistent
plaintext file while retaining reliable startup and recovery after reboot.

**Independent Test**: Start and restart the connector with an unlocked keyring;
test the failure when the keyring is unavailable.

**Acceptance Scenarios**:

1. **Given** the keyring is unlocked, **When** the app starts, **Then** the
   tunnel obtains its credential without a persistent plaintext copy.
2. **Given** the keyring is locked, **When** the tunnel starts, **Then** startup
   reports the problem rather than starting with a missing credential.

### User Story 3 - Track non-secret host configuration (Priority: P2)

The owner tracks the current Hailo and AWS configuration in the home repository.
Existing local configurations and unrelated changes remain intact.

**Independent Test**: Inspect the intended Git changes and validate that the
tracked files contain no secret credentials.

### Edge Cases

- The topic file is missing, malformed, or unreadable.
- The runtime credential disappears after reboot or keyring lock.
- An existing home or project configuration differs from the intended default.
- The visitor application is reachable from local processes without Access login.

## Requirements

### Functional Requirements

- **FR-001**: Use the tracked project push-alert settings for default runs and
  for readiness checks.
- **FR-002**: Display topic setup in both modes while retaining the existing
  ignored plaintext topic file and keeping it out of Git.
- **FR-003**: Retrieve the tunnel token from Secret Service and avoid persistent
  plaintext storage after successful migration and verification.
- **FR-004**: Preserve reliable tunnel startup after reboot and report failures.
- **FR-005**: Track the existing non-secret Hailo and AWS files in the home
  repository without publishing them to a remote.
- **FR-006**: Preserve local data, visitor read-only access, existing access
  controls, and unrelated changes.

### Key Entities

- **Alert configuration**: Non-secret alert species and thresholds.
- **Notification topic**: Existing ignored local file also stored in the keyring.
- **Tunnel credential**: Secret Service item and temporary runtime copy.
- **Host configuration**: Existing Hailo and AWS settings.

## Success Criteria

### Measurable Outcomes

- **SC-001**: Both app modes show the configured notification setup.
- **SC-002**: Alert configuration and readiness checks use the same project file.
- **SC-003**: The tunnel connects without its previous persistent token file.
- **SC-004**: A locked keyring produces a visible startup failure.
- **SC-005**: The two selected host configuration files are tracked without
  committing a token or unrelated change.

## Assumptions

- Cloudflare Access protects remote visitor traffic; localhost access remains local.
- A user keyring must be unlocked before the tunnel can use its credential.
- Home repository commits remain local and are not pushed by this task.
