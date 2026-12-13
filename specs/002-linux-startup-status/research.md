# Research: Linux Startup and Status

## Reuse service managers

**Decision**: Use the existing systemd user units and Docker Compose services.
**Rationale**: Both already provide restart, scheduling, and host isolation.
**Alternative**: A new supervisor duplicates scheduling and failure handling.

## Secret Service

**Decision**: Use the existing Secret Service items and the established
encrypted login-keyring unlock approach. Prompt without echo and do not pass
secret values in command arguments.
**Rationale**: Host services already share the login keyring; unencrypted
session unlock or a second keyring daemon would weaken safety.
**Alternative**: Store plain credentials or start another daemon; both are
rejected.

## Status transport

**Decision**: Extend the existing timestamped, read-only host snapshot.
**Rationale**: The web container does not require the systemd or Docker socket.
**Alternative**: Give the web container host-service control; rejected.

## External setup

**Decision**: Detect missing dependencies and guide the operator instead of
silently installing drivers, creating cloud resources, or asserting remote access
policies are safe.
**Rationale**: These actions are host- and account-specific and can affect
security or existing services.
