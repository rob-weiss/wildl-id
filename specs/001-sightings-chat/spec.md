# Feature Specification: Sightings Chat

**Feature Branch**: existing branch

**Created**: 2026-12-12

**Status**: Draft

**Input**: Add a read-only sightings chat, shared by administrator and visitor
sites, using validated searches over label data and the local model.

## Clarifications

### Session 2026-12-12

- Q: How should the first version handle model interpretations that omit
  unsupported conditions? → A: Limit questions to validated patterns and
  reject unsupported wording.

## User Scenarios & Testing

### User Story 1 - Ask about sightings (Priority: P1)

A user asks a natural-language question about wildlife observations and gets
an answer based on matching label data.

**Independent Test**: Ask when a known species was last observed and compare
the answer and displayed supporting facts with a known dataset.

**Acceptance Scenarios**:

1. **Given** a known species with dated observations, **When** a user asks for
   its latest sighting, **Then** the answer shows the correct date and
   supporting facts.
2. **Given** a supported question about a species, period or location,
   **When** a user requests a count, **Then** the answer identifies the unit
   counted and the verified result.
3. **Given** an ambiguous or unsupported question, **When** it is submitted,
   **Then** the user receives a clarification or limitation, not invented facts.

### User Story 2 - Separate temporary chats (Priority: P1)

Users on either site receive the same chat features without sharing their
conversations, which disappear on page reload.

**Independent Test**: Open two sessions, send a distinct message in each,
reload one, and inspect both histories.

**Acceptance Scenarios**:

1. **Given** two separate page loads, **When** each user chats, **Then**
   neither conversation appears in the other.
2. **Given** a conversation, **When** the user reloads the page, **Then** the
   new chat starts empty and the other page's chat is unchanged.
3. **Given** administrator and visitor modes, **When** users open chat,
   **Then** both have the same read-only capabilities.

### User Story 3 - Safe and dependable use (Priority: P2)

The chat preserves the dataset and handles resource or model failures clearly.

**Independent Test**: Exercise an unavailable model, concurrent requests, and
an attempted request to modify data, while checking the dataset is unchanged.

**Acceptance Scenarios**:

1. **Given** the model is unavailable or busy, **When** the user asks a
   question, **Then** the user sees an actionable error or busy message.
2. **Given** an attempted data modification, **When** it is submitted as a
   question, **Then** no data changes and the action is declined.

### Edge Cases

- Unknown species, locations, dates, missing or invalid timestamps, and no
  matching records do not produce invented results.
- Unsupported questions, ambiguous counts and invalid model output require
  clarification or a clear limitation.
- Duplicate images, reviewed labels, time zones, and visits follow existing
  application semantics; missing observations are not proof of absence.
- Loading, model, connection, timeout, and capacity failures surface clearly.
- A reloaded or disconnected session cannot expose its history to another.

## Requirements

### Functional Requirements

- **FR-001**: Both site modes MUST expose the same read-only chat feature.
- **FR-002**: Each page load MUST start a separate conversation; reload MUST
  start a new empty conversation.
- **FR-003**: The feature MUST NOT persist conversation content or expose
  conversation content to other page sessions.
- **FR-004**: The feature MUST answer supported latest-sighting and counting
  queries using validated species, date and location filters.
- **FR-005**: The feature MUST retrieve facts from label data using existing
  label, timestamp and visit semantics rather than asking the model to invent
  facts or inspect the entire dataset.
- **FR-006**: Responses MUST include the supporting facts and count unit used.
- **FR-007**: Unsupported, ambiguous or invalid requests MUST return a clear
  limitation or request for clarification. Supported question patterns MUST
  be checked independently of model-generated interpretations.
- **FR-008**: The model MUST NOT run commands, execute generated code or alter
  labels, files or system configuration.
- **FR-009**: The feature MUST constrain request size and concurrent model
  work and report busy, unavailable and timeout conditions.
- **FR-010**: Model access MUST remain private to the application, not
  exposed as an unauthenticated public service.
- **FR-011**: The existing visitor and administrator access boundaries and
  unrelated functionality MUST remain unchanged.

### Key Entities

- **Conversation**: Temporary messages belonging to one page load.
- **Sightings query**: Validated question type and optional species, time and
  location constraints.
- **Supporting facts**: Matching observations or aggregate results, with
  source context and counting units.

## Success Criteria

### Measurable Outcomes

- **SC-001**: All fixture-based latest-sighting and count answers match their
  independently calculated results and identify their unit.
- **SC-002**: Two simultaneous page sessions expose no messages to each other;
  refreshing either starts its chat empty.
- **SC-003**: All tested unsupported questions, unavailable-service and
  capacity cases produce an explicit message without changing data.
- **SC-004**: The same acceptance scenarios pass in both site modes.

## Assumptions

- The first release handles a bounded set of validated query types, not every
  possible natural-language question.
- Model inference and label data remain local; visitor access follows the
  existing visitor site's exposure and access policy.
- Correctness of actual species classifications is limited by the underlying
  labels; the system reports observations, not proof of animal absence.
