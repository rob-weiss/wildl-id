# Feature Specification: Interface and notification languages

**Feature Branch**: Current branch

**Created**: 2026-12-20

**Status**: Draft

**Input**: Translate the interface and future notifications into British
English, German and Swabian, while retaining English chat and filter
behaviour.

## User Scenarios & Testing

### User Story 1 - Select an interface language (Priority: P1)

A visitor or private user selects English, German or Swabian and sees the
interface in that language, without changing another browser's preference.

**Why this priority**: Language choice is the central feature.

**Independent Test**: Select different languages in two browser sessions and
visit every available page in each mode.

**Acceptance Scenarios**:

1. **Given** a fresh browser, **When** a user visits the app, **Then** the
   interface uses British English.
2. **Given** a browser choosing German or Swabian, **When** the user navigates
   or reloads, **Then** the choice persists and visible interface text,
   accessible labels, dynamic messages and chart labels use that language.
3. **Given** different browser choices, **When** pages refresh concurrently,
   **Then** each retains its own language.

### User Story 2 - Receive translated notifications (Priority: P1)

A person subscribes to one language's topic and receives future sightings and
daily summaries in that language.

**Why this priority**: Notifications reach people outside the application.

**Independent Test**: Use a fake publisher and isolated topic files to deliver
one sighting and one daily summary to all three topics.

**Acceptance Scenarios**:

1. **Given** three configured topics, **When** a sighting is sent, **Then**
   each topic receives the corresponding translated notification.
2. **Given** one destination fails, **When** delivery is retried, **Then**
   the failure is reported and previously successful destinations are not
   intentionally resent.
3. **Given** the notification feed, **When** a multilingual event is shown,
   **Then** it appears once rather than three times.

### User Story 3 - Maintain translations (Priority: P2)

A native speaker can edit interface and notification translations in one
catalogue without changing application code.

**Why this priority**: Translation quality and future maintenance depend on a
single clear source of wording.

**Independent Test**: Update an isolated catalogue and verify the corresponding
UI and notification output, including placeholders and plural forms.

**Acceptance Scenarios**:

1. **Given** a missing Swabian translation, **When** text is rendered, **Then**
   the German translation is used.
2. **Given** an invalid placeholder or incomplete required translation, **When**
   the catalogue is validated, **Then** the issue is reported explicitly.

### Edge Cases

- A missing, invalid or unreadable topic must not send to a different topic.
- A partial send, restart or retry must not silently mark unsent topics sent.
- An acknowledgement lost after a successful send can cause a duplicate; the
  external notification service cannot guarantee exactly-once delivery.
- Historical notifications remain readable without modification.
- Missing timestamps, species and translations must not corrupt stored data.
- Private-only actions remain unavailable in visitor mode.

## Requirements

### Functional Requirements

- **FR-001**: Support British English, German and Swabian interface text and
  independent persistent browser language choices.
- **FR-002**: Centralise editable translations, including placeholders,
  plural forms, species names and notification wording.
- **FR-003**: Translate user-facing text, accessibility labels, dynamic
  messages and chart labels except the excluded features below.
- **FR-004**: Keep chat and filter prompts, examples, parser behaviour and
  responses in English and preserve existing German aliases.
- **FR-005**: Preserve date ordering, punctuation, time format and time zone;
  use language-appropriate month abbreviations.
- **FR-006**: Read the current notification topic from the existing private
  file rather than Secret Service, then disable delivery for migration.
- **FR-007**: Create three independently random topic names in separate
  private files; retire the previous topic after verification.
- **FR-008**: Publish each eligible future alert and enabled daily summary in
  all three languages, with per-topic delivery status and observable failures.
- **FR-009**: Show one feed entry per event and the selected language's
  subscription details, without modifying historical notifications.
- **FR-010**: Preserve image attachments, cooldowns, filtering, access
  restrictions and existing data.
- **FR-011**: Validate catalogue completeness and placeholder compatibility,
  allowing intentional Swabian fallback to German.
- **FR-012**: Keep topic names out of tracked files, logs and test output.

### Key Entities

- **Language**: Interface and notification language, with translation and
  month-abbreviation rules.
- **Notification event**: One sighting or daily summary, with independent
  delivery outcomes for its language topics.
- **Topic**: A private notification destination associated with one language.

## Success Criteria

### Measurable Outcomes

- **SC-001**: All three languages can be selected and persist independently
  in two concurrent browser sessions in each applicable access mode.
- **SC-002**: Each test sighting and daily summary reaches exactly three
  simulated destinations with the appropriate language and one feed entry.
- **SC-003**: A simulated failure of any one destination is visible and a
  retry attempts that destination without intentionally repeating the other two.
- **SC-004**: Representative date displays retain their current layout in all
  three languages while changing applicable month abbreviations.
- **SC-005**: Automated checks identify missing required translations and
  mismatched placeholders.

## Assumptions

- Swabian text is reviewed by a local speaker before being treated as final.
- Existing ntfy subscriptions must be changed manually by their owners.
- Existing notification history is kept as-is.
- External delivery is at-least-once when acknowledgement is uncertain.
- Notification delivery may remain disabled while the migration is in progress.
