# Feature Specification: Ravensberger Platt

**Feature Branch**: `main`

**Created**: 2026-12-20

**Status**: Approved

**Input**: Add Ostwestfälisches Plattdeutsch using Ravensberger Platt as the reference variety.

## User Scenarios & Testing

### User Story 1 - Select Ravensberger Platt (Priority: P1)

A visitor or private user selects Ravensberger Platt using the Westphalian
horse flag and sees available interface translations across the app.

**Why this priority**: It makes the additional language usable.

**Independent Test**: Select the language in each navigation layout, reload,
and visit representative pages.

**Acceptance Scenarios**:

1. **Given** either app mode, **When** a user selects Ravensberger Platt,
   **Then** the selection persists in that browser.
2. **Given** an untranslated phrase, **When** that phrase is displayed,
   **Then** standard German is displayed instead.
3. **Given** the new language is selected, **When** chat, filters or a date
   are displayed, **Then** chat and filters remain English and date order and
   punctuation remain unchanged.

### User Story 2 - Receive notifications (Priority: P1)

A subscriber receives future notifications through a separate private topic.

**Why this priority**: Notification language cannot change after delivery.

**Independent Test**: Exercise alert and summary delivery with four fake topics.

**Acceptance Scenarios**:

1. **Given** four configured topics, **When** an alert or summary is sent,
   **Then** the new topic receives the Ravensberger translation or German
   fallback without affecting the three existing topics.
2. **Given** older notification history or an incomplete delivery from before
   the addition, **When** the application resumes, **Then** history remains
   readable and existing deliveries are not duplicated.

### Edge Cases

- Reject invalid language values and invalid, missing, duplicate, or insecure topic files.
- Preserve language isolation between browser sessions and read-only visitor restrictions.
- Preserve existing dates, pending notifications and notification history.
- Do not invent dialect translations when their accuracy is uncertain.

## Requirements

### Functional Requirements

- **FR-001**: Offer Ravensberger Platt with a Westphalian horse flag in desktop
  and mobile navigation, persisting selection per browser.
- **FR-002**: Store translations in the existing editable catalogue and use
  standard German for missing Ravensberger entries.
- **FR-003**: Translate recognisable interface and notification phrases where
  reasonably supported; document that native-speaker review remains necessary.
- **FR-004**: Keep chat and filter content in English and preserve date layouts.
- **FR-005**: Provision a fourth private, distinct topic and deliver future
  alerts and summaries independently for all four languages.
- **FR-006**: Preserve historical records and previously sent deliveries while
  accommodating pre-existing pending notification state.
- **FR-007**: Leave existing Swabian text unchanged without verified corrections.

### Key Entities

- **Translation catalogue**: Messages and plural forms per language.
- **Notification topic**: A private delivery destination for one language.
- **Pending notification**: Persisted delivery state that must survive upgrades.

## Success Criteria

### Measurable Outcomes

- **SC-001**: All four languages are selectable in both navigation layouts.
- **SC-002**: Both app modes retain the selected language across reloads.
- **SC-003**: Both notification types reach each of four fake topics in tests.
- **SC-004**: Historical notifications and pending deliveries remain usable.
- **SC-005**: Both application containers start healthy with the new topic.

## Assumptions

- Ravensberger Platt varies by locality and needs native-speaker review.
- German is the fallback where a reliable dialect phrase is unavailable.
- Existing Swabian translations are not certified Stuttgart-area usage.
