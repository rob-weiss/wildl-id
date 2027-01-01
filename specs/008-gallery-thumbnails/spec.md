# Feature Specification: Faster Gallery Image Loading

**Feature Branch**: `main`

**Created**: 2027-01-01

**Status**: Approved

**Input**: User request to reduce gallery and landing-page image transfer size while retaining full-resolution images for viewing and publishing thumbnails to AWS.

## Scope Boundaries

- Only image cards on the landing page and gallery use previews.
- The full-image viewer, label-review workflow, notifications, and source photographs remain unchanged.

## User Scenarios & Testing

### User Story 1 - Browse image cards quickly (Priority: P1)

As a person browsing the landing page or gallery, I want cards to load smaller previews so I can scan images without downloading full-resolution photos.

**Why this priority**: Card grids are the primary image-browsing experience and currently download originals.

**Independent Test**: Open the landing page and gallery with image requests inspected; cards use smaller previews while full-image viewing remains available.

**Acceptance Scenarios**:

1. **Given** a published image with a preview, **When** its card appears, **Then** the browser requests the preview rather than the original.
2. **Given** a preview card, **When** the user opens it, **Then** the full-resolution original is displayed.
3. **Given** a missing preview, **When** its card appears, **Then** the image remains viewable through the original or local fallback.

---

### User Story 2 - Keep previews current and available (Priority: P2)

As an operator adding or updating camera images, I want the matching previews generated and published with those images, without recomputing them on every visit.

**Why this priority**: Preview assets must stay aligned with originals across local and cloud browsing.

**Independent Test**: Publish a new or changed image, then confirm its preview becomes available through local and cloud delivery.

**Acceptance Scenarios**:

1. **Given** a new or changed eligible original, **When** image publishing runs, **Then** a matching preview is generated or refreshed and included in publication.
2. **Given** an unchanged original with a current preview, **When** publishing runs again, **Then** the preview is reused.
3. **Given** an image is deleted or marked irrelevant, **When** publishing completes, **Then** its preview is not left publicly available.

### Edge Cases

- An unreadable or unsupported original must remain untouched, and the failure must be reported.
- A missing cloud preview must use a local preview when available, then the original as a safe fallback.
- Filenames with spaces or non-ASCII characters must map to the same original and preview.
- The visitor experience must keep its read-only access to source images and generated previews.
- Cloud sync failure must not make local originals unavailable.

## Requirements

### Functional Requirements

- **FR-001**: Landing-page and gallery cards MUST use a reduced-size preview when one is available.
- **FR-002**: Opening a card MUST continue to display the unchanged full-resolution original.
- **FR-003**: The preview MUST preserve the original image's orientation and aspect ratio.
- **FR-004**: New and changed eligible images MUST receive updated previews during the existing publishing workflow.
- **FR-005**: Current previews MUST be reused rather than recomputed for every page view or unchanged publish.
- **FR-006**: Previews MUST follow the same publication eligibility and deletion rules as their originals.
- **FR-007**: The app MUST provide a local fallback when cloud preview delivery fails.
- **FR-008**: Preview generation or publication failures MUST be reported without modifying or deleting the original.

### Key Entities

- **Original image**: The preserved, full-resolution camera photograph used for review and detailed viewing.
- **Preview image**: A smaller derived image associated with one original and used only in gallery and landing-page cards.

## Success Criteria

### Measurable Outcomes

- **SC-001**: For originals of at least 3 megapixels, median preview transfer size is no more than 10% of median original size on a representative local sample.
- **SC-002**: For 640×480 originals, median preview transfer size is no more than 60% of median original size.
- **SC-003**: Every tested card with a preview requests the preview, and opening that card requests the original.
- **SC-004**: Re-running publication without original changes does not regenerate existing previews.
- **SC-005**: No preview for a deleted or ineligible original remains accessible from the cloud prefix after a successful publish.

## Assumptions

- Full-resolution originals remain authoritative and are never replaced by previews.
- Previews are persistent derivatives and never replace the originals.
- New and changed previews are prepared as images enter the existing publication process, with a one-time backfill for existing images.
- Preview assets inherit the existing privacy boundary: only eligible images are delivered through the public image distribution.
