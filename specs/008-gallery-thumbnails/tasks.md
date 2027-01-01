# Tasks: Gallery Thumbnail Derivatives

**Input**: Design documents from `specs/008-gallery-thumbnails/`

**Prerequisites**: `plan.md`, `spec.md`, `research.md`, `data-model.md`,
`contracts/thumbnail-delivery.md`

**Tests**: Tests are included because implementation follows the project TDD
workflow. Write each behavior test first and confirm it fails for the expected
missing behavior.

**Organization**: Tasks are grouped by user story. Shared derivative generation
is foundational; local card display and cloud publishing are independent
increments after that foundation.

## Phase 1: Setup

**Purpose**: Keep generated operational assets out of source control.

- [X] T001 Ignore generated `thumbnails/` in `.gitignore`; `logs/` already ignores the local manifest

---

## Phase 2: Foundational Thumbnail Generation

**Purpose**: Provide deterministic local derivatives for the browser and
publisher. This phase blocks both user stories.

- [X] T002 [P] Add failing tests for orientation, bounded dimensions, RGBA and palette transparency, sRGB, EXIF/XMP stripping, manifest reuse, force regeneration, dry-run, stale-source cleanup, and failed transforms in `tests/test_thumbnails.py`
- [X] T003 Implement generation, atomic manifest updates, dry-run, force regeneration, and explicit failure reporting in `src/labelling/thumbnails.py`; satisfy `data-model.md` OriginalImage.identity, OriginalImage.source_signature, OriginalImage.eligibility, ThumbnailDerivative.identity, ThumbnailDerivative.format_and_dimensions, ThumbnailDerivative.metadata_policy, GenerationManifestEntry.source_path, GenerationManifestEntry.source_size, GenerationManifestEntry.source_mtime_ns, and GenerationManifestEntry.transform_version

**Checkpoint**: Generator tests pass; original files remain unchanged.

---

## Phase 3: User Story 1 - Browse Image Cards Quickly (Priority: P1) 🎯 MVP

**Goal**: Landing-page and gallery cards load a smaller local preview, while
opening a card continues to load the full-resolution original.

**Independent Test**: Generate a preview for a fixture image. Confirm both
card types request it, the full-image viewer requests the original, and missing
preview delivery falls back to local preview then original.

### Tests for User Story 1

- [X] T004 [P] Add failing gallery tests for preview card URLs, original viewer URLs, and fallback order in `tests/test_gallery.py`
- [X] T005 [P] Add failing web-app tests for read-only local thumbnail static delivery and Compose mounts in `tests/test_web_app.py`

### Implementation for User Story 1

- [X] T006 Mount `thumbnails/` read-only at `/local-thumbnails` in `web/app.py`
- [X] T007 Mount generated previews read-only in both app services and pass `WILDL_ID_THUMBNAIL_BASE_URL` through `compose.yaml`
- [X] T008 Make landing-page and gallery cards use cloud preview, local preview fallback, then original; keep viewer on original in `web/gallery.py`, satisfying `data-model.md` ThumbnailDerivative.identity

**Checkpoint**: Local preview browsing works without AWS; the original viewer
and other image workflows remain unchanged.

---

## Phase 4: User Story 2 - Keep Previews Current and Available (Priority: P2)

**Goal**: Publishing generates and syncs current previews for eligible images
and removes previews for deleted or ineligible images.

**Independent Test**: Run publisher tests against temporary source and preview
trees. Confirm new and changed previews sync, current previews are reused, and
tombstoned or irrelevant previews are removed without changing originals.

### Tests for User Story 2

- [X] T009 [P] Add failing publisher tests for generated-preview sync, unchanged reuse, dry-run reporting, force-upload, and tombstone or relevance cleanup in `tests/test_publish_images.py`
- [X] T010 [P] Add failing infrastructure assertions for scoped CloudFront thumbnail access and the thumbnail URL output in `tests/test_thumbnail_infra.py`

### Implementation for User Story 2

- [X] T011 Generate eligible previews before publish, sync `thumbnails/`, and clean deleted or ineligible preview objects in `src/labelling/publish_images.py`, following `data-model.md` OriginalImage.eligibility, OriginalImage.lifecycle, and ThumbnailDerivative.lifecycle
- [X] T012 Grant the existing CloudFront OAC read access only to `thumbnails/*` in addition to `images/*`, and expose its thumbnail base URL in `infra/images-stack.yaml`
- [X] T013 Document local generation, dry-run review, and approved cloud publishing steps in `docs/image-storage.md`

**Checkpoint**: Publisher keeps preview objects aligned with eligible originals;
the S3 bucket remains private.

---

## Phase 5: Polish and Cross-Cutting Validation

**Purpose**: Validate the complete feature and document safe operations.

- [X] T014 Align `specs/008-gallery-thumbnails/quickstart.md` with final CLI options and app health checks
- [X] T015 Run focused and full test suites, verify representative-image size thresholds SC-001 and SC-002, generate a local preview backfill, and restart and verify both app modes using `linux/start.py` and `compose.yaml`
- [X] T016 Review `src/labelling/publish_images.py --dry-run` output for exact original and preview transfers; do not perform a real AWS upload or CloudFormation deployment without approval

---

## Dependencies and Execution Order

### Phase Dependencies

- **Setup**: T001 has no prerequisites.
- **Foundational**: T002 follows setup; T003 follows the failing tests and
  blocks both stories.
- **User Story 1**: T004 and T005 follow the foundation and can run in
  parallel. T006 and T007 follow T005 and can run in parallel. T008 follows
  T004, T006, and T007.
- **User Story 2**: T009 and T010 follow the foundation and can run in
  parallel. T011 follows T009; T012 follows T010. T013 can run independently
  from implementation tasks after the design is approved.
- **Polish**: T014 follows the final CLI and runtime behavior. T015 follows
  both stories. T016 follows T011 and remains a dry-run only.

### User Story Dependencies

- **User Story 1 (P1)**: Depends only on foundational generation; independently
  testable using local previews.
- **User Story 2 (P2)**: Depends only on foundational generation; independently
  testable with temporary trees and mocked AWS CLI boundaries.
- User Story 2 cloud delivery is not required to validate User Story 1 local
  preview behavior.

### Parallel Opportunities

- T002 can run alongside T001 because tests and ignore rules touch separate
  files.
- T004 and T005 can run in parallel.
- T006 and T007 can run in parallel after the local static-route test.
- T009 and T010 can run in parallel.
- T011, T012, and T013 can proceed in parallel after their matching tests pass.

## Parallel Example: User Story 1

```text
Task: Add failing gallery behavior tests in tests/test_gallery.py
Task: Add failing static delivery test in tests/test_web_app.py
```

## Parallel Example: User Story 2

```text
Task: Add publisher behavior tests in tests/test_publish_images.py
Task: Add CloudFormation access tests in tests/test_thumbnail_infra.py
```

## Implementation Strategy

### MVP First

1. Complete setup and foundational thumbnail generation.
2. Complete User Story 1 and verify card previews, original viewing, and local
   fallback independently.
3. Stop for validation before adding cloud publishing.

### Incremental Delivery

1. Add User Story 1 for local preview browsing.
2. Add User Story 2 for host-side generation, private CloudFront delivery, and
   S3 cleanup.
3. Run the full suite and the documented app restart and health checks.
4. Inspect the publisher dry run. Keep initial AWS upload and infrastructure
   deployment behind explicit approval.
