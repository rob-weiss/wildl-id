# Tasks: Sightings Chat

**Input**: [spec.md](./spec.md), [plan.md](./plan.md),
[data-model.md](./data-model.md), [research.md](./research.md)

## Phase 1: Setup

- [ ] T001 Confirm the running Hailo server and current Docker isolation in `compose.yaml`.

## Phase 2: Foundational bridge

- [ ] T002 Write failing bridge tests for private socket access, request limits,
  shared concurrency, timeouts and no payload logging in `tests/test_hailo_bridge.py`.
- [ ] T003 Implement the host Unix-socket bridge in `web/hailo_bridge.py`,
  enforcing the Bridge operation rules in [data-model.md](./data-model.md).
- [ ] T004 Add the shared socket mount to both services in `compose.yaml`
  without joining their networks; document the host service in `web/README.md`.

## Phase 3: User Story 1 - Ask about sightings (P1)

**Independent test**: Ask latest and count questions against fixture labels;
verify correct facts, filtering, deduplication and unsupported-input handling.

- [ ] T005 [US1] Write failing retrieval tests for reviewed labels, duplicates,
  dates, locations, aliases, empty results and invalid intent in `tests/test_sightings_chat.py`.
- [ ] T006 [US1] Implement validated Intent and Facts from
  [data-model.md](./data-model.md) using existing gallery semantics in
  `web/sightings_chat.py`; never execute model-generated code.
- [ ] T007 [US1] Add tests and implementation for bounded example-guided model
  classification and deterministic factual results in `web/sightings_chat.py`
  and `tests/test_sightings_chat.py`.

## Phase 4: User Story 2 - Separate temporary chats (P1)

**Independent test**: Two sessions and both site modes have isolated histories;
reload clears one session without changing the other.

- [ ] T008 [US2] Write failing page isolation, reload, streaming-state and mode
  tests in `tests/test_web_app.py`.
- [ ] T009 [US2] Implement page-owned Conversation from
  [data-model.md](./data-model.md), shared navigation and route in
  `web/sightings_chat.py` and `web/app.py`.

## Phase 5: User Story 3 - Safe and dependable use (P2)

**Independent test**: Busy/unavailable/timeout responses are clear, and all
dataset files remain unchanged after attempted modification requests.

- [ ] T010 [US3] Add failure, timeout, invalid model response, oversized input,
  attempted modification and unchanged-data tests in `tests/test_sightings_chat.py`.
- [ ] T011 [US3] Implement explicit failure presentation and non-mutating
  request handling in `web/sightings_chat.py`.

## Phase 6: Validation

- [ ] T012 Update deployment and usage instructions in `web/README.md`.
- [ ] T013 Run focused tests, host bridge checks, and both site mode checks
  from `specs/001-sightings-chat/quickstart.md`; resolve failures.
- [ ] T014 Review and commit only this feature's changes in `web/`, `tests/`,
  `compose.yaml`, and `specs/001-sightings-chat/`.

## Dependencies and execution

T001 → T002 → T003 → T004. T005 → T006 → T007; T008 → T009;
T010 → T011; T012 → T013 → T014. Story integration depends on the bridge.
The retrieval and bridge test designs can be developed independently; UI
integration follows their stable interfaces. Complete all stories for the MVP.
