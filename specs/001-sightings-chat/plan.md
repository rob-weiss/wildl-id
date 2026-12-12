# Implementation Plan: Sightings Chat

**Branch**: existing branch | **Date**: 2026-12-12 | **Spec**: [spec.md](./spec.md)

## Summary

Add a shared NiceGUI chat page to both application modes. Translate questions
into a tightly validated set of read-only queries, retrieve observations with
existing gallery semantics, and display deterministic facts alongside any
model explanation. Keep chat state per page load and do not persist messages.

## Technical Context

**Language/Version**: Python 3.14

**Primary Dependencies**: NiceGUI, FastAPI, existing standard library

**Storage**: Existing label CSV read-only; transient chat state only

**Testing**: unittest, existing NiceGUI tests, focused container checks

**Target Platform**: Docker on Raspberry Pi 5 with local Hailo-10H

**Constraints**: 2,048-token model context; no publicly exposed model API;
bounded input, request concurrency and timeouts; no code execution or edits.

**Scale/Scope**: Initial latest-sighting and counting queries for species,
dates and locations; unsupported questions must fail visibly.

## Constitution Check

- Preserve datasets and existing changes: pass; queries are read-only.
- Keep uncertainty explicit: pass; results report observations, not absences.
- Validate focused tests and integration: required for each task.
- Minimize dependencies and reuse existing semantics: pass; standard library,
  gallery filtering and label handling.

## Project Structure

- `web/sightings_chat.py`: validated retrieval and page-specific chat state.
- `web/app.py`: shared navigation and route.
- `web/hailo_bridge.py`: host-local limited model bridge over a Unix socket.
- Existing `labels` mount: shared private socket, preserving visitor isolation.
- `linux/systemd-user/`: persistent host model and bridge services.
- `tests/`: focused retrieval, bridge, UI and isolation tests.
- `web/README.md`: installation, use, limits, and troubleshooting.

## Design Decisions

The host runs a user-owned bridge connecting an explicitly configured Unix
socket to the existing localhost-only Hailo server. Both web containers use
their existing labels mount and invoke only its narrow bounded operation. The bridge
enforces a shared one-request concurrency limit across both modes, limits
payloads, and never logs messages. Its failure is visible. The bridge and model
remain host-local; other same-UID local processes can access the socket.

Reuse `web.gallery` filtering and `src.labelling.label_data.image_key`.
Parse only independently validated question patterns; do not execute generated
code, SQL or arbitrary filters. Exclude conflicting image records and report
the exclusion. Use deterministic summaries for the final facts;
never present unvalidated model output as verified data. Keep transcripts on
the page instance, with no logging, persistence or cross-page global state.

## Complexity Tracking

The bridge is necessary because both isolated containers must access a model
bound only to host localhost while sharing one concurrency limit. Exposing the
raw model server or attaching the visitor to the administrator network would
weaken the existing boundary.
