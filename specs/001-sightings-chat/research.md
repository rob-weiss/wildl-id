# Research: Sightings Chat

## Existing observation semantics

Decision: reuse gallery loading, effective labels, filters and EXIF timestamps.
They already handle review overrides, aliases and local dates. Count unique
images using existing image identity; never imply counts are individual animals.

## Model capability

Decision: use independently validated, bounded question patterns and display
deterministic facts. An actual basic classification probe returned
`unsupported` with a bare prompt and the right JSON with examples. The model
is not reliable enough to trust its interpretation or factual paraphrases.
It also discarded an injury condition while producing valid JSON. Reject
ambiguous, malformed or unsupported intent visibly.

## Connection to the model

Decision: use a narrow host user-owned Unix-socket bridge, with a single
concurrency gate shared by both containers. Host loopback is not container
loopback, and the visitor network must remain separate. A broad TCP proxy or
host networking for the visitor is rejected because it exposes more access.

## Privacy

Decision: keep messages in page-scoped memory; do not write transcripts or
log model payloads. Docker/system logs must not include request bodies or
secrets. Local same-user processes remain able to access the host socket.
