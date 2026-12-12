# Data Model: Sightings Chat

- **Conversation**: page-owned list of user and assistant messages; created
  for each page load and never shared or persisted.
- **Intent**: one of `latest`, `count`, or `unsupported`; optional validated
  species, location, and date bounds. Reject unknown keys, inconsistent values,
  unrecognized filters and ambiguous units rather than broadening a search.
- **Facts**: effective label, EXIF capture time, location and unique image
  identity, or a deterministic unique-image count with applied filters.
- **Bridge operation**: bounded text request for the configured local model;
  one active operation at a time; errors explicitly surfaced.
