# Chat Contract

- `/sightings-chat` is available in both application modes.
- A new page load has no messages. Two page loads never share messages.
- Supported questions include latest sighting and unique-image counts filtered
  by known species, location and supported dates.
- Results show deterministic supporting facts and identify count units.
- Unsupported, ambiguous, busy, unavailable and timed-out cases are explicit.
- No request can trigger writes, shell commands or arbitrary code.
- The model bridge is private to local application access; maximum one active
  model request across both application instances.
