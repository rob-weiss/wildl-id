# Research decisions

## Language storage

**Decision:** Use an allowlisted browser cookie with explicit language passed
to rendering and callbacks. **Rationale:** NiceGUI browser/user storage
requires a storage secret; the current app has none. A language preference
does not require authentication. Do not use global process locale.

## Translation catalogue

**Decision:** One tracked UTF-8 JSON catalogue, separate from private topic
files. **Rationale:** The project already uses JSON configuration and a native
speaker can edit one file. Validate placeholders and plural entries.

## Delivery state

**Decision:** Persist outcome per event and topic, using atomic state writes.
**Rationale:** The existing single-topic seen/cooldown and summary state cannot
track partial success. An uncertain ntfy acknowledgement can still duplicate.

## Notification history

**Decision:** Preserve existing CSV history and add an event-aware mechanism for
new notifications. **Rationale:** Existing feed and attachment identity depend
on the current title, message and sent fields.

## Topics

**Decision:** Three independent random names in separate private files.
**Rationale:** Shared-prefix variants would make other topics easier to guess.
The host sender and visitor container need access to the relevant files.
