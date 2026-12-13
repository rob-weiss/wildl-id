# Gallery Example Filters Card Design

## Intent

Make the Gallery's Example filters card neutral and consistent with the notification status tile, rather than green-tinted.

## Chosen approach

Reuse the existing `status-panel` visual style. Move its border, radius, shadow, and padding rule from the `/status` page into the shared navigation styles, then apply `status-panel` to the Example filters card and remove its green utility classes.

## Alternatives considered

- Use the default notification-card style: fewer changes, but does not match the user's selected status-tile appearance.
- Copy the status-panel declarations into Gallery-only CSS: avoids globalizing the reusable class, but duplicates styling.

## Scope and constraints

- Change only the Example filters card appearance and the placement of its shared CSS rule.
- Preserve filter behavior and all other card styling.
- Preserve unrelated uncommitted changes.
