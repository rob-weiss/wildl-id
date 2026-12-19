# Mobile navigation overlay

## Intent

Keep the page content at full width on phone-sized screens instead of shifting it aside for the left navigation drawer.

## Design

At widths above 640px, keep the current desktop drawer behavior: the mini icon rail reserves 64px and the expanded drawer reserves 240px. At 640px and below, keep the drawer in mini mode and overlay its 64px rail on the page rather than reserving horizontal space. Preserve the initial visible rail and existing navigation controls; do not add a separate menu button.

## Approaches

- Use Quasar's responsive drawer mode (considered): uses native overlay behavior, but on mobile it ignores mini mode and shows the full 240px drawer, which covers most of an iPhone-width page.
- Keep Quasar's desktop drawer mode and use a narrow-screen CSS override (chosen): preserves the visible 64px mini rail and removes the page's left offset only on narrow screens.

## Constraints

Keep existing navigation items, desktop mini/expanded behavior, initial visibility, and toggle semantics. No navigation links or page content changes. Limit custom CSS to the 640px-and-below layout override.
