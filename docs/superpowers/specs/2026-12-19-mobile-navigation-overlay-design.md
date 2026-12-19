# Mobile navigation overlay

## Intent

Keep navigation off the page content on phone-sized screens while retaining access through a menu button.

## Design

At widths above 640px, keep the current desktop drawer behavior: the mini icon rail reserves 64px and the expanded drawer reserves 240px. At 640px and below, hide the drawer and show a menu button. The button opens the full navigation over the page; selecting a link or clicking outside closes it. Keep navigation links consistent between both layouts.

## Approaches

- Use Quasar's responsive drawer mode (considered): uses native overlay behavior, but on mobile it ignores mini mode and shows the full 240px drawer, which covers most of an iPhone-width page.
- Keep Quasar's desktop drawer mode and overlay its mini rail (previous design): preserves the 64px rail, but it still obscures content on phones.
- Hide the desktop drawer on narrow screens and show a menu button (chosen): keeps content clear until navigation is requested.

## Constraints

Keep existing navigation items, desktop mini/expanded behavior, and visitor-mode restrictions. No navigation links or page content changes.
