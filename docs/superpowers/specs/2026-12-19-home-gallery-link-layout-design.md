# Home gallery links layout

## Intent

Match the first section's “View full gallery” and “Review labels” links to the smaller map-details link while keeping the heading compact.

## Design

Place “Last 24 hours” and a grouped pair of links in one wrapping row. Render both links in `text-sm`, matching “View details on map.” Keep the link group together so it moves below the heading when the available width is too small. Preserve existing labels, destinations, and the conditional visibility of “Review labels.”

## Approaches

- Use a wrapping row with a non-shrinking link group (chosen): adapts to available width and moves both links together.
- Use a fixed responsive breakpoint: stacks predictably but may stack too early or too late for the page's actual content width.
- Only reduce link text size in the existing row: matches the typography but does not place the links beside the heading.

## Constraints

Reuse NiceGUI rows and the existing `/gallery` and `/review` routes. Do not change gallery controls, link destinations, labels, or review visibility.
