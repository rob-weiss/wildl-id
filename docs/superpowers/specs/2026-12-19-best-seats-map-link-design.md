# Best-seats map link

## Intent

Let landing-page visitors open the full map details from the compact “Best seats now” section.

## Design

Add a “View details on map” link beside the “Best seats now” heading. Link to the existing `/map` page, which contains the full seat table and wind details. Keep the compact ranking and map page behavior unchanged.

## Approaches

- Place a labeled link beside the heading (chosen): visible before the compact ranking and clear about its destination.
- Put the link below the ranking: less visible and easy to miss.
- Make the heading itself clickable: saves space but hides the link affordance.

## Constraints

Reuse the existing `/map` route and NiceGUI link patterns. Do not change map data, ranking behavior, or navigation.
