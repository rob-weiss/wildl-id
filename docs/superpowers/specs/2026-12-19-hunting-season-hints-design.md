# Collapsed hunting-season hints

## Intent

Help landing-page visitors see which huntable species open soon and which current seasons are about to close without expanding the chart.

## Design

Keep the current in-season icons and add two compact lines beneath them in the collapsed summary. Show opening seasons with days until opening, and active seasons ending within the next 28 days with remaining huntable days.

For starts, tomorrow is one day away; include starts 1–28 days ahead and omit species already huntable today. For endings, count the last legal day inclusively: if today is the final huntable day, show “1 day left (last day today).” Group each species once, using its latest end among currently active season entries so the hint only says it becomes unhuntable when all its current entries end. Use configured species emojis and the existing midnight refresh.

Do not change season dates, legal notes, active-species icons, or expanded-chart behavior. Hide forecasts outside the chart's displayed hunting-year range.

## Approaches

- Add opening and ending lines below the current icons (chosen): visible while collapsed and preserves the at-a-glance current-season view.
- Replace current icons with countdown text: shows more detail but loses the existing quick status cue.
- Put countdowns in the expanded chart: preserves the collapsed layout but does not meet the request.

## Constraints

Use the existing season entries, `HUNTABLE_SPECIES`, timezone-aware local date, configured emojis, NiceGUI summary, and existing midnight refresh. No dependencies or notification behavior changes.
