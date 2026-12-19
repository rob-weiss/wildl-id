# Notification species hint

## Intent

Clarify on the landing page that alerts consider only species listed in the notification configuration.

## Design

Explain the difference between the two notification types in the existing notification info menu:
daily summaries list every relevant species and live notifications list wild boar, raccoon, and badger. Show each species with its configured emoji. Do not change notification behavior or configuration.

## Approaches

- Add the hint to the existing info menu (chosen): puts the detail beside setup information.
- Add the hint beside the notification heading: more visible, but expands the page outside the info box requested.

The existing menu is the smallest change and keeps the landing page uncluttered.

## Constraints

Use the existing NiceGUI components and tests. Verify the hint appears in the menu; preserve all notification behavior.
