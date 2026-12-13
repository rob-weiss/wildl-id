# Research: Daily Data Consistency

## Annotation history

Identical annotation rows existed in the first tracked legacy dataset and
were carried into the 2026-10-31 split. The exact earlier creation mechanism
is unknown. Repeated identities can also represent different annotations.

## Inventory comparison

Use the existing image-publish stack outputs and AWS profile. Compare current
object paths without writing to S3 or assuming cloud-only objects are errors.
Pixel-level duplicate scanning and historical versions are out of scope.

## Scheduling and status

Reuse systemd user timers, the shared image-job lock, atomic state output, and
the private host snapshot. A failed or stale run must not appear clean.
