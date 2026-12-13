# Data Model: Linux Startup and Status

The host snapshot retains its existing timestamp and mail fields. Add fields
for image-publish scheduler state, next scheduled time, last result, and the
publisher's current process ID. Missing, invalid, or stale data is unavailable,
not healthy.

The setup command uses existing config files and Secret Service entries. It
does not introduce a secrets database or copy credentials into app files.

The systemd user units identify the installed checkout. Existing non-matching
unit files are operator-owned until replacement is explicitly approved.
