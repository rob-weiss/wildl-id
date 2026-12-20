# Ravensberger Platt Implementation Plan

**Goal:** Add a fourth interface and notification language without disturbing
existing notification history or deliveries.

**Architecture:** Extend the existing catalogue and language allowlist with
`ravensberg`, using German fallback. Extend private topic configuration, both
navigation controls, alert delivery, and backwards-compatible history handling.

**Tech Stack:** Python 3.14, NiceGUI, JSON, Docker Compose, unittest.

**Spec:** [spec.md](spec.md)

## Global Constraints

- Keep chat and filters English and preserve date layout.
- Use the Westphalian white horse on red flag.
- Keep all topics private, unique, and excluded from Git.
- Do not publish test messages to real topics.
- Leave Swabian unchanged; mark new dialect text for native review.
- Preserve pending delivery state and prior notification history.

## Review Focus

- Old multilingual event lacks the new language: show German history.
- Pending old summary lacks the new language: resume without resending delivered topics.
- Invalid or duplicate topic: fail explicitly without exposing topic values.
- Browser cookies remain isolated and invalid languages remain rejected.
- Both app modes expose the selector without weakening visitor restrictions.

## Files and Execution

1. Add failing tests in `tests/test_i18n.py`, `tests/test_web_app.py`,
   `tests/test_notification_log.py`, and `tests/test_push_alerts.py` for
   catalogue fallback, navigation selection, historic records and pending
   deliveries. Verify failures before implementation.
2. Extend `src/i18n.py` and `config/translations.json`; translate confidently
   sourced common text, preserve placeholders and plural forms, and leave
   unsupported phrases to German fallback.
3. Extend `web/app.py` navigation and selector flag; preserve both layouts.
4. Extend `src/alerting/topic_settings.py`, `compose.yaml`, startup and related
   tests for the fourth private topic. Provision an ignored file with mode 0600.
5. Update notification history and pending-summary compatibility in
   `src/alerting/notification_log.py` and `src/alerting/push_alerts.py`.
6. Update `web/README.md` and validate focused tests, the project suite,
   both runtime modes and notification delivery with fake topics only.
7. Run `python3 linux/start.py </dev/null`, verify both health endpoints and
   language switching, then commit and push only verified task changes.
