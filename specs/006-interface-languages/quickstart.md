# Validation guide

1. Run targeted tests for translation lookup, date formatting, web pages,
   gallery, review, predictions, visualisations, map, ballistics, notifications
   and alert delivery. Use fake publishers and temporary topic files.
2. Verify two simultaneous browser sessions can select different languages
   in private and visitor modes. Check reloads and charts.
3. Verify the visitor cannot use private-only functions.
4. Check that chat and filter interaction remains English and existing aliases
   continue to work.
5. Verify partial notification failures and retries, one feed entry per event,
   preserved historical entries and translated daily summaries.
6. After runtime changes run `python3 linux/start.py </dev/null`; inspect its
   exit code and exercise the changed behaviour on both localhost endpoints.
7. Never print real topic values or publish test notifications to real topics.
