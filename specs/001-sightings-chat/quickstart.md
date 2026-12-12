# Quickstart Validation

1. Run focused sightings chat, bridge and web mode tests with the repository's
   existing unittest environment.
2. With the local Hailo model running and the bridge started as documented in
   the web README, open the chat in each site mode.
3. Ask when a known species was last observed. Compare the returned facts
   with the gallery and repeat with a count and date filter.
4. Open two pages and send different messages; reload one and verify that
   both the isolation and empty new conversation hold.
5. Simulate an unavailable bridge in the web tests and verify an attempted
   modification is declined without changing data.
