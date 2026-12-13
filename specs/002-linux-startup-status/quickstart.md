# Validation: Linux Startup and Status

1. Run focused setup, host snapshot, and private Status page tests.
2. Exercise setup with temporary homes and simulated missing credentials,
   nonstandard checkout paths, custom unit conflicts, and failed services.
3. On the configured host, run the startup command and verify the timers,
   model, bridge, and three Compose containers.
4. Verify the private Status page reports the image publisher and the visitor
   Status endpoint remains unavailable.
5. Verify stale and missing snapshots, a failed publish, and the shared-lock
   publisher case in tests without stopping real user services.
