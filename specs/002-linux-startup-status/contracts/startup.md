# Startup Contract

From any working directory, the Linux entry point resolves its own checkout.
It accepts interactive input for missing prerequisites and a hidden keyring
passphrase when needed. It reports blockers and exits nonzero if any required
component cannot be started or verified.

It enables and starts the mail, host-status and image-publish timers, the model
and sightings bridge, and the private, visitor and tunnel containers. Existing
running containers and secrets are preserved. Starting a stopped tunnel needs
an explicit confirmation of the access policy.

It does not delete images, recreate cloud resources, bypass authentication,
overwrite custom units without approval, or change the mail pause setting.
