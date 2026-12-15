# Repository instructions

Follow the project-wide instructions in [AGENTS.md](../AGENTS.md), including
the automatic completion workflow. These rules apply to every task in this
repository, not only changes to particular files.

The user grants standing authorization to run `python3 linux/start.py` after
runtime changes, which rebuilds and recreates both the private `web` and
public-facing `visitor` containers, restarts changed host services, and verifies
health and status, and to commit and push the agent's own verified changes
without asking for confirmation. Preserve unrelated work and follow the safeguards and exact
commands in [AGENTS.md](../AGENTS.md). Explicit instructions for the current task
override these defaults.
