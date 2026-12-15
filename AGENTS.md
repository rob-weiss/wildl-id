# Project agent instructions

## Automatic completion workflow

These instructions apply to every agent session working in this repository.
The user authorizes agents to restart the application containers and to commit
and push their own verified changes without asking for confirmation each time.
An explicit instruction for the current task, such as "do not push", overrides
this default.

1. Inspect Git status and staged and unstaged diffs before editing. Preserve
   pre-existing work and the user's index. Never include unrelated changes,
   credentials, secrets, generated artifacts, or large data files in a commit.
2. Make focused changes and run the relevant existing tests or checks. Do not
   bypass failing checks or Git hooks.
3. After changes that affect application code, dependencies, assets, runtime
   configuration, systemd units, or the Docker build, run the start script from
   the repository root instead of individual Docker or systemctl commands:

   ```bash
   python3 linux/start.py </dev/null
   ```

   It checks prerequisites, installs changed systemd units, restarts the
   sightings bridge and any changed timers, path units, or model server,
   rebuilds and recreates both app containers (`web` at
   <http://127.0.0.1:8080> and `visitor` at <http://127.0.0.1:8081>), checks
   container health and both `/health` endpoints, and prints the service
   status. Running oneshot jobs are not interrupted. Redirecting stdin makes
   any prompt fail instead of waiting, so the script never starts a stopped
   tunnel or replaces a custom unit without the user. If something required
   is missing from the script, add it there rather than running extra commands.
   Documentation-only and test-only changes do not require a restart.
4. Treat the exit code as the result: `0` means everything is running and the
   status is clean; `2` means services are running but status items marked `!`
   need attention; `1` means startup failed. Report any non-zero result.
   For runtime changes, also check the changed behavior in both modes where
   applicable; health alone does not prove the feature works. Preserve the
   visitor's read-only restrictions and localhost bindings. Do not alter
   Cloudflare Access or expose additional ports as part of this workflow. See
   [web setup](web/README.md) for tunnel prerequisites.
5. Commit each completed, verified, coherent chunk using explicit paths or
   selected hunks for only the agent's changes. Inspect the intended staged
   diff first, preserve unrelated staged changes, and use a concise Conventional
   Commits message with this trailer:

   ```text
   Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>
   ```

   If agent and user changes cannot be separated safely, leave the affected
   changes uncommitted and report the blocker.
6. Push the completed commits to the current branch's configured upstream
   without asking. If no upstream exists, publish the current named branch to
   `origin` with `git push --set-upstream origin HEAD` only after verifying
   `origin` is this project's intended remote. Do not create another branch,
   force-push, amend, rewrite history, or discard changes. If pushing would
   include unexpected pre-existing local commits, or the remote rejects the
   push, stop and report the blocker rather than pushing unrelated work or
   resolving it destructively.
7. Before the final response, verify the commits reached the upstream. Report
   commit hashes, push status, container verification when applicable, and any
   changes left uncommitted. If tests, Docker, credentials, network access, or
   permissions block completion, report the exact failure and what remains;
   never claim deployment or push success without evidence.
