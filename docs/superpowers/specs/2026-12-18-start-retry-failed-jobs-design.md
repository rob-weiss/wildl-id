# Retry failed jobs during startup

## Intent

When `python3 linux/start.py` runs, retry past failed background jobs so its
final status reports the latest attempt instead of stale failures.

## Goals

- Retry only managed one-shot jobs that are failed when startup reaches its
  health-check and status-report phase: mail download, labelling, image
  publishing, and data consistency.
- Clear systemd's failed/start-limit state before retrying.
- Run retries sequentially and wait for each started retry to finish, avoiding
  contention on the shared image-job lock.
- Wait for any current lock holder before starting a retry.
- Print the job name, lock-wait or retry state, and elapsed time every 30
  seconds; report each retry's outcome.
- Refresh the host status snapshot after retries and report their actual
  outcomes.
- Leave healthy and already-running jobs alone.

## Non-goals

- Do not run every background job on every startup.
- Do not change job schedules or retry behavior within individual jobs.
- Do not interrupt a job already in progress.

## Approaches

1. **Retry failed jobs and wait (chosen).** Retry failed managed one-shot
   services after startup prerequisites and application health checks pass.
   Refresh status after each retry sequence. The final report reflects current
   results, but startup can take several minutes.
2. **Retry asynchronously.** Start failed jobs and return immediately.
   Rejected because the startup report could still show old failures or only
   say that a retry is running.
3. **Keep startup unchanged.** Use the status page's manual controls.
   Rejected because running the startup script would continue reporting stale
   failures.

## Design

Inspect the mail, labelling, image-publishing, and data-consistency systemd
services after prerequisites and app health checks succeed. Retry only
services already failed at that point. Do not restart an active service.
Before each retry, wait for the shared image-job lock to become free. Reset
the failed state to clear any systemd start limit, then start each service
sequentially and wait for it to finish. Print which job is waiting or running
and its elapsed time every 30 seconds. Refresh the host status snapshot after
retries, then return the existing status-based exit code so genuine failures
remain visible.

## Constraints

The jobs may download and label images, publish images to S3, or read cloud
inventory. The startup script must not stage or alter user data outside those
existing job behaviors.
