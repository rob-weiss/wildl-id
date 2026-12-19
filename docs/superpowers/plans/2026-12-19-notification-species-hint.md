# Notification Species Hint Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Tell landing-page visitors that daily summaries cover all relevant species and live alerts cover wild boar, raccoon, and badger.

**Architecture:** Add one label to the existing notification setup menu in `web/app.py`. Extend the home-page test to verify that the label appears inside that menu.

**Tech Stack:** Python 3.14, NiceGUI, `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-19-notification-species-hint-design.md`

## Global Constraints

- Add the hint to the existing notification info menu.
- Do not change notification behavior or configuration.
- Preserve existing notification setup content.

## Review Focus

- The hint appears within the info menu on the landing page; assert the exact sentence in `test_home_notification_setup_displays_configured_topic`.
- The hint remains visible with a configured topic; use the existing configured-topic home-page test.

---

### Task 1: Add the notification species hint

**Files:**
- Modify: `web/app.py` in `build_recent_notifications`
- Test: `tests/test_web_app.py` in `test_home_notification_setup_displays_configured_topic`
- Include: the approved design document

**Interfaces:**
- Consumes: the existing `notification-setup-menu` UI and home-page test setup.
- Produces: the exact menu label `Daily summaries include all relevant species. Live notifications are sent for wild boar, raccoon, and badger.`

- [x] **Step 1: Add a failing assertion**

Assert that the exact notification explanation appears among the labels under `notification-setup-menu` in `test_home_notification_setup_displays_configured_topic`.

- [x] **Step 2: Run the focused test**

Run from the repository root: `PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -p test_web_app.py -k test_home_notification_setup_displays_configured_topic`
Expected: FAIL because the hint is absent.

- [x] **Step 3: Add the menu label**

Add the exact approved explanation to the existing menu in `web/app.py`. Do not change alert logic.

- [x] **Step 4: Verify tests**

Run from the repository root: `PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -p test_web_app.py -k test_home_notification_setup_displays_configured_topic`
Expected: PASS.

Run from the repository root: `PYTHONPATH=. .venv/bin/python -m unittest discover -s tests`
Expected: PASS, with any environment-dependent skips reported.

- [x] **Step 5: Activate and commit**

Run: `python3 linux/start.py </dev/null`; require exit code `0` and healthy web and visitor endpoints.
Inspect and commit only the design, plan, test, and implementation changes. Follow repository push instructions if the branch is safe to publish.
