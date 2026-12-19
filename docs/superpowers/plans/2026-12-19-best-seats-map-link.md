# Best-seats Map Link Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give landing-page visitors a clear link from “Best seats now” to the full map details.

**Architecture:** Add a labeled NiceGUI link beside the existing best-seats heading. Reuse the `/map` route and leave the compact ranking and map page unchanged.

**Tech Stack:** Python 3.14, NiceGUI, `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-19-best-seats-map-link-design.md`

## Global Constraints

- The link text is `View details on map` and its target is `/map`.
- Keep the link beside the `Best seats now` heading.
- Do not change map data, ranking behavior, or navigation.

## Review Focus

None beyond the requirements themselves: the focused test verifies the exact link text and `/map` target, while the implementation places it beside the heading.

---

### Task 1: Link the home best-seats section to map details

**Files:**
- Modify: `web/camera_map.py` in `build_best_seats`
- Test: `tests/test_web_app.py` in `test_home_map_below_best_seats_uses_one_day_and_five_wind_hours`
- Include: the approved design document

**Interfaces:**
- Consumes: the existing `/map` page and `build_best_seats(csv_path: Path)`.
- Produces: a visible `ui.link("View details on map", "/map")` beside the section heading.

- [ ] **Step 1: Add a failing assertion**

In the existing home map test, find the link by its exact label, assert its `href` is `/map`, and assert it renders between the heading and compact map.

- [ ] **Step 2: Run the focused test**

Run: `PYTHONPATH=.:tests .venv/bin/python -m unittest test_web_app.WebAppTests.test_home_map_below_best_seats_uses_one_day_and_five_wind_hours`
Expected: FAIL because the link is not present.

- [ ] **Step 3: Add the link**

In `web/camera_map.py`, render the heading and link in one row before the ranking container is built. Keep the link text and route exact.

- [ ] **Step 4: Verify the focused test and full suite**

Run the focused command from Step 2 and `PYTHONPATH=.:tests .venv/bin/python -m unittest discover -s tests`.
Expected: both pass.

- [ ] **Step 5: Activate and commit**

Run `python3 linux/start.py </dev/null`; confirm ports 8080 and 8081 are healthy and the home page exposes the map link. Commit only the plan, design, test, and implementation.
