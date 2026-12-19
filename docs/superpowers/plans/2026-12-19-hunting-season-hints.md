# Collapsed Hunting-Season Hints Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Show huntable species opening or ending within 28 days in the collapsed landing-page season summary.

**Architecture:** Keep current-season icons and add a separate forecast element beneath them. Derive openings and endings from the existing season entries, group by species, and refresh the forecast with the existing midnight update.

**Tech Stack:** Python 3.14, NiceGUI, `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-19-hunting-season-hints-design.md`

## Global Constraints

- Show opening countdowns for starts 1–28 days ahead and omit species huntable today.
- Show active species ending within 28 days, counting the last legal day as one remaining day.
- Group duplicate season entries by species; use the latest end among entries active today.
- Preserve current icons, chart dates, legal notes, and expanded chart behavior.
- Hide forecasts outside the displayed hunting-year range.

## Review Focus

- A start exactly 28 days away remains included; an opening tomorrow says `opens in 1 day`.
- A species with multiple current season entries appears once and uses its latest ending date.
- The final legal day says `1 day left (last day today)`; the day before says `2 days left`.
- Species outside `HUNTABLE_SPECIES` never appear in either forecast group.
- Midnight refresh updates both active icons and countdown text; dates outside the chart year show no forecast.

---

### Task 1: Add collapsed season forecasts

**Files:**
- Modify: `web/app.py` in `build_hunting_seasons`
- Test: `tests/test_web_app.py` in hunting-season summary tests and the scoped home-thumbnail label test
- Include: the approved design document

**Interfaces:**
- Consumes: the existing `seasons` entries `(species, label, dates, season_start, season_end)`, `HUNTABLE_SPECIES`, `species_emoji`, and `refresh_today`.
- Produces: a marked `hunting-summary-forecast` element and a `summary_forecast(today: date) -> str` renderer.

- [ ] **Step 1: Write failing tests**

Add focused tests asserting:
- On 30 Sep 2026, marten, hare, and pigeon open in 1 day.
- On 3 Sep 2026, those same species open in 28 days.
- On 30 Dec 2026, badger and hare have 2 days left; on 31 Dec, each has `1 day left (last day today)`.
- Crow ends on 15 Jan 2027 and has 16 days left on 31 Dec 2026.
- Badger appears once despite multiple active season entries.
- Forecast excludes non-huntable species and is empty outside the chart period.
- The existing midnight refresh updates forecast countdowns as well as current icons.

Scope the existing `test_home_shows_both_labels_even_without_box` species-label assertion to `thumbnail-info`; notification help copy elsewhere on the page names fox too.

- [ ] **Step 2: Run the focused tests**

Run from the repository root: `PYTHONPATH=.:tests .venv/bin/python -m unittest test_web_app.WebAppTests.test_hunting_summary_lists_openings test_web_app.WebAppTests.test_hunting_summary_counts_endings_inclusively test_web_app.WebAppTests.test_hunting_summary_filters_species_and_chart_range test_web_app.WebAppTests.test_hunting_summary_refreshes_at_midnight`
Expected: FAIL because the forecast element and renderer do not exist.

- [ ] **Step 3: Implement the forecast**

In `web/app.py`, generate two compact lines from the existing season entries. Use next opening start per species for non-active species; for active species, use the latest last-legal-day among current entries. Count starts by date difference and remaining season days inclusively. Use `species_emoji`, render an empty state when no dates qualify, and refresh this marked element at midnight.

- [ ] **Step 4: Verify focused and full tests**

Run the focused tests from Step 2.
Expected: PASS.

Run from the repository root: `PYTHONPATH=. .venv/bin/python -m unittest discover -s tests`
Expected: PASS, with any environment-dependent skips reported.

- [ ] **Step 5: Activate and commit**

Run: `python3 linux/start.py </dev/null`; require exit code `0` and healthy web and visitor endpoints. Confirm the collapsed summary displays forecast lines in both modes.
Inspect and commit only this plan, design, test, and implementation. Follow repository push instructions if the branch is safe to publish.
