# Home Gallery Link Layout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Match the first section's gallery links to the map-details link and keep both actions together at narrow widths.

**Architecture:** Put the “Last 24 hours” heading and an unshrinkable pair of actions in one wrapping row. Give both links the map link's `text-sm` class.

**Tech Stack:** Python 3.14, NiceGUI, `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-19-home-gallery-link-layout-design.md`

## Global Constraints

- Keep the exact labels and `/gallery` and `/review` destinations.
- Keep “Review labels” conditional on `show_review`.
- Both links use `text-sm` and wrap below the heading together.
- Do not change gallery controls or page behavior.

## Review Focus

- At narrow widths, the whole action group moves below the heading; test that the heading row wraps and the link group does not shrink.
- Both links retain their text size and destinations; test their classes and `href` values.
- `Review labels` remains conditional on `show_review`; the existing `test_visitor_home_hides_review_link` covers this.

---

### Task 1: Group and style first-section links

**Files:**
- Modify: `web/gallery.py` in `build_recent_gallery`
- Test: `tests/test_web_app.py` in a focused recent-gallery header test
- Include: the approved design document

**Interfaces:**
- Consumes: the existing `show_review` option and links to `/gallery` and `/review`.
- Produces: marked heading and action rows for the wrapping header, with both actions using `text-sm`.

- [ ] **Step 1: Write a failing test**

Add `test_recent_gallery_links_match_header_style_and_wrap_together`. Assert that:
- The marked heading row has `flex-wrap`.
- The marked links group has `shrink-0`.
- Both marked links exist, use `text-sm`, and target `/gallery` and `/review`.

- [ ] **Step 2: Run the focused test**

Run: `PYTHONPATH=.:tests .venv/bin/python -m unittest test_web_app.WebAppTests.test_recent_gallery_links_match_header_style_and_wrap_together`
Expected: FAIL because the responsive heading and grouped link markers do not exist.

- [ ] **Step 3: Implement the layout**

In `web/gallery.py`, place the heading and a nested links row in a full-width wrapping row. Give the nested row `shrink-0`; apply `text-sm` to each link. Keep `show_review` conditional.

- [ ] **Step 4: Verify focused and full tests**

Run the focused command from Step 2 and `PYTHONPATH=.:tests .venv/bin/python -m unittest discover -s tests`.
Expected: both pass.

- [ ] **Step 5: Activate and commit**

Run `python3 linux/start.py </dev/null`; confirm ports 8080 and 8081 are healthy and both links render beside the heading at wide widths. Commit only the plan, design, test, and implementation.
