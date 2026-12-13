# Gallery Example Filters Card Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Replace the green Gallery Example filters card with the neutral status-panel appearance.

**Architecture:** Promote the existing `.status-panel` declaration into shared navigation styles and apply that class to the Example filters card. Add a focused web UI regression test for the card class and shared style.

**Tech Stack:** Python, NiceGUI, unittest.

**Spec:** [2026-12-13-gallery-example-filters-card-design.md](../specs/2026-12-13-gallery-example-filters-card-design.md)

## Global Constraints

- Preserve Gallery filter behavior.
- Preserve unrelated uncommitted changes.
- Keep the status tile appearance unchanged.

## Review Focus

- Gallery page must receive the shared `.status-panel` CSS while `/status` retains the same appearance; cover both in the UI regression test.

---

### Task 1: Reuse the status-panel appearance

**Files:**
- Modify: `web/app.py`
- Modify: `web/gallery.py`
- Test: `tests/test_web_app.py`

**Interfaces:**
- Consumes: Existing `.status-panel` declarations and Gallery Example filters card.
- Produces: `.status-panel` styles available from shared navigation styles and used by the Example filters card.

- [ ] **Step 1: Write the failing test**

Mark the Gallery card `gallery-example-filters`. Add a test asserting it has `status-panel`, lacks `bg-green-50`, and shared navigation CSS includes the existing status-panel border, radius, shadow, and padding declarations.

- [ ] **Step 2: Run the focused test**

Run: `web/.venv/bin/python -m unittest tests.test_web_app.WebAppTests.test_example_filters_card_uses_status_panel_style`
Expected: FAIL because the Gallery card is green and the style is only added on `/status`.

- [ ] **Step 3: Move and apply the shared style**

Move the existing `.status-panel` CSS rule from `status_page` into `add_navigation` shared styles. Replace the Gallery card's green classes with `status-panel`; preserve its width and spacing classes.

- [ ] **Step 4: Run focused and complete web tests**

Run: `web/.venv/bin/python -m unittest tests.test_web_app`
Expected: 143 tests pass.

- [ ] **Step 5: Commit**

Stage only the related test and implementation hunks, preserving any other work in those files.

```bash
git commit -m "fix: use neutral status styling for example filters"
```
