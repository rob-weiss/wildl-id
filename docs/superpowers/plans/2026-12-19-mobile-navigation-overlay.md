# Mobile Navigation Overlay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Keep the page content from shifting sideways for navigation on phone-sized screens.

**Architecture:** Keep the existing desktop-mode mini drawer. At widths of 640px and below, override only the page container's left padding so the fixed 64px icon rail overlays the page instead of shifting it.

**Tech Stack:** Python 3.14, NiceGUI, Quasar, `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-19-mobile-navigation-overlay-design.md`

## Global Constraints

- At widths above 640px, preserve the current space-reserving mini icon rail.
- At widths of 640px and below, keep the 64px rail fixed over the page and remove the page container's left padding.
- Preserve initial visibility, navigation items, desktop toggle behavior, and links.
- Do not add a separate menu button or custom CSS drawer positioning.

## Review Focus

- The mobile override must not change drawer width or its desktop behavior; verify the drawer stays 64px and page padding becomes zero.
- The initially visible mini icon rail remains interactive on mobile; check toggle and link access.
- The existing desktop mini/expanded toggle continues to work; retain its focused test.

---

### Task 1: Make the navigation drawer responsive

**Files:**
- Modify: `web/app.py` in `add_navigation`
- Test: `tests/test_web_app.py` in `test_navigation_starts_as_icon_rail_on_every_page`
- Include: the approved design document

**Interfaces:**
- Consumes: the existing `ui.left_drawer` with `mini`, `mini-width=64`, `width=240`, and `behavior=desktop`.
- Produces: the same drawer and a `max-width: 640px` style that removes page-container left padding.

- [x] **Step 1: Update the focused test**

In `test_navigation_starts_as_icon_rail_on_every_page`, keep the drawer's `behavior=desktop` assertion and verify `user.client.head_html` contains the mobile `max-width: 640px` rule resetting `.q-page-container` left padding. Keep assertions for initial mini state and existing navigation links.

- [x] **Step 2: Run the focused test to verify it fails**

Run: `PYTHONPATH=.:tests .venv/bin/python -m unittest test_web_app.WebAppTests.test_navigation_starts_as_icon_rail_on_every_page`
Expected: FAIL because the mobile page-padding override does not exist.

- [x] **Step 3: Add the narrow-screen overlay style**

In `web/app.py`, add a `max-width: 640px` rule that sets `.q-page-container` left padding to `0 !important`. Keep the drawer's current desktop behavior, mini setting, and widths unchanged.

- [x] **Step 4: Verify tests and responsive browser layout**

Run the focused command from Step 2 and `PYTHONPATH=.:tests .venv/bin/python -m unittest discover -s tests`.
Expected: both pass.

With the app running, check a wide viewport and a 390px viewport. Confirm desktop page padding remains 64px; at 390px, confirm the drawer is 64px wide, page padding is zero, and the rail overlays content. Confirm the navigation toggle and links remain usable.

- [x] **Step 5: Activate and commit**

Run `python3 linux/start.py </dev/null`; confirm ports 8080 and 8081 are healthy and the responsive behavior remains in both modes. Commit only the plan, design, test, and implementation.
