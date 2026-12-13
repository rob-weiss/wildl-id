# Chat Response Layout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Improve chat guidance, align assistant replies right, and show verified facts and the gallery link only after streaming completes.

**Architecture:** Keep NiceGUI's native chat messages and streaming. Mark the assistant reply as sent, stream commentary into its body, then append the gallery link and collapsed facts only after successful completion. Scope compact padding to sent bubbles on the sightings-chat page.

**Tech Stack:** Python, NiceGUI, unittest.

**Spec:** [2026-12-13-chat-response-layout-design.md](../specs/2026-12-13-chat-response-layout-design.md)

## Global Constraints

- Preserve facts, model prompts, query parsing, gallery URL generation, and error handling.
- Keep verified facts authoritative and clearly labeled; keep model commentary marked unverified.
- Do not show the gallery link or facts until streaming succeeds.
- Do not alter unrelated user changes.

## Review Focus

- Each reply must have exactly one assistant message containing both the gallery link and collapsed facts; cover the descendant structure in a web UI test.
- Assistant replies must align right; gallery link and facts stay absent during streaming and after interruption.
- Prompt compression must affect only sent prompt bubbles on the sightings chat page; cover the scoped style rule in a web UI test.
- Search guidance must precede the examples; cover rendered element order in a web UI test.

---

### Task 1: Refine sightings chat layout

**Files:**
- Modify: `web/sightings_chat.py`
- Test: `tests/test_web_app.py`
- Update: `docs/superpowers/specs/2026-12-13-chat-response-layout-design.md`

**Interfaces:**
- Consumes: Existing `prepare_answer`, streamed `commentary.set_text`, validated gallery query URL, and `ui.chat_message`.
- Produces: One assistant chat message containing streamed commentary, a matching-gallery link, and collapsed verified facts; examples below gallery-search guidance.

- [ ] **Step 1: Write failing tests**

Add tests that:
- Submit a question, then assert the assistant response's descendants include the gallery link and a collapsed `Verified facts` expansion.
- Assert the assistant message is sent/right-aligned and those elements appear only after successful streaming.
- Assert interrupted streams do not show the gallery link or verified facts.
- Assert the example text is below the gallery-search guidance.
- Assert compact padding is scoped to the sent-message bubble inside the sightings-chat transcript.

- [ ] **Step 2: Run the focused tests**

Run:

```bash
web/.venv/bin/python -m unittest \
  tests.test_web_app.WebAppTests.test_chat_response_contains_facts_and_gallery_link \
  tests.test_web_app.WebAppTests.test_chat_examples_follow_search_guidance \
  tests.test_web_app.WebAppTests.test_chat_prompt_uses_compact_padding \
  tests.test_web_app.WebAppTests.test_sightings_chat_shows_loading_and_streams_before_completion \
  tests.test_web_app.WebAppTests.test_sightings_chat_reports_interrupted_stream
```
Expected: FAIL because assistant alignment is left-biased and the gallery link and facts appear before streaming ends.

- [ ] **Step 3: Update the chat layout**

In `web/sightings_chat.py`, place the guidance before examples, style examples with a clear muted typographic hierarchy, and mark the assistant message as sent. Stream commentary into its body; append the gallery link and collapsed facts only after a successful stream. Add a transcript-scoped style for sent-message vertical padding.

- [ ] **Step 4: Run focused and complete web tests**

Run: `web/.venv/bin/python -m unittest tests.test_web_app`
Expected: All tests pass.

- [ ] **Step 5: Commit**

Stage only this task's code, tests, and design/plan docs. Preserve unrelated work.

```bash
git commit -m "fix: refine sightings chat response layout"
```
