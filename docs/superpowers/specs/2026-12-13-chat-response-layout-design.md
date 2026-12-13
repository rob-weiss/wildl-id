# Chat Response Layout Design

## Intent

Make the sightings chat easier to scan and reduce vertical space between a question and its answer.

## Goals

- Keep the gallery link inside the assistant's response message.
- Show verified facts inside that response, collapsed by default.
- Align the assistant's response to the right.
- Show the gallery link and verified facts only after streaming completes.
- Compact the user's prompt bubble vertically.
- Put example queries below the gallery-search guidance with clear typographic hierarchy.
- Preserve native NiceGUI chat bubbles and streaming behavior.

## Chosen approach

Keep `ui.chat_message`, mark the assistant message as sent so it aligns right, and stream commentary into its body. After a successful stream, add the gallery link and collapsed `Verified facts` expansion to that same body. Do not show either item when streaming fails. Scope compact vertical padding to sent bubbles on this chat page. Render search guidance before examples in muted, emphasized typography.

## Alternatives considered

- Use the native chat bubble with a nested body: preserves current chat semantics and stream updates; selected.
- Replace it with custom HTML: offers tighter control but adds markup, sanitization, and accessibility risks.

## Scope and constraints

- Preserve facts, model prompts, query parsing, gallery URL generation, and error handling.
- Keep verified facts authoritative and clearly labeled; keep model commentary marked unverified.
- Keep gallery links and verified facts hidden until streaming completes successfully.
- Do not alter unrelated user changes.
