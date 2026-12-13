# Chat Response Layout Design

## Intent

Make the sightings chat easier to scan and reduce vertical space between a question and its answer.

## Goals

- Keep the gallery link inside the assistant's response message.
- Show verified facts inside that response, collapsed by default.
- Compact the user's prompt bubble vertically.
- Put example queries below the gallery-search guidance with clear typographic hierarchy.
- Preserve native NiceGUI chat bubbles and streaming behavior.

## Chosen approach

Keep `ui.chat_message` and stream the commentary as today. Place commentary, gallery link, and a collapsed `Verified facts` expansion inside one nested content container in the assistant bubble. Scope compact vertical padding to sent prompt bubbles on this chat page. Render the search guidance first, followed by examples in muted, emphasized typography.

## Alternatives considered

- Use the native chat bubble with a nested body: preserves current chat semantics and stream updates; selected.
- Replace it with custom HTML: offers tighter control but adds markup, sanitization, and accessibility risks.

## Scope and constraints

- Preserve facts, model prompts, query parsing, gallery URL generation, and error handling.
- Keep verified facts authoritative and clearly labeled; keep model commentary marked unverified.
- Do not alter unrelated user changes.
