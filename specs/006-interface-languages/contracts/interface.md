# Interface contracts

- Language choice is browser-specific, persists across page navigation and
  does not alter other sessions. Unknown language values fall back to English.
- The same date remains in the same order and time zone; translated month
  abbreviations change only the month text.
- Chat and filter prompts, grammar, examples and responses remain English;
  pre-existing accepted aliases remain accepted.
- A notification event produces one message per configured language topic.
  Partial failures are reported and acknowledged destinations are not
  intentionally retried. Uncertain acknowledgements may produce duplicates.
- A notification appears once in the app. Existing history remains readable.
- A selected UI language presents its own topic subscription instructions.
  Changing the website language does not alter an ntfy subscription.
