# Data model

- **Language:** `en-GB`, `de`, `swabian`; English default, Swabian fallback
  to German for explicitly missing translations.
- **Catalogue entry:** stable key, English and German wording, optional
  Swabian wording; declared placeholders and plural forms must match.
- **Topic:** language plus independently random identifier in a separate
  private, ignored file. Never persist its value in tracked data or logs.
- **Notification event:** stable event identity, structured event fields,
  optional image attachment, and delivery status per language. Persist each
  confirmed delivery before retrying other destinations.
- **History entry:** one logical event for display; existing `sent`, `title`
  and `message` CSV rows remain readable.
