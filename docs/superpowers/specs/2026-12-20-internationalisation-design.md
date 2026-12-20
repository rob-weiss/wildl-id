# Interface and notification languages

## Intent and scope

Offer British English, German and Swabian throughout the web interface, while
keeping chat and gallery filter language and behaviour unchanged. Allow people
to receive future notifications in their chosen language. Historical
notifications need not be translated.

## Approaches

- **Shared translation catalogue and separate notification topics:** keep
  translatable text in one editable file, use a per-browser language choice,
  and publish a translated notification to each language's topic. This is the
  selected approach.
- **Interface translations only:** simpler, but notifications remain in
  English and do not meet the requested outcome.
- **One notification topic for all languages:** simpler topic management, but
  cannot deliver one chosen language to each subscriber.

## Design

- Replace user-facing interface strings with language-aware lookups, including
  accessible labels, dynamic messages, species names and chart text. Keep
  underlying species identifiers and stored records unchanged.
- Keep chat and filter prompts, examples, parser behaviour and responses in
  English. Preserve existing German aliases. Identify these areas clearly so
  that a translated interface does not imply other input languages work.
- Use one translation catalogue for English, German and Swabian, with German
  fallback for missing Swabian entries. Validate keys, placeholders and plural
  forms. Swabian wording needs review by a local speaker.
- Store the interface language independently for each browser. Changing it
  reloads the current page; English is the default.
- Preserve the current date and time layout, time zone and day punctuation.
  Translate month abbreviations for German and Swabian.
- First migrate the current notification sender from Secret Service to the
  existing private topic file. Disable notification delivery during the
  transition. Create three independently random topic names, each in its own
  private file, and remove the old topic after the replacement is verified.
- Send each new sighting or daily summary in all three languages. Record
  delivery per event and topic, retry failed topics without intentionally
  resending successful ones, and report partial failures. ntfy cannot guarantee
  exactly-once delivery if the sender fails after a server accepts a request.
- Show one logical notification per event in the application, not three.
  Preserve historical notifications. Show subscription instructions for the
  selected language; changing the interface language does not change existing
  ntfy subscriptions.
- Maintain the current access model and avoid exposing additional services or
  ports. Topic names must not enter source control, logs or test output.
- Test both private and visitor modes, language isolation, date formatting,
  translation validation, notification failures and retries, and existing
  read-only restrictions. Follow the documented restart procedure after
  runtime changes.

## Exclusions

Multilingual chat and natural-language filter parsing, translation of old
notifications, and automatic migration of users' ntfy subscriptions.
