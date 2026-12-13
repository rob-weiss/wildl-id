# Data Model: Daily Data Consistency

- **Image identity**: NFC-normalized location and unchanged image filename,
  matching `label_data.image_key`.
- **Inventory path**: Relative path under the local images root or cloud
  images prefix. Compare paths exactly.
- **Check result**: completion timestamp, outcome (`complete` or `failed`),
  finding categories with counts and up to ten examples, and a failure
  description without credentials.
