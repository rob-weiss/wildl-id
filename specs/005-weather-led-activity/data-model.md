# Data model

- Visits reuse `src.visits.group_visits`; targets count starts, not photos.
- Coverage CSV: `location_id,start,end,status`; offset-aware UTC boundaries,
  half-open intervals, status `active` or `offline`, no overlapping intervals.
- Assumed coverage spans short inter-capture gaps; long gaps are excluded.
  Explicit intervals override assumptions; forecasts never infer future uptime.
- Model bundle: schema 3, kind `encounter`, window_hours 3, species/sites,
  feature columns, per-species environmental/calendar/history models,
  training cutoff, site config, evaluation and coverage policy.
- Model: constant, standardized logistic, or boosted binary trees, with optional
  probability calibration; all parameters finite and dimensions validated.
- Prediction frame: species, valid_time, encounter_probability, activity_index
  (equal to probability for new models), expected_count (legacy compatibility
  only), method, environment, above_peak false.
- Rolling three-hour windows overlap; sums across hours are not visit counts.
