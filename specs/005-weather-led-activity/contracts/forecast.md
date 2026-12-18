# Forecast contract

`python -m src.forecasting.train_activity` reads canonical labels and optional
coverage CSV, writes a local JSON checkpoint and weather cache, and prints
chronological probability evaluation. Invalid inputs fail explicitly.

`forecast_next24` preserves its call interface and returns all seven species
for 24 future hourly starting times. Schema 3 uses three-hour encounter
probabilities; schemas 1/2 preserve their legacy image-count behavior.

`/predictions` shows encounter probabilities, overlapping window duration,
coverage assumptions and source/fallback status. All cameras remain eligible
even without recent records. Both administrator and visitor modes use it.
