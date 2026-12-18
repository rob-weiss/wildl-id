# Validation

From the project root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m unittest \
  tests.test_activity_forecast tests.test_activity_training \
  tests.test_web_predictions tests.test_forecast_weather tests.test_forecast_astronomy
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m src.forecasting.train_activity
python3 linux/start.py </dev/null
curl -f http://127.0.0.1:8080/health
curl -f http://127.0.0.1:8081/health
```

Inspect `/predictions` in both modes. Quiet cameras must remain available,
probabilities must stay in [0, 1], and weather outages must visibly switch to
calendar fallback. Inspect final test metrics without claiming guaranteed skill.
