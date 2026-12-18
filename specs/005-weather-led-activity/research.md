# Research decisions

- Decision: CPU boosted-tree and smooth logistic models, not Hailo inference.
  Rationale: small tabular inputs; the installed accelerator runs supported
  compiled neural networks, not scikit-learn tree ensembles. CPU leaves Hailo
  available to the existing local chat and image workloads.
  Alternatives: neural network compilation adds deployment risk without proven
  skill benefit; deferred until tabular benchmarks justify it.
- Decision: export public scikit-learn tree arrays to JSON, rather than pickle.
  Rationale: no executable deserialization or extra web dependencies.
- Decision: fixed-lead archived weather for retrospective evaluation and latest
  live weather for operation, with this source difference reported.
  Rationale: historical observations cannot stand in for future forecast inputs.
- Decision: three-hour encounter targets and provisional gap-masked coverage.
  Rationale: fewer burst effects and explicit uncertainty until uptime data exists.

Sources checked 2026-12-18:
- https://www.raspberrypi.org/documentation/accessories/ai-hat-plus.html
- https://open-meteo.com/en/docs/previous-runs-api
- https://open-meteo.com/en/docs/single-runs-api
- https://open-meteo.com/en/docs/model-updates
