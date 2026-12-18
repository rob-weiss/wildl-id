"""Train local encounter probabilities with chronological model comparison."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler

from src.forecasting import activity, weather
from src.forecasting.train import prepare_observations
from src.labelling import label_data
from src.visits import group_visits
from web import camera_map
from web.gallery import RECENT_SPECIES

DEFAULT_OUTPUT = Path("models/activity_forecast/encounter/metadata.json")


def visit_counts(rows: list[dict], hours: pd.DatetimeIndex,
                 location: str, species: str) -> np.ndarray:
    starts = [pd.Timestamp(visit.started_at).floor("h")
              for visit in group_visits(rows).visits
              if visit.location_id == location and visit.species == species]
    return pd.Series(starts, dtype="datetime64[ns, UTC]").value_counts().reindex(
        hours, fill_value=0).to_numpy(dtype=float)


def visit_targets(rows: list[dict], hours: pd.DatetimeIndex,
                  location: str, species: str) -> np.ndarray:
    counts = visit_counts(rows, hours, location, species)
    return (np.convolve(np.append(counts, [0., 0.]), np.ones(3),
                        mode="valid") > 0).astype(int)


def period_masks(times: pd.DatetimeIndex, start: pd.Timestamp,
                 end: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
    return (times + pd.Timedelta(hours=3) <= start,
            (times >= start) & (times + pd.Timedelta(hours=3) <= end))


def export_model(fitted: GradientBoostingClassifier, dimensions: int) -> dict:
    prior = float(fitted.init_.class_prior_[1])
    return {"kind": "boosted", "dimensions": dimensions,
            "intercept": float(np.log(prior / (1 - prior))),
            "learning_rate": fitted.learning_rate,
            "trees": [
                {"left": estimator.tree_.children_left.tolist(),
                 "right": estimator.tree_.children_right.tolist(),
                 "feature": estimator.tree_.feature.tolist(),
                 "threshold": estimator.tree_.threshold.tolist(),
                 "value": estimator.tree_.value[:, 0, 0].tolist()}
                for estimator in fitted.estimators_[:, 0]]}


def fit_model(values: np.ndarray, targets: np.ndarray, kind: str) -> dict:
    dimensions = values.shape[1]
    if len(targets) == 0:
        raise ValueError("No covered training targets")
    if np.unique(targets).size < 2 or targets.sum() < 20:
        return {"kind": "constant", "dimensions": dimensions,
                "probability": float((targets.sum() + .5) / (len(targets) + 1))}
    if kind == "boosted":
        fitted = GradientBoostingClassifier(
            n_estimators=40, learning_rate=.06, max_depth=2,
            min_samples_leaf=40, subsample=.8, random_state=42).fit(values, targets)
        return export_model(fitted, dimensions)
    scaler = StandardScaler().fit(values)
    fitted = LogisticRegression(C=.1, max_iter=1000).fit(
        scaler.transform(values), targets)
    return {"kind": "logistic", "dimensions": dimensions,
            "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "coef": fitted.coef_[0].tolist(), "intercept": float(fitted.intercept_[0])}


def metrics(targets: np.ndarray, probabilities: np.ndarray) -> dict:
    if not len(targets):
        return {"status": "no covered evaluation windows", "windows": 0}
    result = {"windows": len(targets), "positive_windows": int(targets.sum()),
              "brier": float(brier_score_loss(targets, probabilities)),
              "log_loss": float(log_loss(targets, probabilities, labels=[0, 1])),
              "mean_probability": float(probabilities.mean()),
              "observed_frequency": float(targets.mean())}
    if targets.sum():
        top = np.argsort(probabilities, kind="stable")[-max(1, len(targets) // 10):]
        result["top_decile_lift"] = float(targets[top].mean() / targets.mean())
        result["average_precision"] = float(average_precision_score(targets, probabilities))
    bins = np.minimum((probabilities * 10).astype(int), 9)
    result["calibration"] = [
        {"bin": index, "windows": int((bins == index).sum()),
         "predicted": float(probabilities[bins == index].mean()),
         "observed": float(targets[bins == index].mean())}
        for index in range(10) if (bins == index).any()]
    return result


def calibrate(model: dict, targets: np.ndarray, predictions: np.ndarray) -> dict:
    if len(targets) < 100 or targets.sum() < 20 or np.unique(targets).size < 2:
        return model
    probabilities = np.clip(predictions, 1e-6, 1 - 1e-6)
    logits = np.log(probabilities / (1 - probabilities))
    fitted = LogisticRegression(C=1., max_iter=1000).fit(logits[:, None], targets)
    return {**model, "calibration": [float(fitted.coef_[0, 0]),
                                   float(fitted.intercept_[0])]}


def development_folds(times: pd.DatetimeIndex, test_start: pd.Timestamp):
    first = times.min().floor("D") + pd.Timedelta(days=180)
    boundaries = list(pd.date_range(first, test_start - pd.Timedelta(days=60),
                                    freq="120D"))
    last = test_start - pd.Timedelta(days=60)
    if not boundaries or last - boundaries[-1] >= pd.Timedelta(days=60):
        boundaries.append(last)
    for start in boundaries:
        training, evaluation = period_masks(times, start, start + pd.Timedelta(days=60))
        if training.sum() >= 500 and evaluation.any():
            yield start, training, evaluation


def select_species(values: np.ndarray, calendar: np.ndarray, history: np.ndarray,
                   targets: np.ndarray, times: pd.DatetimeIndex,
                   test_start: pd.Timestamp) -> tuple[dict, dict]:
    usable_history = np.isfinite(history).all(axis=1)
    designs = {"seasonal": calendar, "environment_smooth": values,
               "environment_boosted": values,
               "history_boosted": np.column_stack([values, history])}
    collected = {name: [] for name in designs}
    fold_reports = []
    for start, training, evaluation in development_folds(times, test_start):
        fold = {"start": start.isoformat(), "candidates": {}}
        for name, design in designs.items():
            train_mask = training & usable_history if name.startswith("history") else training
            eval_mask = evaluation & usable_history if name.startswith("history") else evaluation
            if train_mask.sum() < 500 or not eval_mask.any():
                fold["candidates"][name] = {"status": "insufficient history"}
                continue
            model = fit_model(design[train_mask], targets[train_mask],
                              "boosted" if name.endswith("boosted") else "smooth")
            probabilities = activity.predict(model, design[eval_mask])
            collected[name].append((np.flatnonzero(eval_mask), probabilities))
            fold["candidates"][name] = metrics(targets[eval_mask], probabilities)
        fold_reports.append(fold)
    final_training = times + pd.Timedelta(hours=3) <= test_start
    test = times >= test_start
    if final_training.sum() < 500:
        raise ValueError("Insufficient chronological training coverage")
    pooled = {}
    for name, parts in collected.items():
        if parts:
            indices = np.concatenate([part[0] for part in parts])
            probabilities = np.concatenate([part[1] for part in parts])
            pooled[name] = (indices, probabilities)
    if not all(name in pooled for name in ("seasonal", "environment_smooth",
                                          "environment_boosted")):
        raise ValueError("Insufficient chronological development coverage")
    selected = min(("seasonal", "environment_smooth", "environment_boosted"),
                   key=lambda name: brier_score_loss(targets[pooled[name][0]], pooled[name][1]))
    use_history = False
    if "history_boosted" in pooled:
        h_indices, h_predictions = pooled["history_boosted"]
        e_indices, e_predictions = pooled[selected]
        common, hp, ep = np.intersect1d(h_indices, e_indices, return_indices=True)
        if len(common):
            use_history = brier_score_loss(targets[common], h_predictions[hp]) + 1e-6 < (
                brier_score_loss(targets[common], e_predictions[ep]))
    # These choices are final before looking at the reserved test period.
    chosen = {"calendar": "seasonal",
              "environment": selected if selected != "seasonal" else None,
              "history": "history_boosted" if use_history else None}
    models, test_reports = {}, {}
    for role, name in chosen.items():
        if name is None:
            models[role] = None
            continue
        available = usable_history if role == "history" else np.ones(len(times), dtype=bool)
        design = designs[name]
        model = fit_model(design[final_training & available],
                          targets[final_training & available],
                          "boosted" if name.endswith("boosted") else "smooth")
        indices, probabilities = pooled[name]
        model = calibrate(model, targets[indices], probabilities)
        activity.validate_model(model, design.shape[1])
        models[role] = model
        prediction = activity.predict(model, design[test & available])
        test_reports[role] = metrics(targets[test & available], prediction)
    # Evaluate the deployed history/environment fallback policy, not only its parts.
    base_role = "environment" if models["environment"] is not None else "calendar"
    base_design = values if base_role == "environment" else calendar
    deployed = activity.predict(models[base_role], base_design[test])
    if models["history"] is not None:
        deployed[usable_history[test]] = activity.predict(
            models["history"], designs["history_boosted"][test & usable_history])
    test_reports["deployed"] = metrics(targets[test], deployed)
    training_rate = (targets[final_training].sum() + .5) / (final_training.sum() + 1)
    test_reports["constant_baseline"] = metrics(
        targets[test], np.full(test.sum(), training_rate))
    same_hour = np.clip(1 - np.exp(-3 * history[:, 2]), 0, 1)
    recent_test = test & usable_history
    test_reports["recent_history_baseline"] = metrics(
        targets[recent_test], same_hour[recent_test])
    return models, {"selected": selected, "history_enabled": bool(use_history),
                    "development": {name: metrics(targets[index], probabilities)
                                    for name, (index, probabilities) in pooled.items()},
                    "folds": fold_reports, "test": test_reports}


def load_weather(path: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    if path.exists():
        frame = pd.read_csv(path, index_col=0, parse_dates=True)
        frame.index = pd.to_datetime(frame.index, utc=True)
        if frame.index.min() <= start and frame.index.max() >= end:
            return frame
    frame = weather.fetch_activity_weather(start.date(), end.date(), archived=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, compression="gzip")
    return frame


def train(labels: Path, output: Path, coverage_path: Path,
          test_days: int = 60) -> dict:
    now = pd.Timestamp.now(tz="UTC")
    rows = label_data.load_rows(labels)
    observations = prepare_observations(rows, now)
    rows = [row for row in rows if label_data.exif_datetime(row) is not None
            and pd.Timestamp(label_data.exif_datetime(row)) <= now]
    cameras = camera_map.read_camera_locations(camera_map.DEFAULT_LOCATIONS)
    sites = [{"location_id": camera.location_id, "latitude": camera.latitude,
              "longitude": camera.longitude, "local_timezone": camera_map.LOCAL_TIMEZONE,
              "timestamp_timezone": "UTC+01:00", "ingestion_delay_hours": 1}
             for camera in cameras]
    names = [site["location_id"] for site in sites]
    intervals = activity.read_coverage(coverage_path)
    if not intervals:
        logging.warning("No uptime intervals: short gaps assume coverage; long gaps are excluded")
    start = observations.timestamp.min().floor("h") - pd.Timedelta(hours=3)
    end = observations.timestamp.max().floor("h") + pd.Timedelta(hours=3)
    logging.info("Loading archived weather from %s to %s", start, end)
    weather_frame = load_weather(output.parent / "weather.csv.gz", start, end)
    test_start = observations.timestamp.max().floor("D") - pd.Timedelta(days=test_days)
    species = sorted(RECENT_SPECIES)
    data = {name: [] for name in species}
    coverage_report = {}
    visits = group_visits(rows).visits
    for site in sites:
        records = observations[observations.location_id == site["location_id"]]
        if records.empty:
            coverage_report[site["location_id"]] = {"status": "no observations"}
            continue
        hours = pd.date_range(records.timestamp.min().floor("h"),
                              records.timestamp.max().floor("h"), freq="h")
        mask = activity.coverage_mask(hours, records.timestamp,
                                      intervals.get(site["location_id"], []))
        window_covered = np.convolve(mask.astype(int), np.ones(3, dtype=int),
                                     mode="valid") == 3
        # Non-overlapping targets; all historical hours still inform context.
        selected = np.flatnonzero(window_covered & (hours[:-2].hour % 3 == 0))
        hourly_weather = weather.select_activity_weather(weather_frame, hours[0],
                                                         len(hours), archived=True,
                                                         require_complete=False)
        calendar = activity.calendar_features(hours, site, names)
        environment = activity.environmental_features(calendar, hourly_weather)
        complete = np.isfinite(environment).all(axis=1)
        skipped_weather = int((~complete[selected]).sum())
        if skipped_weather:
            logging.warning("%s: excluding %s windows with incomplete weather",
                            site["location_id"], skipped_weather)
        selected = selected[complete[selected]]
        coverage_report[site["location_id"]] = {
            "status": "explicit" if site["location_id"] in intervals else "assumed",
            "total_hours": len(hours), "covered_hours": int(mask.sum()),
            "training_windows": len(selected), "skipped_weather_windows": skipped_weather}
        for name in species:
            starts = [pd.Timestamp(visit.started_at).floor("h") for visit in visits
                      if visit.location_id == site["location_id"] and visit.species == name]
            counts = pd.Series(starts, dtype="datetime64[ns, UTC]").value_counts().reindex(
                hours, fill_value=0).to_numpy(dtype=float)
            targets = (np.convolve(np.append(counts, [0., 0.]), np.ones(3),
                                   mode="valid") > 0).astype(int)
            history = activity.history_features(counts, mask)
            data[name].append((environment[selected], calendar[selected],
                               history[selected], targets[selected], hours[selected]))
    models, reports = [], {}
    for name in species:
        logging.info("Evaluating %s", name)
        parts = data[name]
        if not parts:
            raise ValueError("No covered camera data")
        values, calendar, history, targets = [
            np.concatenate([part[i] for part in parts]) for i in range(4)]
        times = pd.DatetimeIndex(np.concatenate([part[4].to_numpy() for part in parts]))
        order = np.argsort(times)
        model, report = select_species(values[order], calendar[order], history[order],
                                       targets[order], times[order], test_start)
        models.append(model)
        reports[name] = report
    bundle = {"schema": 3, "kind": "encounter", "window_hours": 3,
              "species": species, "sites": names, "columns": activity.feature_columns(names),
              "models": models, "training_cutoff": test_start.isoformat(),
              "config": {"sites": sites},
              "coverage": {"status": "explicit" if all(name in intervals for name in names)
                           else "assumed", "max_gap_hours": activity.MAX_GAP_HOURS,
                           "sites": coverage_report},
              "weather": {"historical": "ICON Global fixed 48-hour lead",
                          "live": "latest ICON Global", "latitude": 48.64, "longitude": 9.01,
                          "excluded_variables": {"snow_depth": "missing in ICON archive"}},
              "evaluation": {"test_start": test_start.isoformat(),
                             "test_end": observations.timestamp.max().isoformat(),
                             "metrics": reports},
              "trained_at": now.isoformat()}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(bundle, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(output)
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("labels/human_labels.csv"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--coverage", type=Path, default=Path("labels/observation_coverage.csv"))
    parser.add_argument("--test-days", type=int, default=60)
    args = parser.parse_args()
    if args.test_days < 1:
        parser.error("--test-days must be positive")
    if (args.coverage != Path("labels/observation_coverage.csv")
            and not args.coverage.exists()):
        parser.error("Explicit coverage path does not exist")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    bundle = train(args.labels, args.output, args.coverage, args.test_days)
    print(json.dumps({name: {"selected": report["selected"],
                            "history_enabled": report["history_enabled"],
                            "test": report["test"]}
                      for name, report in bundle["evaluation"]["metrics"].items()}, indent=2))


if __name__ == "__main__":
    main()
