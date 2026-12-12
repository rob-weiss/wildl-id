"""Fit and chronologically evaluate the activity page's Poisson model."""

import argparse
import json
import unicodedata
from datetime import timedelta, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from astral import Observer
from astral.sun import elevation, sun
from sklearn.linear_model import PoissonRegressor

from src.labelling import label_data
from web import camera_map
from web.gallery import RECENT_SPECIES, row_label
from web.predictions import MODEL_COLUMNS


def prepare_observations(rows, now):
    observations = []
    for row in rows:
        image = unicodedata.normalize("NFC", row["image_file"].strip())
        location = unicodedata.normalize("NFC", row["location_id"].strip())
        stamp = pd.Timestamp(row["timestamp_exif"])
        if not image or not location or pd.isna(stamp):
            raise ValueError("Missing image identity, camera, or EXIF timestamp")
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize(timezone(timedelta(hours=1)))
        stamp = stamp.tz_convert("UTC")
        if stamp <= now:
            observations.append((location, image, stamp, row_label(row)))
    frame = pd.DataFrame(
        observations, columns=["location_id", "image_file", "timestamp", "species"]
    )
    if frame.empty:
        raise ValueError("No observations at or before training time")
    if (frame.groupby(["location_id", "image_file"]).timestamp.nunique() > 1).any():
        raise ValueError("Conflicting timestamps for an image")
    return frame.drop_duplicates(["location_id", "image_file", "species"])


def split_origins(origins, cutoff):
    return origins + pd.Timedelta(hours=24) <= cutoff, origins >= cutoff


def sample_origins(start, end):
    return pd.date_range(
        (start + pd.Timedelta(hours=169)).ceil("D"),
        end - pd.Timedelta(hours=24),
        freq="25h",
    )


@lru_cache(maxsize=8)
def calendar_features(start, periods, latitude, longitude, local_timezone):
    hours = pd.date_range(start, periods=periods, freq="h")
    observer = Observer(latitude, longitude)
    local = hours.tz_convert(local_timezone)
    solar = {}
    calendar = []
    for stamp, clock in zip(hours, local):
        if clock.date() not in solar:
            daylight = sun(observer, date=clock.date(), tzinfo=local_timezone)
            solar[clock.date()] = (
                daylight["sunset"] - daylight["sunrise"]
            ).total_seconds() / 3600
        calendar.append(
            [
                np.sin(2 * np.pi * clock.hour / 24),
                np.cos(2 * np.pi * clock.hour / 24),
                np.sin(2 * np.pi * (clock.day_of_year - 1) / 365.25),
                np.cos(2 * np.pi * (clock.day_of_year - 1) / 365.25),
                elevation(observer, stamp.to_pydatetime()),
                solar[clock.date()],
            ]
        )
    return np.asarray(calendar)


def build_examples(hours, counts, origins, site):
    if not len(hours) or not len(origins):
        return np.empty((0, 10)), np.empty(0), pd.DatetimeIndex([], tz="UTC")
    local = hours.tz_convert(site["local_timezone"])
    calendar = calendar_features(
        hours[0],
        len(hours),
        site["latitude"],
        site["longitude"],
        site["local_timezone"],
    )
    positions = hours.get_indexer(origins)
    features, targets, timestamps = [], [], []
    for origin, position in zip(origins, positions):
        end = position - site.get("ingestion_delay_hours", 1)
        if position < 0 or end < 168 or position + 24 > len(hours):
            continue
        past = counts[end - 168 : end]
        past_hours = local.hour[end - 168 : end]
        future_hours = local.hour[position : position + 24]
        same_hour = np.array(
            [
                past[past_hours == hour].mean()
                if (past_hours == hour).any()
                else past.mean()
                for hour in future_hours
            ]
        )
        features.append(
            np.column_stack(
                [
                    np.arange(1, 25),
                    calendar[position : position + 24],
                    same_hour,
                    np.full(24, past[-24:].mean()),
                    np.full(24, past.mean()),
                ]
            )
        )
        targets.append(counts[position : position + 24])
        timestamps.extend([origin] * 24)
    if not features:
        return np.empty((0, 10)), np.empty(0), pd.DatetimeIndex([], tz="UTC")
    return np.vstack(features), np.concatenate(targets), pd.DatetimeIndex(timestamps)


def fit_species(values, sites, targets):
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale == 0] = 1
    design = np.column_stack([(values - mean) / scale, sites])
    model = PoissonRegressor(alpha=1.0, max_iter=1000).fit(design, targets)
    return {
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coef": model.coef_.tolist(),
        "intercept": float(model.intercept_),
    }


def predict(model, values, sites):
    design = np.column_stack([(values - model["mean"]) / model["scale"], sites])
    return np.exp(design @ model["coef"] + model["intercept"])


def evaluate_predictions(targets, baseline, prediction):
    baseline_mae = float(np.mean(np.abs(baseline - targets)))
    model_mae = float(np.mean(np.abs(prediction - targets)))
    baseline_mse = float(np.mean((baseline - targets) ** 2))
    model_mse = float(np.mean((prediction - targets) ** 2))
    return {
        "baseline_mae": baseline_mae,
        "poisson_mae": model_mae,
        "baseline_mse": baseline_mse,
        "poisson_mse": model_mse,
        "status": "poisson" if model_mse < baseline_mse else "baseline",
    }


def evaluate_sites(names, indices, targets, baseline, prediction, training_positives):
    enabled, metrics = [], {}
    for index, name in enumerate(names):
        selected = indices == index
        positive = int((targets[selected] > 0).sum())
        if training_positives[index] < 30 or selected.sum() < 14 * 24 or positive < 5:
            metrics[name] = {"status": "insufficient support"}
            continue
        result = evaluate_predictions(
            targets[selected], baseline[selected], prediction[selected]
        )
        result["validation_hours"] = int(selected.sum())
        result["validation_positive_hours"] = positive
        metrics[name] = result
        if result["status"] == "poisson":
            enabled.append(name)
    return enabled, metrics


def train(csv_path, output, validation_days=60):
    now = pd.Timestamp.now(tz="UTC")
    observations = prepare_observations(label_data.load_rows(csv_path), now)
    cameras = camera_map.read_camera_locations(camera_map.DEFAULT_LOCATIONS)
    sites = [
        {
            "location_id": camera.location_id,
            "latitude": camera.latitude,
            "longitude": camera.longitude,
            "local_timezone": camera_map.LOCAL_TIMEZONE,
            "timestamp_timezone": "UTC+01:00",
            "ingestion_delay_hours": 1,
        }
        for camera in cameras
    ]
    names = [site["location_id"] for site in sites]
    species = sorted(RECENT_SPECIES)
    cutoff = observations.timestamp.max().floor("D") - pd.Timedelta(days=validation_days)
    data = {name: [] for name in species}
    references = {}
    for site_index, site in enumerate(sites):
        records = observations.loc[observations.location_id == site["location_id"]]
        if records.empty:
            references[site["location_id"]] = [0.0] * len(species)
            continue
        # Exclude partially observed first and last hours.
        start = records.timestamp.min().floor("h") + pd.Timedelta(hours=1)
        end = records.timestamp.max().floor("h")
        hours = pd.date_range(start, end, freq="h", inclusive="left")
        origins = sample_origins(start, end)
        references[site["location_id"]] = []
        records = records.assign(hour=records.timestamp.dt.floor("h"))
        for name in species:
            hourly = records.loc[records.species == name].groupby("hour").size()
            counts = hourly.reindex(hours, fill_value=0).to_numpy(dtype=float)
            values, targets, times = build_examples(hours, counts, origins, site)
            encoded = np.zeros((len(values), len(sites)))
            encoded[:, site_index] = 1
            data[name].append((values, targets, times, encoded))
            references[site["location_id"]].append(
                float(counts.max()) if len(counts) else 0.0
            )
    models, metrics = [], {}
    for name in species:
        parts = data[name]
        values = np.concatenate([part[0] for part in parts])
        targets = np.concatenate([part[1] for part in parts])
        times = pd.to_datetime(
            np.concatenate([part[2].to_numpy() for part in parts]), utc=True
        )
        encoded = np.concatenate([part[3] for part in parts])
        training, validation = split_origins(times, cutoff)
        if (
            training.sum() < 30 * 24
            or (targets[training] > 0).sum() < 30
            or not validation.any()
        ):
            models.append(None)
            metrics[name] = {"status": "insufficient support"}
            continue
        candidate = fit_species(values[training], encoded[training], targets[training])
        predicted = predict(candidate, values[validation], encoded[validation])
        metrics[name] = evaluate_predictions(
            targets[validation], values[validation, 7], predicted
        )
        metrics[name]["validation_hours"] = int(validation.sum())
        metrics[name]["validation_positive_hours"] = int(
            (targets[validation] > 0).sum()
        )
        enabled, site_metrics = evaluate_sites(
            names,
            encoded[validation].argmax(axis=1),
            targets[validation],
            values[validation, 7],
            predicted,
            [
                (targets[training & (encoded[:, i] == 1)] > 0).sum()
                for i in range(len(names))
            ],
        )
        metrics[name]["sites"] = site_metrics
        metrics[name]["status"] = "poisson" if enabled else "baseline"
        model = fit_species(values, encoded, targets) if enabled else None
        if model is not None:
            model["enabled_sites"] = enabled
        models.append(model)
    bundle = {
        "schema": 1,
        "kind": "poisson",
        "include_weather": False,
        "include_moon": False,
        "columns": MODEL_COLUMNS,
        "species": species,
        "sites": names,
        "models": models,
        "references": references,
        "training_cutoff": now.isoformat(),
        "config": {"sites": sites},
        "evaluation": {"cutoff": cutoff.isoformat(), "metrics": metrics},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("labels/human_labels.csv"))
    parser.add_argument(
        "--output", type=Path,
        default=Path("models/activity_forecast/poisson/metadata.json"),
    )
    parser.add_argument("--validation-days", type=int, default=60)
    args = parser.parse_args()
    if args.validation_days < 1:
        parser.error("--validation-days must be positive")
    print(json.dumps(train(args.labels, args.output, args.validation_days), indent=2))


if __name__ == "__main__":
    main()
