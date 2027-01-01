"""Train a roe deer sex head on top of the species classifier.

The fine-tuned DeepFaune backbone stays frozen and the species model is not changed.
Each animal crop becomes one embedding, and a logistic regression separates female
from male. Only human decisions (`manual_sex`) are used, so review images first.

Each run writes to models/sex_roe_deer_<date>/:
- head.npz        coefficients and intercept; a positive score means male
- metadata.json   sample counts and cross-validated accuracy

Usage:
    uv run src/labelling/train_sex.py [--min-per-sex N]
"""

import argparse
import json
from ast import literal_eval
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

try:
    from . import label_data
except ImportError:
    import label_data

CLASSES = ["female", "male"]
MIN_PER_SEX = 100
FOLDS = 5
CONFIDENT = 0.8
SEED = 42


def training_rows(rows):
    return [
        row
        for row in rows
        if str(row.get("manual_sex") or "").strip() in CLASSES
        and label_data.sexed_species(row)
        and row.get("box")
    ]


def check_enough(rows, minimum=MIN_PER_SEX):
    counts = {sex: sum(row["manual_sex"] == sex for row in rows) for sex in CLASSES}
    if min(counts.values()) < minimum:
        found = ", ".join(f"{sex} {count}" for sex, count in counts.items())
        raise SystemExit(
            f"Not enough reviewed roe deer images: {found}; "
            f"need {minimum} of each. Review more on the Review page."
        )


def train_head(embeddings, targets, groups, output_dir):
    """Cross-validate by visit, then fit on everything and save the head."""
    model = LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000)
    probabilities = cross_val_predict(
        model,
        embeddings,
        targets,
        groups=groups,
        cv=StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED),
        method="predict_proba",
    )
    predicted = probabilities.argmax(axis=1)
    confident = probabilities.max(axis=1) >= CONFIDENT
    metrics = {
        "balanced_accuracy": float(balanced_accuracy_score(targets, predicted)),
        "confident_share": float(confident.mean()),
        "confident_accuracy": (
            float((predicted == targets)[confident].mean()) if confident.any() else None
        ),
    }
    model.fit(embeddings, targets)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True)
    np.savez(
        output_dir / "head.npz",
        coefficients=model.coef_[0],
        intercept=model.intercept_[0],
    )
    metadata = {
        "classes": CLASSES,
        "samples": {sex: int((targets == i).sum()) for i, sex in enumerate(CLASSES)},
        "confidence_threshold": CONFIDENT,
        **metrics,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--min-per-sex",
        type=int,
        default=MIN_PER_SEX,
        help=f"reviewed images needed per sex, at least {FOLDS} "
        f"(default {MIN_PER_SEX}; fewer gives an unreliable model)",
    )
    minimum = parser.parse_args().min_per_sex
    if minimum < FOLDS:
        parser.error(f"--min-per-sex must be at least {FOLDS}")
    rows = training_rows(
        label_data.load_rows(label_data.REPO_DIR / "labels/human_labels.csv")
    )
    check_enough(rows, minimum)

    # Imported late so that the checks above do not wait for the model libraries.
    import pandas as pd
    import torch
    from PIL import Image
    from tqdm import tqdm

    try:
        from . import finetune_classifier
        from .organize_images import image_paths, nfc
    except ImportError:
        import finetune_classifier
        from organize_images import image_paths, nfc

    indexed = image_paths()
    rows = [
        {**row, "path": indexed[key]}
        for row in rows
        if (key := (nfc(row["location_id"]), row["image_file"])) in indexed
    ]
    check_enough(rows, minimum)

    weights = label_data.latest_weights(label_data.REPO_DIR / "models")
    if weights is None:
        raise SystemExit("No fine-tuned species classifier found in models/.")
    model, _, transform = finetune_classifier.load_finetuned_classifier(weights)

    embeddings = []
    with torch.inference_mode():
        for row in tqdm(rows, desc="Embedding crops"):
            with Image.open(row["path"]) as image:
                crop = finetune_classifier.crop_box(
                    image.convert("RGB"), literal_eval(row["box"])
                )
            features = model.forward_features(transform(crop).unsqueeze(0))
            embeddings.append(model.forward_head(features, pre_logits=True)[0].numpy())

    for row in rows:
        row.setdefault("timestamp_exif", "")
    output_dir = (
        label_data.REPO_DIR / f"models/sex_roe_deer_{datetime.now():%Y%m%d-%H%M%S}"
    )
    metrics = train_head(
        np.stack(embeddings),
        np.array([CLASSES.index(row["manual_sex"]) for row in rows]),
        finetune_classifier.assign_sequence_groups(pd.DataFrame(rows)),
        output_dir,
    )
    print(json.dumps(metrics, indent=2))
    print(f"Saved {output_dir}")


if __name__ == "__main__":
    main()
