import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from src.labelling import train_sex


def reviewed_rows(per_sex):
    return [
        {
            "location_id": "camera",
            "image_file": f"{sex}{index}.jpg",
            "timestamp_exif": f"2025-05-{index % 28 + 1:02d}T06:00:00",
            "class": "roe deer",
            "box": "[0.5, 0.5, 0.2, 0.2]",
            "manual_sex": sex,
        }
        for sex in ("female", "male")
        for index in range(per_sex)
    ]


class TrainSexTests(unittest.TestCase):
    def test_only_human_reviewed_roe_deer_are_training_rows(self):
        row = reviewed_rows(1)[0]
        rows = [
            row,
            {**row, "manual_sex": "", "sex": "male"},
            {**row, "manual_sex": "unknown"},
            {**row, "manual_label": "fox"},
            {**row, "box": ""},
        ]
        self.assertEqual(train_sex.training_rows(rows), [row])

    def test_refuses_to_train_on_too_few_reviewed_images(self):
        with self.assertRaisesRegex(SystemExit, "female 3, male 3"):
            train_sex.check_enough(reviewed_rows(3))
        train_sex.check_enough(reviewed_rows(train_sex.MIN_PER_SEX))
        train_sex.check_enough(reviewed_rows(5), 5)

    def test_head_learns_separable_crops_and_is_saved(self):
        targets = np.array([0, 1] * 50)
        groups = np.arange(100) // 2
        embeddings = np.random.default_rng(0).normal(size=(100, 8))
        embeddings[:, 0] += targets * 8
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "run"
            metrics = train_sex.train_head(embeddings, targets, groups, output)
            saved = np.load(output / "head.npz")
            predicted = embeddings @ saved["coefficients"] + saved["intercept"] > 0
            self.assertGreater((predicted == targets).mean(), 0.95)
            self.assertGreater(metrics["balanced_accuracy"], 0.95)
            self.assertEqual(
                json.loads((output / "metadata.json").read_text())["classes"],
                ["female", "male"],
            )


if __name__ == "__main__":
    unittest.main()
