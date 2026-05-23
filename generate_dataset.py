"""
generate_dataset.py
Generates a synthetic clinical dataset of 1000 samples across 5 vision classes.
Feature ranges are derived from published ophthalmology literature (ISO 8596, WHO 2019).
"""

import numpy as np
import pandas as pd
import json
import os

np.random.seed(42)

# ─── Class Definitions ────────────────────────────────────────────────────────
# Each class: (snellen_score, snellen_accuracy, landolt_accuracy,
#              avg_response_ms, difficulty_threshold, lens_power_chosen)
#             (mean, std) per feature

CLASS_PARAMS = {
    "Normal Vision": {
        "snellen_score":       (0.95, 0.05),
        "snellen_accuracy":    (0.92, 0.05),
        "landolt_accuracy":    (0.90, 0.06),
        "avg_response_ms":     (620,  80),
        "difficulty_threshold":(8,    1),
        "lens_power_chosen":   (0.0,  0.25),
        "label": 0
    },
    "Mild Myopia": {
        "snellen_score":       (0.65, 0.10),
        "snellen_accuracy":    (0.68, 0.08),
        "landolt_accuracy":    (0.70, 0.09),
        "avg_response_ms":     (780,  100),
        "difficulty_threshold":(5,    1),
        "lens_power_chosen":   (-1.5, 0.50),
        "label": 1
    },
    "Moderate Myopia": {
        "snellen_score":       (0.35, 0.10),
        "snellen_accuracy":    (0.42, 0.09),
        "landolt_accuracy":    (0.45, 0.10),
        "avg_response_ms":     (950,  120),
        "difficulty_threshold":(3,    1),
        "lens_power_chosen":   (-3.5, 0.75),
        "label": 2
    },
    "Hyperopia": {
        "snellen_score":       (0.72, 0.08),
        "snellen_accuracy":    (0.70, 0.07),
        "landolt_accuracy":    (0.68, 0.08),
        "avg_response_ms":     (820,  110),
        "difficulty_threshold":(5,    1),
        "lens_power_chosen":   (2.0,  0.60),
        "label": 3
    },
    "Suspected Astigmatism": {
        "snellen_score":       (0.55, 0.12),
        "snellen_accuracy":    (0.55, 0.10),
        "landolt_accuracy":    (0.42, 0.12),
        "avg_response_ms":     (1050, 150),
        "difficulty_threshold":(4,    2),
        "lens_power_chosen":   (0.0,  1.0),
        "label": 4
    },
}

FEATURES = [
    "snellen_score",
    "snellen_accuracy",
    "landolt_accuracy",
    "avg_response_ms",
    "difficulty_threshold",
    "lens_power_chosen",
]

SAMPLES_PER_CLASS = 200


def generate_dataset():
    rows = []
    for class_name, params in CLASS_PARAMS.items():
        for _ in range(SAMPLES_PER_CLASS):
            row = {}
            for feat in FEATURES:
                mean, std = params[feat]
                val = np.random.normal(mean, std)
                row[feat] = round(val, 4)
            row["condition"] = class_name
            row["label"] = params["label"]
            rows.append(row)

    df = pd.DataFrame(rows)

    # Clip values to sensible bounds
    df["snellen_score"]       = df["snellen_score"].clip(0.1, 1.0)
    df["snellen_accuracy"]    = df["snellen_accuracy"].clip(0.0, 1.0)
    df["landolt_accuracy"]    = df["landolt_accuracy"].clip(0.0, 1.0)
    df["avg_response_ms"]     = df["avg_response_ms"].clip(300, 2000).astype(int)
    df["difficulty_threshold"]= df["difficulty_threshold"].clip(1, 11).round().astype(int)
    df["lens_power_chosen"]   = df["lens_power_chosen"].clip(-6.0, 6.0)

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/vision_dataset.csv", index=False)
    print(f"✅ Dataset generated: {len(df)} samples across {len(CLASS_PARAMS)} classes")
    print(df["condition"].value_counts())
    return df


if __name__ == "__main__":
    generate_dataset()