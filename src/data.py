from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]


def get_dataset_path() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "heart.csv"


def generate_demo_dataset(rows: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(29, 78, size=rows)
    sex = rng.integers(0, 2, size=rows)
    cp = rng.integers(0, 4, size=rows)
    trestbps = np.clip(rng.normal(132, 17, size=rows).round(), 90, 200).astype(int)
    chol = np.clip(rng.normal(244, 45, size=rows).round(), 120, 420).astype(int)
    fbs = rng.binomial(1, 0.16, size=rows)
    restecg = rng.integers(0, 3, size=rows)
    thalach = np.clip(rng.normal(151, 22, size=rows).round(), 71, 202).astype(int)
    exang = rng.binomial(1, 0.33, size=rows)
    oldpeak = np.clip(rng.normal(1.0, 1.1, size=rows), 0.0, 6.2).round(1)
    slope = rng.integers(0, 3, size=rows)
    ca = rng.integers(0, 5, size=rows)
    thal = rng.integers(0, 4, size=rows)

    risk_score = (
        0.04 * (age - 50)
        + 0.02 * (trestbps - 130)
        + 0.015 * (chol - 220)
        - 0.025 * (thalach - 150)
        + 0.5 * sex
        + 0.8 * exang
        + 0.9 * oldpeak
        + 0.35 * ca
        + 0.25 * fbs
        + 0.18 * (cp == 3)
    )
    probability = 1 / (1 + np.exp(-risk_score))
    target = rng.binomial(1, np.clip(probability, 0.02, 0.98))

    return pd.DataFrame(
        {
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal,
            "target": target,
        }
    )


def load_heart_data() -> tuple[pd.DataFrame, str]:
    dataset_path = get_dataset_path()
    if dataset_path.exists():
        df = pd.read_csv(dataset_path)
        missing = [column for column in EXPECTED_COLUMNS if column not in df.columns]
        if missing:
            raise ValueError(
                "The dataset is missing required columns: " + ", ".join(missing)
            )
        return df[EXPECTED_COLUMNS].copy(), f"Loaded real dataset from {dataset_path}"

    return (
        generate_demo_dataset(),
        "Using synthetic demo dataset because data/heart.csv was not found.",
    )

