from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


CROP_TYPES = ["Rice", "Wheat", "Tomato", "Cotton", "Maize", "Potato"]
SOIL_TYPES = ["Loamy", "Clay", "Sandy", "Silty"]
SEASONS = ["Kharif", "Rabi", "Zaid"]
DISEASE_LABELS = [
    "Healthy",
    "Leaf Blight",
    "Powdery Mildew",
    "Rust",
    "Bacterial Spot",
    "Nutrient Stress",
]

EXPECTED_COLUMNS = [
    "crop_type",
    "soil_type",
    "season",
    "temperature_c",
    "humidity_pct",
    "rainfall_mm",
    "soil_ph",
    "nitrogen",
    "phosphorus",
    "potassium",
    "soil_moisture_pct",
    "leaf_spot_severity",
    "yellowing_pct",
    "pest_count",
    "sunlight_hours",
    "target",
]


def get_dataset_path() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "agriculture.csv"


def _infer_label(row: dict[str, float | str]) -> str:
    crop = str(row["crop_type"])
    humidity = float(row["humidity_pct"])
    temperature = float(row["temperature_c"])
    rainfall = float(row["rainfall_mm"])
    soil_moisture = float(row["soil_moisture_pct"])
    leaf_spot = float(row["leaf_spot_severity"])
    yellowing = float(row["yellowing_pct"])
    pest_count = float(row["pest_count"])
    soil_ph = float(row["soil_ph"])
    nitrogen = float(row["nitrogen"])

    if crop in {"Tomato", "Potato"} and humidity > 80 and leaf_spot > 55 and soil_moisture > 58:
        return "Leaf Blight"
    if humidity > 84 and 20 <= temperature <= 30 and soil_moisture > 62:
        return "Powdery Mildew"
    if crop in {"Wheat", "Cotton"} and 18 <= temperature <= 29 and yellowing > 35 and humidity < 62:
        return "Rust"
    if pest_count > 22 and temperature > 28 and yellowing > 30:
        return "Bacterial Spot"
    if rainfall < 45 and soil_moisture < 30 and (yellowing > 42 or nitrogen < 35 or soil_ph < 5.4):
        return "Nutrient Stress"
    return "Healthy"


def generate_demo_dataset(rows: int = 900, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    labels = rng.choice(
        DISEASE_LABELS,
        size=rows,
        p=[0.28, 0.16, 0.16, 0.14, 0.13, 0.13],
    )

    records: list[dict[str, float | str | int]] = []
    for label in labels:
        row: dict[str, float | str | int]
        if label == "Leaf Blight":
            row = {
                "crop_type": rng.choice(["Tomato", "Potato"]),
                "soil_type": rng.choice(["Loamy", "Clay"]),
                "season": rng.choice(["Kharif", "Zaid"]),
                "temperature_c": round(float(rng.uniform(24, 34)), 1),
                "humidity_pct": round(float(rng.uniform(80, 96)), 1),
                "rainfall_mm": round(float(rng.uniform(90, 230)), 1),
                "soil_ph": round(float(rng.uniform(5.6, 7.0)), 1),
                "nitrogen": int(rng.integers(35, 85)),
                "phosphorus": int(rng.integers(25, 70)),
                "potassium": int(rng.integers(28, 75)),
                "soil_moisture_pct": round(float(rng.uniform(58, 82)), 1),
                "leaf_spot_severity": round(float(rng.uniform(58, 95)), 1),
                "yellowing_pct": round(float(rng.uniform(18, 55)), 1),
                "pest_count": int(rng.integers(4, 18)),
                "sunlight_hours": round(float(rng.uniform(4, 8)), 1),
            }
        elif label == "Powdery Mildew":
            row = {
                "crop_type": rng.choice(CROP_TYPES),
                "soil_type": rng.choice(SOIL_TYPES),
                "season": rng.choice(SEASONS),
                "temperature_c": round(float(rng.uniform(20, 30)), 1),
                "humidity_pct": round(float(rng.uniform(84, 97)), 1),
                "rainfall_mm": round(float(rng.uniform(60, 180)), 1),
                "soil_ph": round(float(rng.uniform(5.8, 7.4)), 1),
                "nitrogen": int(rng.integers(30, 85)),
                "phosphorus": int(rng.integers(25, 65)),
                "potassium": int(rng.integers(25, 70)),
                "soil_moisture_pct": round(float(rng.uniform(62, 86)), 1),
                "leaf_spot_severity": round(float(rng.uniform(22, 68)), 1),
                "yellowing_pct": round(float(rng.uniform(12, 40)), 1),
                "pest_count": int(rng.integers(2, 14)),
                "sunlight_hours": round(float(rng.uniform(3, 7)), 1),
            }
        elif label == "Rust":
            row = {
                "crop_type": rng.choice(["Wheat", "Cotton"]),
                "soil_type": rng.choice(["Loamy", "Sandy", "Silty"]),
                "season": rng.choice(["Rabi", "Zaid"]),
                "temperature_c": round(float(rng.uniform(18, 29)), 1),
                "humidity_pct": round(float(rng.uniform(35, 61)), 1),
                "rainfall_mm": round(float(rng.uniform(25, 100)), 1),
                "soil_ph": round(float(rng.uniform(5.8, 7.6)), 1),
                "nitrogen": int(rng.integers(32, 78)),
                "phosphorus": int(rng.integers(22, 62)),
                "potassium": int(rng.integers(24, 68)),
                "soil_moisture_pct": round(float(rng.uniform(28, 55)), 1),
                "leaf_spot_severity": round(float(rng.uniform(18, 55)), 1),
                "yellowing_pct": round(float(rng.uniform(36, 78)), 1),
                "pest_count": int(rng.integers(3, 16)),
                "sunlight_hours": round(float(rng.uniform(6, 10)), 1),
            }
        elif label == "Bacterial Spot":
            row = {
                "crop_type": rng.choice(["Tomato", "Cotton", "Maize"]),
                "soil_type": rng.choice(SOIL_TYPES),
                "season": rng.choice(SEASONS),
                "temperature_c": round(float(rng.uniform(28, 38)), 1),
                "humidity_pct": round(float(rng.uniform(55, 84)), 1),
                "rainfall_mm": round(float(rng.uniform(30, 140)), 1),
                "soil_ph": round(float(rng.uniform(5.6, 7.6)), 1),
                "nitrogen": int(rng.integers(28, 82)),
                "phosphorus": int(rng.integers(18, 58)),
                "potassium": int(rng.integers(22, 66)),
                "soil_moisture_pct": round(float(rng.uniform(32, 66)), 1),
                "leaf_spot_severity": round(float(rng.uniform(26, 70)), 1),
                "yellowing_pct": round(float(rng.uniform(30, 72)), 1),
                "pest_count": int(rng.integers(22, 40)),
                "sunlight_hours": round(float(rng.uniform(6, 11)), 1),
            }
        elif label == "Nutrient Stress":
            row = {
                "crop_type": rng.choice(CROP_TYPES),
                "soil_type": rng.choice(["Sandy", "Silty", "Loamy"]),
                "season": rng.choice(SEASONS),
                "temperature_c": round(float(rng.uniform(22, 37)), 1),
                "humidity_pct": round(float(rng.uniform(30, 72)), 1),
                "rainfall_mm": round(float(rng.uniform(5, 55)), 1),
                "soil_ph": round(float(rng.uniform(4.6, 5.8)), 1),
                "nitrogen": int(rng.integers(12, 34)),
                "phosphorus": int(rng.integers(8, 26)),
                "potassium": int(rng.integers(10, 32)),
                "soil_moisture_pct": round(float(rng.uniform(10, 30)), 1),
                "leaf_spot_severity": round(float(rng.uniform(4, 38)), 1),
                "yellowing_pct": round(float(rng.uniform(42, 88)), 1),
                "pest_count": int(rng.integers(0, 14)),
                "sunlight_hours": round(float(rng.uniform(7, 12)), 1),
            }
        else:
            row = {
                "crop_type": rng.choice(CROP_TYPES),
                "soil_type": rng.choice(SOIL_TYPES),
                "season": rng.choice(SEASONS),
                "temperature_c": round(float(rng.uniform(18, 31)), 1),
                "humidity_pct": round(float(rng.uniform(45, 78)), 1),
                "rainfall_mm": round(float(rng.uniform(40, 160)), 1),
                "soil_ph": round(float(rng.uniform(5.9, 7.3)), 1),
                "nitrogen": int(rng.integers(40, 95)),
                "phosphorus": int(rng.integers(28, 70)),
                "potassium": int(rng.integers(30, 82)),
                "soil_moisture_pct": round(float(rng.uniform(34, 62)), 1),
                "leaf_spot_severity": round(float(rng.uniform(0, 28)), 1),
                "yellowing_pct": round(float(rng.uniform(0, 24)), 1),
                "pest_count": int(rng.integers(0, 12)),
                "sunlight_hours": round(float(rng.uniform(5, 10)), 1),
            }

        inferred_label = _infer_label(row)
        row["target"] = label if rng.random() > 0.06 else inferred_label
        records.append(row)
    return pd.DataFrame(records)


def load_agriculture_data() -> tuple[pd.DataFrame, str]:
    dataset_path = get_dataset_path()
    if dataset_path.exists():
        df = pd.read_csv(dataset_path)
        missing = [column for column in EXPECTED_COLUMNS if column not in df.columns]
        if missing:
            raise ValueError("Dataset is missing required columns: " + ", ".join(missing))
        return df[EXPECTED_COLUMNS].copy(), f"Loaded real dataset from {dataset_path}"
    return generate_demo_dataset(), "Using built-in synthetic agriculture dataset for the demo."
