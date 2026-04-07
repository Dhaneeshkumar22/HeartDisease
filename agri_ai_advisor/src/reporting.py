from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def get_history_path() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "consultations.json"


def load_history() -> list[dict]:
    path = get_history_path()
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def save_assessment(assessment: dict) -> None:
    path = get_history_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    history = load_history()
    history.append(assessment)
    path.write_text(json.dumps(history, indent=2), encoding="utf-8")


def build_history_dataframe(history: list[dict]) -> pd.DataFrame:
    if not history:
        return pd.DataFrame()
    rows = []
    for item in history:
        farm = item["farm"]
        rows.append(
            {
                "generated_at": pd.to_datetime(item["generated_at"]),
                "crop_type": farm["crop_type"],
                "soil_type": farm["soil_type"],
                "season": farm["season"],
                "predicted_disease": item["predicted_disease"],
                "base_confidence": item["base_confidence"],
                "adjusted_pressure": item["adjusted_pressure"],
                "pressure_level": item["pressure_level"],
                "farm_score": item["farm_score"],
                "temperature_c": farm["temperature_c"],
                "humidity_pct": farm["humidity_pct"],
                "rainfall_mm": farm["rainfall_mm"],
                "soil_ph": farm["soil_ph"],
                "pest_count": farm["pest_count"],
            }
        )
    return pd.DataFrame(rows)
