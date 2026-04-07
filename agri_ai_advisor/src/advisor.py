from __future__ import annotations

from typing import Any

import pandas as pd

from src.model import FEATURE_COLUMNS, predict_disease
from src.recommendations import generate_recommendations, get_pesticide_guidance, get_pressure_level, suggest_suitable_crops


def clamp(value: float, minimum: float = 0.02, maximum: float = 0.98) -> float:
    return max(minimum, min(maximum, value))


def compute_environment_adjustment(farm: dict[str, Any]) -> tuple[float, list[str], int]:
    adjustment = 0.0
    drivers: list[str] = []
    farm_score = 100

    if farm["humidity_pct"] > 82:
        adjustment += 0.08
        farm_score -= 10
        drivers.append("High humidity can accelerate fungal disease development.")
    if farm["soil_moisture_pct"] > 65:
        adjustment += 0.06
        farm_score -= 8
        drivers.append("Wet soil profile increases stress and pathogen survival risk.")
    if farm["soil_moisture_pct"] < 28:
        adjustment += 0.07
        farm_score -= 10
        drivers.append("Low soil moisture is stressing the crop and weakening recovery.")
    if farm["leaf_spot_severity"] > 55:
        adjustment += 0.10
        farm_score -= 12
        drivers.append("Leaf spot severity is already high on visible foliage.")
    if farm["yellowing_pct"] > 45:
        adjustment += 0.07
        farm_score -= 8
        drivers.append("Yellowing suggests nutrient imbalance or disease-related stress.")
    if farm["pest_count"] > 20:
        adjustment += 0.08
        farm_score -= 10
        drivers.append("Pest count is above a comfortable threshold for field stability.")
    if farm["nitrogen"] < 35 or farm["potassium"] < 30:
        adjustment += 0.05
        farm_score -= 7
        drivers.append("Nutrient support looks weak for strong plant defense.")
    if 5.8 <= farm["soil_ph"] <= 7.2:
        adjustment -= 0.02
        farm_score += 3
    else:
        adjustment += 0.03
        farm_score -= 4
        drivers.append("Soil pH is outside the most comfortable band for many crops.")

    return adjustment, drivers, max(0, min(100, farm_score))


def build_summary(predicted_disease: str, pressure_level: str, adjusted_pressure: float, drivers: list[str]) -> str:
    leading_driver = drivers[0] if drivers else "field conditions are relatively balanced"
    return (
        f"The model points to {predicted_disease.lower()} with a {pressure_level.lower()} pressure band "
        f"at {adjusted_pressure:.1%} estimated field pressure. Main driver: {leading_driver}"
    )


def assess_farm(farm: dict[str, Any]) -> dict[str, Any]:
    input_frame = pd.DataFrame([farm])[FEATURE_COLUMNS]
    predicted_disease, base_confidence, probability_map = predict_disease(input_frame)
    adjustment, environment_drivers, farm_score = compute_environment_adjustment(farm)
    adjusted_pressure = clamp(base_confidence + adjustment)
    pressure_level = get_pressure_level(adjusted_pressure)
    suitable_crops = suggest_suitable_crops(farm)
    pesticide_guidance = get_pesticide_guidance(predicted_disease)
    recommendations = generate_recommendations(
        farm=farm,
        predicted_disease=predicted_disease,
        pressure_level=pressure_level,
    )

    crop_specific_drivers: list[str] = []
    if predicted_disease == "Leaf Blight":
        crop_specific_drivers.append("Hot and wet leaf conditions align with blight-like symptoms.")
    if predicted_disease == "Powdery Mildew":
        crop_specific_drivers.append("Dense humidity and canopy moisture match mildew-friendly weather.")
    if predicted_disease == "Rust":
        crop_specific_drivers.append("Yellowing with moderate temperature aligns with rust pressure.")
    if predicted_disease == "Bacterial Spot":
        crop_specific_drivers.append("Pest activity and warm weather can amplify bacterial spread.")
    if predicted_disease == "Nutrient Stress":
        crop_specific_drivers.append("The field shows a stronger nutrient and moisture stress pattern than infection.")

    drivers = crop_specific_drivers + environment_drivers
    if not drivers:
        drivers.append("Current crop, soil, and weather inputs are comparatively stable.")

    return {
        "predicted_disease": predicted_disease,
        "base_confidence": round(base_confidence, 4),
        "adjusted_pressure": round(adjusted_pressure, 4),
        "pressure_level": pressure_level,
        "farm_score": farm_score,
        "farm": farm,
        "drivers": drivers,
        "recommendations": recommendations,
        "pesticide_guidance": pesticide_guidance,
        "suitable_crops": suitable_crops,
        "summary": build_summary(predicted_disease, pressure_level, adjusted_pressure, drivers),
        "probability_map": probability_map,
        "generated_at": pd.Timestamp.utcnow().isoformat(),
    }
