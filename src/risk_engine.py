from __future__ import annotations

from typing import Any

import pandas as pd

from src.model import FEATURE_COLUMNS, predict_patient_risk
from src.recommendations import generate_recommendations, get_risk_level


def clamp(value: float, minimum: float = 0.01, maximum: float = 0.99) -> float:
    return max(minimum, min(maximum, value))


def compute_lifestyle_adjustment(lifestyle: dict[str, Any]) -> tuple[float, list[str], int]:
    adjustment = 0.0
    drivers: list[str] = []
    score = 100

    if lifestyle["smoking_status"] == "current":
        adjustment += 0.12
        score -= 18
        drivers.append("Current smoking habit increases cardiovascular strain.")
    elif lifestyle["smoking_status"] == "former":
        adjustment += 0.04
        score -= 6
        drivers.append("Past smoking history still contributes mild residual risk.")
    if lifestyle["exercise_days"] <= 1:
        adjustment += 0.07
        score -= 12
        drivers.append("Low physical activity reduces protective heart-health benefit.")
    elif lifestyle["exercise_days"] >= 5:
        adjustment -= 0.04
        score += 5
    if lifestyle["diet_quality"] == "poor":
        adjustment += 0.08
        score -= 12
        drivers.append("Poor food habits suggest higher long-term cholesterol and metabolic risk.")
    elif lifestyle["diet_quality"] == "average":
        adjustment += 0.02
        score -= 3
    elif lifestyle["diet_quality"] == "excellent":
        adjustment -= 0.03
        score += 6
    if lifestyle["fruit_veg_servings"] < 3:
        adjustment += 0.04
        score -= 7
        drivers.append("Low fruit and vegetable intake may weaken protective diet quality.")
    if lifestyle["sleep_hours"] < 6:
        adjustment += 0.05
        score -= 6
        drivers.append("Insufficient sleep may worsen blood pressure and stress response.")
    elif lifestyle["sleep_hours"] >= 7:
        adjustment -= 0.02
        score += 2
    if lifestyle["stress_level"] >= 8:
        adjustment += 0.07
        score -= 10
        drivers.append("High stress level can negatively influence blood pressure and heart rhythm.")
    elif lifestyle["stress_level"] <= 3:
        adjustment -= 0.01
        score += 2
    if lifestyle["bmi"] >= 30:
        adjustment += 0.08
        score -= 10
        drivers.append("BMI is in the obesity range, which raises cardio-metabolic risk.")
    elif lifestyle["bmi"] < 18.5:
        adjustment += 0.02
        score -= 2
    if lifestyle["family_history"] == "yes":
        adjustment += 0.06
        score -= 8
        drivers.append("Family history indicates inherited predisposition.")
    if lifestyle["alcohol_per_week"] >= 10:
        adjustment += 0.03
        score -= 4
    if lifestyle["water_intake_liters"] < 1.5:
        adjustment += 0.01
        score -= 2
    if lifestyle["screen_time_hours"] >= 10:
        adjustment += 0.02
        score -= 3
    if lifestyle["medication_adherence"] == "poor":
        adjustment += 0.06
        score -= 10
        drivers.append("Poor medication adherence weakens prevention and disease control.")
    elif lifestyle["medication_adherence"] == "partial":
        adjustment += 0.03
        score -= 5

    return adjustment, drivers, max(0, min(100, score))


def build_summary(risk_level: str, adjusted_probability: float, risk_drivers: list[str]) -> str:
    driver_summary = (
        "No strong additional lifestyle triggers were detected."
        if not risk_drivers
        else "Key factors: " + " ".join(risk_drivers[:3])
    )
    return (
        f"The user falls into the {risk_level.lower()} risk category with an adjusted "
        f"estimated probability of {adjusted_probability:.1%}. {driver_summary}"
    )


def assess_patient(medical: dict[str, Any], lifestyle: dict[str, Any]) -> dict[str, Any]:
    input_frame = pd.DataFrame([medical])[FEATURE_COLUMNS]
    prediction, base_probability = predict_patient_risk(input_frame)
    adjustment, lifestyle_drivers, lifestyle_score = compute_lifestyle_adjustment(lifestyle)
    adjusted_probability = clamp(base_probability + adjustment)
    risk_level = get_risk_level(adjusted_probability)
    recommendations = generate_recommendations(patient={**medical, **lifestyle}, probability=adjusted_probability)

    medical_drivers = []
    if medical["trestbps"] >= 140:
        medical_drivers.append("Resting blood pressure is elevated.")
    if medical["chol"] >= 240:
        medical_drivers.append("Cholesterol is above the preferred range.")
    if medical["oldpeak"] >= 2:
        medical_drivers.append("ST depression suggests greater exercise-related strain.")
    if medical["exang"] == 1:
        medical_drivers.append("Exercise-induced angina is present.")
    if medical["ca"] >= 2:
        medical_drivers.append("Multiple vessels appear affected.")

    all_drivers = medical_drivers + lifestyle_drivers
    if not all_drivers:
        all_drivers.append("Current measurements look comparatively balanced.")

    return {
        "prediction": prediction,
        "base_probability": round(base_probability, 4),
        "adjusted_probability": round(adjusted_probability, 4),
        "risk_level": risk_level,
        "lifestyle_score": lifestyle_score,
        "medical": medical,
        "lifestyle": lifestyle,
        "risk_drivers": all_drivers,
        "recommendations": recommendations,
        "summary": build_summary(risk_level, adjusted_probability, all_drivers),
        "generated_at": pd.Timestamp.utcnow().isoformat(),
    }
