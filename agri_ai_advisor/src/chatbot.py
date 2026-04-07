from __future__ import annotations

from typing import Any


def _context_lines(assessment: dict[str, Any] | None) -> list[str]:
    if not assessment:
        return [
            "No farm analysis has been run yet, so I am answering with general agriculture guidance.",
            "Run a diagnosis first if you want crop-specific advice from the assistant.",
        ]
    farm = assessment["farm"]
    return [
        f"Latest field context: {farm['crop_type']} crop in {farm['soil_type'].lower()} soil during {farm['season']}.",
        f"Predicted issue: {assessment['predicted_disease']} at {assessment['adjusted_pressure']:.1%} field pressure.",
    ]


def generate_ai_reply(question: str, assessment: dict[str, Any] | None = None) -> str:
    question_lower = question.lower().strip()
    lines = _context_lines(assessment)

    if any(keyword in question_lower for keyword in ["disease", "problem", "infect", "blight", "mildew", "rust"]):
        if assessment:
            lines.append(
                f"The strongest signal right now is {assessment['predicted_disease']}. "
                f"Watch these drivers: {'; '.join(assessment['drivers'][:3])}."
            )
            lines.append("Priority action: start with field sanitation, irrigation control, and symptom scouting before broad spraying.")
        else:
            lines.append("Disease diagnosis depends on crop type, weather, leaf symptoms, and pest pressure. Upload those factors for a sharper answer.")
        return "\n\n".join(lines)

    if any(keyword in question_lower for keyword in ["pesticide", "spray", "medicine", "fungicide", "bactericide"]):
        if assessment:
            lines.append("Suggested spray direction from the current analysis:")
            lines.extend(assessment["pesticide_guidance"])
            lines.append("Use pesticides only after checking label approval, dose, interval, and waiting period for your crop.")
        else:
            lines.append("Do not choose a pesticide only by name. First confirm whether the issue is fungal, bacterial, pest-related, or nutritional.")
        return "\n\n".join(lines)

    if any(keyword in question_lower for keyword in ["crop", "suitable", "best crop", "which crop"]):
        if assessment:
            crops = ", ".join(assessment["suitable_crops"]) or "Rice, Maize, and Tomato"
            lines.append(f"Based on your current soil-weather profile, the best-fit crops are: {crops}.")
            lines.append("Choose the final crop after checking water availability, local market demand, and seed suitability.")
        else:
            lines.append("Best crop choice depends mainly on soil pH, rainfall, temperature, sunlight, and soil type.")
        return "\n\n".join(lines)

    if any(keyword in question_lower for keyword in ["soil", "ph", "fertilizer", "nutrient", "npk"]):
        if assessment:
            farm = assessment["farm"]
            lines.append(
                f"Soil review: pH {farm['soil_ph']}, N {farm['nitrogen']}, P {farm['phosphorus']}, K {farm['potassium']}."
            )
            lines.append("Keep fertilizer balanced and avoid overcorrecting one nutrient without a fresh soil test.")
        else:
            lines.append("For soil management, start with pH balance, organic matter improvement, and split nutrient application.")
        return "\n\n".join(lines)

    if any(keyword in question_lower for keyword in ["weather", "rain", "temperature", "humidity", "climate"]):
        if assessment:
            farm = assessment["farm"]
            lines.append(
                f"Weather pressure is influenced by {farm['temperature_c']} C temperature, "
                f"{farm['humidity_pct']}% humidity, and {farm['rainfall_mm']} mm rainfall."
            )
            lines.append("High humidity and prolonged wetness usually raise fungal pressure faster than temperature alone.")
        else:
            lines.append("Weather risk usually rises when high humidity combines with poor airflow and long leaf wetness duration.")
        return "\n\n".join(lines)

    if any(keyword in question_lower for keyword in ["prevent", "avoid", "protect", "safe"]):
        lines.append("Best prevention plan: start with healthy seed, balanced nutrition, clean irrigation, good spacing, and regular scouting.")
        lines.append("Prevention works best when you act before symptoms spread across the full canopy.")
        return "\n\n".join(lines)

    lines.append("I can help with crop disease, suitable crops, pesticide direction, soil health, or weather risk.")
    lines.append("Ask something like: What disease is likely, which crop suits this soil, or what spray direction is safer?")
    return "\n\n".join(lines)
