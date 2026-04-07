from __future__ import annotations


def get_pressure_level(probability: float) -> str:
    if probability < 0.35:
        return "Low"
    if probability < 0.68:
        return "Moderate"
    return "High"


def get_pesticide_guidance(predicted_disease: str) -> list[str]:
    guidance = {
        "Leaf Blight": [
            "Prefer a copper-based fungicide or mancozeb-class product after checking the label for your crop.",
            "Remove heavily infected leaves and avoid overhead irrigation during late evening.",
        ],
        "Powdery Mildew": [
            "Use a sulfur-based or triazole-compatible fungicide only according to local agricultural guidance.",
            "Improve spacing and airflow so the canopy dries faster after humidity spikes.",
        ],
        "Rust": [
            "Use a rust-labeled fungicide with a rotation plan to reduce resistance build-up.",
            "Scout lower leaves first and remove volunteer plants around the field margin.",
        ],
        "Bacterial Spot": [
            "Use only bactericide options approved for the crop in your area, often copper-based mixes.",
            "Disinfect tools, reduce leaf wetness, and avoid handling wet foliage.",
        ],
        "Nutrient Stress": [
            "This looks more like crop stress than a pathogen issue, so confirm deficiency before spraying.",
            "Correct soil nutrition and irrigation first instead of starting with pesticide use.",
        ],
        "Healthy": [
            "No immediate pesticide spray is suggested from this assessment.",
            "Keep scouting twice weekly so you spray only when symptoms and thresholds justify it.",
        ],
    }
    return guidance.get(predicted_disease, guidance["Healthy"])


def suggest_suitable_crops(farm: dict) -> list[str]:
    scores = {
        "Rice": 0,
        "Wheat": 0,
        "Tomato": 0,
        "Cotton": 0,
        "Maize": 0,
        "Potato": 0,
    }

    soil_ph = farm["soil_ph"]
    rainfall = farm["rainfall_mm"]
    temperature = farm["temperature_c"]
    sunlight = farm["sunlight_hours"]
    soil_type = farm["soil_type"]
    moisture = farm["soil_moisture_pct"]

    if 5.5 <= soil_ph <= 6.8 and rainfall >= 120 and soil_type in {"Clay", "Loamy"}:
        scores["Rice"] += 4
    if 6.0 <= soil_ph <= 7.5 and 16 <= temperature <= 28 and 40 <= rainfall <= 140:
        scores["Wheat"] += 4
    if 6.0 <= soil_ph <= 7.2 and 20 <= temperature <= 32 and sunlight >= 6:
        scores["Tomato"] += 4
    if 5.8 <= soil_ph <= 8.0 and temperature >= 24 and 45 <= rainfall <= 140:
        scores["Cotton"] += 4
    if 5.7 <= soil_ph <= 7.5 and 18 <= temperature <= 34 and 40 <= rainfall <= 160:
        scores["Maize"] += 4
    if 5.0 <= soil_ph <= 6.6 and 14 <= temperature <= 25 and moisture >= 38:
        scores["Potato"] += 4

    if soil_type == "Loamy":
        for crop in ["Tomato", "Maize", "Potato"]:
            scores[crop] += 1
    if soil_type == "Sandy":
        scores["Cotton"] += 1
    if rainfall > 180:
        scores["Rice"] += 1
    if sunlight > 8:
        scores["Cotton"] += 1
        scores["Tomato"] += 1
    if moisture < 30:
        scores["Wheat"] += 1
        scores["Cotton"] += 1

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [crop for crop, score in ordered if score > 0][:3]


def generate_recommendations(farm: dict, predicted_disease: str, pressure_level: str) -> list[str]:
    advice: list[str] = []

    if farm["soil_ph"] < 5.8:
        advice.append("Soil is acidic. Consider lime or pH-balancing inputs after a soil-test confirmation.")
    elif farm["soil_ph"] > 7.6:
        advice.append("Soil pH is high. Add organic matter and choose nutrient forms that work better in alkaline fields.")

    if farm["nitrogen"] < 35:
        advice.append("Nitrogen is low. Split nitrogen application instead of one heavy dose to reduce stress.")
    if farm["phosphorus"] < 25:
        advice.append("Phosphorus looks limited. Support root health with a balanced basal dose.")
    if farm["potassium"] < 30:
        advice.append("Potassium is low. Potassium support can improve disease tolerance and water regulation.")
    if farm["soil_moisture_pct"] < 28:
        advice.append("Soil moisture is low. Move to lighter and more frequent irrigation instead of long gaps.")
    if farm["humidity_pct"] > 82:
        advice.append("Humidity is very high. Improve airflow and reduce canopy wetness to slow disease spread.")
    if farm["pest_count"] > 20:
        advice.append("Pest pressure is elevated. Inspect the underside of leaves and follow threshold-based control.")
    if farm["leaf_spot_severity"] > 50:
        advice.append("Leaf symptoms are already advanced. Isolate the worst-affected area and monitor spread daily.")

    advice.extend(get_pesticide_guidance(predicted_disease))

    if pressure_level == "High":
        advice.append("This field needs close follow-up over the next 3 to 5 days because disease pressure is high.")
    elif pressure_level == "Moderate":
        advice.append("The field is watch-list level. Re-check the crop after the next irrigation or weather change.")
    else:
        advice.append("Current field pressure looks manageable. Focus on prevention and regular scouting.")

    advice.append("Always verify pesticide label, dosage, waiting period, and local extension guidance before spraying.")
    return advice
