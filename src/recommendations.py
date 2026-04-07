from __future__ import annotations


def get_risk_level(probability: float) -> str:
    if probability < 0.35:
        return "Low"
    if probability < 0.65:
        return "Moderate"
    return "High"


def generate_recommendations(patient: dict, probability: float) -> list[str]:
    recommendations: list[str] = []

    if patient["trestbps"] >= 140:
        recommendations.append(
            "Blood pressure is elevated. Reduce salt intake, manage stress, and monitor BP regularly."
        )
    if patient["chol"] >= 240:
        recommendations.append(
            "Cholesterol is high. Focus on a heart-healthy diet with less saturated fat and more fiber."
        )
    if patient["fbs"] == 1:
        recommendations.append(
            "Fasting blood sugar is high. Schedule a diabetes screening and limit sugary foods."
        )
    if patient["exang"] == 1:
        recommendations.append(
            "Exercise-induced chest discomfort is a warning sign. Avoid overexertion and seek clinical evaluation."
        )
    if patient["oldpeak"] >= 2:
        recommendations.append(
            "The ST depression value is concerning. A cardiology consultation and ECG review are recommended."
        )
    if patient["thalach"] < 120:
        recommendations.append(
            "Maximum heart rate is on the lower side. A medically supervised fitness plan may help improve endurance."
        )
    if patient["age"] >= 55:
        recommendations.append(
            "Age-based screening is advisable. Plan routine heart checkups and lipid profile monitoring."
        )
    if patient.get("smoking_status") == "current":
        recommendations.append(
            "Stopping smoking is one of the strongest improvements for long-term heart protection."
        )
    if patient.get("exercise_days", 0) <= 1:
        recommendations.append(
            "Increase physical activity gradually toward at least 150 minutes of moderate exercise each week."
        )
    if patient.get("diet_quality") == "poor":
        recommendations.append(
            "Food habit quality is weak. Reduce fried foods, packaged snacks, and sugary drinks while increasing whole foods."
        )
    if patient.get("fruit_veg_servings", 0) < 3:
        recommendations.append(
            "Try adding more vegetables, fruits, and fiber-rich meals to improve cardio-protective nutrition."
        )
    if patient.get("sleep_hours", 7) < 6:
        recommendations.append(
            "Sleep duration is low. Aim for consistent 7 to 8 hour sleep to support blood pressure and recovery."
        )
    if patient.get("stress_level", 1) >= 8:
        recommendations.append(
            "Stress is high. Add stress-reduction practices such as breathing exercises, walking, or meditation."
        )
    if patient.get("bmi", 24) >= 30:
        recommendations.append(
            "BMI indicates obesity risk. A medically guided weight-management plan would improve prevention outcomes."
        )
    if patient.get("family_history") == "yes":
        recommendations.append(
            "Because of family history, keep up regular screening even when symptoms seem mild."
        )
    if patient.get("medication_adherence") == "poor":
        recommendations.append(
            "Medication adherence needs improvement. Use reminders or family support to avoid missed doses."
        )
    if probability >= 0.65:
        recommendations.append(
            "Overall predicted risk is high. Please treat this as a screening indicator and consult a doctor promptly."
        )

    if not recommendations:
        recommendations.append(
            "Current profile looks relatively stable. Maintain exercise, balanced nutrition, sleep, and periodic screening."
        )

    recommendations.append(
        "This tool supports prevention and awareness. It does not replace medical diagnosis."
    )
    return recommendations
