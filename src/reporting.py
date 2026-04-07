from __future__ import annotations

from datetime import datetime

import pandas as pd


def build_assessment_dataframe(assessments: list[dict]) -> pd.DataFrame:
    rows = []
    for item in assessments:
        rows.append(
            {
                "created_at": pd.to_datetime(item["created_at"]),
                "prediction": item["prediction"],
                "base_probability": item["base_probability"],
                "adjusted_probability": item["adjusted_probability"],
                "risk_level": item["risk_level"],
                "lifestyle_score": item["lifestyle_score"],
                "trestbps": item["medical"]["trestbps"],
                "chol": item["medical"]["chol"],
                "thalach": item["medical"]["thalach"],
                "smoking_status": item["lifestyle"]["smoking_status"],
                "exercise_days": item["lifestyle"]["exercise_days"],
                "diet_quality": item["lifestyle"]["diet_quality"],
            }
        )
    return pd.DataFrame(rows)


def build_printable_report(user: dict, assessment: dict) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    recommendations = "".join(f"<li>{item}</li>" for item in assessment["recommendations"])
    drivers = "".join(f"<li>{item}</li>" for item in assessment["risk_drivers"])
    medical_rows = "".join(f"<tr><td>{key}</td><td>{value}</td></tr>" for key, value in assessment["medical"].items())
    lifestyle_rows = "".join(
        f"<tr><td>{key}</td><td>{value}</td></tr>" for key, value in assessment["lifestyle"].items()
    )
    return f"""
    <html>
    <head>
        <title>Heart Disease Prevention Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; padding: 32px; color: #2f221c; }}
            h1, h2 {{ color: #7a3523; }}
            .card {{ border: 1px solid #e3c1ab; border-radius: 16px; padding: 18px; margin-bottom: 18px; }}
            table {{ width: 100%; border-collapse: collapse; }}
            td {{ border: 1px solid #efdacb; padding: 8px; text-align: left; }}
        </style>
    </head>
    <body>
        <h1>CardioAI Prevent Report</h1>
        <p>Generated on {now}</p>
        <div class="card">
            <h2>User</h2>
            <p><strong>Name:</strong> {user.get("full_name", "")}</p>
            <p><strong>Email:</strong> {user.get("email", "")}</p>
            <p><strong>Phone:</strong> {user.get("phone", "")}</p>
        </div>
        <div class="card">
            <h2>Assessment Summary</h2>
            <p><strong>Predicted Class:</strong> {assessment["prediction"]}</p>
            <p><strong>Base ML Risk:</strong> {assessment["base_probability"]:.1%}</p>
            <p><strong>Adjusted Risk:</strong> {assessment["adjusted_probability"]:.1%}</p>
            <p><strong>Risk Level:</strong> {assessment["risk_level"]}</p>
            <p><strong>Lifestyle Score:</strong> {assessment["lifestyle_score"]}/100</p>
            <p>{assessment["summary"]}</p>
        </div>
        <div class="card">
            <h2>Risk Drivers</h2>
            <ul>{drivers}</ul>
        </div>
        <div class="card">
            <h2>Recommendations</h2>
            <ul>{recommendations}</ul>
        </div>
        <div class="card">
            <h2>Medical Inputs</h2>
            <table>{medical_rows}</table>
        </div>
        <div class="card">
            <h2>Lifestyle Inputs</h2>
            <table>{lifestyle_rows}</table>
        </div>
    </body>
    </html>
    """
