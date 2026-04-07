# Agri AI Advisor

Agri AI Advisor is a fresh standalone Streamlit project for agriculture. It predicts likely crop disease conditions from soil, symptom, and weather factors, suggests suitable crops for the field, gives pesticide direction, and includes an AI doubt assistant for farmer-style questions.

## Features

- Crop disease prediction using a synthetic machine-learning dataset
- Soil and weather aware crop suitability recommendations
- Pesticide direction plus prevention guidance
- Chat-style AI assistant for agriculture doubts
- Local analysis history with charts and CSV export
- Elevated green-and-earth themed UI

## Folder Structure

```text
agri_ai_advisor/
|-- app.py
|-- requirements.txt
|-- README.md
|-- data/
|   `-- consultations.json
|-- models/
`-- src/
    |-- __init__.py
    |-- advisor.py
    |-- chatbot.py
    |-- data.py
    |-- model.py
    |-- recommendations.py
    `-- reporting.py
```

## Run

```powershell
cd agri_ai_advisor
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Real Dataset Support

If you later want to use a real dataset, place `agriculture.csv` inside `data/` with these columns:

`crop_type, soil_type, season, temperature_c, humidity_pct, rainfall_mm, soil_ph, nitrogen, phosphorus, potassium, soil_moisture_pct, leaf_spot_severity, yellowing_pct, pest_count, sunlight_hours, target`

If no CSV is present, the app trains itself using the built-in synthetic agriculture dataset.

## Note

The pesticide suggestions are directional guidance for demonstration and project use. Final spray choice should always follow crop label, dosage, local extension advice, and field verification.
