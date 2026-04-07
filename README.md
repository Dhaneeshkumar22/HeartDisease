# Smart AI Predictive Engine for Personalized Heart Disease Prevention

This project is a fuller heart-health monitoring platform for predicting heart disease risk, generating personalized prevention guidance, managing user accounts, storing monthly reports, and parsing older report documents.

## Project Objectives

- Predict the probability of heart disease risk from patient health parameters.
- Provide personalized prevention suggestions based on the predicted risk profile.
- Offer a simple interface for doctors, students, or evaluators to test patient scenarios.
- Support both demo mode and real dataset mode.

## Core Features

- Login, signup, profile update, and logout flow
- MongoDB-backed user, assessment, and reminder data storage
- AI prediction using clinical factors plus lifestyle personalization
- Food habit, sleep, stress, BMI, exercise, smoking, alcohol, and family history support
- Monthly report tracking with charts and downloadable CSV
- Upload image or PDF health reports and auto-parse useful factors
- Printable HTML report for sharing with doctors or family
- Reminder center with pop-up style alerts and WhatsApp-style message generation
- Automatic fallback to a synthetic dataset if a real CSV is not available

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib
- MongoDB / PyMongo
- Pillow
- PyPDF2
- pytesseract

## Project Structure

```text
.
|-- app.py
|-- train_model.py
|-- requirements.txt
|-- README.md
|-- data/
|   |-- .gitkeep
|   `-- app_state.json
`-- src/
    |-- __init__.py
    |-- auth.py
    |-- database.py
    |-- data.py
    |-- model.py
    |-- recommendations.py
    |-- report_parser.py
    |-- reporting.py
    `-- risk_engine.py
```

## Dataset

The app expects a file at `data/heart.csv` with these columns:

- age
- sex
- cp
- trestbps
- chol
- fbs
- restecg
- thalach
- exang
- oldpeak
- slope
- ca
- thal
- target

If `data/heart.csv` is missing, the app will automatically use a synthetic demo dataset so the project still runs.

## How to Run

### 1. Create a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Train the model

```powershell
python train_model.py
```

### 4. Launch the app

```powershell
streamlit run app.py
```

## MongoDB Setup

MongoDB is used when the `MONGO_URI` environment variable is available. If it is not set, the app falls back to local JSON storage so the project can still be demonstrated.

```powershell
$env:MONGO_URI="mongodb://localhost:27017/"
$env:MONGO_DB_NAME="cardio_ai_prevent"
streamlit run app.py
```

## OCR and Report Parsing Notes

- PDF parsing works for text-based PDFs.
- Image parsing uses `pytesseract`.
- For image OCR, installing the Tesseract engine on Windows improves extraction quality.
- Parsed fields are assistive inputs and should be reviewed before final prediction.

## Suggested Real Dataset Sources

- UCI Heart Disease dataset
- Kaggle heart disease datasets with equivalent columns

Before using a new dataset, make sure the column names match the required schema.

## Important Note

This is an educational screening and prevention support system. It should not be used as a replacement for professional medical diagnosis or treatment.
"# HeartDisease" 
