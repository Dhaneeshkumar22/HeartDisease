from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import EXPECTED_COLUMNS, load_heart_data


FEATURE_COLUMNS = [column for column in EXPECTED_COLUMNS if column != "target"]


@dataclass
class TrainingArtifacts:
    pipeline: Pipeline
    metrics: dict
    dataset_note: str


def get_model_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "models"


def get_model_path() -> Path:
    return get_model_dir() / "heart_risk_pipeline.joblib"


def get_metrics_path() -> Path:
    return get_model_dir() / "metrics.joblib"


def build_pipeline() -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_transformer, FEATURE_COLUMNS)]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1200)),
        ]
    )


def train_model(test_size: float = 0.2, random_state: int = 42) -> TrainingArtifacts:
    df, dataset_note = load_heart_data()
    x = df[FEATURE_COLUMNS]
    y = df["target"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    predictions = pipeline.predict(x_test)
    probabilities = pipeline.predict_proba(x_test)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "classification_report": classification_report(y_test, predictions),
        "rows": int(len(df)),
    }

    model_dir = get_model_dir()
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, get_model_path())
    joblib.dump(metrics, get_metrics_path())

    return TrainingArtifacts(pipeline=pipeline, metrics=metrics, dataset_note=dataset_note)


def load_or_train_model() -> TrainingArtifacts:
    model_path = get_model_path()
    metrics_path = get_metrics_path()

    if model_path.exists() and metrics_path.exists():
        pipeline = joblib.load(model_path)
        metrics = joblib.load(metrics_path)
        _, dataset_note = load_heart_data()
        return TrainingArtifacts(
            pipeline=pipeline,
            metrics=metrics,
            dataset_note=dataset_note,
        )

    return train_model()


def predict_patient_risk(input_frame: pd.DataFrame) -> tuple[int, float]:
    artifacts = load_or_train_model()
    prediction = int(artifacts.pipeline.predict(input_frame)[0])
    probability = float(artifacts.pipeline.predict_proba(input_frame)[0][1])
    return prediction, probability

