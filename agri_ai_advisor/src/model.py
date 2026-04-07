from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import EXPECTED_COLUMNS, load_agriculture_data


FEATURE_COLUMNS = [column for column in EXPECTED_COLUMNS if column != "target"]
CATEGORICAL_COLUMNS = ["crop_type", "soil_type", "season"]
NUMERIC_COLUMNS = [column for column in FEATURE_COLUMNS if column not in CATEGORICAL_COLUMNS]


@dataclass
class TrainingArtifacts:
    pipeline: Pipeline
    metrics: dict[str, float | str | int]
    dataset_note: str


def get_model_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "models"


def get_model_path() -> Path:
    return get_model_dir() / "crop_disease_pipeline.joblib"


def get_metrics_path() -> Path:
    return get_model_dir() / "crop_disease_metrics.joblib"


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_COLUMNS,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_COLUMNS,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=240,
                    max_depth=15,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    random_state=42,
                ),
            ),
        ]
    )


def train_model(test_size: float = 0.2, random_state: int = 42) -> TrainingArtifacts:
    df, dataset_note = load_agriculture_data()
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

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "macro_f1": round(float(f1_score(y_test, predictions, average="macro")), 4),
        "classification_report": classification_report(y_test, predictions, zero_division=0),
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
        _, dataset_note = load_agriculture_data()
        return TrainingArtifacts(pipeline=pipeline, metrics=metrics, dataset_note=dataset_note)
    return train_model()


def predict_disease(input_frame: pd.DataFrame) -> tuple[str, float, dict[str, float]]:
    artifacts = load_or_train_model()
    pipeline = artifacts.pipeline
    predicted_label = str(pipeline.predict(input_frame)[0])
    classes = list(pipeline.named_steps["classifier"].classes_)
    probabilities = pipeline.predict_proba(input_frame)[0]
    probability_map = {
        label: round(float(score), 4)
        for label, score in sorted(zip(classes, probabilities), key=lambda item: item[1], reverse=True)
    }
    confidence = probability_map[predicted_label]
    return predicted_label, confidence, probability_map
