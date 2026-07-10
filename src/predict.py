"""
Inference layer. Loads the fitted pipeline and trained model ONCE (module
level) and reuses them for every prediction — this is what app.py imports,
so the FastAPI process doesn't reload artifacts per-request.
"""
from functools import lru_cache

import joblib
import pandas as pd
from tensorflow import keras

from src import config
from src.preprocess import clean

REQUIRED_FIELDS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]


@lru_cache(maxsize=1)
def _load_artifacts():
    if not config.PIPELINE_PATH.exists() or not config.MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model artifacts not found. Run `python -m src.train` first "
            f"(expected {config.PIPELINE_PATH} and {config.MODEL_PATH})."
        )
    pipeline = joblib.load(config.PIPELINE_PATH)
    model = keras.models.load_model(config.MODEL_PATH)
    return pipeline, model


def predict_one(record: dict, threshold: float = 0.5) -> dict:
    """record: dict of raw feature values, same shape as one row of the
    original Kaggle CSV (minus customerID and Churn)."""
    pipeline, model = _load_artifacts()

    missing = [f for f in REQUIRED_FIELDS if f not in record]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    df = pd.DataFrame([record])
    df = clean(df.assign(**{config.TARGET_COL: "No"})).drop(columns=[config.TARGET_COL])

    X = pipeline.transform(df)
    proba = float(model.predict(X, verbose=0).ravel()[0])
    return {
        "churn_probability": round(proba, 4),
        "will_churn": bool(proba >= threshold),
    }


if __name__ == "__main__":
    sample = {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "tenure": 5, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5, "TotalCharges": 480.0,
    }
    print(predict_one(sample))
