"""
Preprocessing, rebuilt as a proper sklearn Pipeline instead of manual
column-by-column replace() calls. This fixes two real problems with the
tutorial version:

1. Data leakage: the tutorial fits MinMaxScaler on the *entire* dataframe
   before the train/test split, so test-set statistics leak into scaling.
   Here the pipeline is fit ONLY on the training split.

2. Deployability: manual `pd.get_dummies` on the full dataframe means the
   column set you train on depends on which categories happen to appear in
   that batch of data. A single new customer record at inference time won't
   have all those columns, and the model breaks. A fitted ColumnTransformer
   (OneHotEncoder with handle_unknown="ignore") produces the exact same
   column layout every time, so the same pipeline object works identically
   in training and in the FastAPI endpoint.

The fitted pipeline is saved with joblib and reused (not refit) at inference.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder

from src import config

BINARY_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling",
]
# These have a "No internet/phone service" variant that's functionally "No"
SERVICE_BINARY_COLS = [
    "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
MULTI_CATEGORY_COLS = ["InternetService", "Contract", "PaymentMethod"]
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
PASSTHROUGH_COLS = ["SeniorCitizen"]  # already 0/1 in the source data


def load_raw(csv_path=None) -> pd.DataFrame:
    csv_path = csv_path or config.RAW_CSV_PATH
    df = pd.read_csv(csv_path)
    if config.ID_COL in df.columns:
        df = df.drop(columns=[config.ID_COL])
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fixes that must happen before the pipeline sees the data (not
    learnable transforms, just genuine data-quality fixes)."""
    df = df.copy()

    # TotalCharges is blank-string for a handful of new customers -> NaN -> drop.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"])

    for col in SERVICE_BINARY_COLS:
        df[col] = df[col].replace(
            {"No internet service": "No", "No phone service": "No"}
        )

    if config.TARGET_COL in df.columns:
        df[config.TARGET_COL] = df[config.TARGET_COL].map({"Yes": 1, "No": 0})

    return df


def build_pipeline() -> ColumnTransformer:
    """Defines the transform; does NOT fit it. Fitting happens once, on the
    training split only, in train.py."""
    binary_encoder = OrdinalEncoder()  # 2 categories -> 0/1, same as manual mapping
    onehot_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    scaler = MinMaxScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ("binary", binary_encoder, BINARY_COLS + SERVICE_BINARY_COLS),
            ("onehot", onehot_encoder, MULTI_CATEGORY_COLS),
            ("scale", scaler, NUMERIC_COLS),
            ("passthrough", "passthrough", PASSTHROUGH_COLS),
        ],
        remainder="drop",
    )
    return preprocessor


def split_features_target(df: pd.DataFrame):
    X = df.drop(columns=[config.TARGET_COL])
    y = df[config.TARGET_COL]
    return X, y
