"""
Central configuration. Every value comes from the environment (loaded via .env
in local dev, or real env vars in a deployed container) — nothing is hardcoded,
so the same image works in dev, CI, and production with different secrets.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()  # no-op in prod if .env doesn't exist; real env vars still work

BASE_DIR = Path(__file__).resolve().parent.parent

# --- Kaggle ---
KAGGLE_USERNAME = os.getenv("KAGGLE_USERNAME")
KAGGLE_KEY = os.getenv("KAGGLE_KEY")
KAGGLE_DATASET = os.getenv("KAGGLE_DATASET", "blastchar/telco-customer-churn")

# --- Paths ---
DATA_DIR = BASE_DIR / os.getenv("DATA_DIR", "data")
MODEL_DIR = BASE_DIR / os.getenv("MODEL_DIR", "models")
RAW_CSV_PATH = DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PIPELINE_PATH = MODEL_DIR / "preprocess_pipeline.joblib"
MODEL_PATH = MODEL_DIR / "churn_model.keras"
METRICS_PATH = MODEL_DIR / "metrics.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# --- Training ---
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
EPOCHS = int(os.getenv("EPOCHS", "100"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))

# --- Serving ---
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))

TARGET_COL = "Churn"
ID_COL = "customerID"
