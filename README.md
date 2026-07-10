# Customer Churn Prediction (ANN, deployment-ready)

A rebuilt version of the classic Telco churn ANN tutorial, structured as a
real project instead of a notebook:

- **Kaggle credentials via env vars** — no `kaggle.json` file, no hardcoded
  secrets. Works the same locally and in a container.
- **No data leakage** — the preprocessing pipeline (scaling, encoding) is
  fit only on the training split, then reused (not refit) on test data and
  at inference. The original tutorial scales the whole dataframe before
  splitting, which leaks test-set statistics into training.
- **Deployment-safe preprocessing** — `pd.get_dummies` on a full dataframe
  produces a different column layout depending on which categories happen
  to be present. A single customer record at inference time won't have all
  those columns and the model breaks. This version uses a fitted
  `ColumnTransformer` (saved with joblib) that produces identical columns
  every time, for one row or a million.
- **Class imbalance handled** — `class_weight` during training instead of
  silently favoring the majority class.
- **A real API** — FastAPI service with request validation, `/health` and
  `/predict` endpoints, and a Dockerfile.

## Project layout

```
churn-prediction/
├── .env.example        # copy to .env and fill in your Kaggle credentials
├── requirements.txt
├── Dockerfile
├── data/                # gitignored, created by download_data.py
├── models/               # gitignored, created by train.py
└── src/
    ├── config.py         # all settings read from env vars
    ├── download_data.py  # pulls the dataset from Kaggle via API
    ├── preprocess.py      # cleaning + sklearn ColumnTransformer pipeline
    ├── train.py            # trains the ANN, saves pipeline + model + metrics
    ├── predict.py           # loads saved artifacts, single-record inference
    └── app.py                # FastAPI service (/health, /predict)
```

## 1. Setup

```bash
python -m venv venv && source venv/bin/activate   # or your preferred env tool
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and add your real Kaggle credentials. Get them from
**kaggle.com → Settings → API → Create New Token** — that download gives you
a `kaggle.json`; just copy the `username` and `key` values out of it into
`.env` instead of using the file:

```
KAGGLE_USERNAME=your_username
KAGGLE_KEY=your_api_key
```

## 2. Download the dataset

```bash
python -m src.download_data
```

This authenticates to Kaggle purely from env vars and unzips the CSV into
`data/`.

## 3. Train

```bash
python -m src.train
```

Saves three artifacts to `models/`:
- `preprocess_pipeline.joblib` — the fitted ColumnTransformer
- `churn_model.keras` — the trained network
- `metrics.json` — accuracy, precision, recall, f1, ROC-AUC, confusion matrix

## 4. Predict locally

```bash
python -m src.predict
```

Runs one example record through the saved pipeline + model.

## 5. Serve the API

```bash
uvicorn src.app:app --reload
```

Then:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 5, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5, "TotalCharges": 480.0
  }'
```

Interactive docs are auto-generated at `http://localhost:8000/docs`.

## 6. Deploy with Docker

Train first so `models/` is populated, then:

```bash
docker build -t churn-api .
docker run -p 8000:8000 --env-file .env churn-api
```

The image bakes the trained artifacts in at build time. If you'd rather
train out-of-band and mount the model directory instead, replace the
`COPY models/ ./models/` line in the Dockerfile with a volume mount.

## Notes on what changed vs. the tutorial

| Tutorial | This version |
|---|---|
| `kaggle.json` file, manual download | Kaggle API auth from env vars |
| Scaler fit on full dataframe before split | Pipeline fit only on train split |
| `pd.get_dummies` on whole dataframe | `ColumnTransformer` fit once, reused |
| Class imbalance ignored | `class_weight="balanced"` |
| Metrics printed once in a notebook cell | Saved to `metrics.json`, reproducible |
| No inference path | `predict.py` + FastAPI `/predict` endpoint |
| No deployment story | Dockerfile + `/health` check |
