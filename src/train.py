"""
Trains the same style of ANN as the tutorial (Dense -> Dense -> sigmoid),
but:
  - preprocessing is fit only on the training split (see preprocess.py)
  - class imbalance is handled with class_weight instead of being ignored
  - both the fitted preprocessing pipeline and the trained model are saved,
    so predict.py / app.py can load them without ever touching training data
  - metrics (accuracy, precision, recall, f1, roc_auc, confusion matrix) are
    written to a json file instead of only being printed once in a notebook
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras

from src import config
from src.preprocess import load_raw, clean, build_pipeline, split_features_target


def build_model(input_dim: int) -> keras.Model:
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(26, activation="relu"),
        keras.layers.Dense(15, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return model


def train():
    df = clean(load_raw())
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE,
        stratify=y,
    )

    pipeline = build_pipeline()
    X_train_t = pipeline.fit_transform(X_train, y_train)  # fit ONLY on train
    X_test_t = pipeline.transform(X_test)                  # reuse fitted stats

    class_weights = compute_class_weight(
        class_weight="balanced", classes=np.unique(y_train), y=y_train
    )
    class_weight_dict = dict(enumerate(class_weights))

    model = build_model(input_dim=X_train_t.shape[1])

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=10, restore_best_weights=True
        ),
    ]

    model.fit(
        X_train_t, y_train,
        validation_split=0.15,
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=2,
    )

    y_proba = model.predict(X_test_t).ravel()
    y_pred = (y_proba >= 0.5).astype(int)

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, config.PIPELINE_PATH)
    model.save(config.MODEL_PATH)
    with open(config.METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps({k: v for k, v in metrics.items() if k not in
                       ("confusion_matrix", "classification_report")}, indent=2))
    print(f"\nSaved pipeline -> {config.PIPELINE_PATH}")
    print(f"Saved model    -> {config.MODEL_PATH}")
    print(f"Saved metrics  -> {config.METRICS_PATH}")

    return model, pipeline, metrics


if __name__ == "__main__":
    train()
