"""
model_training.py
-----------------
Trains, evaluates, and saves the pest risk classification model.

Run this file directly to train and save the model:
    python model_training.py

The saved model is loaded by predict.py at inference time.
"""

import os
import json
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix
)

from data_preprocessing import (
    generate_training_data, build_pipeline,
    FEATURE_COLS, LABEL_MAP, RANDOM_STATE
)

# ─── Paths ────────────────────────────────────────────────────────────────────
MODEL_DIR  = os.path.join(os.path.dirname(__file__), "model")
MODEL_PATH = os.path.join(MODEL_DIR, "pest_risk_model.joblib")
META_PATH  = os.path.join(MODEL_DIR, "model_meta.json")


def train_and_save():
    """
    Full training pipeline:
      1. Generate synthetic data
      2. Train / test split
      3. Fit pipeline
      4. Evaluate
      5. Save model + metadata
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("=" * 60)
    print("  AI Pest Risk Prediction — Model Training")
    print("=" * 60)

    # 1. Data
    print("\n[1/5] Generating training data …")
    df = generate_training_data()
    X = df[FEATURE_COLS]
    y = df["risk_label"]
    print(f"      Dataset: {len(df):,} samples | Classes: {dict(y.value_counts())}")

    # 2. Split
    print("\n[2/5] Splitting data (80/20) …")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # 3. Train
    print("\n[3/5] Training RandomForest pipeline …")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    print("      Training complete ✓")

    # 4. Evaluate
    print("\n[4/5] Evaluating on test set …")
    y_pred  = pipeline.predict(X_test)
    acc     = accuracy_score(y_test, y_pred)
    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="accuracy", n_jobs=-1)
    cm      = confusion_matrix(y_test, y_pred)
    report  = classification_report(y_test, y_pred, target_names=list(LABEL_MAP.values()))

    print(f"\n  Test Accuracy   : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  CV Accuracy     : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"\n  Classification Report:\n{report}")
    print(f"  Confusion Matrix:\n{cm}")

    # 5. Save
    print("\n[5/5] Saving model and metadata …")
    joblib.dump(pipeline, MODEL_PATH)

    meta = {
        "accuracy":        round(float(acc), 4),
        "cv_mean":         round(float(cv_scores.mean()), 4),
        "cv_std":          round(float(cv_scores.std()), 4),
        "confusion_matrix": cm.tolist(),
        "n_train":         int(len(X_train)),
        "n_test":          int(len(X_test)),
        "features":        FEATURE_COLS,
        "classes":         list(LABEL_MAP.values()),
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n  Model saved  → {MODEL_PATH}")
    print(f"  Meta  saved  → {META_PATH}")
    print("\n" + "=" * 60)
    print(f"  ✅ Training complete | Accuracy: {acc*100:.2f}%")
    print("=" * 60)

    return pipeline, meta


def load_model():
    """
    Load the saved model pipeline.
    If the file is missing or was saved with an incompatible
    scikit-learn version, retrain automatically.
    """
    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception as e:
            print(f"[ModelLoader] Saved model incompatible ({e}). Retraining...")

    pipeline, _ = train_and_save()
    return pipeline
    return joblib.load(MODEL_PATH)


def load_meta() -> dict:
    """Load model metadata (accuracy, confusion matrix, etc.)"""
    if not os.path.exists(META_PATH):
        return {}
    with open(META_PATH) as f:
        return json.load(f)


if __name__ == "__main__":
    train_and_save()
