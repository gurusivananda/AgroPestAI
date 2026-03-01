"""
data_preprocessing.py
----------------------
Generates synthetic training data and builds a preprocessing pipeline.

WHY SYNTHETIC DATA?
-------------------
In a real deployment, this module would ingest:
  - Historical pest outbreak records (from ICAR / state agriculture depts)
  - Matched weather station data for the same dates/locations

For this prototype, we simulate realistic relationships backed by
agronomic science:
  • Temperature 25–35°C + Humidity > 70% → HIGH aphid/whitefly risk
  • Moderate temp (20–30°C) + moderate humidity → MEDIUM risk
  • Cold / dry / windy conditions → LOW risk
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# ─── Feature & Label Definitions ──────────────────────────────────────────────
FEATURE_COLS = ["temperature", "humidity", "wind_speed", "pressure"]
LABEL_MAP = {0: "Low", 1: "Medium", 2: "High"}
RISK_COLORS = {"Low": "#2ECC71", "Medium": "#F39C12", "High": "#E74C3C"}

N_SAMPLES = 5000
RANDOM_STATE = 42


def generate_training_data(n_samples: int = N_SAMPLES, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """
    Generate realistic synthetic dataset with agronomic-based labeling logic.
    
    Feature ranges based on real Indian agricultural weather patterns.
    
    Returns a DataFrame with FEATURE_COLS + 'risk_label'.
    """
    rng = np.random.default_rng(seed)

    temperature = rng.uniform(10, 42, n_samples)    # °C
    humidity    = rng.uniform(20, 100, n_samples)   # %
    wind_speed  = rng.uniform(0, 15, n_samples)     # m/s
    pressure    = rng.uniform(990, 1030, n_samples) # hPa

    labels = _assign_labels(temperature, humidity, wind_speed)

    df = pd.DataFrame({
        "temperature": np.round(temperature, 1),
        "humidity":    np.round(humidity, 1),
        "wind_speed":  np.round(wind_speed, 1),
        "pressure":    np.round(pressure, 1),
        "risk_label":  labels
    })
    return df


def _assign_labels(temp: np.ndarray, humidity: np.ndarray, wind: np.ndarray) -> np.ndarray:
    """
    Agronomic labeling rules:
    
    HIGH   → Warm (25–35°C) + High humidity (>70%) + Low wind (<4 m/s)
    MEDIUM → Moderate conditions OR partial overlap with high-risk factors
    LOW    → Cold (<15°C) or Hot (>38°C) or Dry (<40%) or Windy (>8 m/s)
    
    A small noise factor is added to simulate real-world variability.
    """
    n = len(temp)
    rng = np.random.default_rng(42)
    labels = np.zeros(n, dtype=int)  # default: Low

    # HIGH risk
    high_mask = (
        (temp >= 25) & (temp <= 35) &
        (humidity >= 70) &
        (wind <= 4)
    )
    # MEDIUM risk
    medium_mask = (
        ~high_mask & (
            ((temp >= 20) & (temp <= 38)) |
            ((humidity >= 50) & (humidity < 70))
        )
    )

    labels[high_mask]   = 2
    labels[medium_mask] = 1

    # Add 8% noise to simulate real-world uncertainty
    noise_idx = rng.choice(n, size=int(0.08 * n), replace=False)
    labels[noise_idx] = rng.integers(0, 3, size=len(noise_idx))

    return labels


def build_pipeline(model=None) -> Pipeline:
    """
    Returns a scikit-learn Pipeline:
      StandardScaler → RandomForestClassifier
    
    WHY StandardScaler?
      RandomForest doesn't strictly need scaling, but including it future-proofs
      the pipeline for when we swap to SVM / Logistic Regression.
    
    WHY RandomForest?
      ✓ Handles non-linear feature interactions (temp × humidity)
      ✓ Robust to outliers (extreme weather events)
      ✓ Provides feature importances out-of-the-box
      ✓ No distributional assumptions
      ✓ Excellent accuracy on tabular data without hyperparameter tuning
    """
    if model is None:
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=5,
            class_weight="balanced",  # handles class imbalance
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", model)
    ])


def prepare_input(weather: dict) -> pd.DataFrame:
    """
    Convert a weather dict (from weather_api.py) into a model-ready DataFrame.
    """
    return pd.DataFrame([{
        "temperature": weather["temperature"],
        "humidity":    weather["humidity"],
        "wind_speed":  weather["wind_speed"],
        "pressure":    weather["pressure"],
    }])


def get_feature_importance(pipeline: Pipeline) -> pd.DataFrame:
    """Extract and return feature importances from the trained RF model."""
    clf = pipeline.named_steps["classifier"]
    importances = clf.feature_importances_
    return pd.DataFrame({
        "feature": FEATURE_COLS,
        "importance": np.round(importances * 100, 1)
    }).sort_values("importance", ascending=False)
