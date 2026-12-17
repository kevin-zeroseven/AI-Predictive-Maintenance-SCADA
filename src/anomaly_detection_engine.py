
import joblib
import pandas as pd
from pathlib import Path


# Locate project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "anomaly_model_full.pkl"
SCALER_PATH = PROJECT_ROOT / "models" / "anomaly_scaler_full.pkl"
FEATURE_PATH = PROJECT_ROOT / "models" / "anomaly_features_full.pkl"


# Load saved components
anomaly_model = joblib.load(MODEL_PATH)
anomaly_scaler = joblib.load(SCALER_PATH)
sensor_features = joblib.load(FEATURE_PATH)


def detect_anomalies(data):

    # Check required sensor columns
    missing_columns = [
        sensor for sensor in sensor_features
        if sensor not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required sensor columns: {missing_columns}"
        )

    # Extract sensor readings
    sensor_data = data[sensor_features].copy()

    # Apply the original training scaler
    scaled_data = anomaly_scaler.transform(sensor_data)

    # Detect anomalies
    predictions = anomaly_model.predict(scaled_data)

    # Calculate anomaly scores
    scores = -anomaly_model.decision_function(scaled_data)

    # Prepare results
    results = data.copy()

    results["Anomaly_Status"] = predictions
    results["Anomaly_Score"] = scores

    return results
