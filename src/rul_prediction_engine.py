
import joblib
import pandas as pd
from pathlib import Path

from src.rul_feature_generator import prepare_rul_features


# Locate the main project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "rul_model_30cycle.pkl"
FEATURE_PATH = PROJECT_ROOT / "models" / "rul_feature_columns_30cycle.pkl"
SENSOR_PATH = PROJECT_ROOT / "models" / "rul_sensor_features_30cycle.pkl"


# Load the trained model and configurations
rul_model = joblib.load(MODEL_PATH)

feature_columns = joblib.load(FEATURE_PATH)

sensor_features = joblib.load(SENSOR_PATH)


def predict_engine_rul(data):

    required_columns = (
        ["unit_number", "time_in_cycles"]
        + [f"setting_{i}" for i in range(1, 4)]
        + sensor_features
    )

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Sort observations chronologically
    prepared_data = (
        data[required_columns]
        .copy()
        .sort_values(["unit_number", "time_in_cycles"])
        .reset_index(drop=True)
    )

    # Generate the 48 model input features
    model_features = prepare_rul_features(
        prepared_data,
        sensor_features,
        feature_columns
    )

    # Select the latest observation for every engine
    latest_indices = (
        prepared_data.groupby("unit_number")
        .tail(1)
        .index
    )

    latest_rows = prepared_data.loc[latest_indices].copy()

    latest_features = model_features.loc[latest_indices]

    # Predict remaining useful life
    predictions = rul_model.predict(latest_features)

    # Prepare the results
    results = latest_rows[
        ["unit_number", "time_in_cycles"]
    ].copy()

    results["Predicted_RUL"] = predictions

    return results.reset_index(drop=True)
