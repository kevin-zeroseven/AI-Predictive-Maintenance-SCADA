
import pandas as pd

from src.rul_prediction_engine import predict_engine_rul
from src.anomaly_detection_engine import detect_anomalies


def monitor_engine_health(data):

    # Generate RUL predictions
    rul_results = predict_engine_rul(data)

    # Detect unusual sensor patterns
    anomaly_results = detect_anomalies(data)

    # Sort observations chronologically
    anomaly_results = anomaly_results.sort_values(
        ["unit_number", "time_in_cycles"]
    )

    # Summarise anomaly history for each engine
    anomaly_summary = (
        anomaly_results.groupby("unit_number")
        .agg(
            Total_Observations=("Anomaly_Status", "size"),
            Anomaly_Count=(
                "Anomaly_Status",
                lambda values: (values == -1).sum()
            )
        )
        .reset_index()
    )

    # Calculate the percentage of flagged observations
    anomaly_summary["Anomaly_Rate_Percent"] = (
        anomaly_summary["Anomaly_Count"]
        / anomaly_summary["Total_Observations"]
        * 100
    )

    # Extract the latest anomaly result for each engine
    latest_anomalies = (
        anomaly_results.groupby("unit_number")
        .tail(1)[
            [
                "unit_number",
                "time_in_cycles",
                "Anomaly_Status",
                "Anomaly_Score"
            ]
        ]
    )

    # Combine latest anomaly information with anomaly history
    anomaly_summary = anomaly_summary.merge(
        latest_anomalies,
        on="unit_number",
        validate="one_to_one"
    )

    # Combine anomaly information with RUL predictions
    health_report = rul_results.merge(
        anomaly_summary,
        on="unit_number",
        validate="one_to_one"
    )

    # Verify that both systems use the same latest cycle
    if not (
        health_report["time_in_cycles_x"]
        == health_report["time_in_cycles_y"]
    ).all():
        raise ValueError(
            "RUL and anomaly results do not refer to the same latest cycle."
        )

    # Keep one clear cycle column
    health_report = health_report.rename(
        columns={"time_in_cycles_x": "Latest_Cycle"}
    )

    health_report = health_report.drop(
        columns=["time_in_cycles_y"]
    )

    # Arrange the final report columns
    health_report = health_report[
        [
            "unit_number",
            "Latest_Cycle",
            "Predicted_RUL",
            "Anomaly_Status",
            "Anomaly_Score",
            "Total_Observations",
            "Anomaly_Count",
            "Anomaly_Rate_Percent"
        ]
    ]

    return health_report.sort_values(
        "unit_number"
    ).reset_index(drop=True)
