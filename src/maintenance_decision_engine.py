
import pandas as pd


def classify_rul_priority(predicted_rul):

    if predicted_rul <= 30:
        return "Critical Review"

    elif predicted_rul <= 60:
        return "High Priority"

    elif predicted_rul <= 90:
        return "Moderate Priority"

    else:
        return "Routine Monitoring"


def classify_anomaly_evidence(anomaly_status, anomaly_count):

    if anomaly_status == -1:
        return "Latest Observation Flagged"

    elif anomaly_count > 0:
        return "Historical Anomalies Detected"

    else:
        return "No Anomalies Detected"


def generate_maintenance_decisions(health_report):

    required_columns = [
        "unit_number",
        "Predicted_RUL",
        "Anomaly_Status",
        "Anomaly_Count",
        "Anomaly_Rate_Percent"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in health_report.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    decisions = health_report.copy()

    decisions["Maintenance_Priority"] = (
        decisions["Predicted_RUL"]
        .apply(classify_rul_priority)
    )

    decisions["Anomaly_Evidence"] = decisions.apply(
        lambda row: classify_anomaly_evidence(
            row["Anomaly_Status"],
            row["Anomaly_Count"]
        ),
        axis=1
    )

    decisions = decisions.sort_values(
        "Predicted_RUL"
    ).reset_index(drop=True)

    return decisions
