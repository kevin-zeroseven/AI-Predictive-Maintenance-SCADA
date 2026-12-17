
from pathlib import Path

import pandas as pd

from src.health_monitoring_engine import monitor_engine_health

from src.maintenance_decision_engine import generate_maintenance_decisions


# Locate the main project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Define dataset and report locations
TEST_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "test_FD001.txt"
REPORT_PATH = PROJECT_ROOT / "reports" / "engine_health_report.csv"
DECISION_REPORT_PATH = PROJECT_ROOT / "reports" / "maintenance_decision_report.csv"


def main():

    print("=" * 65)
    print("AI-DRIVEN PREDICTIVE MAINTENANCE AND HEALTH MONITORING")
    print("SYSTEM FOR TURBOFAN ENGINES")
    print("=" * 65)

    # Define dataset column names
    columns = (
        ["unit_number", "time_in_cycles"]
        + [f"setting_{i}" for i in range(1, 4)]
        + [f"sensor_{i}" for i in range(1, 22)]
    )

    # Load test sensor data
    print("\nLoading engine sensor data...")

    test_data = pd.read_csv(
        TEST_DATA_PATH,
        sep=r"\s+",
        header=None,
        names=columns
    )

    print("Observations loaded:", len(test_data))
    print("Engines detected:", test_data["unit_number"].nunique())

    # Generate the unified health report
    print("\nRunning health monitoring engines...")

    health_report = monitor_engine_health(test_data)

    # Create reports directory if necessary
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Save the report
    health_report.to_csv(REPORT_PATH, index=False)

    print("\nGenerating maintenance decisions...")
    maintenance_decisions = generate_maintenance_decisions(
        health_report
    )

    maintenance_decisions.to_csv(
        DECISION_REPORT_PATH,
        index=False
    )

    print("\nHEALTH MONITORING COMPLETE")
    print("-" * 50)
    print("Engines processed:", len(health_report))
    print("Report columns:", len(health_report.columns))
    print("Report saved to:", REPORT_PATH)

    print("\nFIRST 10 ENGINE RESULTS")
    print("-" * 50)

    print(
        health_report.head(10).to_string(index=False)
    )

    print("\nMAINTENANCE DECISION REPORT")
    print("-" * 50)
    print("Decision report saved to:", DECISION_REPORT_PATH)

    print("\nMAINTENANCE PRIORITY SUMMARY")
    print("-" * 50)
    print(
        maintenance_decisions["Maintenance_Priority"]
        .value_counts()
        .to_string()
    )

    print("\nFIRST 10 MAINTENANCE DECISIONS")
    print("-" * 50)
    print(
        maintenance_decisions[
            [
                "unit_number",
                "Predicted_RUL",
                "Maintenance_Priority",
                "Anomaly_Evidence"
            ]
        ].head(10).to_string(index=False)
    )



if __name__ == "__main__":
    main()
