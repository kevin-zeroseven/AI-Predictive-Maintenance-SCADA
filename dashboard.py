
from pathlib import Path

import pandas as pd
import streamlit as st
from src.anomaly_detection_engine import detect_anomalies


# Locate the project directory
PROJECT_ROOT = Path(__file__).resolve().parent

# Define report locations
HEALTH_REPORT_PATH = (
    PROJECT_ROOT / "reports" / "engine_health_report.csv"
)

DECISION_REPORT_PATH = (
    PROJECT_ROOT / "reports" / "maintenance_decision_report.csv"
)


# Configure the dashboard
st.set_page_config(
    page_title="AI-Driven Predictive Maintenance and Health Monitoring",
    page_icon="🛠️",
    layout="wide"
)

st.title("AI-Driven Predictive Maintenance and Health Monitoring"
    " System for Turbofan Engines"    
)

st.write(
    "An integrated machine learning and SCADA-based system "
    "for turbofan engine health monitoring, Remaining Useful "
    "Life (RUL) prediction, anomaly detection, and "
    "maintenance decision support."
)

st.divider()


# Load the generated reports
@st.cache_data
def load_reports():

    health_report = pd.read_csv(HEALTH_REPORT_PATH)

    decision_report = pd.read_csv(DECISION_REPORT_PATH)

    return health_report, decision_report


@st.cache_data
def load_anomaly_history():

    columns = (
        ["unit_number", "time_in_cycles"]
        + [f"setting_{i}" for i in range(1, 4)]
        + [f"sensor_{i}" for i in range(1, 22)]
    )

    test_data = pd.read_csv(
        PROJECT_ROOT / "data" / "raw" / "test_FD001.txt",
        sep=r"\s+",
        header=None,
        names=columns
    )

    anomaly_history = detect_anomalies(test_data)

    return anomaly_history


# Check whether both reports exist
if (
    HEALTH_REPORT_PATH.exists()
    and DECISION_REPORT_PATH.exists()
):

    health_report, decision_report = load_reports()

    st.success("Engine monitoring reports loaded successfully.")

    st.divider()

    st.header("System Overview")

    # Calculate system-wide statistics
    total_engines = len(health_report)

    critical_engines = (
        decision_report["Maintenance_Priority"]
        == "Critical Review"
    ).sum()

    high_priority_engines = (
        decision_report["Maintenance_Priority"]
        == "High Priority"
    ).sum()

    flagged_engines = (
        health_report["Anomaly_Status"] == -1
    ).sum()

    average_rul = health_report["Predicted_RUL"].mean()


    # Display key metrics
    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Total Engines", total_engines)

    col2.metric("Critical Review", critical_engines)

    col3.metric("High Priority", high_priority_engines)

    col4.metric("Currently Flagged", flagged_engines)

    col5.metric("Average Predicted RUL", f"{average_rul:.1f} cycles")


    st.divider()

    st.header("Maintenance Priority Distribution")

    # Count engines in each maintenance category
    priority_counts = (
        decision_report["Maintenance_Priority"]
        .value_counts()
        .reindex(
            [
                "Critical Review",
                "High Priority",
                "Moderate Priority",
                "Routine Monitoring"
            ],
            fill_value=0
        )
    )

    # Display the distribution
    st.bar_chart(
        priority_counts,
        horizontal=True
    )

    # Display exact counts
    st.dataframe(
        priority_counts.rename("Number of Engines"),
        use_container_width=True
    )

    
    st.divider()

    st.header("Fleet Monitoring")

    st.write(
        "Overview of all monitored engines, ranked by "
        "their predicted Remaining Useful Life."
    )

    # Create a display copy of the decision report
    fleet_data = decision_report.copy()

    # Convert anomaly status into readable labels
    fleet_data["Latest Anomaly Status"] = (
        fleet_data["Anomaly_Status"]
        .map({
            -1: "Flagged",
            1: "Normal"
        })
    )

    # Search by engine number
    search_engine = st.text_input(
        "Search Engine Number",
        placeholder="Enter an engine number..."
    )

    # Filter by maintenance priority
    priority_options = [
        "All Priorities",
        "Critical Review",
        "High Priority",
        "Moderate Priority",
        "Routine Monitoring"
    ]

    selected_priority = st.selectbox(
        "Filter by Maintenance Priority",
        priority_options
    )

    # Apply filters
    filtered_fleet = fleet_data.copy()

    if search_engine.strip():

        filtered_fleet = filtered_fleet[
            filtered_fleet["unit_number"]
            .astype(str)
            .str.contains(search_engine.strip(), case=False)
        ]

    if selected_priority != "All Priorities":

        filtered_fleet = filtered_fleet[
            filtered_fleet["Maintenance_Priority"]
            == selected_priority
        ]

    # Sort engines by lowest predicted RUL first
    filtered_fleet = filtered_fleet.sort_values(
        "Predicted_RUL"
    )

    # Display the fleet table
    st.subheader("Engine Fleet Status")

    st.write(
        f"Engines displayed: {len(filtered_fleet)}"
    )

    
    fleet_display = filtered_fleet[
        [
            "unit_number",
            "Predicted_RUL",
            "Maintenance_Priority",
            "Anomaly_Count",
            "Latest Anomaly Status",
            "Anomaly_Evidence",
            "Anomaly_Rate_Percent"
        ]
    ].rename(
        columns={
            "unit_number": "Engine Number",
            "Predicted_RUL": "Predicted RUL (Cycles)",
            "Maintenance_Priority": "Maintenance Priority",
            "Anomaly_Count": "Anomaly Count",
            "Anomaly_Evidence": "Anomaly Evidence",
            "Anomaly_Rate_Percent": "Anomaly Rate (%)"
        }
    )

    st.dataframe(
        fleet_display,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Predicted RUL (Cycles)": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "Anomaly Count": st.column_config.NumberColumn(
                format="%d"
            ),
            "Anomaly Rate (%)": st.column_config.NumberColumn(
                format="%.2f%%"
            )
        }
    )



    st.divider()

    st.header("Individual Engine Monitoring")

    st.write(
        "Select an engine to inspect its latest health "
        "and maintenance assessment."
    )

    # Engine selection
    engine_list = sorted(
        health_report["unit_number"].unique()
    )

    selected_engine = st.selectbox(
        "Select Engine Number",
        engine_list
    )
    anomaly_history = load_anomaly_history()

    # Retrieve the selected engine's reports
    selected_health = health_report[
        health_report["unit_number"] == selected_engine
    ].iloc[0]

    selected_decision = decision_report[
        decision_report["unit_number"] == selected_engine
    ].iloc[0]


    # Display selected engine information
    st.subheader(f"Engine {selected_engine}")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Predicted Remaining Useful Life",
        f"{selected_health['Predicted_RUL']:.1f} cycles"
    )

    col2.metric(
        "Maintenance Priority",
        selected_decision["Maintenance_Priority"]
    )

    col3.metric(
        "Anomaly Count",
        int(selected_health["Anomaly_Count"])
    )

    col4.metric(
        "Latest Recorded Cycle",
        int(selected_health["Latest_Cycle"])
    )


    # Latest anomaly status
    if selected_health["Anomaly_Status"] == -1:

        st.warning(
            "The latest observation has been flagged as unusual."
        )

    else:

        st.success(
            "The latest observation has not been flagged as unusual."
        )


    # Display additional information
    st.subheader("Detailed Engine Assessment")

    st.write(
        "Anomaly Evidence:",
        selected_decision["Anomaly_Evidence"]
    )

    st.write(
        "Historical Anomaly Rate:",
        f"{selected_health['Anomaly_Rate_Percent']:.2f}%"
    )

    st.write(
        "Anomaly Score:",
        f"{selected_health['Anomaly_Score']:.5f}"
    )

    st.caption(
        "Anomaly scores indicate how unusual an observation is "
        "according to the trained detector. They are not failure "
        "probabilities."
    )
    
    st.divider()

    st.header("Historical Anomaly Monitoring")

    # Get observations belonging to the selected engine
    engine_history = anomaly_history[
        anomaly_history["unit_number"] == selected_engine
    ].copy()

    # Display anomaly score across recorded cycles
    st.subheader("Anomaly Score Over Time")

    st.write(
        "Higher scores indicate more unusual sensor observations."
    )

    anomaly_chart_data = engine_history.set_index(
        "time_in_cycles"
    )["Anomaly_Score"]

    st.line_chart(anomaly_chart_data)


    # Identify flagged observations
    flagged_observations = engine_history[
        engine_history["Anomaly_Status"] == -1
    ]

    st.subheader("Flagged Observations")

    st.metric(
        "Total Flagged Observations",
        len(flagged_observations)
    )

    if len(flagged_observations) > 0:

        st.dataframe(
            flagged_observations[
                [
                    "unit_number",
                    "time_in_cycles",
                    "Anomaly_Score"
                ]
            ].rename(
                columns={
                    "unit_number": "Engine",
                    "time_in_cycles": "Cycle",
                    "Anomaly_Score": "Anomaly Score"
                }
            ),
            use_container_width=True
        )

    else:

        st.info("No anomalous observations were detected for this engine.")

    
    st.divider()

    st.header("Sensor Analytics")

    st.write(
        "Explore individual sensor readings across the selected "
        "engine's recorded operating cycles."
    )

    # Identify non-constant sensor channels
    sensor_list = [
        column
        for column in anomaly_history.columns
        if column.startswith("sensor_")
        and anomaly_history[column].nunique() > 1
    ]

    # Allow the user to select a sensor
    selected_sensor = st.selectbox(
        "Select Sensor Channel",
        sensor_list
    )

    # Extract the selected engine's sensor readings
    sensor_history = engine_history[
        ["time_in_cycles", selected_sensor]
    ].set_index("time_in_cycles")

    # Display sensor trend
    st.subheader(f"{selected_sensor} — Engine {selected_engine}")

    st.line_chart(sensor_history)

    # Display basic sensor statistics
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average Reading",
        f"{engine_history[selected_sensor].mean():.3f}"
    )

    col2.metric(
        "Minimum Reading",
        f"{engine_history[selected_sensor].min():.3f}"
    )

    col3.metric(
        "Maximum Reading",
        f"{engine_history[selected_sensor].max():.3f}"
    )


    st.divider()

    st.header("System Information")

    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset", "NASA C-MAPSS FD001")
    col2.metric("Training Engines", "100")
    col3.metric("Test Engines", "100")

    st.write(
        "The system uses simulated turbofan engine sensor data "
        "from the NASA C-MAPSS FD001 benchmark dataset."
    )

    st.divider()

    st.subheader("RUL Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("Test MAE", "12.03 cycles")
    col2.metric("Test RMSE", "15.33 cycles")
    col3.metric("Test R²", "0.8639")

    st.caption(
        "Performance measured on the FD001 test dataset using "
        "the 30-cycle temporal feature model with RUL targets "
        "capped at 125 cycles."
    )

    st.divider()

    st.subheader("System Capabilities")

    st.markdown("""
    - Remaining Useful Life (RUL) prediction.
    - Sensor anomaly detection using Isolation Forest.
    - Engine health monitoring.
    - Maintenance priority classification.
    - Historical anomaly investigation.
    - Individual sensor trend analysis.
    """)

    st.divider()

    st.subheader("Research Limitations")

    st.markdown("""
    - Uses simulated NASA C-MAPSS data rather than real operational
    turbofan engine data.
    - Anomaly detection identifies unusual sensor patterns; it does
    not confirm equipment failure.
    - RUL predictions are estimates, not guaranteed failure times.
    - Maintenance priority categories are illustrative and are not
    certified aviation maintenance limits.
    - Real-world deployment requires equipment-specific data,
    domain validation and safety assurance.
    """)


else:

    st.error(
        "One or more reports could not be found. "
        "Run the health monitoring system first."
    )
