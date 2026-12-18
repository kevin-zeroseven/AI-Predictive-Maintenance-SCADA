# AI-Driven Predictive Maintenance and Health Monitoring System

An AI/ML-based predictive maintenance system for turbofan engine health monitoring, Remaining Useful Life (RUL) prediction, anomaly detection, and maintenance decision support.

## Overview

This project uses machine learning to analyse turbofan engine sensor data and estimate potential maintenance requirements.

### Key Features

- **RUL Prediction:** Random Forest Regression with 30-cycle temporal feature engineering.
- **Anomaly Detection:** Isolation Forest for identifying unusual engine behaviour.
- **Health Monitoring:** Combines RUL predictions and anomaly information.
- **Maintenance Decisions:** Classifies engine conditions into Routine Monitoring, Moderate, High, and Critical priorities.
- **Interactive Dashboard:** Streamlit-based interface for visualising engine health and predictions.

## Technologies

- Python 3.13
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit
- NASA C-MAPSS FD001 dataset
- Inductive Automation Ignition
- OPC UA (integration in development)

## Model Performance

| Metric | Validation | Official Test Set |
|---|---:|---:|
| MAE | 10.96 | 12.03 |
| RMSE | 15.53 | 15.33 |
| R² | 0.8613 | 0.8639 |

Results are based on the NASA C-MAPSS FD001 benchmark.

## Project Structure

```text
AI_Predictive_Maintenance_SCADA/
├── data/
│   └── raw/
│       ├── train_FD001.txt
│       ├── test_FD001.txt
│       └── RUL_FD001.txt
├── models/
│   └── Trained ML models and feature files
├── reports/
│   ├── engine_health_report.csv
│   └── maintenance_decision_report.csv
├── src/
│   ├── anomaly_detection_engine.py
│   ├── health_monitoring_engine.py
│   ├── maintenance_decision_engine.py
│   ├── rul_feature_generator.py
│   ├── rul_prediction_engine.py
│   └── run_health_monitoring.py
├── 01_dataset_exploration.ipynb
├── dashboard.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/kevin-zeroseven/AI-Predictive-Maintenance-SCADA.git
```

```bash
cd AI-Predictive-Maintenance-SCADA
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## Run the Dashboard

```bash
python -m streamlit run dashboard.py
```

The Streamlit application will open locally in your browser.

## SCADA Integration

The project is being extended using Inductive Automation Ignition.

The Ignition gateway, initial project, and tag structure have been configured. Python-to-Ignition telemetry communication and complete OPC UA integration remain under development.

### Planned Integration

- Engine telemetry exchange.
- OPC UA communication.
- Real-time engine parameter monitoring.
- Transfer of predicted RUL values.
- Anomaly detection alerts.
- Maintenance priority monitoring.

## Project Status

| Component | Status |
|---|---|
| Dataset preprocessing | Implemented |
| RUL prediction | Implemented |
| Anomaly detection | Implemented |
| Health monitoring | Implemented |
| Maintenance decision engine | Implemented |
| Streamlit dashboard | Implemented |
| Ignition gateway setup | Configured |
| OPC UA integration | In development |
| Python-SCADA communication | In development |

## Disclaimer

This is an academic and experimental project. Its outputs are intended for research and demonstration and should not be used as the sole basis for safety-critical maintenance decisions.