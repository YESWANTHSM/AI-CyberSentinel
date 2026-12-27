import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent)
)
import joblib
import pandas as pd

from log_analysis.wazuh_adapter import (
    load_wazuh_alerts,
    convert_alerts
)

from ml_engine.risk_score import calculate_risk


# Model paths
ISOLATION_MODEL_FILE = "ml_engine/anomaly_model.joblib"
RANDOM_FOREST_FILE = "ml_engine/random_forest_model.joblib"


# Load trained models
anomaly_data = joblib.load(ISOLATION_MODEL_FILE)

isolation_model = anomaly_data["model"]
preprocessor = anomaly_data["preprocessor"]
threshold = anomaly_data["threshold"]

rf_model = joblib.load(RANDOM_FOREST_FILE)


# Convert Wazuh alert into model event type
def identify_event_type(event):
   return event.get("event_type", "normal_activity")


# Load Wazuh alerts
alerts = load_wazuh_alerts()
events = convert_alerts(alerts)


print("=" * 55)
print("          AI CYBERSENTINEL - WAZUH ANALYSIS")
print("=" * 55)

print("Total Wazuh alerts:", len(alerts))
print("Converted events:", len(events))


# Stop if there are no events
if not events:
    print("No Wazuh events available.")
    raise SystemExit


# Prepare model input
results = []

for event in events:

    event_type = identify_event_type(event)

    failed_attempts = int(event.get("failed_attempts", 0))
    severity = int(event.get("severity", 0))

    features = pd.DataFrame([{
        "event_type": event_type,
        "failed_attempts": failed_attempts,
        "severity": severity
    }])

    # Isolation Forest with calibrated threshold
    encoded_features = preprocessor.transform(features)

    anomaly_score = float(
        isolation_model.decision_function(encoded_features)[0]
    )

    isolation_result = (
        "ANOMALY"
        if anomaly_score < threshold
        else "NORMAL"
    )

    # Random Forest prediction
    rf_prediction = int(rf_model.predict(features)[0])

    rf_result = (
        "ANOMALY" if rf_prediction == 1 else "NORMAL"
    )

    # Suspicious probability
    probabilities = rf_model.predict_proba(features)[0]

    suspicious_index = list(rf_model.classes_).index(1)

    suspicious_probability = float(
        probabilities[suspicious_index] * 100
    )

    # Risk score based on Random Forest result
    risk, risk_level = calculate_risk(
        rf_result,
        severity
    )

    results.append({
        "event_type": event_type,
        "rule_id": event.get("rule_id"),
        "severity": severity,
        "isolation_result": isolation_result,
        "anomaly_score": anomaly_score,
        "rf_result": rf_result,
        "suspicious_probability": suspicious_probability,
        "risk": risk,
        "risk_level": risk_level
    })


# Display results
print("\n===== WAZUH EVENT PREDICTIONS =====")

for index, result in enumerate(results, start=1):

    print("\nEvent:", index)
    print("Event type:", result["event_type"])
    print("Rule ID:", result["rule_id"])
    print("Severity:", result["severity"])

    print(
        "Isolation Forest:",
        result["isolation_result"]
    )

    print(
        "Anomaly score:",
        round(result["anomaly_score"], 4)
    )

    print("Random Forest:", result["rf_result"])

    print(
        "Suspicious probability:",
        round(result["suspicious_probability"], 2),
        "%"
    )

    print(
        "Risk score:",
        result["risk"],
        "/ 100"
    )

    print("Risk level:", result["risk_level"])


# Summary
print("\n" + "=" * 55)
print("                 ANALYSIS SUMMARY")
print("=" * 55)

print("Total events analysed:", len(results))

print(
    "Isolation Forest anomalies:",
    sum(r["isolation_result"] == "ANOMALY" for r in results)
)

print(
    "Random Forest suspicious events:",
    sum(r["rf_result"] == "ANOMALY" for r in results)
)

print(
    "High-risk events:",
    sum(r["risk_level"] == "HIGH" for r in results)
)

print(
    "Medium-risk events:",
    sum(r["risk_level"] == "MEDIUM" for r in results)
)

print(
    "Low-risk events:",
    sum(r["risk_level"] == "LOW" for r in results)
)

print("\nWazuh analysis completed.")
print("=" * 55)
