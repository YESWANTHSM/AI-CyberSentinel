import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd

from log_analysis.wazuh_adapter import (
    load_wazuh_alerts,
    convert_alerts
)

from ml_engine.risk_score import calculate_risk


# Load Isolation Forest model and preprocessor
anomaly_data = joblib.load(
    "ml_engine/anomaly_model.joblib"
)

isolation_model = anomaly_data["model"]
preprocessor = anomaly_data["preprocessor"]

# Load Random Forest pipeline
random_forest_model = joblib.load(
    "ml_engine/random_forest_model.joblib"
)

# Load Wazuh alerts
alerts = load_wazuh_alerts()
events = convert_alerts(alerts)


print("\n========== AI CYBERSENTINEL ==========")
print("REAL WAZUH ALERT ANALYSIS")
print("=====================================")

print("Total Wazuh alerts:", len(alerts))
print("Converted events:", len(events))

print("\n========== PREDICTIONS ==========")

for event in events:

    description = event["event_type"].lower()
    rule_id = str(event["rule_id"])

    # Map Wazuh events to dataset categories
    if rule_id in ("5503", "2501"):
        model_event_type = "login_failure"

    elif "authentication success" in description:
        model_event_type = "login_success"

    elif "port" in description and "changed" in description:
        model_event_type = "unusual_activity"

    else:
        model_event_type = "normal_activity"

    # Prepare input
    features = pd.DataFrame([{
        "event_type": model_event_type,
        "failed_attempts": event["failed_attempts"],
        "severity": event["severity"]
    }])

    # Isolation Forest
    encoded_features = preprocessor.transform(features)

    iso_prediction = isolation_model.predict(
        encoded_features
    )[0]

    iso_score = isolation_model.decision_function(
        encoded_features
    )[0]

    iso_result = (
        "ANOMALY" if iso_prediction == -1 else "NORMAL"
    )

    # Random Forest
    rf_prediction = random_forest_model.predict(
        features
    )[0]

    probabilities = random_forest_model.predict_proba(
        features
    )[0]

    suspicious_index = list(
        random_forest_model.classes_
    ).index(1)

    rf_probability = float(
        probabilities[suspicious_index] * 100
    )

    rf_result = (
        "SUSPICIOUS" if rf_prediction == 1 else "NORMAL"
    )

    # Risk calculation
    ml_result = (
        "ANOMALY" if rf_result == "SUSPICIOUS"
        else "NORMAL"
    )

    score, risk_level = calculate_risk(
        ml_result,
        event["severity"]
    )

    # Display results
    print("\n-------------------------------------")
    print("Time:", event["timestamp"])
    print("Agent:", event["agent"])
    print("Wazuh Event:", event["event_type"])
    print("Model Category:", model_event_type)
    print("Rule ID:", event["rule_id"])
    print("Failed Attempts:", event["failed_attempts"])
    print("Severity:", event["severity"])

    print("\nIsolation Forest:", iso_result)
    print("Isolation Forest Score:", round(float(iso_score), 4))

    print("Random Forest:", rf_result)
    print(
        "RF Suspicious Probability:",
        round(rf_probability, 2),
        "%"
    )

    print("Risk Score:", score, "/ 100")
    print("Risk Level:", risk_level)

print("\n========== ANALYSIS COMPLETED ==========")

print(
    "\nNote: Wazuh predictions are experimental. "
    "Models were trained on synthetic data, "
    "not labelled real-world Wazuh events."
)
