
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from log_analysis.wazuh_adapter import (
    load_wazuh_alerts,
    convert_alerts
)

from ml_engine.risk_score import calculate_risk


# MODEL PATHS

ANOMALY_MODEL_PATH = (
    PROJECT_ROOT / "ml_engine" / "anomaly_model.joblib"
)

RF_MODEL_PATH = (
    PROJECT_ROOT / "ml_engine" / "random_forest_model.joblib"
)


# LOAD MODELS

def load_models():

    anomaly_data = joblib.load(ANOMALY_MODEL_PATH)

    isolation_model = anomaly_data["model"]
    preprocessor = anomaly_data["preprocessor"]
    threshold = anomaly_data["threshold"]

    rf_model = joblib.load(RF_MODEL_PATH)

    return (
        isolation_model,
        preprocessor,
        threshold,
        rf_model
    )


# MAP WAZUH EVENT TYPES

def map_event_type(event):

    description = event["event_type"].lower()
    rule_id = str(event["rule_id"])

    if rule_id in ("5503", "2501"):
        return "login_failure"

    elif "authentication success" in description:
        return "login_success"

    elif "port" in description and "changed" in description:
        return "unusual_activity"

    else:
        return "normal_activity"


# ANALYZE WAZUH EVENTS

def analyze_wazuh_events():

    alerts = load_wazuh_alerts()
    events = convert_alerts(alerts)

    (
        isolation_model,
        preprocessor,
        threshold,
        rf_model
    ) = load_models()

    results = []

    suspicious_index = list(
        rf_model.classes_
    ).index(1)

    for event in events:

        model_event_type = map_event_type(event)

        original_severity = int(event["severity"])

        # Keep model input within its trained range
        model_severity = max(
            0,
            min(10, original_severity)
        )

        features = pd.DataFrame([{
            "event_type": model_event_type,
            "failed_attempts": event["failed_attempts"],
            "severity": model_severity
        }])

        # ISOLATION FOREST

        encoded_features = preprocessor.transform(features)

        isolation_score = float(
            isolation_model.decision_function(
                encoded_features
            )[0]
        )

        isolation_result = (
            "ANOMALY"
            if isolation_score < threshold
            else "NORMAL"
        )

        # RANDOM FOREST

        rf_prediction = rf_model.predict(features)[0]

        probabilities = rf_model.predict_proba(features)[0]

        rf_probability = float(
            probabilities[suspicious_index] * 100
        )

        rf_result = (
            "SUSPICIOUS"
            if rf_prediction == 1
            else "NORMAL"
        )

        # RISK ASSESSMENT

        ml_result = (
            "ANOMALY"
            if rf_result == "SUSPICIOUS"
            else "NORMAL"
        )

        risk_score, risk_level = calculate_risk(
            ml_result,
            original_severity
        )

        # STORE RESULTS

        results.append({
            "timestamp": event["timestamp"],
            "agent": event["agent"],
            "event_type": event["event_type"],
            "model_event_type": model_event_type,
            "rule_id": event["rule_id"],
            "failed_attempts": event["failed_attempts"],
            "severity": original_severity,
            "isolation_result": isolation_result,
            "isolation_score": isolation_score,
            "random_forest_result": rf_result,
            "suspicious_probability": rf_probability,
            "risk_score": risk_score,
            "risk_level": risk_level
        })

    return alerts, results


# TERMINAL EXECUTION

if __name__ == "__main__":

    alerts, results = analyze_wazuh_events()

    print("\n========== AI CYBERSENTINEL ==========")
    print("REAL WAZUH ALERT ANALYSIS")
    print("=====================================")

    print("Total Wazuh alerts:", len(alerts))
    print("Converted events:", len(results))

    print("\n========== PREDICTIONS ==========")

    for event in results:

        print("\n-------------------------------------")

        print("Time:", event["timestamp"])
        print("Agent:", event["agent"])
        print("Wazuh Event:", event["event_type"])
        print("Model Category:", event["model_event_type"])
        print("Rule ID:", event["rule_id"])
        print("Failed Attempts:", event["failed_attempts"])
        print("Severity:", event["severity"])

        print("\nIsolation Forest:", event["isolation_result"])
        print(
            "Isolation Forest Score:",
            round(event["isolation_score"], 4)
        )

        print(
            "Random Forest:",
            event["random_forest_result"]
        )

        print(
            "RF Suspicious Probability:",
            round(event["suspicious_probability"], 2),
            "%"
        )

        print(
            "Risk Score:",
            event["risk_score"],
            "/ 100"
        )

        print("Risk Level:", event["risk_level"])

    print("\n========== ANALYSIS COMPLETED ==========")

    print(
        "\nNote: Wazuh predictions are experimental. "
        "Models were trained on synthetic data, "
        "not labelled real-world Wazuh events."
    )
