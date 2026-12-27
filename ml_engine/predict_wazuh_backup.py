import joblib

from log_analysis.wazuh_adapter import (
    load_wazuh_alerts,
    convert_alerts
)

from ml_engine.risk_score import calculate_risk


# Load existing trained models
isolation_model = joblib.load(
    "ml_engine/anomaly_model.joblib"
)

random_forest_model = joblib.load(
    "ml_engine/random_forest_model.joblib"
)


# Load and convert real Wazuh alerts
alerts = load_wazuh_alerts()
events = convert_alerts(alerts)


print("\n========== AI CYBERSENTINEL ==========")
print("REAL WAZUH ALERT ANALYSIS")
print("=====================================")

print("Total Wazuh alerts:", len(alerts))
print("Converted events:", len(events))

print("\n========== PREDICTIONS ==========")

for event in events:

    features = [[
        event["failed_attempts"],
        event["severity"]
    ]]

    # Isolation Forest prediction
    iso_prediction = isolation_model.predict(features)[0]

    if iso_prediction == -1:
        iso_result = "ANOMALY"
    else:
        iso_result = "NORMAL"

    # Random Forest prediction
    rf_prediction = random_forest_model.predict(features)[0]

    if rf_prediction == 1:
        rf_result = "SUSPICIOUS"
    else:
        rf_result = "NORMAL"

    rf_probability = random_forest_model.predict_proba(
        features
    )[0][1] * 100

    # Risk calculation using RF result
    ml_result = (
        "ANOMALY"
        if rf_result == "SUSPICIOUS"
        else "NORMAL"
    )

    score, risk_level = calculate_risk(
        ml_result,
        event["severity"]
    )

    print("\n-------------------------------------")
    print("Time:", event["timestamp"])
    print("Agent:", event["agent"])
    print("Event:", event["event_type"])
    print("Rule ID:", event["rule_id"])
    print("Failed Attempts:", event["failed_attempts"])
    print("Severity:", event["severity"])

    print("\nIsolation Forest:", iso_result)
    print("Random Forest:", rf_result)
    print("RF Suspicious Probability:", round(rf_probability, 2), "%")

    print("Risk Score:", score, "/ 100")
    print("Risk Level:", risk_level)

print("\n========== ANALYSIS COMPLETED ==========")
