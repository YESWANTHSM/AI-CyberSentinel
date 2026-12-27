import joblib
from ml_engine.risk_score import calculate_risk

RANDOM_FOREST_MODEL = "ml_engine/random_forest_model.joblib"


def predict_event(failed_attempts, severity):
    event = [[failed_attempts, severity]]

    model = joblib.load(RANDOM_FOREST_MODEL)

    prediction = model.predict(event)[0]
    probability = model.predict_proba(event)[0][1]

    result = "ANOMALY" if prediction == 1 else "NORMAL"

    risk_score, risk_level = calculate_risk(result, severity)

    return result, probability, risk_score, risk_level


if __name__ == "__main__":
    print("===== AI CYBERSENTINEL =====")

    try:
        attempts = int(input("Failed login attempts: "))
        severity = int(input("Event severity (0-10): "))

        if attempts < 0 or not 0 <= severity <= 10:
            print("Invalid input")
        else:
            result, probability, score, level = predict_event(
                attempts, severity
            )

            print("\n===== AI ANALYSIS RESULTS =====")
            print("Random Forest:", result)
            print("Suspicious Probability:", round(probability * 100, 2), "%")

            print("\n===== FINAL RISK ASSESSMENT =====")
            print("Risk Score:", score, "/ 100")
            print("Risk Level:", level)

            print("\nNote: Experimental prediction using synthetic training data.")

    except ValueError:
        print("Please enter valid whole numbers.")

import joblib
from ml_engine.risk_score import calculate_risk

ANOMALY_MODEL = "ml_engine/anomaly_model.joblib"
RANDOM_FOREST_MODEL = "ml_engine/random_forest_model.joblib"


def predict_event(failed_attempts, severity):

    event = [[failed_attempts, severity]]

    # Isolation Forest
    anomaly_model = joblib.load(ANOMALY_MODEL)
    anomaly_prediction = anomaly_model.predict(event)[0]
    anomaly_score = anomaly_model.decision_function(event)[0]

    anomaly_result = (
        "ANOMALY" if anomaly_prediction == -1 else "NORMAL"
    )

    # Random Forest
    rf_model = joblib.load(RANDOM_FOREST_MODEL)
    rf_prediction = rf_model.predict(event)[0]
    probability = rf_model.predict_proba(event)[0][1]

    rf_result = "ANOMALY" if rf_prediction == 1 else "NORMAL"

    # Risk score uses Random Forest result
    risk_score, risk_level = calculate_risk(rf_result, severity)

    return (
        anomaly_result,
        anomaly_score,
        rf_result,
        probability,
        risk_score,
        risk_level
    )


if __name__ == "__main__":

    print("===== AI CYBERSENTINEL =====")

    try:
        attempts = int(input("Failed login attempts: "))
        severity = int(input("Event severity (0-10): "))

        if attempts < 0 or not 0 <= severity <= 10:
            print("Invalid input")

        else:
            anomaly, anomaly_score, rf, probability, score, level = (
                predict_event(attempts, severity)
            )

            print("\n===== AI ANALYSIS RESULTS =====")
            print("Isolation Forest:", anomaly)
            print("Isolation Forest Score:", round(anomaly_score, 4))

            print("\nRandom Forest:", rf)
            print("Suspicious Probability:", round(probability * 100, 2), "%")

            print("\n===== FINAL RISK ASSESSMENT =====")
            print("Risk Score:", score, "/ 100")
            print("Risk Level:", level)

            print("\nNote: Experimental predictions using synthetic training data.")

    except ValueError:
        print("Please enter valid whole numbers.")
