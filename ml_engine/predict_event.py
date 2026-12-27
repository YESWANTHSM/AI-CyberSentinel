import joblib
import pandas as pd

try:
    from ml_engine.risk_score import calculate_risk
except ModuleNotFoundError:
    from risk_score import calculate_risk

ANOMALY_MODEL = "ml_engine/anomaly_model.joblib"
RANDOM_FOREST_MODEL = "ml_engine/random_forest_model.joblib"


def predict_event(event_type, failed_attempts, severity):

    # Load trained models
    anomaly_data = joblib.load(ANOMALY_MODEL)
    anomaly_model = anomaly_data["model"]
    preprocessor = anomaly_data["preprocessor"]
    threshold=anomaly_data["threshold"]    
    rf_model = joblib.load(RANDOM_FOREST_MODEL)

    # Prepare event
    event = pd.DataFrame([{
        "event_type": event_type,
        "failed_attempts": failed_attempts,
        "severity": severity
    }])

    # Isolation Forest prediction
    encoded_event = preprocessor.transform(event)

    anomaly_prediction = anomaly_model.predict(encoded_event)[0]
    anomaly_result = (
        "NORMAL" if anomaly_prediction == 1 else "ANOMALY"
    )

    anomaly_score = float(
        anomaly_model.decision_function(encoded_event)[0]
    )
    anomaly_score = float(
         anomaly_model.decision_function(encoded_event)[0]
    )

    anomaly_result = (
         "ANOMALY" if anomaly_score < threshold else "NORMAL"
    )
    # Random Forest prediction
    rf_prediction = rf_model.predict(event)[0]

    probabilities = rf_model.predict_proba(event)[0]
    classes = list(rf_model.classes_)

    suspicious_index = classes.index(1)
    suspicious_probability = float(
        probabilities[suspicious_index]
    )

    rf_result = (
        "ANOMALY" if rf_prediction == 1 else "NORMAL"
    )

    # Risk score uses Random Forest result
    risk_score, risk_level = calculate_risk(
        rf_result,
        severity
    )

    return (
        anomaly_result,
        anomaly_score,
        rf_result,
        suspicious_probability,
        risk_score,
        risk_level
    )


if __name__ == "__main__":

    print("===== AI CYBERSENTINEL EVENT PREDICTION =====")

    event_type = input(
        "Event type (login_success/login_failure/"
        "file_access/normal_activity/multiple_login_failures/"
        "account_locked/unusual_activity): "
    ).strip()

    try:
        attempts = int(input("Failed attempts: "))
        severity = int(input("Severity (0-10): "))

        if attempts < 0 or not 0 <= severity <= 10:
            raise ValueError

        results = predict_event(
            event_type,
            attempts,
            severity
        )

        (
            anomaly_result,
            anomaly_score,
            rf_result,
            probability,
            risk_score,
            risk_level
        ) = results

        print("\n===== PREDICTION RESULTS =====")
        print("Isolation Forest:", anomaly_result)
        print("Anomaly score:", round(anomaly_score, 4))
        print("Random Forest:", rf_result)
        print(
            "Suspicious probability:",
            round(probability * 100, 2), "%"
        )
        print("Risk score:", risk_score, "/ 100")
        print("Risk level:", risk_level)

    except ValueError:
        print("Invalid input. Check failed attempts and severity.")
