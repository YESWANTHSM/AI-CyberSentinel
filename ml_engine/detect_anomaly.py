import joblib
import pandas as pd

MODEL_FILE = "ml_engine/anomaly_model.joblib"


def detect_event(event_type, failed_attempts, severity):

    anomaly_data = joblib.load(MODEL_FILE)

    model = anomaly_data["model"]
    preprocessor = anomaly_data["preprocessor"]
    threshold = anomaly_data["threshold"]

    event = pd.DataFrame([{
        "event_type": event_type,
        "failed_attempts": failed_attempts,
        "severity": severity
    }])

    encoded_event = preprocessor.transform(event)

    score = model.decision_function(encoded_event)[0]

    result = "ANOMALY" if score < threshold else "NORMAL"

    return result, float(score)


if __name__ == "__main__":

    print("===== AI CYBERSENTINEL ANOMALY DETECTION =====")

    event_type = input("Enter event type: ").strip()

    try:
        attempts = int(input("Enter failed login attempts: "))
        severity = int(input("Enter event severity (0-10): "))

        if attempts < 0 or not 0 <= severity <= 10:
            raise ValueError

        result, score = detect_event(
            event_type,
            attempts,
            severity
        )

        print("\nPrediction:", result)
        print("Anomaly score:", round(score, 4))
        print("Note: Experimental ML prediction using calibrated threshold.")

    except ValueError:
        print("Invalid input.")
