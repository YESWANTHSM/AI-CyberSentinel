import json
import joblib

from sklearn.ensemble import RandomForestClassifier

with open("dataset/sample_logs.json", "r") as file:
    data = json.load(file)

X = [
    [event["failed_attempts"], event["severity"]]
    for event in data
]

y = [
    1 if event["label"] == "suspicious" else 0
    for event in data
]

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

model.fit(X, y)

joblib.dump(
    model,
    "ml_engine/random_forest_model.joblib"
)

print("Random Forest model trained successfully!")
print("Model saved: ml_engine/random_forest_model.joblib")
