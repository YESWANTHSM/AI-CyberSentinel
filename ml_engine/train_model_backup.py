import json
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

# Load dataset
with open("dataset/sample_logs.json", "r") as file:
    data = json.load(file)

# Features and labels
X = [
    [event["failed_attempts"], event["severity"]]
    for event in data
]

y = [
    1 if event["label"] == "suspicious" else 0
    for event in data
]

# Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train using normal events only
normal_training_data = [
    features
    for features, label in zip(X_train, y_train)
    if label == 0
]

model = IsolationForest(
    n_estimators=100,
    contamination=0.05,
    random_state=42
)

model.fit(normal_training_data)

# Predict unseen test events
predictions = model.predict(X_test)

# Convert predictions: -1 = anomaly, 1 = normal
predictions = [
    1 if prediction == -1 else 0
    for prediction in predictions
]

print("===== AI CYBERSENTINEL MODEL EVALUATION =====")
print("Total records:", len(data))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Normal", "Suspicious"],
    zero_division=0
))

# Save model
joblib.dump(model, "ml_engine/anomaly_model.joblib")

print("Model saved successfully!")      
