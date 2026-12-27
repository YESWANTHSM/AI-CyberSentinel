import json
import joblib
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Load dataset
with open("dataset/sample_logs.json", "r") as file:
    data = json.load(file)

df = pd.DataFrame(data)

X = df[[
    "event_type",
    "failed_attempts",
    "severity"
]]

y = (df["label"] == "suspicious").astype(int)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "event_type",
            OneHotEncoder(handle_unknown="ignore"),
            ["event_type"]
        ),
        (
            "numeric_features",
            "passthrough",
            ["failed_attempts", "severity"]
        )
    ]
)

X_train_encoded = preprocessor.fit_transform(X_train)
X_test_encoded = preprocessor.transform(X_test)

# Train Isolation Forest on normal training records
normal_mask = (y_train == 0).to_numpy()
X_normal = X_train_encoded[normal_mask]

model = IsolationForest(
    n_estimators=100,
    contamination=0.10,
    random_state=42
)

model.fit(X_normal)

# Predict
raw_predictions = model.predict(X_test_encoded)

# Isolation Forest: 1 = normal, -1 = anomaly
predictions = [
    0 if value == 1 else 1
    for value in raw_predictions
]

print("===== ISOLATION FOREST EVALUATION =====")
print("Total records:", len(df))
print("Normal training records:", len(X_normal))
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

# Save model and preprocessing together
joblib.dump(
    {
        "preprocessor": preprocessor,
        "model": model
    },
    "ml_engine/anomaly_model.joblib"
)

print("\nIsolation Forest training completed!")
print("Model and preprocessor saved successfully!")
