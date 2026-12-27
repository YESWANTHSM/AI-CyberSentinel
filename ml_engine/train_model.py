
import json
import joblib
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve
)

# 1. Load dataset
with open("dataset/sample_logs.json", "r") as file:
    data = json.load(file)

df = pd.DataFrame(data)

X = df[[
    "event_type",
    "failed_attempts",
    "severity"
]]

y = (df["label"] == "suspicious").astype(int)

# 2. Split into training, validation and testing
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)

# 3. Preprocessing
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
X_val_encoded = preprocessor.transform(X_val)
X_test_encoded = preprocessor.transform(X_test)

# 4. Train only on normal training records
normal_mask = (y_train == 0).to_numpy()
X_normal = X_train_encoded[normal_mask]

model = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=42
)

model.fit(X_normal)

# 5. Select threshold using validation data
val_scores = model.decision_function(X_val_encoded)

precision, recall, thresholds = precision_recall_curve(
    y_val,
    -val_scores
)

f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

best_index = f1_scores.argmax()
threshold = -thresholds[best_index]

# 6. Evaluate on unseen test data
test_scores = model.decision_function(X_test_encoded)

predictions = (test_scores < threshold).astype(int)

print("===== ISOLATION FOREST EVALUATION =====")
print("Total records:", len(df))
print("Training records:", len(X_train))
print("Normal training records:", len(X_normal))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

print("\nSelected threshold:", round(threshold, 5))
print("Validation F1 score:", round(f1_scores[best_index], 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions, labels=[0, 1]))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Normal", "Suspicious"],
    zero_division=0
))

# 7. Save model, preprocessing and threshold
joblib.dump(
    {
        "preprocessor": preprocessor,
        "model": model,
        "threshold": float(threshold)
    },
    "ml_engine/anomaly_model.joblib"
)

print("\nIsolation Forest training completed!")
print("Model, preprocessor and threshold saved!")
