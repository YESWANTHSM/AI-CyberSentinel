import json
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

# Load dataset
with open("dataset/sample_logs.json", "r") as file:
    data = json.load(file)

df = pd.DataFrame(data)

X = df[
    ["event_type", "failed_attempts", "severity"]
]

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

# Random Forest pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "classifier",
        RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced"
        )
    )
])

# Train and evaluate
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("===== RANDOM FOREST COMPARISON =====")
print("Accuracy:", round(
    accuracy_score(y_test, predictions), 4
))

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
