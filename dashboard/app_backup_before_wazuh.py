
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ml_engine.risk_score import calculate_risk

DATASET_PATH = PROJECT_ROOT / "dataset" / "sample_logs.json"

ISOLATION_MODEL_PATH = (
    PROJECT_ROOT / "ml_engine" / "anomaly_model.joblib"
)

RF_MODEL_PATH = (
    PROJECT_ROOT / "ml_engine" / "random_forest_model.joblib"
)

EVENT_TYPES = [
    "login_success",
    "login_failure",
    "file_access",
    "normal_activity",
    "multiple_login_failures",
    "account_locked",
    "unusual_activity"
]

st.set_page_config(
    page_title="AI CyberSentinel",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ AI CyberSentinel")
st.subheader("AI-Based Cyber Threat Detection System")
st.caption("Security event analysis using Machine Learning")
st.divider()


# LOAD MODELS

@st.cache_resource
def load_models():

    anomaly_data = joblib.load(ISOLATION_MODEL_PATH)

    isolation_model = anomaly_data["model"]
    preprocessor = anomaly_data["preprocessor"]
    threshold = anomaly_data["threshold"]

    rf_model = joblib.load(RF_MODEL_PATH)

    return isolation_model, preprocessor, threshold, rf_model


@st.cache_data
def load_data():

    with open(DATASET_PATH, "r") as file:
        data = json.load(file)

    return pd.DataFrame(data)


try:

    isolation_model, preprocessor, threshold, rf_model = load_models()

    df = load_data()

except Exception as error:

    st.error(f"Unable to load project files: {error}")
    st.stop()


# PREPARE FEATURES

features = df[
    ["event_type", "failed_attempts", "severity"]
]

encoded_features = preprocessor.transform(features)


# ISOLATION FOREST

isolation_scores = isolation_model.decision_function(
    encoded_features
)

df["isolation_forest"] = [
    "ANOMALY" if value < threshold else "NORMAL"
    for value in isolation_scores
]

df["isolation_score"] = isolation_scores


# RANDOM FOREST

rf_predictions = rf_model.predict(features)

df["random_forest"] = [
    "ANOMALY" if value == 1 else "NORMAL"
    for value in rf_predictions
]

probabilities = rf_model.predict_proba(features)

suspicious_index = list(rf_model.classes_).index(1)

df["suspicious_probability"] = (
    probabilities[:, suspicious_index] * 100
)


# RISK SCORE

risk_results = df.apply(
    lambda row: calculate_risk(
        row["random_forest"],
        int(row["severity"])
    ),
    axis=1
)

df["risk_score"] = [
    result[0] for result in risk_results
]

df["risk_level"] = [
    result[1] for result in risk_results
]


# DASHBOARD METRICS

st.header("📊 Security Overview")

total_events = len(df)

normal_events = (
    df["random_forest"] == "NORMAL"
).sum()

anomaly_events = (
    df["random_forest"] == "ANOMALY"
).sum()

high_risk_events = (
    df["risk_level"] == "HIGH"
).sum()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Events", total_events)
col2.metric("Normal Events", int(normal_events))
col3.metric("Suspicious Events", int(anomaly_events))
col4.metric("High Risk Events", int(high_risk_events))

st.divider()


# MODEL PERFORMANCE INFORMATION

st.header("🤖 Model Analysis")

col1, col2 = st.columns(2)

with col1:

    st.subheader("Isolation Forest")

    st.write(
        "Unsupervised anomaly detection model."
    )

    st.metric(
        "Detected Anomalies",
        int((df["isolation_forest"] == "ANOMALY").sum())
    )

    st.metric(
        "Calibrated Threshold",
        round(float(threshold), 5)
    )

with col2:

    st.subheader("Random Forest")

    st.write(
        "Supervised classification model."
    )

    st.metric(
        "Detected Suspicious Events",
        int(anomaly_events)
    )

    st.metric(
        "Average Suspicious Probability",
        f"{df['suspicious_probability'].mean():.2f}%"
    )

st.divider()


# EVENT DISTRIBUTION

st.header("📈 Security Event Visualization")

col1, col2 = st.columns(2)

with col1:

    event_counts = (
        df["event_type"]
        .value_counts()
        .reset_index()
    )

    event_counts.columns = ["Event Type", "Count"]

    fig1 = px.pie(
        event_counts,
        names="Event Type",
        values="Count",
        title="Event Type Distribution"
    )

    st.plotly_chart(fig1, use_container_width=True)


with col2:

    risk_counts = (
        df["risk_level"]
        .value_counts()
        .reset_index()
    )

    risk_counts.columns = ["Risk Level", "Count"]

    fig2 = px.bar(
        risk_counts,
        x="Risk Level",
        y="Count",
        title="Risk Level Distribution",
        text="Count"
    )

    st.plotly_chart(fig2, use_container_width=True)


# MODEL COMPARISON

st.subheader("Model Prediction Comparison")

comparison = pd.DataFrame({
    "Model": ["Isolation Forest", "Random Forest"],
    "Normal": [
        int((df["isolation_forest"] == "NORMAL").sum()),
        int((df["random_forest"] == "NORMAL").sum())
    ],
    "Anomaly": [
        int((df["isolation_forest"] == "ANOMALY").sum()),
        int((df["random_forest"] == "ANOMALY").sum())
    ]
})

fig3 = px.bar(
    comparison,
    x="Model",
    y=["Normal", "Anomaly"],
    barmode="group",
    title="Model Prediction Comparison"
)

st.plotly_chart(fig3, use_container_width=True)

st.divider()


# MANUAL EVENT PREDICTION

st.header("🔍 Test a Security Event")

st.write(
    "Enter event details to test both machine learning models."
)

with st.form("prediction_form"):

    event_type = st.selectbox(
        "Event Type",
        EVENT_TYPES
    )

    attempts = st.number_input(
        "Failed Login Attempts",
        min_value=0,
        max_value=100,
        value=0
    )

    severity = st.number_input(
        "Event Severity (0-10)",
        min_value=0,
        max_value=10,
        value=5
    )

    submitted = st.form_submit_button(
        "Analyze Security Event"
    )


if submitted:

    event = pd.DataFrame([{
        "event_type": event_type,
        "failed_attempts": int(attempts),
        "severity": int(severity)
    }])

    # ISOLATION FOREST

    encoded_event = preprocessor.transform(event)

    isolation_score = float(
        isolation_model.decision_function(
            encoded_event
        )[0]
    )

    isolation_result = (
        "ANOMALY"
        if isolation_score < threshold
        else "NORMAL"
    )

    # RANDOM FOREST

    rf_value = rf_model.predict(event)[0]

    event_probabilities = rf_model.predict_proba(event)[0]

    probability = float(
        event_probabilities[suspicious_index]
    )

    rf_result = (
        "ANOMALY" if rf_value == 1 else "NORMAL"
    )

    # RISK ASSESSMENT

    score, level = calculate_risk(
        rf_result,
        int(severity)
    )

    st.divider()
    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Isolation Forest")

        st.write("Prediction:", isolation_result)

        st.write(
            "Anomaly Score:",
            round(isolation_score, 4)
        )

        st.write(
            "Calibrated Threshold:",
            round(float(threshold), 5)
        )

    with col2:

        st.markdown("### Random Forest")

        st.write("Prediction:", rf_result)

        st.write(
            "Suspicious Probability:",
            f"{probability * 100:.2f}%"
        )

    st.divider()

    st.subheader("⚠️ Risk Assessment")

    col1, col2 = st.columns(2)

    col1.metric("Risk Score", f"{score}/100")
    col2.metric("Risk Level", level)

    st.progress(score / 100)

    if level == "HIGH":

        st.error(
            "High risk event detected. Further investigation is recommended."
        )

    elif level == "MEDIUM":

        st.warning(
            "Medium risk event. Review the event."
        )

    else:

        st.success(
            "Low risk event."
        )


st.divider()


# SEARCH AND FILTER EVENTS

st.header("📋 Security Event Records")

col1, col2 = st.columns(2)

with col1:

    selected_risk = st.multiselect(
        "Filter by Risk Level",
        ["LOW", "MEDIUM", "HIGH"],
        default=["LOW", "MEDIUM", "HIGH"]
    )

with col2:

    selected_prediction = st.multiselect(
        "Filter by Random Forest Prediction",
        ["NORMAL", "ANOMALY"],
        default=["NORMAL", "ANOMALY"]
    )

filtered_df = df[
    df["risk_level"].isin(selected_risk)
    & df["random_forest"].isin(selected_prediction)
]

st.dataframe(
    filtered_df,
    use_container_width=True,
    hide_index=True
)

st.caption(
    f"Showing {len(filtered_df)} of {len(df)} events."
)


# FOOTER

st.divider()

st.caption(
    "AI CyberSentinel | AI-Based Cyber Threat Detection System"
)

st.caption(
    "Experimental ML predictions. Models were trained using a synthetic dataset. "
    "Results do not establish real-world attack detection accuracy."
)
