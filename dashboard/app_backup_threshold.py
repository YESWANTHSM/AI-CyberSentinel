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

    rf_model = joblib.load(RF_MODEL_PATH)

    return isolation_model, preprocessor, rf_model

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
    isolation_model, preprocessor, threshold,rf_model = load_models()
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

df["isolation_score"] = isolation_scores# ISOLATION FOREST

isolation_predictions = isolation_model.predict(
    encoded_features
)

df["isolation_forest"] = [
    "ANOMALY" if value == -1 else "NORMAL"
    for value in isolation_predictions
]

df["isolation_score"] = isolation_model.decision_function(
    encoded_features
)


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


# SECURITY OVERVIEW

st.header("📊 Security Overview")

total = len(df)
normal = int((df["random_forest"] == "NORMAL").sum())
suspicious = int((df["random_forest"] == "ANOMALY").sum())
high_risk = int((df["risk_level"] == "HIGH").sum())

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Events", total)
col2.metric("Normal Events", normal)
col3.metric("Suspicious Events", suspicious)
col4.metric("High Risk Events", high_risk)

st.divider()


# MODEL ANALYSIS

st.header("🤖 AI Model Analysis")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Isolation Forest")

    st.metric(
        "Anomalies Detected",
        int((df["isolation_forest"] == "ANOMALY").sum())
    )

    st.metric(
        "Normal Events",
        int((df["isolation_forest"] == "NORMAL").sum())
    )

    st.caption("Detects unusual patterns in security events.")

with col2:
    st.subheader("Random Forest")

    st.metric("Suspicious Events", suspicious)
    st.metric("Normal Events", normal)

    st.caption("Classifies events as normal or suspicious.")

st.divider()


# CHARTS

st.header("📈 Security Visualizations")

col1, col2 = st.columns(2)

with col1:
    chart_data = pd.DataFrame({
        "Classification": ["Normal", "Suspicious"],
        "Count": [normal, suspicious]
    })

    fig1 = px.pie(
        chart_data,
        names="Classification",
        values="Count",
        hole=0.4,
        title="Event Classification"
    )

    st.plotly_chart(fig1, use_container_width=True)

with col2:
    risk_data = (
        df["risk_level"]
        .value_counts()
        .reindex(["LOW", "MEDIUM", "HIGH"], fill_value=0)
        .rename_axis("Risk Level")
        .reset_index(name="Count")
    )

    fig2 = px.bar(
        risk_data,
        x="Risk Level",
        y="Count",
        text="Count",
        title="Risk Distribution"
    )

    st.plotly_chart(fig2, use_container_width=True)

st.divider()


# MANUAL EVENT PREDICTION

st.header("🔍 Manual Security Event Analysis")

with st.form("prediction_form"):

    event_type = st.selectbox(
        "Security Event Type",
        EVENT_TYPES
    )

    attempts = st.number_input(
        "Failed Login Attempts",
        min_value=0,
        max_value=100,
        value=5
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

    # Isolation Forest
    encoded_event = preprocessor.transform(event)

    isolation_value = isolation_model.predict(
        encoded_event
    )[0]

    isolation_score = isolation_model.decision_function(
        encoded_event
    )[0]

    isolation_result = (
        "ANOMALY" if isolation_value == -1 else "NORMAL"
    )

    # Random Forest
    rf_value = rf_model.predict(event)[0]

    event_probabilities = rf_model.predict_proba(event)[0]

    probability = event_probabilities[suspicious_index]

    rf_result = (
        "ANOMALY" if rf_value == 1 else "NORMAL"
    )

    # Risk assessment
    score, level = calculate_risk(
        rf_result,
        int(severity)
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Isolation Forest")
        st.write("Prediction:", isolation_result)
        st.write(
            "Anomaly Score:",
            round(float(isolation_score), 4)
        )

    with col2:
        st.subheader("Random Forest")
        st.write("Prediction:", rf_result)
        st.write(
            "Suspicious Probability:",
            f"{probability * 100:.2f}%"
        )

    st.divider()
    st.subheader("Final Risk Assessment")

    col1, col2 = st.columns(2)

    col1.metric("Risk Score", f"{score}/100")
    col2.metric("Risk Level", level)

    st.caption(
        "Risk score uses Random Forest prediction and severity."
    )


st.divider()


# SECURITY EVENT TABLE

st.header("📋 Security Event Details")

search_text = st.text_input(
    "Search Event Type or Source IP"
)

risk_filter = st.multiselect(
    "Filter Risk Level",
    ["LOW", "MEDIUM", "HIGH"],
    default=["LOW", "MEDIUM", "HIGH"]
)

filtered_df = df.copy()

if search_text:
    mask = (
        filtered_df["event_type"].astype(str).str.contains(
            search_text,
            case=False,
            na=False,
            regex=False
        )
        |
        filtered_df["source_ip"].astype(str).str.contains(
            search_text,
            case=False,
            na=False,
            regex=False
        )
    )

    filtered_df = filtered_df[mask]

filtered_df = filtered_df[
    filtered_df["risk_level"].isin(risk_filter)
]

display_columns = [
    "event_id",
    "timestamp",
    "source_ip",
    "event_type",
    "failed_attempts",
    "severity",
    "isolation_forest",
    "random_forest",
    "suspicious_probability",
    "risk_score",
    "risk_level"
]

st.dataframe(
    filtered_df[display_columns],
    use_container_width=True,
    hide_index=True
)

st.divider()

st.caption(
    "AI CyberSentinel | Experimental project using synthetic "
    "security data. Wazuh analysis is available separately."
)

st.warning(
    "Model predictions are experimental. Models were trained "
    "on synthetic data, not labelled real-world Wazuh events."
)
