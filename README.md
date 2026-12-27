# AI CyberSentinel
## AI-Based Cyber Threat Detection System using Wazuh and Machine Learning

AI CyberSentinel is an academic project that analyses security events using Wazuh alerts and machine-learning models. It combines event parsing, anomaly detection, suspicious-event classification, risk scoring, and a Streamlit dashboard.

## Features
- Analyse generated security-event datasets.
- Parse and normalize exported Wazuh alerts.
- Use Isolation Forest for anomaly detection.
- Use Random Forest for suspicious-event classification.
- Calculate risk scores and assign Low, Medium, or High levels.
- Display results in a Streamlit dashboard.
- Run automated project tests.

## Architecture
1. **Data input:** Synthetic security events and exported Wazuh alert JSON.
2. **Log analysis:** Parse and normalize event fields.
3. **Machine learning:** Isolation Forest and Random Forest.
4. **Risk assessment:** Combine event severity and model output into a risk score.
5. **Dashboard:** Present event counts, predictions, and risk summaries.

## Technologies
- Python, Wazuh
- scikit-learn, pandas, NumPy
- Streamlit, Plotly
- pytest

## Demonstration results
The current synthetic dataset contains 200 events (157 normal and 43 suspicious). The exported Wazuh sample contained 81 original alerts, converted into 79 events after processing.

On the current held-out synthetic test split:
- Isolation Forest accuracy: 0.88
- Random Forest accuracy: 1.00

These results come from a small synthetic dataset and are not evidence of production or real-world detection performance.

For the exported Wazuh sample, the dashboard reports 79 converted events: 0 Isolation Forest anomalies, 0 Random Forest suspicious classifications, 0 High-risk, 4 Medium-risk, and 75 Low-risk events.

## Limitations
- Wazuh analysis currently uses an exported alert file; it is not continuous live monitoring.
- The ML dataset is small and synthetic.
- Larger, diverse, independently collected datasets are needed for meaningful evaluation before real-world deployment.

## Run locally
Create and activate a Python virtual environment, install the dependencies, and start the dashboard:

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

Run the demo and tests:

```bash
python demo.py
python -m pytest tests/ -v
```

Adjust the install and launch commands if your local project uses a different dependency file or entry point.

## Repository safety
Do not commit virtual environments, backup archives, credentials, API keys, private configuration, or raw Wazuh logs. Include only sanitized sample data.

## Author
Yeswanth S M [B.E CAE(AIML)]
V.S.B Engineering college 
