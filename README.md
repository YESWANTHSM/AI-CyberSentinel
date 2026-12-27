# AI-CyberSentinel

AI-CyberSentinel is a prototype for machine-learning-based security event analysis with support for exported Wazuh alerts.

## Project layout

- `dashboard/` — Streamlit dashboard (`app.py`)
- `dataset/` — sample data and dataset generation
- `log_analysis/` — log parsing and Wazuh alert conversion
- `ml_engine/` — model training, prediction, anomaly detection, and risk scoring
- `tests/` — automated tests
- `archive/legacy_versions/` — older backup scripts
- `demo.py` — demo entry point
- `requirements.txt` — Python dependencies

## Setup

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
python ml_engine/train_model.py
python ml_engine/train_random_forest.py
streamlit run dashboard/app.py
```

Run tests with:

```bash
python -m unittest discover -s tests -v
```

## Scope and limitations

The current Wazuh integration processes exported alerts; it does not provide continuous live monitoring. The included dataset is for demonstration, and model results require validation with representative real-world security data.

The original uploaded project archive is retained at `AI-CyberSentinel-Upload.zip` for the complete source set.
