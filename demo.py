import subprocess
import sys

def run_step(title, command):
    print(f"\n\n========== {title} ==========", flush=True)

    result = subprocess.run(command)

    if result.returncode != 0:
        print(f"\nERROR: {title} failed.")
        sys.exit(result.returncode)


print("\n====================================")
print("       AI CYBERSENTINEL DEMO")
print(" AI-BASED CYBER THREAT DETECTION")
print("====================================")

python = sys.executable

# 1. Generate dataset
run_step(
    "DATASET GENERATION",
    [python, "dataset/generate_dataset.py"]
)

# 2. Analyze logs
run_step(
    "LOG ANALYSIS",
    [python, "log_analysis/log_parser.py"]
)

# 3. Train Isolation Forest
run_step(
    "ISOLATION FOREST TRAINING",
    [python, "ml_engine/train_model.py"]
)

# 4. Train Random Forest
run_step(
    "RANDOM FOREST TRAINING",
    [python, "ml_engine/train_random_forest.py"]
)

# 5. Run anomaly detection
run_step(
    "ISOLATION FOREST PREDICTION",
    [python, "ml_engine/detect_anomaly.py"]
)

# 6. Run Random Forest prediction
run_step(
    "RANDOM FOREST PREDICTION",
    [python, "ml_engine/predict_event.py"]
)

# 7. Risk scoring
run_step(
    "RISK SCORING",
    [python, "ml_engine/risk_score.py"]
)
# 8. Real Wazuh Alert Analysis
run_step(
    "WAZUH SECURITY ANALYSIS",
    [python, "ml_engine/predict_wazuh.py"]
)
print("\n====================================")
print("       DEMO COMPLETED")
print("====================================")
print("\nNote: ML predictions are experimental.")
print("Models are trained using synthetic dataset.")
