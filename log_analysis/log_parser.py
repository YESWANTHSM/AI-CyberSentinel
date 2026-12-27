
import json
from pathlib import Path

# Dataset location
DATA_FILE = Path("dataset/sample_logs.json")


def load_logs():
    with open(DATA_FILE, "r") as file:
        return json.load(file)


def analyze_logs(logs):
    normal = 0
    suspicious = 0
    high_severity = []

    for log in logs:
        if log["label"] == "normal":
            normal += 1
        elif log["label"] == "suspicious":
            suspicious += 1

        if log["severity"] >= 7:
            high_severity.append(log)

    print("\n========== AI CYBERSENTINEL ==========")
    print("Total Events       :", len(logs))
    print("Normal Events      :", normal)
    print("Suspicious Events  :", suspicious)
    print("High Severity      :", len(high_severity))

    print("\n========== HIGH SEVERITY EVENTS ==========")

    for event in high_severity:
        print(
            "Event ID:", event["event_id"],
            "| Type:", event["event_type"],
            "| Severity:", event["severity"],
            "| IP:", event["source_ip"]
        )


if __name__ == "__main__":
    logs = load_logs()
    analyze_logs(logs)
