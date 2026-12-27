import json
import random
from datetime import datetime, timedelta

random.seed(42)

events = []
start_time = datetime(2026, 12, 2, 9, 0)

event_types = [
    "login_success",
    "login_failure",
    "file_access",
    "normal_activity",
    "multiple_login_failures",
    "account_locked",
    "unusual_activity"
]

for i in range(1, 201):

    if random.random() < 0.80:
        label = "normal"
    else:
        label = "suspicious"

    event_type = random.choice(event_types)

    if label == "normal":

        if event_type == "login_success":
            failed_attempts = 0
            severity = random.randint(0, 3)

        elif event_type == "login_failure":
            failed_attempts = random.randint(0, 3)
            severity = random.randint(1, 6)

        elif event_type == "file_access":
            failed_attempts = random.randint(0, 2)
            severity = random.randint(0, 5)

        elif event_type == "account_locked":
            failed_attempts = random.randint(1, 4)
            severity = random.randint(2, 6)

        else:
            failed_attempts = random.randint(0, 3)
            severity = random.randint(1, 6)

    else:

        if event_type == "login_success":
            failed_attempts = random.randint(3, 8)
            severity = random.randint(4, 8)

        elif event_type == "login_failure":
            failed_attempts = random.randint(4, 15)
            severity = random.randint(5, 10)

        elif event_type == "file_access":
            failed_attempts = random.randint(2, 8)
            severity = random.randint(5, 9)

        elif event_type == "account_locked":
            failed_attempts = random.randint(4, 15)
            severity = random.randint(5, 10)

        else:
            failed_attempts = random.randint(3, 15)
            severity = random.randint(5, 10)

    event = {
        "event_id": i,
        "timestamp": (
            start_time + timedelta(minutes=i * 5)
        ).isoformat(),
        "source_ip": f"192.168.1.{random.randint(10, 50)}",
        "event_type": event_type,
        "failed_attempts": failed_attempts,
        "severity": severity,
        "label": label
    }

    events.append(event)

with open("dataset/sample_logs.json", "w") as file:
    json.dump(events, file, indent=4)

print("Dataset generated successfully!")
print("Total events:", len(events))
print("Normal events:", sum(
    e["label"] == "normal" for e in events
))
print("Suspicious events:", sum(
    e["label"] == "suspicious" for e in events
))
