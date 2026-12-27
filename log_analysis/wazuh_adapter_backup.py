import json
import re
from pathlib import Path

WAZUH_FILE = Path("dataset/wazuh-alerts-clean.json")


def load_wazuh_alerts():
    alerts = []

    with open(WAZUH_FILE, "r") as file:
        for line in file:
            try:
                alerts.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    return alerts


def convert_alerts(alerts):
    converted = []
    seen_failures = set()

    for alert in alerts:
        rule = alert.get("rule", {})
        rule_id = str(rule.get("id", ""))
        description = rule.get("description", "")
        full_log = alert.get("full_log", "")
        agent = alert.get("agent", {}).get("name")

        severity = int(rule.get("level", 0))
        failed_attempts = 0

        # Process only explicit authentication failures
        if rule_id in ("5503", "2501"):
            pid_match = re.search(r"login\[(\d+)\]", full_log)

            if pid_match:
                pid = pid_match.group(1)
                key = (agent, pid)

                # Skip the second Wazuh alert for the same incident
                if key in seen_failures:
                    continue

                seen_failures.add(key)

            failed_attempts = 1

        event = {
            "timestamp": alert.get("timestamp"),
            "agent": agent,
            "event_type": description,
            "rule_id": rule_id,
            "failed_attempts": failed_attempts,
            "severity": severity
        }

        converted.append(event)

    return converted


if __name__ == "__main__":
    alerts = load_wazuh_alerts()
    events = convert_alerts(alerts)

    total_failures = sum(
        event["failed_attempts"] for event in events
    )

    print("===== WAZUH AI CYBERSENTINEL =====")
    print("Original Wazuh alerts:", len(alerts))
    print("Events after deduplication:", len(events))
    print("Unique failed-login incidents:", total_failures)

    print("\n===== FAILED LOGIN EVENTS =====")

    for event in events:
        if event["failed_attempts"] == 1:
            print(event)
