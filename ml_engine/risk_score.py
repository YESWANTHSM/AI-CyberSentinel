def calculate_risk(ml_result, severity):
    risk_score = severity * 10

    if ml_result == "ANOMALY":
        risk_score += 20

    risk_score = min(risk_score, 100)

    if risk_score >= 80:
        level = "HIGH"
    elif risk_score >= 50:
        level = "MEDIUM"
    else:
        level = "LOW"

    return risk_score, level


if __name__ == "__main__":
    print("===== CYBERSENTINEL RISK SCORING =====")

    ml_result = input("Enter ML result (NORMAL/ANOMALY): ").strip().upper()
    severity = int(input("Enter severity (0-10): "))

    if ml_result not in ["NORMAL", "ANOMALY"] or not 0 <= severity <= 10:
        print("Invalid input")
    else:
        score, level = calculate_risk(ml_result, severity)

        print("\nRisk Score:", score, "/ 100")
        print("Risk Level:", level)
