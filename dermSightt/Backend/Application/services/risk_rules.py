def apply_risk_rules(features: dict):
    score = 0

    if features.get("bleeding") and features.get("growth"):
        score += 0.4

    if features.get("fever") and features.get("pus"):
        score += 0.5

    if features.get("pain"):
        score += 0.2

    return min(score, 1.0)
