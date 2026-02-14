def generate_explanation(text: str, features: dict):
    triggers = [k for k, v in features.items() if v == 1]

    explanation = {
        "detected_symptoms": triggers,
        "summary": f"Risk influenced by: {', '.join(triggers)}"
    }

    return explanation
