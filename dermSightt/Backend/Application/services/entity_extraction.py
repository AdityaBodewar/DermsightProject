SYMPTOM_KEYWORDS = {
    "itching": ["itch", "itching"],
    "bleeding": ["bleeding", "blood", "oozing"],
    "pain": ["pain", "hurts", "tender"],
    "growth": ["growing", "bigger", "expanding"],
    "color_change": ["dark", "black", "red", "brown"],
    "fever": ["fever"],
    "pus": ["pus", "infection"],
}

def extract_entities(text: str):
    extracted = {}
    for key, keywords in SYMPTOM_KEYWORDS.items():
        extracted[key] = int(any(word in text for word in keywords))
    return extracted
