import re

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def validate_input(text: str) -> bool:
    if not text or len(text.split()) < 3:
        return False
    return True
