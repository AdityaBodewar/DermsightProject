from flask import Flask, request, jsonify
from pydantic import BaseModel, ValidationError
from services.preprocessing import clean_text, validate_input
from services.entity_extraction import extract_entities
from services.risk_rules import apply_risk_rules
from services.explainability import generate_explanation
from models.text_model import TextClassifier
from config import RISK_THRESHOLDS

import os
import json
import numpy as np
import cv2
import tensorflow as tf
import google.generativeai as genai
from dotenv import load_dotenv

# =====================================================
# INITIALIZATION
# =====================================================

load_dotenv()
app = Flask(__name__)

text_classifier = TextClassifier()

MODEL_PATH = "skin_model.h5"
LABEL_PATH = "labels.json"
IMG_SIZE = 224

# =====================================================
# LOAD IMAGE MODEL
# =====================================================

image_model = tf.keras.models.load_model(MODEL_PATH)

with open(LABEL_PATH, "r") as f:
    class_indices = json.load(f)

inv_map = {v: k for k, v in class_indices.items()}

# =====================================================
# LOAD GEMINI MODEL
# =====================================================

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

try:
    gemini_model = genai.GenerativeModel("gemini-2.5-flash")
except Exception as e:
    print("Gemini initialization failed:", e)
    gemini_model = None


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def preprocess_image(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Invalid image")

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    return img


def get_severity(confidence):
    if confidence >= 0.75:
        return "High"
    elif confidence >= 0.50:
        return "Medium"
    else:
        return "Low"


def determine_risk_level(score: float):
    if score >= RISK_THRESHOLDS["high"]:
        return "high"
    elif score >= RISK_THRESHOLDS["moderate"]:
        return "moderate"
    else:
        return "low"


def generate_medical_report(data_dict):
    """
    Generates a structured dermatology precaution & treatment report
    using Gemini.
    """

    if gemini_model is None:
        return "AI report generation unavailable."

    prompt = f"""
You are an AI dermatology triage assistant.

Based on the structured prediction data below, generate a detailed,
patient-friendly medical report.

The report must include:

1. Clinical Interpretation
2. Risk Level Explanation
3. Possible Condition Overview (educational only, not diagnosis)
4. Immediate Precautions
5. Home Care Recommendations
6. General Treatment Options (non-prescriptive, no dosage)
7. Warning Signs (when to seek urgent care)
8. Lifestyle Advice
9. Safety Disclaimer

STRICT RULES:
- Do NOT diagnose.
- Do NOT prescribe medication.
- Do NOT give dosage.
- Keep it medically responsible.
- Keep it patient-friendly.

Structured Prediction Data:
{json.dumps(data_dict, indent=2)}
"""

    response = gemini_model.generate_content(prompt)
    return response.text


# =====================================================
# ROUTES
# =====================================================

@app.route("/")
def home():
    return jsonify({"message": "Skin Disease Classification API Running"})


# =====================================================
# IMAGE ONLY
# =====================================================

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        image_bytes = request.files["file"].read()
        img = preprocess_image(image_bytes)

        predictions = image_model.predict(img)[0]
        class_index = np.argmax(predictions)
        confidence = float(predictions[class_index])
        disease = inv_map[class_index]

        return jsonify({
            "disease": disease,
            "confidence": round(confidence, 4),
            "severity": get_severity(confidence)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# =====================================================
# TEXT ONLY
# =====================================================

class TextInput(BaseModel):
    text: str


@app.route("/analyze-text", methods=["POST"])
def analyze_text():
    try:
        data = TextInput(**request.json)
    except ValidationError as e:
        return jsonify({"error": str(e)}), 400

    if not validate_input(data.text):
        return jsonify({"error": "Please provide more detailed symptoms."}), 400

    cleaned = clean_text(data.text)
    features = extract_entities(cleaned)

    rule_score = apply_risk_rules(features)
    ml_probs = text_classifier.predict(cleaned)
    ml_score = max(ml_probs)

    final_score = max(rule_score, ml_score)

    return jsonify({
        "risk_score": round(final_score, 3),
        "risk_level": determine_risk_level(final_score),
        "clinical_features": features,
        "disclaimer": "This is not a medical diagnosis."
    })


# =====================================================
# COMBINED + AUTO AI REPORT
# =====================================================

@app.route("/analyze-combined", methods=["POST"])
def analyze_combined():
    try:
        if "file" not in request.files or "text" not in request.form:
            return jsonify({"error": "Image and text required"}), 400

        image_bytes = request.files["file"].read()
        user_text = request.form["text"]

        if not validate_input(user_text):
            return jsonify({"error": "Please provide more detailed symptoms."}), 400

        # TEXT ANALYSIS
        cleaned = clean_text(user_text)
        features = extract_entities(cleaned)

        rule_score = apply_risk_rules(features)
        ml_probs = text_classifier.predict(cleaned)
        text_score = max(rule_score, max(ml_probs))
        text_risk_level = determine_risk_level(text_score)

        # IMAGE ANALYSIS
        img = preprocess_image(image_bytes)
        predictions = image_model.predict(img)[0]

        class_index = np.argmax(predictions)
        confidence = float(predictions[class_index])
        predicted_disease = inv_map[class_index]
        image_severity = get_severity(confidence)

        # FINAL FUSION
        final_score = max(text_score, confidence)
        final_risk_level = determine_risk_level(final_score)

        combined_result = {
            "predicted_disease": predicted_disease,
            "image_confidence": round(confidence, 3),
            "image_severity": image_severity,
            "text_risk_score": round(text_score, 3),
            "text_risk_level": text_risk_level,
            "final_risk_score": round(final_score, 3),
            "final_risk_level": final_risk_level,
            "clinical_features": features
        }

        # GENERATE AI MEDICAL REPORT
        ai_report = generate_medical_report(combined_result)

        return jsonify({
            "combined_analysis": combined_result,
            "ai_medical_report": ai_report,
            "system_disclaimer": "This AI-generated report is not a medical diagnosis. Always consult a licensed healthcare provider."
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# =====================================================
# RUN
# =====================================================

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
