import tensorflow as tf
import numpy as np
import cv2
import json

# -------- LOAD MODEL --------
model = tf.keras.models.load_model("skin_model.h5")

# -------- LOAD LABELS --------
with open("labels.json", "r") as f:
    class_indices = json.load(f)
inv_map = {v:k for k,v in class_indices.items()}

# ------- HELPER --------
def predict_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (224,224))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    preds = model.predict(img)[0]
    class_idx = np.argmax(preds)
    confidence = preds[class_idx]

    label = inv_map[class_idx]

    # severity logic
    if confidence >= 0.75:
        severity = "High"
    elif confidence >= 0.50:
        severity = "Medium"
    else:
        severity = "Low"

    return {
        "disease": label,
        "confidence": float(confidence),
        "severity": severity
    }

if __name__ == "__main__":
    import sys
    image_path = sys.argv[1]
    result = predict_image(image_path)
    print(result)
