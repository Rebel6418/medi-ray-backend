from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import os
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from datetime import datetime

# ---------------- APP INIT ----------------
app = Flask(__name__)
CORS(app)

# ---------------- MODEL ----------------
model = MobileNetV2(weights="imagenet", include_top=True)

# ---------------- REPORT STORAGE ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

# ---------------- HEALTH CHECK ----------------
@app.route("/")
def home():
    return jsonify({
        "status": "MEDI-RAY backend is running",
        "model": "MobileNetV2 (ImageNet)"
    })

# ---------------- PDF GENERATOR ----------------
def generate_pdf(report):
    filename = f"{report['patient_id']}_report.pdf"
    filepath = os.path.join(REPORT_DIR, filename)

    c = canvas.Canvas(filepath, pagesize=A4)
    width, height = A4

    y = height - 50
    c.setFont("Helvetica-Bold", 18)
    c.drawString(50, y, "MEDI-RAY : AI Radiology Report")

    y -= 30
    c.setFont("Helvetica", 11)

    for key, value in report.items():
        c.drawString(50, y, f"{key.replace('_',' ').title()}: {value}")
        y -= 18

    y -= 20
    c.setFont("Helvetica-Oblique", 9)
    c.drawString(
        50,
        y,
        "Disclaimer: This AI-generated report is for clinical assistance only and not a final diagnosis."
    )

    c.showPage()
    c.save()
    return filename

# ---------------- PREDICTION API ----------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        file = request.files["image"]
        patient = request.form

        img = Image.open(file).convert("RGB")
        img = img.resize((224, 224))

        arr = np.expand_dims(np.array(img), axis=0)
        arr = preprocess_input(arr)

        preds = model.predict(arr)
        confidence = float(np.max(preds))

        # --- Clinical-style decision logic ---
        if confidence < 0.40:
            prediction = "Needs further radiological review"
        elif confidence < 0.70:
            prediction = "Possible abnormality detected"
        else:
            prediction = "No significant abnormality detected"

        report = {
            "patient_id": patient.get("id", "N/A"),
            "patient_name": patient.get("name", "N/A"),
            "age": patient.get("age", "N/A"),
            "study": "Chest X-ray (PA View)",
            "finding": prediction,
            "confidence": f"{round(confidence * 100, 2)}%",
            "date": datetime.now().strftime("%d-%m-%Y %H:%M")
        }

        pdf_name = generate_pdf(report)

        return jsonify({
            "prediction": prediction,
            "confidence": round(confidence * 100, 2),
            "report": report,
            "download_url": f"/download/{pdf_name}"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ---------------- DOWNLOAD REPORT ----------------
@app.route("/download/<filename>")
def download(filename):
    filepath = os.path.join(REPORT_DIR, filename)
    if not os.path.exists(filepath):
        return jsonify({"error": "File not found"}), 404

    return send_file(filepath, as_attachment=True)

# ---------------- RUN ----------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
