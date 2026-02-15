from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import json
import numpy as np
from drift_detection import DriftDetector

# Load model, vectorizer, baseline
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

with open("baseline.json", "r") as f:
    baseline = json.load(f)

# Initialize
app = FastAPI(title="Sentiment Drift Detection API")
detector = DriftDetector(baseline)

from fastapi import Request

@app.post("/predict")
async def predict(request: Request):
    body = await request.json()
    req_text = body["text"]

    X = vectorizer.transform([req_text])

    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    confidence = float(np.max(probabilities))
    label = "positive" if prediction == 1 else "negative"

    detector.log_prediction(
        label=label,
        confidence=confidence,
        text_length=len(req_text.split())
    )

    return {
        "label": label,
        "confidence": round(confidence, 4),
        "scores": {
            "positive": round(float(probabilities[1]), 4),
            "negative": round(float(probabilities[0]), 4),
        }
    }

# ── /metrics ──
@app.get("/metrics")
def metrics():
    return detector.get_metrics()

# ── /health ──
@app.get("/health")
def health():
    return {"status": "healthy", "model": "v1"}