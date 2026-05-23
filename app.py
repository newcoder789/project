"""
api.py
Flask REST API — bridges Unity VR frontend (or any HTTP client) to the ML backend.

Endpoints:
  POST /predict        — accepts JSON test data, returns prediction
  GET  /health         — health check
  GET  /model_info     — returns model metadata and accuracy stats
  GET  /demo/<profile> — returns prediction for a demo profile

Run:
  python api.py
  
Then Unity (or the web demo) calls:
  POST http://localhost:5000/predict
  Content-Type: application/json
  Body: { "snellen_score": 0.62, "snellen_accuracy": 0.65, ... }
"""

from flask import Flask, request, jsonify
import json
import os
from predict import predict, DEMO_PROFILES, CLASS_NAMES, CLASS_INFO
from datetime import datetime

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False


# ── Health check ──────────────────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    models_ready = os.path.exists("models/xgboost.pkl")
    return jsonify({
        "status":       "ok" if models_ready else "models_not_trained",
        "models_ready": models_ready,
        "timestamp":    datetime.now().isoformat(),
    })


# ── Model metadata ────────────────────────────────────────────────────────────
@app.route("/model_info", methods=["GET"])
def model_info():
    try:
        with open("models/metadata.json") as f:
            metadata = json.load(f)
        return jsonify({"status": "ok", "data": metadata})
    except FileNotFoundError:
        return jsonify({"status": "error", "message": "Models not trained yet"}), 404


# ── Main prediction endpoint ──────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict_endpoint():
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"status": "error", "message": "No JSON body provided"}), 400

        result = predict(data)
        return jsonify({"status": "ok", "result": result})

    except ValueError as e:
        return jsonify({"status": "error", "message": str(e)}), 422
    except FileNotFoundError as e:
        return jsonify({"status": "error", "message": str(e)}), 503
    except Exception as e:
        return jsonify({"status": "error", "message": f"Internal error: {str(e)}"}), 500


# ── Demo endpoint ─────────────────────────────────────────────────────────────
@app.route("/demo/<profile>", methods=["GET"])
def demo_endpoint(profile):
    if profile not in DEMO_PROFILES:
        return jsonify({
            "status": "error",
            "message": f"Unknown profile. Choose from: {list(DEMO_PROFILES.keys())}"
        }), 404

    result = predict(DEMO_PROFILES[profile])
    return jsonify({"status": "ok", "profile": profile, "result": result})


# ── All classes info ──────────────────────────────────────────────────────────
@app.route("/classes", methods=["GET"])
def classes_endpoint():
    return jsonify({"status": "ok", "classes": CLASS_INFO})


if __name__ == "__main__":
    print("🚀 VR Eye ML API starting...")
    print("   Endpoints:")
    print("     GET  /health")
    print("     GET  /model_info")
    print("     GET  /classes")
    print("     POST /predict")
    print("     GET  /demo/<profile>")
    print()
    app.run(host="0.0.0.0", port=5000, debug=True)