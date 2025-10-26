from __future__ import annotations
from pathlib import Path
from typing import Any, Dict

import numpy as np
from flask import Flask, jsonify, render_template, request

from .pipeline import load_artifacts, predict_one

app = Flask(__name__, template_folder=str(Path(__file__).with_name("templates")))

# Try to warm-load artifacts for both datasets
ART: Dict[str, Dict[str, Any]] = {}
for ds in ("CICIDS2017", "NSL-KDD"):
    try:
        ART[ds] = load_artifacts(ds)
    except Exception:
        ART[ds] = {}

@app.get("/health")
def health():
    return jsonify({"status": "ok", "datasets": list(ART.keys())})

@app.get("/")
def index():
    return render_template("index.html")

@app.post("/predict")
def predict():
    payload = request.get_json(force=True, silent=True) or {}
    dataset = payload.get("dataset", "CICIDS2017")
    features = payload.get("features")
    if dataset not in ("CICIDS2017", "NSL-KDD"):
        return jsonify({"error": f"Unknown dataset '{dataset}'"}), 400
    if features is None:
        return jsonify({"error": "Missing 'features' (array of numbers)"}), 400
    if isinstance(features, dict):
        values = features.get("values")
    else:
        values = features
    try:
        x = np.array(values, dtype=float)
    except Exception:
        return jsonify({"error": "Invalid 'features' format; must be list of numbers"}), 400

    try:
        out = predict_one(dataset, x)
        out["dataset"] = dataset
        return jsonify(out)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # Run: python -m app.dashboard
    app.run(host="0.0.0.0", port=8000, debug=False)