# ML-based Intrusion Detection System (IDS)

Supervised + anomaly detection with human-readable explanations and CVSS severity mapping. Minimal Flask dashboard for random predictions and single-row uploads. Supports NSL-KDD and CICIDS2017.

This repository contains:
- Training/prediction pipeline (`app/pipeline.py`)
- Data cleaners (`app/clean.py`, `app/clean_nslkdd.py`)
- Web dashboard (`app/dashboard.py`, `app/templates/index.html`)
- CVSS mapping (`data/cvss_mapping.csv`)
- Processed artifacts under `data/processed/<dataset>/artifacts/`

## Prerequisites
- Windows (PowerShell), macOS, or Linux
- Python 3.10–3.13 (the repo was used with 3.13)
- (Optional) NVIDIA CUDA for GPU-accelerated XGBoost/Torch

## Quickstart (Windows PowerShell)

```pwsh
# 1) Create and activate a virtual environment
python -m venv venv
./venv/Scripts/Activate.ps1

# 2) Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3) Prepare data (CICIDS2017 loader concatenates all CSVs to ensure label variety)
python -m app.clean
# If you also need NSL-KDD cleaning, use app.clean_nslkdd similarly (if required)

# 4) Train models (GPU will be used automatically when available; safe fallbacks to CPU)
python -m app.pipeline --train all --gpu

# 5) Calibrate anomaly score orientation (optional but recommended)
python -m app.pipeline --calibrate both

# 6) Launch the dashboard
python -m app.dashboard
# Open http://127.0.0.1:8000 in your browser
```

## Dashboard usage
- Dataset selector: choose CICIDS2017 or NSL-KDD
- Health: loads artifacts on demand and shows feature count and SHAP availability
- Predict Random: uniformly samples a label from `X_test` for more variety
- Upload & Predict: accepts a single-row CSV or a JSON array of numbers

Outputs include predicted label (+ ground truth when applicable), attack probability, IF/AE anomaly scores, fused risk, CVSS value and severity pill, a ranked list of top factors with feature values/directions, and a one-line summary.

## Training details
- Classifier
  - Prefers XGBoost; uses GPU path when available (`device=cuda`), otherwise CPU (`tree_method=hist`).
  - If XGBoost is unavailable or fails, falls back to RandomForest.
  - Saved to `artifacts/rf_model.pkl` for backward compatibility regardless of model type.
- Unsupervised models
  - Isolation Forest fit on benign-only rows.
  - Autoencoder: PyTorch MLP (CUDA if available) at training time; if the trained AE can’t be unpickled during serving, the loader uses a fast echo fallback so endpoints remain responsive. To restore a proper AE at inference, re-run training in the same venv.
- SHAP
  - If `shap` is installed, a `TreeExplainer` is created and cached. Otherwise, explanations fall back to feature importances.

## Files and artifacts
- `data/processed/<dataset>/X_train.csv, X_test.csv, y_train.csv, y_test.csv`
- `data/processed/<dataset>/scaler.pkl`
- `data/processed/<dataset>/artifacts/`
  - `rf_model.pkl` (XGBoost or RandomForest)
  - `iso_forest.pkl`
  - `ae_mlp.pkl` (AE; may be Torch or sklearn)
  - `metrics.json`, `feature_names.json`, `label_encoder.pkl`
  - `ae_stats.json`, `iso_stats.json`
  - `shap_explainer.pkl`, `shap_background.npy` (optional)

## Troubleshooting
- App starts but page doesn’t load
  - Verify you’re opening `http://127.0.0.1:8000/`
  - Try the health endpoint: `http://127.0.0.1:8000/health`
  - Hard refresh (Ctrl+F5) or try another browser/private window
- XGBoost GPU warnings
  - Informational; training falls back automatically as needed.
- Torch autoencoder unpickle error at runtime
  - The loader now avoids retraining during serving. To restore AE inference, retrain in the same venv and restart the dashboard.
- SHAP not available
  - Install `shap` (already in `requirements.txt`), or rely on importances fallback.

## Notes on GPU
- Windows pip wheels may be CPU-only for XGBoost; the pipeline auto-falls back to CPU.
- For guaranteed GPU builds, consider conda/conda-forge, WSL2 with CUDA, or building from source.

## Project structure
```
app/
  clean.py            # CICIDS2017 preprocessing
  clean_nslkdd.py     # NSL-KDD preprocessing (if used)
  pipeline.py         # Train, calibrate, predict
  dashboard.py        # Flask app with UI
  templates/index.html

data/
  cvss_mapping.csv
  processed/
    CICIDS2017/ ...
    NSL-KDD/    ...
```

## License
Specify your license here (e.g., MIT).