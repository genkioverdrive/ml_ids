ML-based Intrusion Detection System (IDS)
========================================

This project implements a hybrid IDS that combines:
- Supervised detection (RandomForest) for attack classification
- Unsupervised anomaly detection (IsolationForest, Autoencoder) for out-of-distribution scoring
- CVSS-based risk context fused into the decision output

It includes a Flask dashboard to test models on prepared datasets, random test samples, quick batch evaluation, and CSV uploads with colored CVSS severity visualization.


1) Quick start (Windows PowerShell)
-----------------------------------
Assumes Python 3.13. From project root (this folder):

1. Create or reuse a virtual environment
   - If you already have `venv`, skip this step.
   - OneDrive can block venv creation; consider using `.venv` or a path outside OneDrive.

   Examples:
   - `.\venv\Scripts\python.exe -V`  (reuse existing)
   - `py -3.13 -m venv .venv`

2. Install dependencies
   - `.<venv>\Scripts\python.exe -m pip install -r requirements.txt`

3. (Optional) Build CVSS mapping (uses NVD API)
   - Set API key for better rate limits: `$env:NVD_API_KEY = "your-key"`
   - `.<venv>\Scripts\python.exe -m app.fetch_cvss`

4. Preprocess datasets (ensure raw files exist under data/…)
   - CICIDS2017 CSV at `data/CICIDS2017/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`
   - NSL-KDD train/test at `data/NSLKDD/train/KDDTrain+.txt` and `data/NSLKDD/test/KDDTest+.txt`

   Run:
   - `.<venv>\Scripts\python.exe -m app.clean`
   - `.<venv>\Scripts\python.exe -m app.clean_nslkdd`

5. Train models (writes artifacts under data/processed/*/artifacts)
   - `.<venv>\Scripts\python.exe -m app.pipeline --train all`

6. Launch the dashboard
   - `.<venv>\Scripts\python.exe -m app.dashboard`
   - Open http://localhost:8000


2) Dashboard features
----------------------
- Health: shows readiness and feature metadata for CICIDS2017 and NSL-KDD
- Meta: shows expected feature count and list
- Predict: paste a single feature vector (array of numbers) and get a full prediction payload
- Predict Random Test Row: runs inference on a random (or indexed) row from X_test.csv
- Evaluate: runs a mini-batch (count you choose) and reports accuracy + confusion matrix (requires labels)
- Upload CSV: upload a CSV of feature rows (header optional) and get per-row predictions plus aggregates; includes a colored bar chart of CVSS severity counts

CSV expectations:
- Columns must match the processed feature set. Two supported formats:
  1) Headered: columns named exactly like data/processed/<dataset>/X_train.csv
  2) Headerless: same number of columns as features; the server will assign names in order


3) Output fields (predict API)
------------------------------
- predicted_label_id: integer class id
- predicted_label_text: decoded class label (e.g., BENIGN, DDoS, normal/attack)
- attack_probability: max softmax probability from the RandomForest
- anomaly:
  - isolation_forest: [0..1] normalized anomaly score (higher means more anomalous)
  - autoencoder: [0..1] normalized reconstruction error score
- risk: fused score ∈ [0,1]
- cvss: mapped CVSS score (float) when available
- severity: one of Unknown, Low, Medium, High, Critical
- explanation: top features by SHAP impact when SHAP artifacts are available


4) How it works
----------------
Data processing
- CICIDS2017: `app/clean.py` reads the CSV, auto-detects the label column, coerces non-label features to numeric, handles infinities/NaNs, splits into train/test, scales features, and writes:
  - X_train.csv, X_test.csv (with headers)
  - y_train.csv, y_test.csv (Label + CVSS columns)
  - feature_names.json, scaler.pkl, label_encoder.pkl
- NSL-KDD: `app/clean_nslkdd.py` assigns known headers, encodes categorical features, scales numeric, writes the same structure (labels are 0=normal, 1=attack; no CVSS columns here)

Models
- RandomForestClassifier: main supervised classifier; metrics saved to artifacts/metrics.json; optional SHAP explainer
- IsolationForest: trained on benign-like rows (or majority class) for anomaly scores
- Autoencoder (MLPRegressor): trained to reconstruct benign-like samples; reconstruction error yields anomaly score

Risk fusion
- The final risk combines supervised and anomaly signals:
  risk = 0.6 * p_attack + 0.2 * iso_score + 0.2 * ae_score
- You can change weights in `app/pipeline.py` (function `fuse_scores`).

CVSS mapping
- `data/cvss_mapping.csv` holds average CVSS per attack keyword; built by `app/fetch_cvss.py`
- At inference, the predicted label text is matched (case-insensitive substring) against mapping keys to select a CVSS value. Severity is derived from CVSS:
  - [0,4): Low
  - [4,7): Medium
  - [7,9): High
  - [9,10]: Critical
  - missing/NaN: Unknown

Endpoints (server)
- `GET /health` – readiness and feature counts
- `GET /meta?dataset=...` – feature metadata
- `POST /predict` – body: { dataset, features } where features is an array of numbers
- `GET /predict_sample?dataset=...&index=optional` – one test row prediction with ground truth
- `GET /evaluate?dataset=...&limit=N` – mini-batch evaluation over X_test and y_test
- `POST /upload_csv` – multipart/form-data: dataset, limit, file; returns per-row predictions and aggregates


5) Troubleshooting
-------------------
- OneDrive/Defender blocks venv creation: use `.venv` or move project outside OneDrive
- Relative import error when running dashboard: prefer `python -m app.dashboard` from project root; direct run is supported by an import fallback
- Feature mismatch on CSV upload: ensure same column order as processed X_train.csv or upload headerless data with the exact number of columns
- SHAP is slow/heavy: you can remove shap from requirements; explanations will be omitted gracefully


6) Repo layout (key files)
---------------------------
- app/clean.py, app/clean_nslkdd.py – preprocessing scripts
- app/pipeline.py – training, artifact loading, prediction, fusion
- app/dashboard.py – Flask server and endpoints
- app/templates/index.html – dashboard UI (Meta, Health, Predict, Predict Sample, Evaluate, Upload CSV, CVSS chart)
- app/fetch_cvss.py – builds `data/cvss_mapping.csv` from NVD
- requirements.txt – dependencies
- data/ – raw datasets
- data/processed/ – outputs and artifacts


7) Credits & License
---------------------
- CVSS data from NVD (https://nvd.nist.gov/). Please respect their API usage policies.
- Datasets: CICIDS2017, NSL-KDD.
- This code is provided for educational/research purposes.
