from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from flask import Flask, jsonify, render_template, request

# Support both package execution (-m app.dashboard) and direct script execution (python dashboard.py)
try:
    from .pipeline import load_artifacts, predict_one  # type: ignore
except Exception:
    import sys
    # Add project root to sys.path: .../ml_ids
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from app.pipeline import load_artifacts, predict_one  # type: ignore

app = Flask(__name__, template_folder=str(Path(__file__).with_name("templates")))

# Try to warm-load artifacts for both datasets
ART: Dict[str, Dict[str, Any]] = {}
for ds in ("CICIDS2017", "NSL-KDD"):
    try:
        ART[ds] = load_artifacts(ds)
    except Exception:
        ART[ds] = {}

# Cache for baseline vectors (scaler means) per dataset
BASELINES: Dict[str, np.ndarray] = {}

# Paths helpers to access processed splits
ROOT = Path(__file__).resolve().parents[1]
def _proc_dir(dataset: str) -> Path:
    if dataset.upper() == "CICIDS2017":
        return ROOT / "data" / "processed" / "CICIDS2017"
    return ROOT / "data" / "processed" / "NSL-KDD"

def _read_test_row(dataset: str, idx: int | None = None) -> Tuple[np.ndarray, int]:
    import pandas as pd  # local import to keep dashboard lightweight
    ddir = _proc_dir(dataset)
    xdf = pd.read_csv(ddir / "X_test.csv")
    ydf = pd.read_csv(ddir / "y_test.csv")
    n = len(xdf)
    if n == 0:
        raise ValueError("Empty X_test.csv")
    if idx is None:
        idx = np.random.randint(0, n)
    idx = int(max(0, min(idx, n - 1)))
    x = xdf.iloc[idx].values.astype(float)
    # Determine label column name
    if dataset.upper() == "CICIDS2017":
        y_val = int(ydf.iloc[idx]["Label"]) if "Label" in ydf.columns else int(ydf.iloc[idx].values[0])
    else:
        # NSL-KDD uses 'label' (0=normal, 1=attack)
        y_val = int(ydf.iloc[idx]["label"]) if "label" in ydf.columns else int(ydf.iloc[idx].values[0])
    return x, y_val

@app.get("/health")
def health():
    """Report dataset readiness. If cached artifacts are missing, try to load them now.
    This avoids the need to restart the server after training.
    """
    info = {}
    for ds in ("CICIDS2017", "NSL-KDD"):
        art = ART.get(ds) or {}
        err: str | None = None
        if not art:
            try:
                art = load_artifacts(ds)
                ART[ds] = art
            except Exception as e:  # keep error to surface minimal diagnostics
                err = str(e)
                art = {}
        info[ds] = {
            "ready": bool(art),
            "feature_count": len((art.get("features") or [])) if art else None,
            "has_shap": bool(art.get("shap_explainer")) if art else False,
            "error": err,
        }
    return jsonify({"status": "ok", "datasets": info})

@app.get("/meta")
def meta():
    ds = request.args.get("dataset", "CICIDS2017")
    if ds not in ("CICIDS2017", "NSL-KDD"):
        return jsonify({"error": f"Unknown dataset '{ds}'"}), 400
    try:
        art = ART.get(ds) or load_artifacts(ds)
        ART[ds] = art
    except Exception as e:
        return jsonify({"error": f"Artifacts not available for {ds}: {e}"}), 503
    feats = art.get("features") or []
    return jsonify({"dataset": ds, "feature_count": len(feats), "features": feats})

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

@app.post("/predict/random")
def predict_random():
    """Balanced random prediction from test set.
    Picks benign vs attack with ~50/50 probability to avoid always sampling benign on imbalanced sets.
    Body JSON: {"dataset": "CICIDS2017"|"NSL-KDD"}
    """
    import pandas as pd
    from numpy.random import default_rng
    ds = (request.get_json(force=True, silent=True) or {}).get("dataset", "CICIDS2017")
    if ds not in ("CICIDS2017", "NSL-KDD"):
        return jsonify({"error": f"Unknown dataset '{ds}'"}), 400
    try:
        art = ART.get(ds) or load_artifacts(ds)
        ART[ds] = art
        ddir = _proc_dir(ds)
        X = pd.read_csv(ddir / "X_test.csv")
        ydf = pd.read_csv(ddir / "y_test.csv")
        y = (ydf["Label"].values if ds.upper() == "CICIDS2017" else ydf["label"].values).astype(int)
        # Uniformly sample a target label id to encourage variety (not frequency-weighted)
        rng = default_rng()
        label_ids = np.unique(y)
        target_label = int(rng.choice(label_ids))
        idx_pool = np.where(y == target_label)[0]
        if len(idx_pool) == 0:
            idx_pool = np.arange(len(y))
        idx = int(rng.choice(idx_pool))
        x_scaled = X.iloc[idx].values.astype(float)
        # Inverse-transform to raw for predict_one
        try:
            x_raw = art["scaler"].inverse_transform(x_scaled.reshape(1, -1)).reshape(-1)
        except Exception:
            x_raw = x_scaled.reshape(-1)
        # Ground truth mapping
        if ds.upper() == "CICIDS2017":
            try:
                y_true_text = str(art["le"].inverse_transform([int(y[idx])])[0])
            except Exception:
                y_true_text = str(int(y[idx]))
        else:
            y_true_text = "normal" if int(y[idx]) == 0 else "attack"
        pred = predict_one(ds, x_raw)
        pred.update({
            "dataset": ds,
            "source": "random",
            "index": idx,
            "ground_truth": {"id": int(y[idx]), "text": y_true_text},
        })
        return jsonify(pred)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.post("/predict/upload")
def predict_upload():
    """Upload a single sample and get a human-focused single prediction back.
    Accepts multipart/form-data with fields:
      - dataset: CICIDS2017 | NSL-KDD (default CICIDS2017)
      - file: a CSV containing a single row OR a JSON file containing an array of numbers
    The CSV may include a header; the number of columns must match expected features.
    """
    import io, json
    import pandas as pd

    ds = request.form.get("dataset", "CICIDS2017")
    if ds not in ("CICIDS2017", "NSL-KDD"):
        return jsonify({"error": f"Unknown dataset '{ds}'"}), 400
    f = request.files.get("file")
    if not f or f.filename == "":
        return jsonify({"error": "No file uploaded"}), 400

    try:
        art = ART.get(ds) or load_artifacts(ds)
        ART[ds] = art
        feature_names = art.get("features") or []
        feat_count = len(feature_names)
        if feat_count == 0:
            return jsonify({"error": "Feature metadata not found; ensure preprocessing/training completed."}), 500

        raw = f.read()
        row_values = None

        # Try CSV parse first
        try:
            df = pd.read_csv(io.BytesIO(raw), low_memory=False)
            if df.shape[1] == feat_count:
                df.columns = feature_names
                row_values = df.iloc[0]
            else:
                # Try headerless
                df2 = pd.read_csv(io.BytesIO(raw), header=None, low_memory=False)
                if df2.shape[1] == feat_count:
                    df2.columns = feature_names
                    row_values = df2.iloc[0]
        except Exception:
            row_values = None

        if row_values is None:
            # Try JSON array of numbers
            try:
                arr = json.loads(raw.decode("utf-8"))
                if isinstance(arr, dict) and "values" in arr:
                    arr = arr.get("values")
                arr = np.array(arr, dtype=float).reshape(1, -1)
                if arr.shape[1] != feat_count:
                    return jsonify({"error": f"Feature length {arr.shape[1]} does not match expected {feat_count}"}), 400
                import pandas as _pd
                row_values = _pd.DataFrame(arr, columns=feature_names).iloc[0]
            except Exception:
                return jsonify({"error": "Unsupported file format. Upload a single-row CSV or a JSON array of numbers."}), 400

        # Predict
        pred = predict_one(ds, row_values)
        pred.update({"dataset": ds, "source": "upload"})
        return jsonify(pred)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.post("/predict_partial")
def predict_partial():
    """Predict by overriding a few feature values by name.
    Body JSON: {"dataset": "CICIDS2017"|"NSL-KDD", "overrides": {feature_name: value, ...}}
    Baseline values are taken from the training scaler's mean_ to keep scale realistic.
    Returns the prediction plus the effective feature row and any warnings.
    """
    import pandas as pd
    payload = request.get_json(force=True, silent=True) or {}
    dataset = payload.get("dataset", "CICIDS2017")
    overrides = payload.get("overrides", {}) or {}
    if dataset not in ("CICIDS2017", "NSL-KDD"):
        return jsonify({"error": f"Unknown dataset '{dataset}'"}), 400
    try:
        art = ART.get(dataset) or load_artifacts(dataset)
        ART[dataset] = art
        feats = art.get("features") or []
        if not feats:
            return jsonify({"error": "Feature metadata missing; train/preprocess first."}), 500
        # Baseline = scaler mean_
        if dataset not in BASELINES:
            meanv = getattr(art["scaler"], "mean_", None)
            if meanv is None or len(meanv) != len(feats):
                # Fallback: zeros
                meanv = np.zeros(len(feats), dtype=float)
            BASELINES[dataset] = np.array(meanv, dtype=float)
        row = BASELINES[dataset].copy()
        name_to_idx = {name: i for i, name in enumerate(feats)}
        warnings_list = []
        used_overrides = {}
        # Apply overrides
        if isinstance(overrides, dict):
            for k, v in overrides.items():
                if k in name_to_idx:
                    try:
                        row[name_to_idx[k]] = float(v)
                        used_overrides[k] = float(v)
                    except Exception:
                        warnings_list.append(f"Non-numeric override ignored: {k}={v}")
                else:
                    warnings_list.append(f"Unknown feature ignored: {k}")
        else:
            return jsonify({"error": "'overrides' must be an object mapping feature_name->value"}), 400

        df = pd.DataFrame([row], columns=feats)
        pred = predict_one(dataset, df)
        return jsonify({
            "dataset": dataset,
            "used_overrides": used_overrides,
            "warnings": warnings_list,
            "prediction": pred,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.get("/predict_sample")
def predict_sample():
    ds = request.args.get("dataset", "CICIDS2017")
    idx = request.args.get("index")
    try:
        idx_i = int(idx) if idx is not None else None
    except Exception:
        idx_i = None
    if ds not in ("CICIDS2017", "NSL-KDD"):
        return jsonify({"error": f"Unknown dataset '{ds}'"}), 400
    try:
        x_scaled, y_true = _read_test_row(ds, idx_i)
        art = ART.get(ds) or load_artifacts(ds)
        ART[ds] = art
        try:
            x = art["scaler"].inverse_transform(np.array(x_scaled, dtype=float).reshape(1, -1)).reshape(-1)
        except Exception:
            x = np.array(x_scaled, dtype=float).reshape(-1)
        # Ground truth text mapping
        if ds.upper() == "CICIDS2017":
            try:
                y_true_text = str(art["le"].inverse_transform([y_true])[0])
            except Exception:
                y_true_text = str(y_true)
        else:
            y_true_text = "normal" if y_true == 0 else "attack"
        pred = predict_one(ds, x)
        return jsonify({
            "dataset": ds,
            "index": idx_i,
            "ground_truth": {"id": int(y_true), "text": y_true_text},
            "prediction": pred
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.get("/evaluate")
def evaluate():
    import pandas as pd
    ds = request.args.get("dataset", "CICIDS2017")
    limit = request.args.get("limit", "200")
    try:
        limit_i = max(1, int(limit))
    except Exception:
        limit_i = 200
    if ds not in ("CICIDS2017", "NSL-KDD"):
        return jsonify({"error": f"Unknown dataset '{ds}'"}), 400
    try:
        art = ART.get(ds) or load_artifacts(ds)
        ART[ds] = art
        ddir = _proc_dir(ds)
        X = pd.read_csv(ddir / "X_test.csv")
        if ds.upper() == "CICIDS2017":
            y = pd.read_csv(ddir / "y_test.csv")["Label"].values
        else:
            y = pd.read_csv(ddir / "y_test.csv")["label"].values
        n = min(len(X), limit_i)
        X_df = X.iloc[:n]
        y = y[:n]
        X_scaled = art["scaler"].transform(X_df)
        y_pred = art["rf"].predict(X_scaled)
        acc = float((y_pred == y).mean())
        # Build simple confusion counts
        labels = sorted(set(map(int, y)) | set(map(int, y_pred)))
        cm = {str(lbl): {str(lbl2): 0 for lbl2 in labels} for lbl in labels}
        for t, p in zip(y, y_pred):
            cm[str(int(t))][str(int(p))] += 1
        # Optional text labels
        label_texts = None
        try:
            classes = list(getattr(art["le"], "classes_", []))
            label_texts = {str(i): str(c) for i, c in enumerate(classes)}
            if ds.upper() == "NSL-KDD" and not any(s.isalpha() for s in "".join(classes)):
                label_texts = {"0": "normal", "1": "attack"}
        except Exception:
            if ds.upper() == "NSL-KDD":
                label_texts = {"0": "normal", "1": "attack"}
        return jsonify({
            "dataset": ds,
            "count": int(n),
            "accuracy": acc,
            "confusion": cm,
            "label_texts": label_texts
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.post("/upload_csv")
def upload_csv():
    """Upload a CSV containing feature rows and get predictions + aggregates.
    Accepted formats:
      - Headered CSV with columns exactly matching X_train.csv feature names
      - Headerless CSV with the same number of columns as expected features
    Query/Form fields:
      - dataset: CICIDS2017 or NSL-KDD (default CICIDS2017)
      - limit: optional int cap on processed rows (default 500)
      - file: the CSV file
    """
    import io
    import pandas as pd

    ds = request.form.get("dataset", "CICIDS2017")
    if ds not in ("CICIDS2017", "NSL-KDD"):
        return jsonify({"error": f"Unknown dataset '{ds}'"}), 400
    try:
        limit_i = int(request.form.get("limit", "500"))
        limit_i = max(1, min(5000, limit_i))
    except Exception:
        limit_i = 500

    file = request.files.get("file")
    if not file:
        return jsonify({"error": "Missing file field named 'file'"}), 400

    try:
        art = ART.get(ds) or load_artifacts(ds)
        ART[ds] = art
        feature_names = art.get("features") or []
        feat_count = len(feature_names)
        if feat_count == 0:
            return jsonify({"error": "Feature metadata not found; ensure preprocessing/training completed."}), 500

        raw = file.read()
        # Try to parse with header first
        try:
            df = pd.read_csv(io.BytesIO(raw), low_memory=False)
        except Exception:
            df = None
        ok = False
        if df is not None and df.shape[1] == feat_count:
            # If column names differ but count matches, override to expected names
            df.columns = feature_names
            ok = True
        if not ok:
            # Try headerless
            try:
                df2 = pd.read_csv(io.BytesIO(raw), header=None, low_memory=False)
                if df2.shape[1] == feat_count:
                    df2.columns = feature_names
                    df = df2
                    ok = True
            except Exception:
                pass
        if not ok:
            return jsonify({"error": f"CSV columns do not match expected feature count ({feat_count})."}), 400

        total_rows = len(df)
        # Coerce numeric and drop NaNs
        df = df.apply(pd.to_numeric, errors="coerce")
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        cleaned_rows = len(df)
        dropped = total_rows - cleaned_rows
        if cleaned_rows == 0:
            return jsonify({"error": "No valid numeric rows after cleaning."}), 400

        # Limit rows
        df = df.iloc[:limit_i]
        processed = len(df)

        items = []
        # Loop using predict_one for consistency with single-row pipeline
        for _, row in df.iterrows():
            pred = predict_one(ds, row)
            items.append(pred)

        # Aggregates
        def _avg(vals):
            arr = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
            return float(np.mean(arr)) if arr else None

        sev_counts = {}
        label_counts = {}
        risks = []
        cvsss = []
        for it in items:
            s = it.get("severity", "Unknown")
            sev_counts[s] = sev_counts.get(s, 0) + 1
            lbl = it.get("predicted_label_text") or str(it.get("predicted_label_id"))
            label_counts[lbl] = label_counts.get(lbl, 0) + 1
            risks.append(float(it.get("risk", 0.0)))
            cvsss.append(it.get("cvss"))

        result = {
            "dataset": ds,
            "processed": int(processed),
            "dropped": int(dropped),
            "aggregates": {
                "avg_risk": float(np.mean(risks)) if risks else None,
                "avg_cvss": _avg(cvsss),
                "severity_counts": sev_counts,
                "label_counts": label_counts,
            },
            "items": items,
        }
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.post("/upload_csv_download")
def upload_csv_download():
    """Upload a CSV and download per-row predictions as a CSV attachment.
    Form fields: dataset (default CICIDS2017), limit (default 500), file (CSV)
    Output columns: index, predicted_label_text, predicted_label_id, attack_probability,
                    iso_score, ae_score, risk, cvss, severity
    """
    import io
    import pandas as pd
    from flask import make_response

    ds = request.form.get("dataset", "CICIDS2017")
    if ds not in ("CICIDS2017", "NSL-KDD"):
        return jsonify({"error": f"Unknown dataset '{ds}'"}), 400
    try:
        limit_i = int(request.form.get("limit", "500"))
        limit_i = max(1, min(5000, limit_i))
    except Exception:
        limit_i = 500

    file = request.files.get("file")
    if not file:
        return jsonify({"error": "Missing file field named 'file'"}), 400

    try:
        art = ART.get(ds) or load_artifacts(ds)
        ART[ds] = art
        feature_names = art.get("features") or []
        feat_count = len(feature_names)
        if feat_count == 0:
            return jsonify({"error": "Feature metadata not found; ensure preprocessing/training completed."}), 500

        raw = file.read()
        # Parse with/without header
        df = None
        try:
            df = pd.read_csv(io.BytesIO(raw), low_memory=False)
            if df.shape[1] == feat_count:
                df.columns = feature_names
            else:
                df = None
        except Exception:
            df = None
        if df is None:
            try:
                df2 = pd.read_csv(io.BytesIO(raw), header=None, low_memory=False)
                if df2.shape[1] == feat_count:
                    df2.columns = feature_names
                    df = df2
            except Exception:
                pass
        if df is None:
            return jsonify({"error": f"CSV columns do not match expected feature count ({feat_count})."}), 400

        # Clean and limit
        df = df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        df = df.iloc[:limit_i]

        # Predict per-row
        rows = []
        for i, (_, row) in enumerate(df.iterrows()):
            pred = predict_one(ds, row)
            rows.append({
                "index": i,
                "predicted_label_text": pred.get("predicted_label_text"),
                "predicted_label_id": pred.get("predicted_label_id"),
                "attack_probability": pred.get("attack_probability"),
                "iso_score": pred.get("anomaly", {}).get("isolation_forest"),
                "ae_score": pred.get("anomaly", {}).get("autoencoder"),
                "risk": pred.get("risk"),
                "cvss": pred.get("cvss"),
                "severity": pred.get("severity"),
            })

        out_df = pd.DataFrame(rows)
        buf = io.StringIO()
        out_df.to_csv(buf, index=False)
        resp = make_response(buf.getvalue())
        resp.headers["Content-Type"] = "text/csv"
        resp.headers["Content-Disposition"] = f"attachment; filename={ds}_predictions.csv"
        return resp
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # Run: python -m app.dashboard
    app.run(host="0.0.0.0", port=8000, debug=True)