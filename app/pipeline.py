from __future__ import annotations
import os, json, warnings
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import LabelEncoder

# Optional SHAP for explanations
try:
    import shap  # type: ignore
    HAVE_SHAP = True
except Exception:
    HAVE_SHAP = False
    warnings.warn("SHAP not installed; explanations will be skipped.")

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
PROC_DIR = DATA_DIR / "processed"
CICIDS_DIR = PROC_DIR / "CICIDS2017"
NSL_DIR = PROC_DIR / "NSL-KDD"
CVSS_MAP_PATH = DATA_DIR / "cvss_mapping.csv"

# ---------- Helpers ----------

def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path)

def _dataset_feature_names(proc_dir: Path) -> Optional[List[str]]:
    f = proc_dir / "X_train.csv"
    try:
        return list(pd.read_csv(f, nrows=1).columns)
    except Exception:
        return None

def _load_cvss_mapping() -> Dict[str, Optional[float]]:
    if not CVSS_MAP_PATH.exists():
        return {}
    df = pd.read_csv(CVSS_MAP_PATH)
    m: Dict[str, Optional[float]] = {}
    for _, r in df.iterrows():
        key = str(r.get("Attack", "")).strip().lower()
        val = r.get("Average_CVSS", None)
        try:
            m[key] = float(val) if pd.notnull(val) else None
        except Exception:
            m[key] = None
    return m

def _load_dataset(proc_dir: Path, has_cvss: bool) -> Dict[str, object]:
    X_train = _safe_read_csv(proc_dir / "X_train.csv").values
    X_test = _safe_read_csv(proc_dir / "X_test.csv").values
    scaler = joblib.load(proc_dir / "scaler.pkl")
    feature_names = _dataset_feature_names(proc_dir)

    if has_cvss:
        y_train_df = _safe_read_csv(proc_dir / "y_train.csv")
        y_test_df = _safe_read_csv(proc_dir / "y_test.csv")
        y_train = y_train_df["Label"].values
        y_test = y_test_df["Label"].values
        cvss_train = y_train_df.get("CVSS", pd.Series(np.full(len(y_train), np.nan))).values
        cvss_test = y_test_df.get("CVSS", pd.Series(np.full(len(y_test), np.nan))).values
        le = joblib.load(proc_dir / "label_encoder.pkl")
    else:
        y_train = _safe_read_csv(proc_dir / "y_train.csv").values.squeeze()
        y_test = _safe_read_csv(proc_dir / "y_test.csv").values.squeeze()
        cvss_train = np.full_like(y_train, np.nan, dtype=float)
        cvss_test = np.full_like(y_test, np.nan, dtype=float)
        le = LabelEncoder().fit(np.concatenate([y_train, y_test], axis=0))

    return dict(
        X_train=X_train, X_test=X_test,
        y_train=y_train, y_test=y_test,
        cvss_train=cvss_train, cvss_test=cvss_test,
        scaler=scaler, label_encoder=le,
        features=feature_names
    )

def _find_benign_id(le: LabelEncoder) -> Optional[int]:
    for i, c in enumerate(getattr(le, "classes_", [])):
        if str(c).strip().lower() in {"benign", "normal"}:
            return i
    return None

def _train_rf(X_train, y_train, X_test, y_test, out_dir: Path, feature_names: Optional[List[str]] = None) -> Path:
    rf = RandomForestClassifier(
        n_estimators=250, max_depth=None, n_jobs=-1, random_state=42, class_weight="balanced_subsample"
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    metrics = {"classification_report": classification_report(y_test, y_pred, output_dict=True)}
    try:
        y_prob = rf.predict_proba(X_test)
        metrics["auc_ovr"] = roc_auc_score(y_test, y_prob, multi_class="ovr")
    except Exception:
        metrics["auc_ovr"] = None

    art = out_dir / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf, art / "rf_model.pkl")
    (art / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if feature_names:
        (art / "feature_names.json").write_text(json.dumps(feature_names, indent=2))

    if HAVE_SHAP:
        try:
            explainer = shap.TreeExplainer(rf)
            background = X_train[: min(200, len(X_train))]
            joblib.dump(explainer, art / "shap_explainer.pkl")
            np.save(art / "shap_background.npy", background)
        except Exception:
            pass

    return art / "rf_model.pkl"

def _train_iforest_and_autoencoder(X_train, y_train, le: LabelEncoder, out_dir: Path) -> Tuple[Path, Path]:
    benign_id = _find_benign_id(le)
    if benign_id is not None:
        Xn = X_train[y_train == benign_id]
    else:
        vals, cnts = np.unique(y_train, return_counts=True)
        Xn = X_train[y_train == vals[np.argmax(cnts)]]

    iso = IsolationForest(n_estimators=256, contamination="auto", random_state=42)
    iso.fit(Xn)

    ae = MLPRegressor(hidden_layer_sizes=(128, 32, 128), activation="relu",
                      solver="adam", random_state=42, max_iter=120, verbose=False)
    ae.fit(Xn, Xn)

    art = out_dir / "artifacts"
    joblib.dump(iso, art / "iso_forest.pkl")
    joblib.dump(ae, art / "ae_mlp.pkl")

    recon = ae.predict(Xn)
    err = ((recon - Xn) ** 2).mean(axis=1)
    stats = {"ae_err_mean": float(np.mean(err)), "ae_err_std": float(np.std(err))}
    (art / "ae_stats.json").write_text(json.dumps(stats, indent=2))

    return art / "iso_forest.pkl", art / "ae_mlp.pkl"

# ---------- Scoring utilities ----------

def _normalize_iso_score(iso: IsolationForest, X: np.ndarray) -> np.ndarray:
    raw = iso.score_samples(X)
    mn, mx = np.min(raw), np.max(raw)
    if mx - mn < 1e-12:
        return np.zeros_like(raw)
    s = (raw - mn) / (mx - mn)
    return 1.0 - s

def _ae_recon_error(ae: MLPRegressor, X: np.ndarray, stats: Dict[str, float]) -> np.ndarray:
    pred = ae.predict(X)
    err = ((pred - X) ** 2).mean(axis=1)
    mu, sigma = stats.get("ae_err_mean", 0.0), stats.get("ae_err_std", 1.0)
    if sigma < 1e-12:
        return np.zeros_like(err)
    z = (err - mu) / sigma
    return 1.0 / (1.0 + np.exp(-z))

def _severity_from_cvss(cvss: Optional[float]) -> str:
    if cvss is None or (isinstance(cvss, float) and np.isnan(cvss)):
        return "Unknown"
    if cvss < 4.0:
        return "Low"
    if cvss < 7.0:
        return "Medium"
    if cvss < 9.0:
        return "High"
    return "Critical"

def fuse_scores(p_attack: float, s_iso: float, s_ae: float,
                w_sup: float = 0.6, w_iso: float = 0.2, w_ae: float = 0.2) -> float:
    return float(w_sup * p_attack + w_iso * s_iso + w_ae * s_ae)

def _attack_probability(rf: RandomForestClassifier, x_row: np.ndarray) -> float:
    try:
        probs = rf.predict_proba(x_row)
        return float(np.max(probs))
    except Exception:
        return float(0.5)

def _label_text(le: LabelEncoder, label_id: int) -> Optional[str]:
    try:
        return str(le.inverse_transform([label_id])[0])
    except Exception:
        return None

def _cvss_for_label_text(label_text: Optional[str], cvss_map: Dict[str, Optional[float]]) -> Optional[float]:
    if not label_text:
        return None
    lt = label_text.strip().lower()
    for k, v in cvss_map.items():
        if k and k in lt:
            return v
    return None

# ---------- Public API ----------

def load_artifacts(dataset: str) -> Dict[str, object]:
    ddir = CICIDS_DIR if dataset.upper() == "CICIDS2017" else NSL_DIR
    scaler = joblib.load(ddir / "scaler.pkl")
    rf = joblib.load(ddir / "artifacts" / "rf_model.pkl")
    iso = joblib.load(ddir / "artifacts" / "iso_forest.pkl")
    ae = joblib.load(ddir / "artifacts" / "ae_mlp.pkl")
    le = joblib.load(ddir / "artifacts" / "label_encoder.pkl")
    ae_stats = json.loads((ddir / "artifacts" / "ae_stats.json").read_text())
    feat_names = None
    fpath = ddir / "artifacts" / "feature_names.json"
    if fpath.exists():
        feat_names = json.loads(fpath.read_text())
    shap_explainer = None
    shap_bg = None
    if HAVE_SHAP:
        try:
            shap_explainer = joblib.load(ddir / "artifacts" / "shap_explainer.pkl")
            shap_bg = np.load(ddir / "artifacts" / "shap_background.npy", allow_pickle=True)
        except Exception:
            pass
    cvss_map = _load_cvss_mapping()
    return dict(scaler=scaler, rf=rf, iso=iso, ae=ae, ae_stats=ae_stats,
                le=le, features=feat_names, shap_explainer=shap_explainer, shap_bg=shap_bg,
                cvss_map=cvss_map)

def train_cicids() -> Path:
    ds = _load_dataset(CICIDS_DIR, has_cvss=True)
    model_path = _train_rf(ds["X_train"], ds["y_train"], ds["X_test"], ds["y_test"], CICIDS_DIR, ds["features"])
    _train_iforest_and_autoencoder(ds["X_train"], ds["y_train"], ds["label_encoder"], CICIDS_DIR)
    joblib.dump(ds["label_encoder"], CICIDS_DIR / "artifacts" / "label_encoder.pkl")
    return model_path

def train_nslkdd() -> Path:
    ds = _load_dataset(NSL_DIR, has_cvss=False)
    model_path = _train_rf(ds["X_train"], ds["y_train"], ds["X_test"], ds["y_test"], NSL_DIR, ds["features"])
    _train_iforest_and_autoencoder(ds["X_train"], ds["y_train"], ds["label_encoder"], NSL_DIR)
    joblib.dump(ds["label_encoder"], NSL_DIR / "artifacts" / "label_encoder.pkl")
    return model_path

def predict_one(dataset: str, features: np.ndarray) -> Dict[str, object]:
    art = load_artifacts(dataset)
    x = features.reshape(1, -1)
    x = art["scaler"].transform(x)

    rf = art["rf"]; iso = art["iso"]; ae = art["ae"]; ae_stats = art["ae_stats"]; le = art["le"]
    cvss_map = art["cvss_map"]

    y_pred = int(rf.predict(x)[0])
    p_attack = _attack_probability(rf, x)
    s_iso = float(_normalize_iso_score(iso, x)[0])
    s_ae = float(_ae_recon_error(ae, x, ae_stats)[0])
    risk = fuse_scores(p_attack, s_iso, s_ae)

    label_text = _label_text(le, y_pred)
    cvss = _cvss_for_label_text(label_text, cvss_map)
    severity = _severity_from_cvss(cvss)

    explanation = None
    if HAVE_SHAP and art.get("shap_explainer", None) is not None:
        try:
            sv = art["shap_explainer"].shap_values(x)
            if isinstance(sv, list):
                sv_arr = np.stack([np.abs(sv_i).reshape(-1) for sv_i in sv], axis=0).max(axis=0)
            else:
                sv_arr = np.abs(sv).reshape(-1)
            feat_names = art.get("features") or [f"f{i}" for i in range(len(sv_arr))]
            top_idx = np.argsort(-sv_arr)[:10]
            explanation = [{"feature": feat_names[i], "impact": float(sv_arr[i])} for i in top_idx]
        except Exception:
            explanation = None

    return {
        "predicted_label_id": y_pred,
        "predicted_label_text": label_text,
        "attack_probability": float(p_attack),
        "anomaly": {"isolation_forest": float(s_iso), "autoencoder": float(s_ae)},
        "risk": float(risk),
        "cvss": None if cvss is None else float(cvss),
        "severity": severity,
        "explanation": explanation
    }

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", choices=["cicids", "nslkdd", "all"], default="all")
    args = ap.parse_args()
    if args.train in ("cicids", "all"):
        print("[Train] CICIDS2017")
        train_cicids()
    if args.train in ("nslkdd", "all"):
        print("[Train] NSL-KDD")
        train_nslkdd()
    print("Done. Artifacts saved under data/processed/*/artifacts")