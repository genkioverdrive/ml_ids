from __future__ import annotations
import os, json, warnings
from pathlib import Path
from typing import Dict, Optional, Tuple, List, Any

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

# Optional XGBoost for GPU-accelerated classifier
try:
    import xgboost as xgb  # type: ignore
    HAVE_XGB = True
except Exception:
    HAVE_XGB = False

# Optional PyTorch for GPU-accelerated autoencoder
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False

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

def _train_classifier(
    X_train,
    y_train,
    X_test,
    y_test,
    out_dir: Path,
    feature_names: Optional[List[str]] = None,
    use_gpu: bool = False,
) -> Path:
    """Train classifier. If XGBoost is available and use_gpu=True, use GPU-accelerated XGBoost.
    Otherwise, fall back to RandomForest.
    The trained model is always saved to artifacts/rf_model.pkl for backward compatibility.
    """
    clf = None
    metrics: Dict[str, Any] = {}
    if use_gpu and HAVE_XGB:
        base = dict(
            n_estimators=400,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            random_state=42,
            n_jobs=-1,
        )
        # Determine number of classes (sklearn wrapper usually infers this, but it's safe to add)
        try:
            base["num_class"] = int(len(np.unique(y_train)))
        except Exception:
            pass
        variants = [
            {"device": "cuda", "tree_method": "hist", "predictor": "auto"},  # XGB >= 2.0 device API
            {"tree_method": "gpu_hist", "predictor": "gpu_predictor"},          # legacy GPU params
            {"tree_method": "hist", "predictor": "auto"},                      # CPU fallback
        ]
        clf = None
        last_err = None
        for v in variants:
            try:
                params = dict(base)
                params.update(v)
                clf_try = xgb.XGBClassifier(**params)
                clf_try.fit(X_train, y_train)
                clf = clf_try
                break
            except Exception as e:  # includes XGBoostError
                last_err = e
                clf = None
        if clf is None:
            warnings.warn(f"XGBoost training failed, falling back to RandomForest. Last error: {last_err}")
            clf = RandomForestClassifier(
                n_estimators=300, max_depth=None, n_jobs=-1, random_state=42, class_weight="balanced_subsample"
            )
            clf.fit(X_train, y_train)
    else:
        clf = RandomForestClassifier(
            n_estimators=300, max_depth=None, n_jobs=-1, random_state=42, class_weight="balanced_subsample"
        )
        clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    # Some XGBoost/special cases may return 2D outputs; coerce to label ids for metrics
    try:
        yp = np.asarray(y_pred)
        if yp.ndim == 2:
            if yp.shape[1] == 1:
                # Likely probabilities/margins shaped (n,1) for binary
                yp = (yp[:, 0] > 0.5).astype(int)
            else:
                # Multiclass probability matrix -> class ids
                yp = np.argmax(yp, axis=1)
        y_pred = yp
    except Exception:
        pass
    metrics["classification_report"] = classification_report(y_test, y_pred, output_dict=True)
    try:
        y_prob = clf.predict_proba(X_test)
        metrics["auc_ovr"] = roc_auc_score(y_test, y_prob, multi_class="ovr")
    except Exception:
        metrics["auc_ovr"] = None

    art = out_dir / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, art / "rf_model.pkl")
    (art / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if feature_names:
        (art / "feature_names.json").write_text(json.dumps(feature_names, indent=2))

    if HAVE_SHAP:
        try:
            explainer = shap.TreeExplainer(clf)
            background = X_train[: min(200, len(X_train))]
            joblib.dump(explainer, art / "shap_explainer.pkl")
            np.save(art / "shap_background.npy", background)
        except Exception:
            pass

    return art / "rf_model.pkl"


class TorchAutoencoder(nn.Module):
    """A small symmetrical autoencoder with an sklearn-like API.
    It supports .fit(X) and .predict(X) that returns reconstructed inputs.
    When a GPU is available and requested, training/inference will use CUDA.
    """
    def __init__(self, n_features: int, hidden1: int = 128, bottleneck: int = 32, device: Optional[str] = None):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden1), nn.ReLU(),
            nn.Linear(hidden1, bottleneck), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, hidden1), nn.ReLU(),
            nn.Linear(hidden1, n_features),
        )
        if device is None:
            if HAVE_TORCH and torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        self._device = device
        self.to(self._device)

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out

    # Sklearn-like helpers
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None, epochs: int = 40, batch_size: int = 1024) -> "TorchAutoencoder":
        if not HAVE_TORCH:
            raise RuntimeError("PyTorch not available")
        self.train()
        X_t = torch.tensor(X, dtype=torch.float32, device=self._device)
        dataset = torch.utils.data.TensorDataset(X_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=min(batch_size, len(X)), shuffle=True, drop_last=False)
        opt = optim.Adam(self.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        for _ in range(epochs):
            for (xb,) in loader:
                opt.zero_grad()
                recon = self.forward(xb)
                loss = loss_fn(recon, xb)
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def predict(self, X: np.ndarray) -> np.ndarray:
        if not HAVE_TORCH:
            raise RuntimeError("PyTorch not available")
        self.eval()
        X_t = torch.tensor(X, dtype=torch.float32, device=self._device)
        out = self.forward(X_t)
        return out.detach().cpu().numpy()

def _train_iforest_and_autoencoder(X_train, y_train, le: LabelEncoder, out_dir: Path, use_gpu: bool = False) -> Tuple[Path, Path]:
    benign_id = _find_benign_id(le)
    if benign_id is not None:
        Xn = X_train[y_train == benign_id]
    else:
        vals, cnts = np.unique(y_train, return_counts=True)
        Xn = X_train[y_train == vals[np.argmax(cnts)]]

    iso = IsolationForest(n_estimators=256, contamination="auto", random_state=42)
    iso.fit(Xn)
    # Train autoencoder on GPU if requested and available, else fall back to sklearn MLP
    ae: Any
    if use_gpu and HAVE_TORCH:
        try:
            ae = TorchAutoencoder(n_features=Xn.shape[1])
            ae.fit(Xn, epochs=50, batch_size=1024)
        except Exception:
            # Fallback to sklearn if any GPU/Torch issue
            ae = MLPRegressor(hidden_layer_sizes=(128, 32, 128), activation="relu",
                              solver="adam", random_state=42, max_iter=120, verbose=False)
            ae.fit(Xn, Xn)
    else:
        ae = MLPRegressor(hidden_layer_sizes=(128, 32, 128), activation="relu",
                          solver="adam", random_state=42, max_iter=120, verbose=False)
        ae.fit(Xn, Xn)

    art = out_dir / "artifacts"
    joblib.dump(iso, art / "iso_forest.pkl")
    joblib.dump(ae, art / "ae_mlp.pkl")

    # Compute and persist stats for both AE and IsolationForest (based on benign-only Xn)
    recon = ae.predict(Xn)
    err = ((recon - Xn) ** 2).mean(axis=1)
    stats = {"ae_err_mean": float(np.mean(err)), "ae_err_std": float(np.std(err))}
    (art / "ae_stats.json").write_text(json.dumps(stats, indent=2))

    # IsolationForest scores: higher = more normal. We'll normalize to [0,1] where 1 = more anomalous.
    iso_raw = iso.score_samples(Xn)
    iso_stats = {"iso_score_mean": float(np.mean(iso_raw)), "iso_score_std": float(np.std(iso_raw))}
    (art / "iso_stats.json").write_text(json.dumps(iso_stats, indent=2))

    return art / "iso_forest.pkl", art / "ae_mlp.pkl"

# ---------- Scoring utilities ----------

def _normalize_iso_score(iso: IsolationForest, X: np.ndarray, stats: Dict[str, float]) -> np.ndarray:
    """Return anomaly score in [0,1] where 1 is more anomalous.
    Uses IsolationForest score_samples distribution from benign training data.
    score_samples: higher = more normal, lower = more anomalous.
    We compute z = (raw - mu)/sigma and return sigmoid(-z).
    """
    raw = iso.score_samples(X)
    mu = float(stats.get("iso_score_mean", 0.0))
    sigma = float(stats.get("iso_score_std", 1.0))
    if sigma < 1e-12:
        return np.zeros_like(raw)
    z = (raw - mu) / sigma
    s = 1.0 / (1.0 + np.exp(z))
    # Optional orientation flip calibrated on a labeled holdout
    if bool(stats.get("flip", False)):
        s = 1.0 - s
    return s

def _ae_recon_error(ae: Any, X: np.ndarray, stats: Dict[str, float]) -> np.ndarray:
    pred = ae.predict(X)
    err = ((pred - X) ** 2).mean(axis=1)
    mu, sigma = stats.get("ae_err_mean", 0.0), stats.get("ae_err_std", 1.0)
    if sigma < 1e-12:
        return np.zeros_like(err)
    z = (err - mu) / sigma
    s = 1.0 / (1.0 + np.exp(-z))
    if bool(stats.get("flip", False)):
        s = 1.0 - s
    return s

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
    """Robust CVSS lookup using relaxed normalization and common synonyms.
    - Lowercase and remove non-alphanumeric characters for both sides
    - Try exact, substring, and token-based matches
    - Map common CICIDS variants to canonical tokens (e.g., 'ftp-patator' -> 'bruteforce')
    """
    if not label_text:
        return None
    import re
    def norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", s.lower())

    lt_raw = str(label_text).strip().lower()
    lt = norm(lt_raw)
    if not lt:
        return None

    # Quick direct/substring
    for k, v in cvss_map.items():
        if not k:
            continue
        nk = norm(k)
        if not nk:
            continue
        if nk == lt or nk in lt or lt in nk:
            return v

    # Token/synonym mapping
    tokens = set(re.findall(r"[a-z0-9]+", lt_raw))
    synonyms = {
        "dos": {"dos", "hulk", "goldeneye", "slowloris", "slowhttptest"},
        "ddos": {"ddos"},
        "portscan": {"portscan", "port", "scan"},
        "bruteforce": {"bruteforce", "patator", "ftp", "ssh"},
        "webattack": {"webattack", "xss", "sql", "injection", "brute", "force"},
        "bot": {"bot"},
        "infiltration": {"infiltration"},
    }
    # Build reverse index of map keys
    norm_map = {norm(k): v for k, v in cvss_map.items() if k}
    # Preference order for likely CICIDS families
    pref = ["ddos", "dos", "portscan", "bruteforce", "webattack", "bot", "infiltration"]
    for canon in pref:
        if tokens & synonyms[canon]:
            # find best match among mapping keys containing the canonical token
            for nk, v in norm_map.items():
                if canon in nk:
                    return v
    return None

# ---------- Public API ----------

def load_artifacts(dataset: str) -> Dict[str, object]:
    ddir = CICIDS_DIR if dataset.upper() == "CICIDS2017" else NSL_DIR
    scaler = joblib.load(ddir / "scaler.pkl")
    rf = joblib.load(ddir / "artifacts" / "rf_model.pkl")
    iso = joblib.load(ddir / "artifacts" / "iso_forest.pkl")
    # Be robust to custom class pickles (e.g., TorchAutoencoder) not being importable in this process.
    # If loading the AE fails, DO NOT retrain at load time; use a tiny no-op echo model instead.
    try:
        ae = joblib.load(ddir / "artifacts" / "ae_mlp.pkl")
    except Exception:
        class _EchoAE:
            def predict(self, X):
                return np.array(X, dtype=float)
        ae = _EchoAE()
    le = joblib.load(ddir / "artifacts" / "label_encoder.pkl")
    ae_stats = json.loads((ddir / "artifacts" / "ae_stats.json").read_text())
    # Optional iso stats (added later). If missing, estimate from benign training rows.
    iso_stats_path = ddir / "artifacts" / "iso_stats.json"
    if iso_stats_path.exists():
        iso_stats = json.loads(iso_stats_path.read_text())
    else:
        try:
            # Attempt to rebuild stats on the fly from processed training data
            import pandas as _pd
            X_tr_df = _pd.read_csv(ddir / "X_train.csv")
            if (ddir / "y_train.csv").exists():
                y_tr_df = _pd.read_csv(ddir / "y_train.csv")
                if (ddir.name.upper() == "CICIDS2017"):
                    y_tr = y_tr_df["Label"].values
                else:
                    y_tr = y_tr_df["label"].values
            else:
                y_tr = None
            # Use scaler to ensure same space as model
            X_tr_scaled = scaler.transform(X_tr_df)
            if y_tr is not None:
                ben_id = _find_benign_id(le)
                if ben_id is not None:
                    Xb = X_tr_scaled[y_tr == ben_id]
                else:
                    vals, cnts = np.unique(y_tr, return_counts=True)
                    Xb = X_tr_scaled[y_tr == vals[np.argmax(cnts)]]
            else:
                Xb = X_tr_scaled[: min(5000, len(X_tr_scaled))]
            raw = iso.score_samples(Xb)
            iso_stats = {"iso_score_mean": float(np.mean(raw)), "iso_score_std": float(np.std(raw))}
        except Exception:
            iso_stats = {"iso_score_mean": 0.0, "iso_score_std": 1.0}
    feat_names = None
    fpath = ddir / "artifacts" / "feature_names.json"
    if fpath.exists():
        feat_names = json.loads(fpath.read_text())
    shap_explainer = None
    shap_bg = None
    if HAVE_SHAP:
        # Try to load a persisted explainer first
        try:
            shap_explainer = joblib.load(ddir / "artifacts" / "shap_explainer.pkl")
            shap_bg = np.load(ddir / "artifacts" / "shap_background.npy", allow_pickle=True)
        except Exception:
            shap_explainer = None
            shap_bg = None
        # If missing, build a lightweight explainer on the fly using a small background from X_train
        if shap_explainer is None:
            try:
                import shap as _shap  # type: ignore
                X_tr_df = pd.read_csv(ddir / "X_train.csv")
                # Use up to 200 rows as background to keep it fast
                bg = X_tr_df.iloc[: min(200, len(X_tr_df))].values
                shap_explainer = _shap.TreeExplainer(rf)
                shap_bg = bg
            except Exception:
                shap_explainer = None
                shap_bg = None
    cvss_map = _load_cvss_mapping()
    return dict(scaler=scaler, rf=rf, iso=iso, ae=ae, ae_stats=ae_stats, iso_stats=iso_stats,
                le=le, features=feat_names, shap_explainer=shap_explainer, shap_bg=shap_bg,
                cvss_map=cvss_map)

def calibrate_unsupervised(dataset: str) -> Dict[str, object]:
    """Calibrate the orientation (flip) of unsupervised anomaly scores using labeled test data.
    If ROC AUC < 0.5, set stats['flip']=True so that higher values consistently mean more anomalous.
    Writes back to artifacts/ae_stats.json and artifacts/iso_stats.json for the selected dataset.
    Returns a small report with AUCs before/after and flip decisions.
    """
    ddir = CICIDS_DIR if dataset.upper() == "CICIDS2017" else NSL_DIR
    art = load_artifacts(dataset)
    X_df = pd.read_csv(ddir / "X_test.csv")
    if dataset.upper() == "CICIDS2017":
        y = pd.read_csv(ddir / "y_test.csv")["Label"].values
    else:
        y = pd.read_csv(ddir / "y_test.csv")["label"].values
    X_scaled = art["scaler"].transform(X_df)
    ben_id = _find_benign_id(art["le"]) 
    if ben_id is None:
        vals, cnts = np.unique(y, return_counts=True)
        ben_id = int(vals[np.argmax(cnts)])
    y_attack = (y != ben_id).astype(int)

    # Evaluate IF without considering flip
    iso_stats = dict(art.get("iso_stats", {}))
    iso_stats.pop("flip", None)
    ae_stats = dict(art.get("ae_stats", {}))
    ae_stats.pop("flip", None)
    iso_scores = _normalize_iso_score(art["iso"], X_scaled, iso_stats)
    ae_scores = _ae_recon_error(art["ae"], X_scaled, ae_stats)
    report: Dict[str, object] = {"dataset": dataset}
    try:
        auc_if = float(roc_auc_score(y_attack, iso_scores))
    except Exception:
        auc_if = float("nan")
    try:
        auc_ae = float(roc_auc_score(y_attack, ae_scores))
    except Exception:
        auc_ae = float("nan")
    flip_if = bool(auc_if < 0.5) if np.isfinite(auc_if) else False
    flip_ae = bool(auc_ae < 0.5) if np.isfinite(auc_ae) else False
    # Persist flips
    iso_stats_p = json.loads((ddir / "artifacts" / "iso_stats.json").read_text()) if (ddir / "artifacts" / "iso_stats.json").exists() else {}
    iso_stats_p["flip"] = flip_if
    (ddir / "artifacts" / "iso_stats.json").write_text(json.dumps(iso_stats_p, indent=2))
    ae_stats_p = json.loads((ddir / "artifacts" / "ae_stats.json").read_text()) if (ddir / "artifacts" / "ae_stats.json").exists() else {}
    ae_stats_p["flip"] = flip_ae
    (ddir / "artifacts" / "ae_stats.json").write_text(json.dumps(ae_stats_p, indent=2))
    # Compute post-flip AUCs for confirmation
    iso_scores_f = 1.0 - iso_scores if flip_if else iso_scores
    ae_scores_f = 1.0 - ae_scores if flip_ae else ae_scores
    try:
        auc_if_post = float(roc_auc_score(y_attack, iso_scores_f))
    except Exception:
        auc_if_post = float("nan")
    try:
        auc_ae_post = float(roc_auc_score(y_attack, ae_scores_f))
    except Exception:
        auc_ae_post = float("nan")
    report.update({
        "auc_if_pre": auc_if, "auc_if_post": auc_if_post, "flip_if": flip_if,
        "auc_ae_pre": auc_ae, "auc_ae_post": auc_ae_post, "flip_ae": flip_ae,
    })
    return report

def train_cicids(use_gpu: bool = False) -> Path:
    ds = _load_dataset(CICIDS_DIR, has_cvss=True)
    model_path = _train_classifier(ds["X_train"], ds["y_train"], ds["X_test"], ds["y_test"], CICIDS_DIR, ds["features"], use_gpu=use_gpu)
    _train_iforest_and_autoencoder(ds["X_train"], ds["y_train"], ds["label_encoder"], CICIDS_DIR, use_gpu=use_gpu)
    joblib.dump(ds["label_encoder"], CICIDS_DIR / "artifacts" / "label_encoder.pkl")
    return model_path

def train_nslkdd(use_gpu: bool = False) -> Path:
    ds = _load_dataset(NSL_DIR, has_cvss=False)
    model_path = _train_classifier(ds["X_train"], ds["y_train"], ds["X_test"], ds["y_test"], NSL_DIR, ds["features"], use_gpu=use_gpu)
    _train_iforest_and_autoencoder(ds["X_train"], ds["y_train"], ds["label_encoder"], NSL_DIR, use_gpu=use_gpu)
    joblib.dump(ds["label_encoder"], NSL_DIR / "artifacts" / "label_encoder.pkl")
    return model_path

def predict_one(dataset: str, features: Any) -> Dict[str, object]:
    """Predict on a single row of features.
    Accepts one of:
      - numpy array shaped (n_features,) or (1, n_features)
      - pandas Series with length n_features
      - pandas DataFrame with shape (1, n_features)
    Guarantees StandardScaler sees column names when available, eliminating
    scikit-learn feature-name warnings. If feature names are known and the
    provided row cannot be aligned, a clear ValueError is raised instead of
    silently falling back to unnamed arrays.
    """
    art = load_artifacts(dataset)
    feat_names: Optional[List[str]] = art.get("features")
    if feat_names is None or len(feat_names) == 0:
        # Fall back to array path; warning may appear if scaler expects names
        x_arr = np.array(features, dtype=float).reshape(1, -1)
        x_scaled = art["scaler"].transform(x_arr)
        x_raw = art["scaler"].inverse_transform(x_scaled).reshape(-1)
    else:
        # Build a 1-row DataFrame with correct column names
        import pandas as pd  # local import; pandas is installed
        if hasattr(features, "to_frame") and not hasattr(features, "columns"):
            # pandas Series
            ser = features
            # Reindex to ensure correct order and fill missing as NaN
            df = ser.reindex(feat_names).to_frame().T
        elif hasattr(features, "columns"):
            # pandas DataFrame (use only the first row)
            df_full = features
            # Select and order columns; ignore extras
            missing = [c for c in feat_names if c not in df_full.columns]
            if missing:
                raise ValueError(f"Missing expected feature columns: {missing[:5]}{'...' if len(missing) > 5 else ''}")
            df = df_full[feat_names]
            if df.shape[0] != 1:
                df = df.iloc[:1]
        else:
            arr = np.array(features, dtype=float).reshape(1, -1)
            # Validate length match when possible
            if arr.shape[1] != len(feat_names):
                raise ValueError(f"Feature length {arr.shape[1]} does not match expected {len(feat_names)}")
            df = pd.DataFrame(arr, columns=feat_names)
        # Coerce numeric and ensure no infs
        df = df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        if df.isna().any(axis=None):
            # Provide a clearer error to the caller; don't silently proceed unnamed
            bad = list(df.columns[df.isna().any(axis=0)])
            raise ValueError(f"Input contains NaNs for columns: {bad[:5]}{'...' if len(bad) > 5 else ''}")
    x_scaled = art["scaler"].transform(df)
    # Derive raw values for explanations and UI
    x_raw = art["scaler"].inverse_transform(x_scaled).reshape(-1)

    rf = art["rf"]; iso = art["iso"]; ae = art["ae"]; ae_stats = art["ae_stats"]; le = art["le"]
    cvss_map = art["cvss_map"]

    y_pred = int(rf.predict(x_scaled)[0])
    p_attack = _attack_probability(rf, x_scaled)
    s_iso = float(_normalize_iso_score(iso, x_scaled, art.get("iso_stats", {"iso_score_mean": 0.0, "iso_score_std": 1.0}))[0])
    s_ae = float(_ae_recon_error(ae, x_scaled, ae_stats)[0])
    risk = fuse_scores(p_attack, s_iso, s_ae)

    label_text = _label_text(le, y_pred)
    # Improve NSL-KDD readability: map 0/1 to normal/attack when labels are numeric
    if dataset.upper() == "NSL-KDD":
        try:
            # If label_text is numeric-like or empty, override with friendly names
            if label_text is None or (str(label_text).strip().isdigit()):
                label_text = "normal" if int(y_pred) == 0 else "attack"
        except Exception:
            label_text = "normal" if int(y_pred) == 0 else "attack"
    # Treat benign/normal explicitly as non-severity
    lt_norm = (label_text or "").strip().lower()
    if any(k in lt_norm for k in ("benign", "normal")):
        cvss = 0.0
        severity = "Benign"
    else:
        cvss = _cvss_for_label_text(label_text, cvss_map)
        severity = _severity_from_cvss(cvss)

    explanation = None
    if HAVE_SHAP and art.get("shap_explainer", None) is not None:
        try:
            sv = art["shap_explainer"].shap_values(x_scaled)
            # sv may be list (multiclass) or array
            if isinstance(sv, list):
                sv_arr = np.stack([np.abs(np.array(s).reshape(-1)) for s in sv], axis=0).max(axis=0)
            else:
                sv_arr = np.abs(np.array(sv).reshape(-1))
            _names = art.get("features") or [f"f{i}" for i in range(len(sv_arr))]
            top_idx = np.argsort(-sv_arr)[:10]
            explanation = [
                {
                    "feature": _names[i],
                    "impact": float(sv_arr[i]),
                    "value": float(x_raw[i]) if i < len(x_raw) else None,
                    "direction": "higher than normal" if float(x_scaled[0, i]) > 0 else "lower than normal",
                }
                for i in top_idx
            ]
        except Exception:
            explanation = None

    # Fallback explanation using RandomForest feature_importances_
    if explanation is None:
        try:
            importances = getattr(rf, "feature_importances_", None)
            if importances is not None:
                _names = art.get("features") or [f"f{i}" for i in range(len(importances))]
                idx = np.argsort(-importances)[:10]
                explanation = [
                    {
                        "feature": _names[i],
                        "impact": float(importances[i]),
                        "value": float(x_raw[i]) if i < len(x_raw) else None,
                        "direction": "higher than normal" if float(x_scaled[0, i]) > 0 else "lower than normal",
                    }
                    for i in idx
                ]
        except Exception:
            explanation = None

    # Optional compact text summary
    summary = None
    try:
        if explanation:
            top_words = []
            for e in explanation[:5]:
                word = f"{e['feature']} {('high' if 'higher' in e.get('direction','') else 'low')}"
                top_words.append(word)
            pred_txt = (label_text or str(y_pred)).upper()
            summary = f"Model predicts {pred_txt} (risk {risk:.3f}). Key factors: " + ", ".join(top_words) + "."
    except Exception:
        summary = None

    return {
        "predicted_label_id": y_pred,
        "predicted_label_text": label_text,
        "attack_probability": float(p_attack),
        "anomaly": {"isolation_forest": float(s_iso), "autoencoder": float(s_ae)},
        "risk": float(risk),
        "cvss": None if cvss is None else float(cvss),
        "severity": severity,
        "explanation": explanation,
        "summary": summary,
        "features_raw": { (art.get("features") or [f"f{i}" for i in range(len(x_raw))])[i]: float(x_raw[i]) for i in range(len(x_raw)) } if isinstance(x_raw, np.ndarray) else None,
    }

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", choices=["cicids", "nslkdd", "all"], default=None)
    ap.add_argument("--calibrate", choices=["cicids", "nslkdd", "both"], default=None)
    ap.add_argument("--gpu", action="store_true", help="Use GPU for training where supported (XGBoost/Torch)")
    args = ap.parse_args()
    if args.train:
        if args.train in ("cicids", "all"):
            print("[Train] CICIDS2017")
            train_cicids(use_gpu=args.gpu)
        if args.train in ("nslkdd", "all"):
            print("[Train] NSL-KDD")
            train_nslkdd(use_gpu=args.gpu)
        print("Done. Artifacts saved under data/processed/*/artifacts")
    if args.calibrate:
        ds_list = ["CICIDS2017", "NSL-KDD"] if args.calibrate == "both" else (["CICIDS2017"] if args.calibrate=="cicids" else ["NSL-KDD"])
        for ds in ds_list:
            print(f"[Calibrate] {ds}")
            rep = calibrate_unsupervised(ds)
            print(json.dumps(rep, indent=2))