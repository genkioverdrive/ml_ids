import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler  # fixed stray char
from sklearn.model_selection import train_test_split
import joblib
import os
import sys
import subprocess
import json
from pathlib import Path

# === CONFIG === (paths relative to project root)
ROOT = Path(__file__).resolve().parents[1]
# Load ALL CICIDS2017 CSVs so we cover every attack family, not only DDoS
DATA_DIR = ROOT / "data" / "CICIDS2017"
SAVE_DIR = ROOT / "data" / "processed" / "CICIDS2017"
os.makedirs(SAVE_DIR, exist_ok=True)

# Helper: load CVSS mapping produced by fetch_cvss.py
def _load_cvss_mapping(csv_path=None):
    if csv_path is None:
        csv_path = str(ROOT / "data" / "cvss_mapping.csv")
    if not os.path.exists(csv_path):
        print(f"[CVSS] Mapping file not found at {csv_path}. Attempting to generate via fetch_cvss.py ...")
        try:
            # Run the module to generate mapping
            subprocess.run([sys.executable, "-m", "app.fetch_cvss"], check=False)
        except Exception as e:
            print(f"[CVSS] Failed to run fetch_cvss.py: {e}")
    if not os.path.exists(csv_path):
        print("[CVSS] Mapping still not available. CVSS scores will be set to NaN.")
        return {}

    df_map = pd.read_csv(csv_path)
    # Normalize keys to lowercase for substring matching and cast value to float when possible
    mapping = {}
    for _, row in df_map.iterrows():
        key = str(row.get("Attack", "")).strip().lower()
        val = row.get("Average_CVSS", None)
        try:
            mapping[key] = float(val) if pd.notnull(val) else None
        except Exception:
            mapping[key] = None
    return mapping

def _label_to_cvss(label: str, mapping: dict) -> float | None:
    if not isinstance(label, str):
        return None
    s = label.strip().lower()
    # Explicit benign handling
    if "benign" in s:
        return 0.0
    # Prefer more specific keywords by length
    for key in sorted(mapping.keys(), key=len, reverse=True):
        if key and key in s:
            return mapping[key]
    return None

print("[1] Loading dataset(s)...")
csv_paths = sorted([
    *DATA_DIR.glob("*.pcap_ISCX.csv"),  # main CICIDS pattern
    *DATA_DIR.glob("*.csv"),            # fallback if files are named differently
])
seen = set()
files = []
for p in csv_paths:
    if p.name in seen:
        continue
    seen.add(p.name)
    files.append(p)
if not files:
    raise FileNotFoundError(f"No CSV files found under {DATA_DIR}")
print(f"Found {len(files)} files. Reading and concatenating...")

dfs = []
for p in files:
    try:
        df_part = pd.read_csv(str(p), low_memory=False)
        df_part.columns = df_part.columns.str.strip()
        dfs.append(df_part)
        print(f"  + {p.name} -> {df_part.shape}")
    except Exception as e:
        print(f"  ! Skipped {p.name}: {e}")
if not dfs:
    raise RuntimeError("No valid CSV files could be read.")
df = pd.concat(dfs, axis=0, ignore_index=True)
print(f"Concatenated shape: {df.shape}")

# === BASIC CLEANUP ===
print("[2] Cleaning column names...")
df.columns = df.columns.str.strip()

# Identify label column automatically (handles ' Label', 'Label', or 'Attack Type')
label_col = None
for c in df.columns:
    if c.lower().strip() in ["label", "attack type", "category"]:
        label_col = c
        break
if label_col is None:
    raise ValueError("❌ No label column found! Please check df.columns.")

print(f"Detected label column: '{label_col}'")

# Drop non-numeric / irrelevant metadata columns (keep label)
drop_cols = [c for c in df.columns if df[c].dtype == 'object' and c != label_col]
df = df.drop(columns=drop_cols, errors="ignore")

# === HANDLE INFINITY & NaNs ===
print("[3] Replacing inf / NaN values...")
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna()

# === MAP CVSS FROM LABELS USING fetch_cvss.py OUTPUT ===
print("[3b] Mapping CVSS scores from labels...")
cvss_mapping = _load_cvss_mapping()
# We need the original label strings for mapping
label_text = df[label_col].astype(str)
cvss_scores = label_text.map(lambda s: _label_to_cvss(s, cvss_mapping))

# === ENCODE LABELS ===
print("[4] Encoding labels...")
le = LabelEncoder()
df[label_col] = le.fit_transform(df[label_col])

# === SPLIT FEATURES / LABEL ===
X_raw = df.drop(label_col, axis=1)
y = df[label_col]
feature_names = list(X_raw.columns)

# === SCALE FEATURES ===
print("[5] Scaling features...")
scaler = StandardScaler()
X = scaler.fit_transform(X_raw)

# === TRAIN / TEST SPLIT ===
print("[6] Splitting dataset (stratified by label)...")
X_train, X_test, y_train, y_test, cvss_train, cvss_test = train_test_split(
    X, y, cvss_scores, test_size=0.2, random_state=42, stratify=y
)

# === SAVE OUTPUTS ===
print("[7] Saving processed files...")
pd.DataFrame(X_train, columns=feature_names).to_csv(str(SAVE_DIR / "X_train.csv"), index=False)
pd.DataFrame(X_test, columns=feature_names).to_csv(str(SAVE_DIR / "X_test.csv"), index=False)
pd.DataFrame({"Label": y_train, "CVSS": cvss_train}).to_csv(str(SAVE_DIR / "y_train.csv"), index=False)
pd.DataFrame({"Label": y_test, "CVSS": cvss_test}).to_csv(str(SAVE_DIR / "y_test.csv"), index=False)
with open(SAVE_DIR / "feature_names.json", "w", encoding="utf-8") as f:
    json.dump(feature_names, f, indent=2)

joblib.dump(scaler, SAVE_DIR / "scaler.pkl")
joblib.dump(le, SAVE_DIR / "label_encoder.pkl")

print(f"[✅] Cleaning complete. Processed data saved to: {SAVE_DIR}")
classes = list(le.classes_)
print(f"Classes found ({len(classes)}): {classes}")