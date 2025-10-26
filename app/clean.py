import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler  # fixed stray char
from sklearn.model_selection import train_test_split
import joblib
import os
import sys
import subprocess

# === CONFIG ===
DATA_PATH = "./../data/CICIDS2017/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
SAVE_DIR = "./../data/processed/CICIDS2017"
os.makedirs(SAVE_DIR, exist_ok=True)

# Helper: load CVSS mapping produced by fetch_cvss.py
def _load_cvss_mapping(csv_path="./../data/cvss_mapping.csv"):
    if not os.path.exists(csv_path):
        print(f"[CVSS] Mapping file not found at {csv_path}. Attempting to generate via fetch_cvss.py ...")
        try:
            subprocess.run([sys.executable, "fetch_cvss.py"], check=False)
        except Exception as e:
            print(f"[CVSS] Failed to run fetch_cvss.py: {e}")
    if not os.path.exists(csv_path):
        print("[CVSS] Mapping still not available. CVSS scores will be set to NaN.")
        return {}

    df_map = pd.read_csv(csv_path)
    # Normalize keys to lowercase for substring matching
    mapping = {str(row["Attack"]).strip().lower(): row["Average_CVSS"] for _, row in df_map.iterrows()}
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

print("[1] Loading dataset...")
df = pd.read_csv(DATA_PATH, low_memory=False)
print(f"Loaded shape: {df.shape}")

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
cvss_mapping = _load_cvss_mapping("./../``data/cvss_mapping.csv")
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

# === SCALE FEATURES ===
print("[5] Scaling features...")
scaler = StandardScaler()
X = scaler.fit_transform(X_raw)

# === TRAIN / TEST SPLIT ===
print("[6] Splitting dataset...")
X_train, X_test, y_train, y_test, cvss_train, cvss_test = train_test_split(
    X, y, cvss_scores, test_size=0.2, random_state=42, stratify=y
)

# === SAVE OUTPUTS ===
print("[7] Saving processed files...")
pd.DataFrame(X_train).to_csv(os.path.join(SAVE_DIR, "X_train.csv"), index=False)
pd.DataFrame(X_test).to_csv(os.path.join(SAVE_DIR, "X_test.csv"), index=False)
pd.DataFrame({"Label": y_train, "CVSS": cvss_train}).to_csv(os.path.join(SAVE_DIR, "y_train.csv"), index=False)
pd.DataFrame({"Label": y_test, "CVSS": cvss_test}).to_csv(os.path.join(SAVE_DIR, "y_test.csv"), index=False)

joblib.dump(scaler, os.path.join(SAVE_DIR, "scaler.pkl"))
joblib.dump(le, os.path.join(SAVE_DIR, "label_encoder.pkl"))

print(f"[✅] Cleaning complete. Processed data saved to: {SAVE_DIR}")
print(f"Classes found: {list(le.classes_)}")