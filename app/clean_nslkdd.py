import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_TRAIN = ROOT / 'data' / 'NSLKDD' / 'train' / 'KDDTrain+.txt'
DATA_TEST = ROOT / 'data' / 'NSLKDD' / 'test' / 'KDDTest+.txt'
SAVE_DIR = ROOT / 'data' / 'processed' / 'NSL-KDD'
os.makedirs(SAVE_DIR, exist_ok=True)

print("[1] Loading NSL-KDD data...")

# NSL-KDD has no header, so we assign columns manually
cols = [
    'duration','protocol_type','service','flag','src_bytes','dst_bytes','land',
    'wrong_fragment','urgent','hot','num_failed_logins','logged_in','num_compromised',
    'root_shell','su_attempted','num_root','num_file_creations','num_shells',
    'num_access_files','num_outbound_cmds','is_host_login','is_guest_login',
    'count','srv_count','serror_rate','srv_serror_rate','rerror_rate',
    'srv_rerror_rate','same_srv_rate','diff_srv_rate','srv_diff_host_rate',
    'dst_host_count','dst_host_srv_count','dst_host_same_srv_rate',
    'dst_host_diff_srv_rate','dst_host_same_src_port_rate','dst_host_srv_diff_host_rate',
    'dst_host_serror_rate','dst_host_srv_serror_rate','dst_host_rerror_rate',
    'dst_host_srv_rerror_rate','label','difficulty'
]

df_train = pd.read_csv(str(DATA_TRAIN), names=cols, sep=',', engine='python')
df_test = pd.read_csv(str(DATA_TEST), names=cols, sep=',', engine='python')

print(f"Train shape: {df_train.shape}, Test shape: {df_test.shape}")

# Drop 'difficulty' column
df_train.drop(columns=['difficulty'], inplace=True)
df_test.drop(columns=['difficulty'], inplace=True)

# Merge for consistent encoding
df_full = pd.concat([df_train, df_test], axis=0)
df_full.replace([np.inf, -np.inf], np.nan, inplace=True)
df_full.dropna(inplace=True)

# Encode categorical columns
cat_cols = ['protocol_type', 'service', 'flag']
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df_full[col] = le.fit_transform(df_full[col])
    encoders[col] = le

# Separate features & labels
X_full = df_full.drop('label', axis=1)
y_full = df_full['label']

# Simplify label classes: normal=0, attack=1
y_full = y_full.apply(lambda x: 0 if x.strip() == 'normal' else 1)

# Split back to train/test
X_train, X_test, y_train, y_test = train_test_split(
    X_full, y_full, test_size=0.2, random_state=42, stratify=y_full
)

# Normalize
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Save processed data with feature names
feature_names = list(X_full.columns)
pd.DataFrame(X_train, columns=feature_names).to_csv(str(SAVE_DIR / "X_train.csv"), index=False)
pd.DataFrame(X_test, columns=feature_names).to_csv(str(SAVE_DIR / "X_test.csv"), index=False)
pd.DataFrame(y_train, columns=["label"]).to_csv(str(SAVE_DIR / "y_train.csv"), index=False)
pd.DataFrame(y_test, columns=["label"]).to_csv(str(SAVE_DIR / "y_test.csv"), index=False)
with open(SAVE_DIR / "feature_names.json", "w", encoding="utf-8") as f:
    json.dump(feature_names, f, indent=2)
joblib.dump(scaler, SAVE_DIR / "scaler.pkl")

print("✅ NSL-KDD preprocessing complete and saved to data/processed/NSL-KDD")
