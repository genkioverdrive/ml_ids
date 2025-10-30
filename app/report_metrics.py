import json, pandas as pd, numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
from app.pipeline import load_artifacts, _normalize_iso_score, _ae_recon_error, _find_benign_id

def ci95(p: float, n: int):
    import math
    se = math.sqrt(max(p*(1-p), 0.0) / max(n,1))
    lo = max(0.0, p - 1.96*se)
    hi = min(1.0, p + 1.96*se)
    return lo, hi

def main():
    ROOT = Path(__file__).resolve().parents[1]
    for ds in ("CICIDS2017","NSL-KDD"):
        ddir = ROOT / 'data' / 'processed' / ds
        # RF metrics
        m = json.loads((ddir/ 'artifacts' / 'metrics.json').read_text())
        acc = float(m.get('classification_report',{}).get('accuracy', 0.0))
        macro = m.get('classification_report',{}).get('macro avg', {})
        weighted = m.get('classification_report',{}).get('weighted avg', {})
        n = len(pd.read_csv(ddir / 'X_test.csv'))
        lo, hi = ci95(acc, n)

        # IF/AE AUCs against attack vs benign
        art = load_artifacts(ds)
        X_df = pd.read_csv(ddir / 'X_test.csv')
        if ds.upper()=="CICIDS2017":
            y = pd.read_csv(ddir / 'y_test.csv')['Label'].values
        else:
            y = pd.read_csv(ddir / 'y_test.csv')['label'].values
        X_scaled = art['scaler'].transform(X_df)
        ben_id = _find_benign_id(art['le'])
        if ben_id is None:
            vals, cnts = np.unique(y, return_counts=True)
            ben_id = int(vals[np.argmax(cnts)])
        y_attack = (y != ben_id).astype(int)
        iso_scores = _normalize_iso_score(art['iso'], X_scaled, art.get('iso_stats', {'iso_score_mean':0.0,'iso_score_std':1.0}))
        ae_scores = _ae_recon_error(art['ae'], X_scaled, art['ae_stats'])
        try:
            auc_if = float(roc_auc_score(y_attack, iso_scores))
        except Exception:
            auc_if = None
        try:
            auc_ae = float(roc_auc_score(y_attack, ae_scores))
        except Exception:
            auc_ae = None

        print(f"\n=== {ds} ===")
        print(f"Test size n = {n}")
        print(f"RF accuracy = {acc:.4f}  95% CI ≈ [{lo:.4f}, {hi:.4f}]")
        print(f"RF macro avg P/R/F1 = {macro.get('precision',0):.4f}/{macro.get('recall',0):.4f}/{macro.get('f1-score',0):.4f}")
        print(f"RF weighted avg P/R/F1 = {weighted.get('precision',0):.4f}/{weighted.get('recall',0):.4f}/{weighted.get('f1-score',0):.4f}")
        print("IF ROC AUC (attack vs benign) =", 'NA' if auc_if is None else f"{auc_if:.4f}")
        print("AE ROC AUC (attack vs benign) =", 'NA' if auc_ae is None else f"{auc_ae:.4f}")

if __name__ == '__main__':
    main()
