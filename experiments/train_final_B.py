import os
import csv
import numpy as np
import xgboost as xgb
import subprocess
from sklearn.model_selection import GroupKFold
from sklearn.calibration import CalibratedClassifierCV
from features import load_wav
from train_v2 import extract_features_v2
from xgboost import XGBClassifier

def main():
    X, y, groups, keys = [], [], [], []
    cache = {}
    
    for d in ["../eot_data/english", "../eot_data/hindi"]:
        if not os.path.exists(d): continue
        for r in csv.DictReader(open(os.path.join(d, "labels.csv"))):
            path = os.path.join(d, r["audio_file"])
            if path not in cache: cache[path] = load_wav(path)
            x, sr = cache[path]
            X.append(extract_features_v2(x, sr, float(r["pause_start"])))
            y.append(1 if r["label"] == "eot" else 0)
            groups.append(f"{os.path.basename(d)}_{r['turn_id']}")
            keys.append((r["turn_id"], r["pause_index"], os.path.basename(d)))
            
    X, y, groups = np.nan_to_num(np.array(X)), np.array(y), np.array(groups)
    gkf = GroupKFold(n_splits=5)
    final_preds = np.zeros(len(y))
    
    for train_idx, test_idx in gkf.split(X, y, groups):
        xgb_clf = XGBClassifier(max_depth=3, reg_lambda=5.0, learning_rate=0.05, tree_method='hist')
        # Calibrate heavily regularized XGBoost
        calib = CalibratedClassifierCV(estimator=xgb_clf, method='sigmoid', cv=2)
        calib.fit(X[train_idx], y[train_idx])
        final_preds[test_idx] = calib.predict_proba(X[test_idx])[:, 1]
        
    pred_file = "predictions_final_B.csv"
    with open(pred_file, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for i, (tid, pi, lang) in enumerate(keys):
            if lang == "english": w.writerow([tid, pi, final_preds[i]])
                
    subprocess.run(["python", "score.py", "--data_dir", "../eot_data/english", "--pred", pred_file])

if __name__ == "__main__":
    main()
