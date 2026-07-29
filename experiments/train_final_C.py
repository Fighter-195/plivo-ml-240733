import os
import csv
import numpy as np
import subprocess
from sklearn.model_selection import GroupKFold
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from features import load_wav
from train_v2 import extract_features_v2

def main():
    X, y, groups, keys, pause_idx = [], [], [], [], []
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
            pause_idx.append(int(r["pause_index"]))
            
    X, y, groups = np.nan_to_num(np.array(X)), np.array(y), np.array(groups)
    pause_idx = np.array(pause_idx)
    
    # Calculate sample weights: pause_index > 1 gets 2.0 weight, else 1.0
    sample_weights = np.where(pause_idx > 1, 2.0, 1.0)
    
    gkf = GroupKFold(n_splits=5)
    final_preds = np.zeros(len(y))
    
    for train_idx, test_idx in gkf.split(X, y, groups):
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_idx])
        X_test = scaler.transform(X[test_idx])
        
        # We pass sample_weight directly to the calibrator's fit method
        svc = SVC(kernel='rbf', class_weight='balanced', probability=True)
        
        calib = CalibratedClassifierCV(estimator=svc, method='sigmoid', cv=2)
        calib.fit(X_train, y[train_idx], sample_weight=sample_weights[train_idx])
        
        final_preds[test_idx] = calib.predict_proba(X_test)[:, 1]
        
    pred_file = "predictions_final_C.csv"
    with open(pred_file, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for i, (tid, pi, lang) in enumerate(keys):
            if lang == "english": w.writerow([tid, pi, final_preds[i]])
                
    subprocess.run(["python", "score.py", "--data_dir", "../eot_data/english", "--pred", pred_file])

if __name__ == "__main__":
    main()
