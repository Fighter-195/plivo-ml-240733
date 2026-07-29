import os
import csv
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.calibration import CalibratedClassifierCV
import subprocess

from train_v2 import extract_features_v2
from features import load_wav

def main():
    data_dirs = ["../eot_data/english", "../eot_data/hindi"]
    
    X, y, groups, keys, lang_ids = [], [], [], [], []
    cache = {}
    
    for d in data_dirs:
        labels_file = os.path.join(d, "labels.csv")
        if not os.path.exists(labels_file):
            continue
        rows = list(csv.DictReader(open(labels_file)))
        lang = os.path.basename(d)
        for r in rows:
            path = os.path.join(d, r["audio_file"])
            if path not in cache:
                cache[path] = load_wav(path)
            x, sr = cache[path]
            features = extract_features_v2(x, sr, float(r["pause_start"]))
            X.append(features)
            y.append(1 if r["label"] == "eot" else 0)
            turn_id = f"{lang}_{r['turn_id']}"
            groups.append(turn_id)
            keys.append((r["turn_id"], r["pause_index"]))
            lang_ids.append(lang)
            
    X = np.array(X)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.array(y)
    groups = np.array(groups)
    lang_ids = np.array(lang_ids)
    
    print(f"Loaded {len(X)} samples.")
    
    gkf = GroupKFold(n_splits=5)
    
    # Store predictions for each method
    methods = ['raw', 'isotonic', 'sigmoid', 'pow_0.5', 'pow_0.7', 'pow_1.0', 'pow_1.5', 'pow_2.0']
    all_preds = {m: np.zeros(len(y)) for m in methods}
    
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        
        clf = SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=42)
        clf.fit(X_train_s, y_train)
        
        # Raw probs
        probs = clf.predict_proba(X_test_s)[:, 1]
        all_preds['raw'][test_idx] = probs
        
        from sklearn.frozen import FrozenEstimator
        # Isotonic
        cal_iso = CalibratedClassifierCV(estimator=FrozenEstimator(clf), method='isotonic')
        cal_iso.fit(X_train_s, y_train)
        all_preds['isotonic'][test_idx] = cal_iso.predict_proba(X_test_s)[:, 1]
        
        # Sigmoid
        cal_sig = CalibratedClassifierCV(estimator=FrozenEstimator(clf), method='sigmoid')
        cal_sig.fit(X_train_s, y_train)
        all_preds['sigmoid'][test_idx] = cal_sig.predict_proba(X_test_s)[:, 1]
        
        # Powers
        for a in [0.5, 0.7, 1.0, 1.5, 2.0]:
            p_adj = probs ** a
            all_preds[f'pow_{a}'][test_idx] = p_adj

    best_auc = 0
    best_method = ''
    for m in methods:
        auc = roc_auc_score(y, all_preds[m])
        print(f"Method {m} AUC: {auc:.4f}")
        if auc > best_auc:
            best_auc = auc
            best_method = m
            
    print(f"Best method: {best_method} with AUC: {best_auc:.4f}")
    
    # Save best to predictions_calibrated.csv
    best_preds = all_preds[best_method]
    with open("predictions_calibrated.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), p in zip(keys, best_preds):
            w.writerow([tid, pi, f"{p:.4f}"])
            
    # Save english to predictions_calibrated_en.csv
    with open("predictions_calibrated_en.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), p, lang in zip(keys, best_preds, lang_ids):
            if lang == 'english':
                w.writerow([tid, pi, f"{p:.4f}"])
                
    # Run score.py
    print("Running score.py...")
    subprocess.run(["python", "score.py", "--pred", "predictions_calibrated_en.csv", "--data_dir", "../eot_data/english"])

if __name__ == "__main__":
    main()
