import os
import csv
import numpy as np
import subprocess
from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
import warnings

# Import features and extract_features_v2
from features import load_wav
from train_v2 import extract_features_v2

warnings.filterwarnings('ignore')

def main():
    data_dirs = ["../eot_data/english", "../eot_data/hindi"]
    
    X, y, groups, keys, pause_indices, is_english = [], [], [], [], [], []
    cache = {}
    
    for d in data_dirs:
        labels_file = os.path.join(d, "labels.csv")
        if not os.path.exists(labels_file):
            print(f"Warning: {labels_file} does not exist.")
            continue
            
        lang_is_en = "english" in d
        rows = list(csv.DictReader(open(labels_file)))
        for r in rows:
            path = os.path.join(d, r["audio_file"])
            if path not in cache:
                cache[path] = load_wav(path)
            x, sr = cache[path]
            
            p_start = float(r["pause_start"])
            features = extract_features_v2(x, sr, p_start)
            
            X.append(features)
            y.append(1 if r["label"] == "eot" else 0)
            
            turn_id = f"{os.path.basename(d)}_{r['turn_id']}"
            groups.append(turn_id)
            keys.append((r["turn_id"], int(r["pause_index"])))
            pause_indices.append(int(r["pause_index"]))
            is_english.append(lang_is_en)
            
    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    groups = np.array(groups)
    pause_indices = np.array(pause_indices)
    is_english = np.array(is_english)
    
    print(f"Loaded {len(X)} samples.")
    
    gkf = GroupKFold(n_splits=5)
    
    cv_preds = np.zeros(len(y))
    
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, y_train = X[train_idx], y[train_idx]
        pi_train = pause_indices[train_idx]
        
        X_test, y_test = X[test_idx], y[test_idx]
        pi_test = pause_indices[test_idx]
        
        idx_first = (pi_train == 1)
        idx_later = (pi_train > 1)
        
        X_train_first, y_train_first = X_train[idx_first], y_train[idx_first]
        X_train_later, y_train_later = X_train[idx_later], y_train[idx_later]
        
        scaler_first = StandardScaler()
        scaler_later = StandardScaler()
        
        X_train_first_scaled = scaler_first.fit_transform(X_train_first)
        X_train_later_scaled = scaler_later.fit_transform(X_train_later)
        
        svc_first = SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=42)
        svc_later = SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=42)
        
        svc_first.fit(X_train_first_scaled, y_train_first)
        svc_later.fit(X_train_later_scaled, y_train_later)
        
        calib_first = CalibratedClassifierCV(svc_first, method='sigmoid', cv='prefit')
        calib_later = CalibratedClassifierCV(svc_later, method='sigmoid', cv='prefit')
        
        calib_first.fit(X_train_first_scaled, y_train_first)
        calib_later.fit(X_train_later_scaled, y_train_later)
        
        for i in range(len(X_test)):
            idx_in_overall = test_idx[i]
            pi = pi_test[i]
            x_val = X_test[i].reshape(1, -1)
            
            if pi == 1:
                x_scaled = scaler_first.transform(x_val)
                prob = calib_first.predict_proba(x_scaled)[0, 1]
            else:
                x_scaled = scaler_later.transform(x_val)
                prob = calib_later.predict_proba(x_scaled)[0, 1]
            
            cv_preds[idx_in_overall] = prob
            
        auc = roc_auc_score(y_test, cv_preds[test_idx])
        print(f"Fold {fold+1} - AUC: {auc:.4f}")
        
    overall_auc = roc_auc_score(y, cv_preds)
    print(f"Overall CV AUC: {overall_auc:.4f}")
    
    with open("predictions_hierarchical_en.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for i in range(len(y)):
            if is_english[i]:
                w.writerow([keys[i][0], keys[i][1], f"{cv_preds[i]:.4f}"])
                
    print("Wrote predictions to predictions_hierarchical_en.csv")
    
    # 8. Run score.py using subprocess and print the mean response delay.
    print("Running score.py...")
    cmd = ["python", "score.py", "--data_dir", "../eot_data/english", "--pred", "predictions_hierarchical_en.csv"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    
    print(res.stdout)
    if res.stderr:
        print("Errors from score.py:", res.stderr)

if __name__ == "__main__":
    main()
