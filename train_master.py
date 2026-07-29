import os
import csv
import numpy as np
import subprocess
from sklearn.model_selection import GroupKFold
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.calibration import CalibratedClassifierCV
from imblearn.over_sampling import SMOTE
import warnings

warnings.filterwarnings('ignore')

from features import load_wav
from train_v3 import extract_features_v3
from train_iseli import get_iseli_features

def extract_mega_features(x, sr, pause_start, pause_index):
    # This returns v2 + v3 features
    v3_feats = extract_features_v3(x, sr, float(pause_start), int(pause_index))
    # This returns iseli features (13)
    iseli_feats = get_iseli_features(x, sr, float(pause_start))
    
    # Concatenate all
    all_feats = np.concatenate([v3_feats, iseli_feats])
    all_feats = np.nan_to_num(all_feats, nan=0.0, posinf=0.0, neginf=0.0)
    return np.array(all_feats, dtype=np.float32)

def main():
    data_dirs = ["../eot_data/english", "../eot_data/hindi"]
    
    X, y, groups, keys, pause_indices = [], [], [], [], []
    cache = {}
    
    for d in data_dirs:
        labels_file = os.path.join(d, "labels.csv")
        if not os.path.exists(labels_file):
            continue
        rows = list(csv.DictReader(open(labels_file)))
        for r in rows:
            path = os.path.join(d, r["audio_file"])
            if path not in cache:
                cache[path] = load_wav(path)
            x, sr = cache[path]
            
            p_start = float(r["pause_start"])
            p_idx = int(r["pause_index"])
            
            features = extract_mega_features(x, sr, p_start, p_idx)
            X.append(features)
            y.append(1 if r["label"] == "eot" else 0)
            
            turn_id = f"{os.path.basename(d)}_{r['turn_id']}"
            groups.append(turn_id)
            keys.append((r["turn_id"], r["pause_index"], os.path.basename(d)))
            pause_indices.append(p_idx)
            
    X = np.array(X)
    y = np.array(y)
    groups = np.array(groups)
    pause_indices = np.array(pause_indices)
    
    print(f"Loaded {len(X)} samples with {X.shape[1]} mega-features.")
    
    # 5-fold GroupKFold
    gkf = GroupKFold(n_splits=5)
    cv_preds = np.zeros(len(y))
    
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        
        pi_train = pause_indices[train_idx]
        pi_test = pause_indices[test_idx]
        
        # 1. Feature Selection (using train set only)
        selector = SelectKBest(mutual_info_classif, k=40)
        X_train_sel = selector.fit_transform(X_train, y_train)
        X_test_sel = selector.transform(X_test)
        
        # 2. Hierarchical Split
        first_mask_train = pi_train == 1
        later_mask_train = pi_train > 1
        
        X_train_first, y_train_first = X_train_sel[first_mask_train], y_train[first_mask_train]
        X_train_later, y_train_later = X_train_sel[later_mask_train], y_train[later_mask_train]
        
        # 3. SMOTE Augmentation on the splits
        smote = SMOTE(random_state=42, k_neighbors=3)
        
        # Only SMOTE if we have enough samples of both classes
        if len(np.unique(y_train_first)) > 1 and np.sum(y_train_first == 0) > 3 and np.sum(y_train_first == 1) > 3:
            X_train_first, y_train_first = smote.fit_resample(X_train_first, y_train_first)
            
        if len(np.unique(y_train_later)) > 1 and np.sum(y_train_later == 0) > 3 and np.sum(y_train_later == 1) > 3:
            X_train_later, y_train_later = smote.fit_resample(X_train_later, y_train_later)
            
        # 4. Scaling
        scaler_first = StandardScaler()
        X_train_first = scaler_first.fit_transform(X_train_first)
        
        scaler_later = StandardScaler()
        X_train_later = scaler_later.fit_transform(X_train_later)
        
        # 5. Model Training (SVC)
        svc_first = SVC(kernel='rbf', class_weight='balanced', probability=True)
        calib_first = CalibratedClassifierCV(estimator=svc_first, method="sigmoid", cv=2)
        calib_first.fit(X_train_first, y_train_first)
        
        svc_later = SVC(kernel='rbf', class_weight='balanced', probability=True)
        calib_later = CalibratedClassifierCV(estimator=svc_later, method="sigmoid", cv=2)
        calib_later.fit(X_train_later, y_train_later)
        
        # 6. Prediction
        for i, idx in enumerate(test_idx):
            feat = X_test_sel[i].reshape(1, -1)
            p_idx = pi_test[i]
            
            if p_idx == 1:
                feat_scaled = scaler_first.transform(feat)
                prob = calib_first.predict_proba(feat_scaled)[0, 1]
            else:
                feat_scaled = scaler_later.transform(feat)
                prob = calib_later.predict_proba(feat_scaled)[0, 1]
                
            cv_preds[idx] = prob
            
        print(f"Fold {fold+1} processed.")
        
    # Save English predictions
    pred_file = "predictions_master_en.csv"
    with open(pred_file, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi, lang), p in zip(keys, cv_preds):
            if lang == "english":
                w.writerow([tid, pi, f"{p:.4f}"])
                
    print("Running score.py...")
    subprocess.run(["python", "score.py", "--data_dir", "../eot_data/english", "--pred", pred_file])

if __name__ == "__main__":
    main()
