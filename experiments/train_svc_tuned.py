import os
import csv
import numpy as np
import librosa
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
import warnings

warnings.filterwarnings('ignore', category=UserWarning)

from train_v2 import extract_features_v2
from features import load_wav

def add_noise(signal, snr_db):
    if len(signal) == 0:
        return signal
    signal_power = np.mean(signal ** 2)
    if signal_power == 0:
        return signal
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.normal(0, np.sqrt(noise_power), len(signal))
    return signal + noise

def main():
    data_dirs = ["../eot_data/english", "../eot_data/hindi"]
    
    # We will load original and augmented features
    X_orig, y_all, groups_all, keys_all = [], [], [], []
    X_aug_20, X_aug_15, X_aug_10 = [], [], []
    
    cache = {}
    
    print("Loading data and extracting features (including augmented)...")
    for d in data_dirs:
        labels_file = os.path.join(d, "labels.csv")
        if not os.path.exists(labels_file):
            print(f"Warning: {labels_file} does not exist.")
            continue
        rows = list(csv.DictReader(open(labels_file)))
        for r in rows:
            path = os.path.join(d, r["audio_file"])
            if path not in cache:
                try:
                    cache[path] = load_wav(path)
                except Exception as e:
                    print(f"Error loading {path}: {e}")
                    continue
            
            x, sr = cache[path]
            pause_start = float(r["pause_start"])
            
            # Original feature
            try:
                feat = extract_features_v2(x, sr, pause_start)
            except Exception as e:
                print(f"Error extracting features: {e}")
                feat = np.zeros(46, dtype=np.float32)
            X_orig.append(feat)
            
            # Augmented features
            for snr, X_list in zip([20, 15, 10], [X_aug_20, X_aug_15, X_aug_10]):
                try:
                    x_noisy = add_noise(x, snr)
                    feat_noisy = extract_features_v2(x_noisy, sr, pause_start)
                except Exception as e:
                    feat_noisy = np.zeros(46, dtype=np.float32)
                X_list.append(feat_noisy)
                
            y_all.append(1 if r["label"] == "eot" else 0)
            turn_id = f"{os.path.basename(d)}_{r['turn_id']}"
            groups_all.append(turn_id)
            keys_all.append((r["turn_id"], r["pause_index"]))
            
    X_orig = np.array(X_orig)
    X_aug_20 = np.array(X_aug_20)
    X_aug_15 = np.array(X_aug_15)
    X_aug_10 = np.array(X_aug_10)
    y_all = np.array(y_all)
    groups_all = np.array(groups_all)
    
    print(f"Loaded {len(X_orig)} samples.")
    
    # Feature selection
    print("Running feature selection...")
    et = ExtraTreesClassifier(n_estimators=100, random_state=42)
    et.fit(X_orig, y_all)
    importances = et.feature_importances_
    
    selected_indices = np.where(importances > 0.02)[0]
    print(f"Selected {len(selected_indices)} features out of {X_orig.shape[1]}")
    
    X_orig_sel = X_orig[:, selected_indices]
    X_aug_20_sel = X_aug_20[:, selected_indices]
    X_aug_15_sel = X_aug_15[:, selected_indices]
    X_aug_10_sel = X_aug_10[:, selected_indices]
    
    # CV configurations
    gkf = GroupKFold(n_splits=5)
    
    # Define param grid
    params = []
    for C in [0.1, 0.5, 1.0, 5.0, 10.0]:
        for gamma in ['scale', 'auto', 0.01, 0.05]:
            params.append({'kernel': 'rbf', 'C': C, 'gamma': gamma})
    for C in [0.5, 1.0, 5.0]:
        for degree in [2, 3]:
            params.append({'kernel': 'poly', 'C': C, 'degree': degree})
            
    results = []
    
    print("Evaluating SVC hyperparameter combinations...")
    for p in params:
        cv_preds = np.zeros(len(y_all))
        for fold, (train_idx, test_idx) in enumerate(gkf.split(X_orig_sel, y_all, groups_all)):
            X_train, y_train = X_orig_sel[train_idx], y_all[train_idx]
            X_test = X_orig_sel[test_idx]
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            clf = SVC(**p, probability=True, random_state=42, class_weight='balanced')
            clf.fit(X_train_scaled, y_train)
            probs = clf.predict_proba(X_test_scaled)[:, 1]
            cv_preds[test_idx] = probs
            
        auc = roc_auc_score(y_all, cv_preds)
        results.append({'params': p, 'auc': auc, 'preds': cv_preds})
        
    results.sort(key=lambda x: x['auc'], reverse=True)
    
    print("\nAll Results (sorted by mean AUC):")
    for r in results:
        print(f"AUC: {r['auc']:.4f} | Params: {r['params']}")
        
    best_result = results[0]
    best_params = best_result['params']
    best_preds = best_result['preds']
    
    with open("predictions_svc_tuned.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), p in zip(keys_all, best_preds):
            w.writerow([tid, pi, f"{p:.4f}"])
    print(f"\nWrote best model predictions to predictions_svc_tuned.csv")
    
    # Try augmented SVC
    print("\nRunning Augmented SVC with best hyperparameters...")
    aug_cv_preds = np.zeros(len(y_all))
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X_orig_sel, y_all, groups_all)):
        # Build augmented train set
        X_train_orig = X_orig_sel[train_idx]
        X_train_20 = X_aug_20_sel[train_idx]
        X_train_15 = X_aug_15_sel[train_idx]
        X_train_10 = X_aug_10_sel[train_idx]
        y_train_orig = y_all[train_idx]
        
        X_train_aug = np.vstack([X_train_orig, X_train_20, X_train_15, X_train_10])
        y_train_aug = np.concatenate([y_train_orig]*4)
        
        X_test = X_orig_sel[test_idx]
        
        scaler = StandardScaler()
        X_train_aug_scaled = scaler.fit_transform(X_train_aug)
        X_test_scaled = scaler.transform(X_test)
        
        clf = SVC(**best_params, probability=True, random_state=42, class_weight='balanced')
        clf.fit(X_train_aug_scaled, y_train_aug)
        probs = clf.predict_proba(X_test_scaled)[:, 1]
        aug_cv_preds[test_idx] = probs
        
    aug_auc = roc_auc_score(y_all, aug_cv_preds)
    
    print("\n--- Comparison ---")
    print(f"Original SVC AUC : {best_result['auc']:.4f}")
    print(f"Augmented SVC AUC: {aug_auc:.4f}")

if __name__ == "__main__":
    main()
