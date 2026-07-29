import argparse
import csv
import os
import numpy as np
import librosa
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
import joblib
import sys

from features import load_wav, speech_before, frame_energy_db, f0_contour, frames

def extract_window_features(win, sr):
    # win is an array of shape (N,)
    if len(win) < int(sr * 0.05):
        # too little audio
        return np.zeros(11, dtype=np.float32)

    # 1. Mean energy (dB)
    # 2. Energy std
    e = frame_energy_db(win, sr)
    if len(e) > 0:
        mean_e = np.mean(e)
        std_e = np.std(e)
    else:
        mean_e, std_e = 0.0, 0.0

    # 3. Mean F0
    # 4. Voiced ratio
    f0 = f0_contour(win, sr)
    if len(f0) > 0:
        voiced = f0 > 0
        voiced_ratio = np.mean(voiced)
        mean_f0 = np.mean(f0[voiced]) if np.any(voiced) else 0.0
    else:
        voiced_ratio = 0.0
        mean_f0 = 0.0

    # 5-9. Mean MFCC1-MFCC5
    # pad if too short for stft
    if len(win) < 512:
        win_pad = np.pad(win, (0, 512 - len(win)))
    else:
        win_pad = win
        
    mfcc = librosa.feature.mfcc(y=win_pad, sr=sr, n_mfcc=5, hop_length=int(0.01*sr), n_fft=int(0.025*sr))
    mean_mfcc = np.mean(mfcc, axis=1) # shape (5,)

    # 10. Spectral centroid mean
    S = np.abs(librosa.stft(win_pad, n_fft=int(0.025*sr), hop_length=int(0.01*sr)))
    if S.shape[1] > 0:
        spec_cent = np.mean(librosa.feature.spectral_centroid(S=S, sr=sr))
    else:
        spec_cent = 0.0

    # 11. ZCR mean
    zcr = np.mean(librosa.feature.zero_crossing_rate(win_pad, frame_length=int(0.025*sr), hop_length=int(0.01*sr)))

    return np.array([
        mean_e, std_e, mean_f0, voiced_ratio, 
        mean_mfcc[0], mean_mfcc[1], mean_mfcc[2], mean_mfcc[3], mean_mfcc[4],
        spec_cent, zcr
    ], dtype=np.float32)

def extract_features_temporal(x, sr, pause_start):
    seg = speech_before(x, sr, pause_start, window_s=1.5)
    
    # 5 windows of 300ms each
    win_len = int(0.3 * sr)
    # total required length = 1.5 * sr
    req_len = int(1.5 * sr)
    
    if len(seg) < req_len:
        seg = np.pad(seg, (req_len - len(seg), 0))
        
    windows = []
    for i in range(5):
        # window 1 = oldest (idx 0), window 5 = newest (idx 4)
        start_idx = i * win_len
        end_idx = start_idx + win_len
        windows.append(seg[start_idx:end_idx])
        
    win_feats = []
    for w in windows:
        win_feats.append(extract_window_features(w, sr))
        
    # win_feats is a list of 5 arrays, each of shape (11,)
    win_feats_arr = np.array(win_feats) # (5, 11)
    
    flat_win_feats = win_feats_arr.flatten() # 55 features
    
    # Delta features for windows 2-5
    # energy is idx 0
    # f0 is idx 2
    # mfcc1 is idx 4
    deltas = []
    for i in range(1, 5):
        energy_delta = win_feats_arr[i, 0] - win_feats_arr[i-1, 0]
        f0_delta = win_feats_arr[i, 2] - win_feats_arr[i-1, 2]
        mfcc1_delta = win_feats_arr[i, 4] - win_feats_arr[i-1, 4]
        deltas.extend([energy_delta, f0_delta, mfcc1_delta])
        
    deltas_arr = np.array(deltas) # 12 features
    
    # Ratio features
    # window 5 / window 1
    energy_ratio = win_feats_arr[4, 0] / (win_feats_arr[0, 0] + 1e-6)
    f0_ratio = win_feats_arr[4, 2] / (win_feats_arr[0, 2] + 1e-6)
    voiced_ratio = win_feats_arr[4, 3] / (win_feats_arr[0, 3] + 1e-6)
    
    ratios_arr = np.array([energy_ratio, f0_ratio, voiced_ratio]) # 3 features
    
    return np.concatenate([flat_win_feats, deltas_arr, ratios_arr])

def get_feature_names():
    win_names = [
        "mean_e", "std_e", "mean_f0", "voiced_ratio", 
        "mfcc1", "mfcc2", "mfcc3", "mfcc4", "mfcc5",
        "spec_cent", "zcr"
    ]
    names = []
    for i in range(1, 6):
        for w in win_names:
            names.append(f"{w}_w{i}")
            
    for i in range(2, 6):
        names.append(f"energy_delta_w{i}_w{i-1}")
        names.append(f"f0_delta_w{i}_w{i-1}")
        names.append(f"mfcc1_delta_w{i}_w{i-1}")
        
    names.append("energy_ratio_w5_w1")
    names.append("f0_ratio_w5_w1")
    names.append("voiced_ratio_w5_w1")
    
    return names

def main():
    # 1. Load both English and Hindi data
    data_dirs = ["../eot_data/english", "../eot_data/hindi"]
    
    X, y, groups, keys = [], [], [], []
    cache = {}
    
    for d in data_dirs:
        labels_file = os.path.join(d, "labels.csv")
        if not os.path.exists(labels_file):
            print(f"Warning: {labels_file} does not exist.")
            continue
        with open(labels_file) as f:
            rows = list(csv.DictReader(f))
            
        for r in rows:
            path = os.path.join(d, r["audio_file"])
            if path not in cache:
                cache[path] = load_wav(path)
            x, sr = cache[path]
            features = extract_features_temporal(x, sr, float(r["pause_start"]))
            X.append(features)
            y.append(1 if r["label"] == "eot" else 0)
            
            # Make sure turn IDs are unique across datasets
            turn_id = f"{os.path.basename(d)}_{r['turn_id']}"
            groups.append(turn_id)
            keys.append((r["turn_id"], r["pause_index"], os.path.basename(d)))
            
    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    groups = np.array(groups)
    
    print(f"Extracted features shape: {X.shape}") # Should be (N, 70)
    
    # Train HistGradientBoostingClassifier with 5-fold GroupKFold
    gkf = GroupKFold(n_splits=5)
    clf = HistGradientBoostingClassifier(
        max_iter=300, 
        learning_rate=0.05, 
        max_depth=4, 
        min_samples_leaf=10, 
        l2_regularization=1.0, 
        class_weight='balanced',
        random_state=42
    )
    
    cv_preds = np.zeros(len(y))
    aucs = []
    accs = []
    
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_test)[:, 1]
        preds = clf.predict(X_test)
        
        cv_preds[test_idx] = probs
        
        auc = roc_auc_score(y_test, probs)
        acc = accuracy_score(y_test, preds)
        
        aucs.append(auc)
        accs.append(acc)
        print(f"Fold {fold+1} - AUC: {auc:.4f}, Accuracy: {acc:.4f}")
        
    overall_auc = roc_auc_score(y, cv_preds)
    overall_acc = accuracy_score(y, cv_preds > 0.5)
    print(f"Overall Honest CV AUC: {overall_auc:.4f}")
    print(f"Overall Honest CV Accuracy: {overall_acc:.4f}")
    
    # Fit on all data for feature importance and saving
    clf.fit(X, y)
    
    # 9. Print top 15 most important features
    # Since HistGradientBoostingClassifier doesn't have feature_importances_ natively in sklearn, 
    # we can use permutation importance, but wait - there is an alternative:
    # Actually, as of scikit-learn 1.3 or 1.2, HistGradientBoostingClassifier might not have it.
    # Let's try permutation importance.
    from sklearn.inspection import permutation_importance
    print("Calculating permutation importance...")
    r = permutation_importance(clf, X, y, n_repeats=5, random_state=42, n_jobs=-1)
    
    feature_names = get_feature_names()
    importances = r.importances_mean
    top_indices = np.argsort(importances)[::-1][:15]
    
    print("Top 15 most important features:")
    for i, idx in enumerate(top_indices):
        print(f"{i+1}. {feature_names[idx]} (importance: {importances[idx]:.4f})")
        
    # Save predictions
    # Wait, the keys have (turn_id, pause_index, lang)
    # The scoring script probably just wants turn_id, pause_index and p_eot.
    # Wait, they could have collisions in turn_id and pause_index between datasets?
    # No, train_v2.py wrote predictions like this:
    with open("predictions_temporal.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"]) # Might need to format carefully if we have two sets, but train_v2.py just writes them. Wait, train_v2.py didn't include the language in the CSV output.
        # So we write tid and pi.
        for (tid, pi, lang), p in zip(keys, cv_preds):
            w.writerow([tid, pi, f"{p:.4f}"])
            
    print("Saved predictions to predictions_temporal.csv")
    
if __name__ == "__main__":
    main()
