import os
import csv
import numpy as np
import librosa
import joblib
import subprocess
from sklearn.model_selection import GroupKFold
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, accuracy_score

from train_v2 import extract_features_v2
from features import load_wav, speech_before, autocorr_f0

def get_iseli_features(x, sr, pause_start):
    try:
        # We need the audio strictly before the pause.
        # "Implement the Iseli-Alwan correction for the last 300ms of audio"
        end = int(pause_start * sr)
        start = max(0, end - int(0.3 * sr))
        seg = x[start:end]
        
        if len(seg) < 512:
            seg = np.pad(seg, (0, 512 - len(seg)))
            
        # 4a. Compute LPC coefficients (order 10)
        lpc_coeffs = librosa.lpc(seg, order=10)
        
        # 4b. Find roots
        roots = np.roots(lpc_coeffs)
        
        # 4c. Find F1
        angles = np.angle(roots)
        freqs = angles * (sr / (2 * np.pi))
        pos_mask = freqs > 0
        pos_freqs = freqs[pos_mask]
        pos_roots = roots[pos_mask]
        
        sorted_idx = np.argsort(pos_freqs)
        pos_freqs = pos_freqs[sorted_idx]
        pos_roots = pos_roots[sorted_idx]
        
        f1 = 500.0
        b1 = 50.0
        for f, r in zip(pos_freqs, pos_roots):
            if 200 < f < 1500:
                f1 = f
                b1 = - (sr / np.pi) * np.log(np.abs(r) + 1e-10)
                break
                
        # 4d. Estimate H1 and H2
        S = np.abs(np.fft.rfft(seg))
        fft_freqs = np.fft.rfftfreq(len(seg), 1/sr)
        
        f0 = autocorr_f0(seg, sr)
        if f0 == 0:
            f0 = 150.0
            
        h1_idx = np.argmin(np.abs(fft_freqs - f0))
        h2_idx = np.argmin(np.abs(fft_freqs - 2*f0))
        
        h1_mag = 20 * np.log10(S[h1_idx] + 1e-10)
        h2_mag = 20 * np.log10(S[h2_idx] + 1e-10)
        
        # 4e. Subtract F1 resonant boost
        def boost(f, F1, B1):
            num = F1**2
            den = np.sqrt((F1**2 - f**2)**2 + (B1 * f)**2)
            return 20 * np.log10((num / (den + 1e-10)) + 1e-10)
            
        boost_h1 = boost(f0, f1, b1)
        boost_h2 = boost(2*f0, f1, b1)
        
        h1_corrected = h1_mag - boost_h1
        h2_corrected = h2_mag - boost_h2
        h1_h2_corrected = h1_corrected - h2_corrected
        
        # Append F1 frequency and LPC coefficients as new features
        return np.array([h1_h2_corrected, f1] + lpc_coeffs.tolist(), dtype=np.float32)
    except Exception as e:
        # gracefully handle instabilities
        return np.zeros(13, dtype=np.float32)

def extract_all_features(x, sr, pause_start):
    base_feats = extract_features_v2(x, sr, pause_start)
    iseli_feats = get_iseli_features(x, sr, pause_start)
    return np.concatenate([base_feats, iseli_feats])

def main():
    data_dirs = ["../eot_data/english", "../eot_data/hindi"]
    
    X, y, groups, keys = [], [], [], []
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
            features = extract_all_features(x, sr, float(r["pause_start"]))
            X.append(features)
            y.append(1 if r["label"] == "eot" else 0)
            turn_id = f"{os.path.basename(d)}_{r['turn_id']}"
            groups.append(turn_id)
            keys.append((r["turn_id"], r["pause_index"], os.path.basename(d)))
            
    X = np.array(X)
    y = np.array(y)
    groups = np.array(groups)
    
    print(f"Loaded {len(X)} samples with {X.shape[1]} features.")
    
    # Remove NaN/Inf
    X = np.nan_to_num(X)
    
    gkf = GroupKFold(n_splits=5)
    base_clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced", probability=True))
    clf = CalibratedClassifierCV(estimator=base_clf, method="sigmoid", cv=2)
    
    cv_preds = np.zeros(len(y))
    
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_test)[:, 1]
        cv_preds[test_idx] = probs
        
        auc = roc_auc_score(y_test, probs)
        print(f"Fold {fold+1} - AUC: {auc:.4f}")
        
    overall_auc = roc_auc_score(y, cv_preds)
    print(f"Overall CV AUC: {overall_auc:.4f}")
    
    pred_file = "predictions_iseli_en.csv"
    with open(pred_file, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi, lang), p in zip(keys, cv_preds):
            if lang == "english":
                w.writerow([tid, pi, f"{p:.4f}"])
    
    print(f"Wrote predictions to {pred_file}")
    
    # Run score.py
    cmd = ["python", "score.py", "--data_dir", "../eot_data/english", "--pred", pred_file]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd)

if __name__ == "__main__":
    main()
