import os
import csv
import numpy as np
import librosa
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, accuracy_score

from features import load_wav, speech_before, frame_energy_db, f0_contour, frames, autocorr_f0
from train_v2 import extract_features_v2

def extract_window_features(seg, sr):
    if len(seg) < 512:
        seg_pad = np.pad(seg, (0, 512 - len(seg)))
    else:
        seg_pad = seg
        
    e = frame_energy_db(seg, sr)
    if len(e) == 0:
        mean_e = 0.0
        std_e = 0.0
    else:
        mean_e = np.mean(e)
        std_e = np.std(e)
        
    f0 = f0_contour(seg, sr)
    voiced = f0[f0 > 0]
    if len(voiced) > 0:
        mean_f0 = np.mean(voiced)
    else:
        mean_f0 = 0.0
    voiced_ratio = len(voiced) / len(f0) if len(f0) > 0 else 0.0
    
    S = np.abs(librosa.stft(seg_pad, n_fft=int(0.025*sr), hop_length=int(0.01*sr)))
    if S.size > 0:
        centroid = np.mean(librosa.feature.spectral_centroid(S=S, sr=sr))
    else:
        centroid = 0.0
        
    return mean_e, std_e, mean_f0, voiced_ratio, centroid


def extract_features_v3(x, sr, pause_start, pause_index):
    # Base v2 features
    v2_feats = extract_features_v2(x, sr, pause_start)
    
    # Context
    seg_1500 = speech_before(x, sr, pause_start, window_s=1.5)
    
    if len(seg_1500) < sr // 10:
        return np.concatenate([v2_feats, np.zeros(30, dtype=np.float32)])
        
    # A. Pause Context Features
    pause_idx = float(pause_index)
    p_start = float(pause_start)
    
    # B. Multi-window features
    seg_500 = seg_1500[-int(0.5*sr):] if len(seg_1500) >= int(0.5*sr) else seg_1500
    seg_300 = seg_1500[-int(0.3*sr):] if len(seg_1500) >= int(0.3*sr) else seg_1500
    
    w1500 = extract_window_features(seg_1500, sr)
    w500 = extract_window_features(seg_500, sr)
    w300 = extract_window_features(seg_300, sr)
    
    # Ratios (300ms / 1500ms)
    ratios = []
    for i in range(5):
        val = w300[i] / (w1500[i] + 1e-6) if w1500[i] != 0 else 0.0
        ratios.append(val)
        
    # C. Speaking Rate Proxy
    e = frame_energy_db(seg_1500, sr)
    if len(e) > 0:
        e_mean_sub = e - np.mean(e)
        zc = np.sum(librosa.zero_crossings(e_mean_sub))
        dur = len(seg_1500) / sr
        speak_rate = zc / dur if dur > 0 else 0.0
    else:
        speak_rate = 0.0
        
    # D. Energy Contour Shape
    if len(e) >= 3:
        x_axis = np.linspace(0, 1, len(e))
        a, b, c = np.polyfit(x_axis, e, 2)
    else:
        a, b, c = 0.0, 0.0, 0.0
        
    # E. Pitch Range
    f0 = f0_contour(seg_1500, sr)
    voiced = f0[f0 > 0]
    if len(voiced) > 0:
        p_range = np.max(voiced) - np.min(voiced)
        p_cov = np.std(voiced) / (np.mean(voiced) + 1e-6)
    else:
        p_range = 0.0
        p_cov = 0.0
        
    new_feats = [
        pause_idx, p_start,
        *w1500, *w500, *w300, *ratios,
        speak_rate, a, b, c,
        p_range, p_cov
    ]
    
    all_feats = np.concatenate([v2_feats, new_feats])
    all_feats = np.nan_to_num(all_feats, nan=0.0, posinf=0.0, neginf=0.0)
    return np.array(all_feats, dtype=np.float32)

def main():
    data_dirs = ["../eot_data/english", "../eot_data/hindi"]
    
    X, y, groups, keys = [], [], [], []
    cache = {}
    
    for d in data_dirs:
        labels_file = os.path.join(d, "labels.csv")
        if not os.path.exists(labels_file):
            print(f"Warning: {labels_file} does not exist.")
            continue
        rows = list(csv.DictReader(open(labels_file)))
        for r in rows:
            path = os.path.join(d, r["audio_file"])
            if path not in cache:
                cache[path] = load_wav(path)
            x, sr = cache[path]
            
            p_start = float(r["pause_start"])
            p_idx = int(r["pause_index"])
            
            features = extract_features_v3(x, sr, p_start, p_idx)
            X.append(features)
            y.append(1 if r["label"] == "eot" else 0)
            
            turn_id = f"{os.path.basename(d)}_{r['turn_id']}"
            groups.append(turn_id)
            keys.append((r["turn_id"], r["pause_index"]))
            
    X = np.array(X)
    y = np.array(y)
    groups = np.array(groups)
    
    print(f"Loaded {len(X)} samples with {X.shape[1]} features each.")
    
    # 5-fold GroupKFold
    gkf = GroupKFold(n_splits=5)
    
    # Pipeline: Scaler -> SelectKBest -> SVC
    clf = Pipeline([
        ('scaler', StandardScaler()),
        ('selector', SelectKBest(mutual_info_classif, k=30)),
        ('svc', SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, class_weight='balanced'))
    ])
    
    cv_preds = np.zeros(len(y))
    aucs, accs = [], []
    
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
        
        print(f"Fold {fold+1} - AUC: {auc:.4f}, Acc: {acc:.4f}")
        
    overall_auc = roc_auc_score(y, cv_preds)
    overall_acc = accuracy_score(y, cv_preds > 0.5)
    print(f"Overall CV AUC: {overall_auc:.4f}")
    print(f"Overall CV Acc: {overall_acc:.4f}")
    
    # Print selected features
    # Refit on all data to see which features are selected
    clf.fit(X, y)
    selector = clf.named_steps['selector']
    selected_indices = selector.get_support(indices=True)
    print(f"Selected feature indices: {selected_indices}")
    
    with open("predictions_v3.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), p in zip(keys, cv_preds):
            w.writerow([tid, pi, f"{p:.4f}"])
            
    print("Saved predictions to predictions_v3.csv")

if __name__ == "__main__":
    main()
