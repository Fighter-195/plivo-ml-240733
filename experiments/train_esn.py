import os
import csv
import numpy as np
import subprocess
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import RidgeClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score

from features import load_wav, speech_before, frames, frame_energy_db, f0_contour

def build_esn(u_shape, reservoir_size=500, spectral_radius=0.9, seed=42):
    np.random.seed(seed)
    W_in = np.random.uniform(-0.1, 0.1, (reservoir_size, u_shape))
    W = np.random.normal(0, 1, (reservoir_size, reservoir_size))
    # scale spectral radius
    eigenvalues = np.linalg.eigvals(W)
    max_eigenvalue = np.max(np.abs(eigenvalues))
    W = W * (spectral_radius / max_eigenvalue)
    return W_in, W

def run_esn(sequence, W_in, W):
    reservoir_size = W.shape[0]
    x = np.zeros(reservoir_size)
    for t in range(len(sequence)):
        u = sequence[t]
        x = np.tanh(W_in.dot(u) + W.dot(x))
    return x

def extract_sequence(x, sr, pause_start, max_frames=150):
    seg = speech_before(x, sr, pause_start, window_s=1.5)
    e = frame_energy_db(seg, sr)
    f0 = f0_contour(seg, sr)
    
    min_len = min(len(e), len(f0))
    if min_len == 0:
        return np.zeros((max_frames, 2))
        
    e = e[-min_len:]
    f0 = f0[-min_len:]
    
    e_scaled = (e - np.mean(e)) / (np.std(e) + 1e-6)
    f0_scaled = f0 / 200.0
    
    seq = np.column_stack((e_scaled, f0_scaled))
    
    if len(seq) > max_frames:
        seq = seq[-max_frames:]
    elif len(seq) < max_frames:
        pad = max_frames - len(seq)
        seq = np.pad(seq, ((pad, 0), (0, 0)), mode='constant')
        
    return seq

def load_data(data_dir):
    rows = list(csv.DictReader(open(os.path.join(data_dir, "labels.csv"))))
    cache = {}
    sequences, y, groups, keys = [], [], [], []
    for r in rows:
        path = os.path.join(data_dir, r["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        
        seq = extract_sequence(x, sr, float(r["pause_start"]))
        sequences.append(seq)
        y.append(1 if r["label"] == "eot" else 0)
        groups.append(r["turn_id"])
        keys.append((r["turn_id"], r["pause_index"]))
    
    return np.array(sequences), np.array(y), np.array(groups), keys

def main():
    print("Loading English data...")
    en_seq, en_y, en_groups, en_keys = load_data("../eot_data/english")
    print("Loading Hindi data...")
    hi_seq, hi_y, hi_groups, hi_keys = load_data("../eot_data/hindi")
    
    # We combine them for CV if needed, but since it's 5-fold CV on turn_id, 
    # we should prefix turn_id so they don't overlap between languages
    en_groups_prefixed = np.array([f"en_{g}" for g in en_groups])
    hi_groups_prefixed = np.array([f"hi_{g}" for g in hi_groups])
    
    all_seq = np.concatenate([en_seq, hi_seq], axis=0)
    all_y = np.concatenate([en_y, hi_y], axis=0)
    all_groups = np.concatenate([en_groups_prefixed, hi_groups_prefixed], axis=0)
    
    print("Building ESN...")
    W_in, W = build_esn(u_shape=2, reservoir_size=500, spectral_radius=0.9)
    
    print("Running ESN...")
    X_res = np.array([run_esn(seq, W_in, W) for seq in all_seq])
    
    print("Training Ridge Classifier CV...")
    gkf = GroupKFold(n_splits=5)
    predictions = np.zeros(len(all_seq))
    
    for train_idx, test_idx in gkf.split(X_res, all_y, all_groups):
        X_tr, y_tr = X_res[train_idx], all_y[train_idx]
        X_te = X_res[test_idx]
        
        base_clf = RidgeClassifier()
        clf = CalibratedClassifierCV(base_clf, cv=3, method='sigmoid')
        clf.fit(X_tr, y_tr)
        
        predictions[test_idx] = clf.predict_proba(X_te)[:, 1]
        
    en_len = len(en_seq)
    en_predictions = predictions[:en_len]
    
    with open("predictions_esn_en.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), p in zip(en_keys, en_predictions):
            w.writerow([tid, pi, f"{p:.4f}"])
            
    print("Saved predictions to predictions_esn_en.csv")
    
    cmd = ["python", "score.py", "--data_dir", "../eot_data/english", "--pred", "predictions_esn_en.csv"]
    print("Running scorer:", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    print(res.stdout)
    if res.stderr:
        print("Scorer errors:")
        print(res.stderr)

if __name__ == "__main__":
    main()
