"""Cross-language test: train on English, score on Hindi (true unseen data)."""
import csv, os, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score

sys.path.append(os.path.abspath('.'))
from features import load_wav, speech_before, frame_energy_db, f0_contour

def extract_features(x, sr, pause_start):
    seg = speech_before(x, sr, pause_start, window_s=1.5)
    if len(seg) < sr // 10:
        return np.zeros(8, dtype=np.float32)
    e = frame_energy_db(seg, sr)
    f0 = f0_contour(seg, sr)
    mean_e = np.mean(e)
    end_e = np.mean(e[-5:]) if len(e) >= 5 else mean_e
    energy_drop = mean_e - end_e
    voiced_indices = np.where(f0 > 0)[0]
    if len(voiced_indices) > 0:
        last_voiced = f0[voiced_indices]
        breaks = np.where(np.diff(voiced_indices) > 2)[0]
        if len(breaks) > 0:
            last_segment_idx = voiced_indices[breaks[-1]+1:]
        else:
            last_segment_idx = voiced_indices
        last_segment_f0 = f0[last_segment_idx]
        voiced_duration = len(last_segment_f0) * 10 / 1000.0
        if len(last_segment_f0) >= 3:
            x_axis = np.arange(len(last_segment_f0))
            slope, _ = np.polyfit(x_axis, last_segment_f0, 1)
        else:
            slope = 0.0
        f0_mean = np.mean(last_voiced)
        f0_end = np.mean(last_segment_f0[-3:]) if len(last_segment_f0) >= 3 else f0_mean
    else:
        voiced_duration = 0.0
        slope = 0.0
        f0_mean = 0.0
        f0_end = 0.0
    return np.array([
        end_e, energy_drop, voiced_duration, slope, f0_mean, f0_end,
        len(seg) / sr, np.std(e[-15:]) if len(e) >= 15 else 0.0
    ], dtype=np.float32)

def load_dataset(data_dir):
    rows = list(csv.DictReader(open(os.path.join(data_dir, "labels.csv"))))
    cache = {}
    X, y, groups = [], [], []
    for r in rows:
        path = os.path.join(data_dir, r["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        X.append(extract_features(x, sr, float(r["pause_start"])))
        y.append(1 if r["label"] == "eot" else 0)
        groups.append(r["turn_id"])
    return np.array(X), np.array(y), np.array(groups)

def main():
    print("Loading English (train)...")
    X_en, y_en, g_en = load_dataset('../eot_data/english')
    print("Loading Hindi (test)...")
    X_hi, y_hi, g_hi = load_dataset('../eot_data/hindi')

    clf = HistGradientBoostingClassifier(random_state=42, max_iter=200, class_weight='balanced')
    clf.fit(X_en, y_en)

    p_hi = clf.predict_proba(X_hi)[:, 1]
    auc = roc_auc_score(y_hi, p_hi)
    acc = accuracy_score(y_hi, (p_hi >= 0.5).astype(int))
    
    print(f"\n=== CROSS-LANGUAGE: Train English -> Test Hindi ===")
    print(f"  AUC:      {auc:.3f}")
    print(f"  Accuracy: {acc:.3f}")
    print(f"  (Chance accuracy: {max(np.mean(y_hi), 1-np.mean(y_hi)):.3f})")

if __name__ == '__main__':
    main()
