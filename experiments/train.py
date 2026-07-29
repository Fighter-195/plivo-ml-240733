"""Skeleton: prosodic features + classifier. Runs as-is, scores poorly ON
PURPOSE. Your hour goes into extract_features() and what you learn from
your errors.

    python train.py --data_dir eot_data/english --out predictions.csv

Ideas worth testing (this is the assignment, not a checklist):
  - F0 slope over the last voiced region (statements fall, continuations
    often stay level or rise)
  - final-syllable lengthening: last voiced stretch duration vs the
    speaker's average
  - energy decay rate into the pause
  - speaking-rate context, position of the pause within the turn so far
  - anything you discover by LISTENING to your misclassified pauses
"""
import argparse
import csv
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit

from features import load_wav, speech_before, frame_energy_db, f0_contour


def extract_features(x, sr, pause_start):
    seg = speech_before(x, sr, pause_start, window_s=1.5)
    if len(seg) < sr // 10:
        return np.zeros(8, dtype=np.float32) # Updated dimension
        
    e = frame_energy_db(seg, sr)
    f0 = f0_contour(seg, sr)
    
    # Energy features
    mean_e = np.mean(e)
    end_e = np.mean(e[-5:]) if len(e) >= 5 else mean_e
    energy_drop = mean_e - end_e
    
    # Pitch features
    voiced_indices = np.where(f0 > 0)[0]
    if len(voiced_indices) > 0:
        last_voiced = f0[voiced_indices]
        # Find the last continuous voiced segment
        breaks = np.where(np.diff(voiced_indices) > 2)[0]
        if len(breaks) > 0:
            last_segment_idx = voiced_indices[breaks[-1]+1:]
        else:
            last_segment_idx = voiced_indices
            
        last_segment_f0 = f0[last_segment_idx]
        voiced_duration = len(last_segment_f0) * 10 / 1000.0 # 10ms hop
        
        if len(last_segment_f0) >= 3:
            # Slope of the last voiced segment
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
        end_e,                # 1. Final energy
        energy_drop,          # 2. Drop in energy
        voiced_duration,      # 3. How long the last syllable dragged
        slope,                # 4. Pitch slope at the end
        f0_mean,              # 5. Average pitch
        f0_end,               # 6. Final pitch
        len(seg) / sr,        # 7. Total context available
        np.std(e[-15:]) if len(e) >= 15 else 0.0 # 8. Energy variance at end
    ], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="predictions.csv")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(args.data_dir, "labels.csv"))))
    cache = {}
    X, y, groups, keys = [], [], [], []
    for r in rows:
        path = os.path.join(args.data_dir, r["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        X.append(extract_features(x, sr, float(r["pause_start"])))
        y.append(1 if r["label"] == "eot" else 0)
        groups.append(r["turn_id"])
        keys.append((r["turn_id"], r["pause_index"]))
    X, y = np.array(X), np.array(y)

    # quick sanity check on held-out TURNS (never split a turn across sets)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
                  .split(X, y, groups))
    from sklearn.ensemble import HistGradientBoostingClassifier
    import joblib
    clf = HistGradientBoostingClassifier(random_state=42, max_iter=200, class_weight='balanced')
    clf.fit(X[tr], y[tr])
    print(f"held-out turn accuracy: {clf.score(X[te], y[te]):.3f} "
          f"(chance ~ {max(np.mean(y), 1-np.mean(y)):.3f})")

    # refit on everything, write predictions for the scorer
    clf.fit(X, y)
    joblib.dump(clf, "model.pkl")
    p = clf.predict_proba(X)[:, 1]
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), pi_p in zip(keys, p):
            w.writerow([tid, pi, f"{pi_p:.4f}"])
    print(f"wrote {len(keys)} predictions -> {args.out}")
    print("NOTE for your final predict.py: it must load a SAVED model and "
          "predict on unseen data, not refit like this sanity script.")


if __name__ == "__main__":
    main()
