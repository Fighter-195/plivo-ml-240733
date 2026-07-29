"""Proper cross-validated evaluation to expose overfitting."""
import csv, os, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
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

def main():
    data_dir = '../eot_data/english'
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
    X, y, groups = np.array(X), np.array(y), np.array(groups)

    print("=" * 60)
    print("HONEST CROSS-VALIDATED EVALUATION (GroupKFold, k=5)")
    print("Splits are by TURN_ID - no turn appears in both train and test.")
    print("=" * 60)

    gkf = GroupKFold(n_splits=5)
    all_aucs, all_accs = [], []
    all_y_test, all_p_test = [], []

    for fold, (tr, te) in enumerate(gkf.split(X, y, groups)):
        clf = HistGradientBoostingClassifier(random_state=42, max_iter=200, class_weight='balanced')
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        auc = roc_auc_score(y[te], p)
        acc = accuracy_score(y[te], (p >= 0.5).astype(int))
        all_aucs.append(auc)
        all_accs.append(acc)
        all_y_test.extend(y[te])
        all_p_test.extend(p)
        print(f"  Fold {fold+1}: AUC={auc:.3f}  Accuracy={acc:.3f}  (test size={len(te)})")

    print(f"\n  MEAN AUC across folds:      {np.mean(all_aucs):.3f} ± {np.std(all_aucs):.3f}")
    print(f"  MEAN Accuracy across folds: {np.mean(all_accs):.3f} ± {np.std(all_accs):.3f}")
    
    overall_auc = roc_auc_score(all_y_test, all_p_test)
    print(f"  Overall pooled AUC:         {overall_auc:.3f}")

    # Now compare to train-on-all, evaluate-on-all (what we were doing before)
    print("\n" + "=" * 60)
    print("COMPARISON: TRAIN ON ALL, EVALUATE ON ALL (what we reported)")
    print("=" * 60)
    clf = HistGradientBoostingClassifier(random_state=42, max_iter=200, class_weight='balanced')
    clf.fit(X, y)
    p_all = clf.predict_proba(X)[:, 1]
    auc_all = roc_auc_score(y, p_all)
    acc_all = accuracy_score(y, (p_all >= 0.5).astype(int))
    print(f"  AUC:      {auc_all:.3f}")
    print(f"  Accuracy: {acc_all:.3f}")
    print(f"\n  >>> The gap between {auc_all:.3f} (train) and {overall_auc:.3f} (CV) is the OVERFITTING. <<<")

if __name__ == '__main__':
    main()
