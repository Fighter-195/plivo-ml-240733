import os
import csv
import numpy as np
import librosa
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, accuracy_score
import warnings

# Suppress librosa warnings
warnings.filterwarnings('ignore', category=UserWarning)

from features import load_wav, speech_before, frame_energy_db, f0_contour, frames, autocorr_f0

def extract_features_v2(x, sr, pause_start):
    try:
        seg = speech_before(x, sr, pause_start, window_s=1.5)
        if len(seg) < sr // 10:
            return np.zeros(46, dtype=np.float32)
        
        e = frame_energy_db(seg, sr)
        f0 = f0_contour(seg, sr)
        
        # 1. Energy Drop
        mean_e = np.mean(e)
        end_e = np.mean(e[-5:]) if len(e) >= 5 else mean_e
        energy_drop = mean_e - end_e
        
        # 5. Energy Variance
        energy_var = np.std(e[-15:]) if len(e) >= 15 else 0.0
        
        # 4. Context Length
        context_len = len(seg) / sr

        # Pitch features
        voiced_indices = np.where(f0 > 0)[0]
        if len(voiced_indices) > 0:
            last_voiced = f0[voiced_indices]
            breaks = np.where(np.diff(voiced_indices) > 2)[0]
            if len(breaks) > 0:
                last_segment_idx = voiced_indices[breaks[-1]+1:]
            else:
                last_segment_idx = voiced_indices
                
            last_segment_f0 = f0[last_segment_idx]
            voiced_duration = len(last_segment_f0) * 10 / 1000.0 # 10ms hop
            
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
            
        final_500 = seg[-int(0.5*sr):] if len(seg) >= int(0.5*sr) else seg
        final_300 = seg[-int(0.3*sr):] if len(seg) >= int(0.3*sr) else seg
        final_200 = seg[-int(0.2*sr):] if len(seg) >= int(0.2*sr) else seg
        
        if len(final_500) < 512: final_500 = np.pad(final_500, (0, 512 - len(final_500)))
        if len(final_300) < 512: final_300 = np.pad(final_300, (0, 512 - len(final_300)))
        if len(final_200) < 512: final_200 = np.pad(final_200, (0, 512 - len(final_200)))

        # MFCC
        mfcc = librosa.feature.mfcc(y=final_500, sr=sr, n_mfcc=13, hop_length=int(0.01*sr), n_fft=int(0.025*sr))
        mfcc_mean = np.mean(mfcc, axis=1)
        if mfcc.shape[1] > 2:
            mfcc_delta = librosa.feature.delta(mfcc)
            mfcc_delta_mean = np.mean(mfcc_delta, axis=1)
        else:
            mfcc_delta_mean = np.zeros(13)
            
        S = np.abs(librosa.stft(final_500, n_fft=int(0.025*sr), hop_length=int(0.01*sr)))
        spec_cent = np.mean(librosa.feature.spectral_centroid(S=S, sr=sr))
        spec_roll = np.mean(librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85))
        spec_flat = np.mean(librosa.feature.spectral_flatness(S=S))
        
        spec_flux = np.mean(np.diff(S, axis=1)**2) if S.shape[1] > 1 else 0.0
        
        zcr = np.mean(librosa.feature.zero_crossing_rate(final_300, frame_length=int(0.025*sr), hop_length=int(0.01*sr)))
        
        freqs = librosa.fft_frequencies(sr=sr, n_fft=int(0.025*sr))
        mean_spec = np.mean(S, axis=1)
        mean_spec_db = 20 * np.log10(np.maximum(mean_spec, 1e-10))
        tilt = np.polyfit(freqs, mean_spec_db, 1)[0] if len(freqs) > 1 else 0.0
            
        idx_1k = np.searchsorted(freqs, 1000)
        idx_4k = np.searchsorted(freqs, 4000)
        energy_0_1k = np.sum(mean_spec[:idx_1k]**2)
        energy_1_4k = np.sum(mean_spec[idx_1k:idx_4k]**2)
        alpha_ratio_db = 10 * np.log10((energy_0_1k / (energy_1_4k + 1e-10)) + 1e-10)

        fr_500 = frames(final_500, sr)
        lpc_var = 0.0
        if len(fr_500) > 0:
            lpc_coeffs = [librosa.lpc(f, order=12) for f in fr_500 if np.max(np.abs(f)) > 1e-4]
            if len(lpc_coeffs) > 0:
                lpc_var = np.var(np.array(lpc_coeffs), axis=0).mean()

        hnr_vals = []
        for f in fr_500:
            f = f - np.mean(f)
            if np.max(np.abs(f)) > 1e-4:
                ac = np.correlate(f, f, mode='full')[len(f)-1:]
                if ac[0] > 0:
                    ac = ac / ac[0]
                    lo, hi = int(sr / 400.0), min(int(sr / 60.0), len(ac) - 1)
                    if hi > lo:
                        peak = np.max(ac[lo:hi])
                        hnr_vals.append(10 * np.log10(peak / (1.0 - peak + 1e-10)) if peak < 1.0 else 100.0)
        hnr = np.mean(hnr_vals) if hnr_vals else 0.0

        periods, amps = [], []
        for f in fr_500:
            f0_val = autocorr_f0(f, sr)
            if f0_val > 0:
                periods.append(1.0 / f0_val)
                amps.append(np.max(np.abs(f)))
                
        rap, apq3, h1_h2 = 0.0, 0.0, 0.0
        if len(periods) >= 3:
            p, a = np.array(periods), np.array(amps)
            p_m = (p[:-2] + p[1:-1] + p[2:]) / 3
            rap = np.mean(np.abs(p[1:-1] - p_m)) / (np.mean(p) + 1e-10)
            a_m = (a[:-2] + a[1:-1] + a[2:]) / 3
            apq3 = np.mean(np.abs(a[1:-1] - a_m)) / (np.mean(a) + 1e-10)
            
            avg_f0 = 1.0 / np.mean(periods)
            h1_idx, h2_idx = np.searchsorted(freqs, avg_f0), np.searchsorted(freqs, avg_f0 * 2)
            if h1_idx < len(mean_spec) and h2_idx < len(mean_spec):
                h1_h2 = 20 * np.log10(mean_spec[h1_idx] + 1e-10) - 20 * np.log10(mean_spec[h2_idx] + 1e-10)

        f0_200 = f0_contour(final_200, sr)
        S_200 = np.abs(librosa.stft(final_200, n_fft=int(0.025*sr), hop_length=int(0.01*sr)))
        sf_200 = np.mean(librosa.feature.spectral_flatness(S=S_200))
        zcr_200 = np.mean(librosa.feature.zero_crossing_rate(final_200, frame_length=int(0.025*sr), hop_length=int(0.01*sr)))
        is_breath = float(np.all(f0_200 == 0) and sf_200 > 0.05 and zcr_200 > 0.05 and zcr_200 < 0.3)

        features = [
            energy_drop, slope, voiced_duration, context_len, energy_var, f0_mean, f0_end,
            *mfcc_mean.tolist(), *mfcc_delta_mean.tolist(),
            spec_cent, spec_roll, spec_flat, spec_flux, zcr, tilt, alpha_ratio_db, lpc_var,
            hnr, rap, apq3, h1_h2, is_breath
        ]
        
        return np.array(features, dtype=np.float32)
    except Exception as e:
        print(f"Error extracting: {e}")
        return np.zeros(46, dtype=np.float32)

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
            features = extract_features_v2(x, sr, float(r["pause_start"]))
            X.append(features)
            y.append(1 if r["label"] == "eot" else 0)
            turn_id = f"{os.path.basename(d)}_{r['turn_id']}"
            groups.append(turn_id)
            keys.append((r["turn_id"], r["pause_index"]))
            
    X = np.array(X)
    y = np.array(y)
    groups = np.array(groups)
    
    print(f"Loaded {len(X)} samples.")
    
    gkf = GroupKFold(n_splits=5)
    clf = HistGradientBoostingClassifier(random_state=42, max_iter=200, class_weight='balanced')
    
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
        
        print(f"Fold {fold+1} - AUC: {auc:.4f}, Acc: {acc:.4f}")
        
    overall_auc = roc_auc_score(y, cv_preds)
    overall_acc = accuracy_score(y, cv_preds > 0.5)
    print(f"Overall CV AUC: {overall_auc:.4f}")
    print(f"Overall CV Acc: {overall_acc:.4f}")
    
    with open("predictions_cv.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), p in zip(keys, cv_preds):
            w.writerow([tid, pi, f"{p:.4f}"])
    
    print(f"Wrote predictions for honest scoring to predictions_cv.csv")
            
    clf.fit(X, y)
    joblib.dump(clf, "model_v2.pkl")
    print("Saved model_v2.pkl")

if __name__ == "__main__":
    main()
