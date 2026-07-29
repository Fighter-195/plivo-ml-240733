import os
import csv
import numpy as np
import scipy.signal
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, accuracy_score
import warnings

warnings.filterwarnings('ignore', category=UserWarning)

from train_v2 import extract_features_v2
from features import load_wav, speech_before

def add_gaussian_noise(seg, snr_db):
    if len(seg) == 0: return seg
    signal_power = np.mean(seg ** 2)
    if signal_power == 0: return seg
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.normal(0, np.sqrt(noise_power), len(seg))
    return seg + noise

def add_pink_noise(seg, snr_db):
    if len(seg) == 0: return seg
    signal_power = np.mean(seg ** 2)
    if signal_power == 0: return seg
    
    # Generate pink noise
    # Simple 1/f noise generation
    uneven = len(seg) % 2
    X = np.fft.rfft(np.random.randn(len(seg)))
    S = np.sqrt(np.arange(len(X)) + 1.) # +1 to avoid divide by zero
    Y = X / S
    pink_noise = np.fft.irfft(Y, len(seg))
    
    pink_power = np.mean(pink_noise ** 2)
    if pink_power == 0: return seg
    target_noise_power = signal_power / (10 ** (snr_db / 10))
    pink_noise = pink_noise * np.sqrt(target_noise_power / pink_power)
    
    return seg + pink_noise

def resample_segment(seg, ratio):
    if len(seg) == 0: return seg
    new_len = int(len(seg) / ratio)
    return scipy.signal.resample(seg, new_len)

def get_augmented_segments(seg):
    augments = []
    
    # a. Add Gaussian white noise at SNR=20dB, SNR=15dB, SNR=10dB
    augments.append(add_gaussian_noise(seg, 20))
    augments.append(add_gaussian_noise(seg, 15))
    augments.append(add_gaussian_noise(seg, 10))
    
    # b. Add pink noise at SNR=15dB
    augments.append(add_pink_noise(seg, 15))
    
    # c. Pitch shift using resample (+1 and -1 semitones)
    # +1 semitone -> frequency increases -> ratio = 2**(1/12)
    augments.append(resample_segment(seg, 2**(1/12)))
    # -1 semitone -> frequency decreases -> ratio = 2**(-1/12)
    augments.append(resample_segment(seg, 2**(-1/12)))
    
    # d. Time stretch using resample (speed up 1.1x, slow down 0.9x)
    augments.append(resample_segment(seg, 1.1))
    augments.append(resample_segment(seg, 0.9))
    
    return augments

def main():
    data_dirs = ["../eot_data/english", "../eot_data/hindi"]
    
    X, y, groups, is_original = [], [], [], []
    cache = {}
    
    for d in data_dirs:
        labels_file = os.path.join(d, "labels.csv")
        if not os.path.exists(labels_file):
            print(f"Warning: {labels_file} does not exist.")
            continue
        
        with open(labels_file, "r") as f:
            rows = list(csv.DictReader(f))
            
        for r in rows:
            path = os.path.join(d, r["audio_file"])
            if path not in cache:
                cache[path] = load_wav(path)
            x, sr = cache[path]
            pause_start = float(r["pause_start"])
            
            # Extract raw segment for augmentation
            seg = speech_before(x, sr, pause_start, window_s=1.5)
            
            label = 1 if r["label"] == "eot" else 0
            turn_id = f"{os.path.basename(d)}_{r['turn_id']}"
            
            # 1. Original sample
            # We can use extract_features_v2 by passing the segment and its length as pause_start
            feats_orig = extract_features_v2(seg, sr, len(seg) / sr)
            X.append(feats_orig)
            y.append(label)
            groups.append(turn_id)
            is_original.append(True)
            
            # 2. Augmented samples
            augmented_segs = get_augmented_segments(seg)
            for aug_seg in augmented_segs:
                feats_aug = extract_features_v2(aug_seg, sr, len(aug_seg) / sr)
                X.append(feats_aug)
                y.append(label)
                groups.append(turn_id)
                is_original.append(False)
                
    X = np.array(X)
    y = np.array(y)
    groups = np.array(groups)
    is_original = np.array(is_original)
    
    print(f"Loaded {len(X)} total samples (Originals: {sum(is_original)}, Augmented: {sum(~is_original)}).")
    
    # 5-fold GroupKFold
    gkf = GroupKFold(n_splits=5)
    clf = HistGradientBoostingClassifier(
        random_state=42, 
        max_iter=300, 
        learning_rate=0.05, 
        max_depth=4, 
        class_weight='balanced'
    )
    
    cv_preds = np.zeros(np.sum(is_original))
    aucs = []
    accs = []
    
    # To store indices for original samples to track overall metrics properly
    orig_indices_global = np.where(is_original)[0]
    orig_y = y[orig_indices_global]
    
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, y_train = X[train_idx], y[train_idx]
        
        # We only evaluate on the original (non-augmented) test samples
        test_orig_mask = is_original[test_idx]
        test_idx_orig = test_idx[test_orig_mask]
        
        X_test_orig, y_test_orig = X[test_idx_orig], y[test_idx_orig]
        
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_test_orig)[:, 1]
        preds = clf.predict(X_test_orig)
        
        # map back to global orig index
        for i, global_idx in enumerate(test_idx_orig):
            # find pos in orig_indices_global
            pos = np.where(orig_indices_global == global_idx)[0][0]
            cv_preds[pos] = probs[i]
        
        auc = roc_auc_score(y_test_orig, probs)
        acc = accuracy_score(y_test_orig, preds)
        
        aucs.append(auc)
        accs.append(acc)
        
        print(f"Fold {fold+1} - AUC: {auc:.4f}, Acc: {acc:.4f}")
        
    overall_auc = roc_auc_score(orig_y, cv_preds)
    overall_acc = accuracy_score(orig_y, cv_preds > 0.5)
    print(f"Overall CV AUC: {overall_auc:.4f}")
    print(f"Overall CV Acc: {overall_acc:.4f}")
            
    clf.fit(X, y)
    joblib.dump(clf, "model_augmented.pkl")
    print("Saved model_augmented.pkl")

if __name__ == "__main__":
    main()
