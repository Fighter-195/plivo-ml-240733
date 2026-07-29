import os
import csv
import numpy as np
import subprocess
import joblib
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
import warnings
from train_v2 import extract_features_v2, load_wav

warnings.filterwarnings('ignore')

try:
    from imblearn.over_sampling import SMOTE
except ImportError:
    subprocess.check_call(["pip", "install", "imbalanced-learn"])
    from imblearn.over_sampling import SMOTE

def main():
    data_dirs = ["../eot_data/english", "../eot_data/hindi"]
    
    X, y, groups, keys, langs = [], [], [], [], []
    cache = {}
    
    print("Loading data and extracting features...")
    for d in data_dirs:
        labels_file = os.path.join(d, "labels.csv")
        if not os.path.exists(labels_file):
            print(f"Warning: {labels_file} does not exist.")
            continue
        lang = os.path.basename(d)
        rows = list(csv.DictReader(open(labels_file)))
        for r in rows:
            path = os.path.join(d, r["audio_file"])
            if path not in cache:
                cache[path] = load_wav(path)
            x, sr = cache[path]
            features = extract_features_v2(x, sr, float(r["pause_start"]))
            X.append(features)
            y.append(1 if r["label"] == "eot" else 0)
            turn_id = f"{lang}_{r['turn_id']}"
            groups.append(turn_id)
            keys.append((r["turn_id"], r["pause_index"]))
            langs.append(lang)
            
    X = np.array(X)
    y = np.array(y)
    groups = np.array(groups)
    langs = np.array(langs)
    keys = np.array(keys, dtype=object)
    
    print(f"Loaded {len(X)} samples.")
    
    gkf = GroupKFold(n_splits=5)
    
    all_preds = np.zeros(len(y))
    
    print("Training with SMOTE...")
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
        print(f"Fold {fold+1}...")
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        
        # Apply SMOTE to train set only
        smote = SMOTE(random_state=42)
        X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
        
        # Scale
        scaler = StandardScaler()
        X_train_sm_scaled = scaler.fit_transform(X_train_sm)
        X_test_scaled = scaler.transform(X_test)
        
        # Train SVC
        svc = SVC(kernel='rbf', probability=True, random_state=42)
        svc.fit(X_train_sm_scaled, y_train_sm)
        
        # Calibrate
        calibrated_svc = CalibratedClassifierCV(svc, method='sigmoid', cv='prefit')
        calibrated_svc.fit(X_train_sm_scaled, y_train_sm)
        
        # Predict on untouched test fold
        probs = calibrated_svc.predict_proba(X_test_scaled)[:, 1]
        
        all_preds[test_idx] = probs
        
    print("Saving predictions for English samples...")
    en_indices = np.where(langs == 'english')[0]
    en_keys = keys[en_indices]
    en_preds = all_preds[en_indices]
    
    out_csv = "predictions_smote_en.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["turn_id", "pause_index", "p_eot"])
        for (turn_id, pause_index), p in zip(en_keys, en_preds):
            writer.writerow([turn_id, pause_index, p])
            
    print("Running score.py...")
    try:
        result = subprocess.run(["python", "score.py", "--data_dir", "../eot_data/english", "--pred", out_csv], capture_output=True, text=True, check=True)
        print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"Error running score.py: {e.stderr}")

if __name__ == "__main__":
    main()
