import os
import csv
import numpy as np
import subprocess
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import warnings

# Suppress warnings
warnings.filterwarnings('ignore', category=UserWarning)

from train_v2 import extract_features_v2
from features import load_wav

def main():
    data_dirs = ["../eot_data/english", "../eot_data/hindi"]
    
    X, y, groups, keys = [], [], [], []
    cache = {}
    
    # 2. Load both English and Hindi datasets.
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
            # 3. Extract the 46 DSP features.
            features = extract_features_v2(x, sr, float(r["pause_start"]))
            X.append(features)
            # 4. Create SOFT continuous targets instead of binary labels
            # - If 'eot', target = 0.95
            # - If 'hold', target = 0.05
            target = 0.95 if r["label"] == "eot" else 0.05
            y.append(target)
            
            turn_id = f"{os.path.basename(d)}_{r['turn_id']}"
            groups.append(turn_id)
            keys.append((r["turn_id"], r["pause_index"], os.path.basename(d)))
            
    X = np.nan_to_num(np.array(X))
    y = np.array(y)
    groups = np.array(groups)
    
    print(f"Loaded {len(X)} samples.")
    
    # 5. Perform 5-fold GroupKFold CV.
    gkf = GroupKFold(n_splits=5)
    
    # 6. For each fold, train a Ridge regression (alpha=1.0) on the scaled features.
    cv_preds = np.zeros(len(y))
    
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model = Ridge(alpha=1.0)
        model.fit(X_train_scaled, y_train)
        
        preds = model.predict(X_test_scaled)
        
        # 7. Apply np.clip(pred, 0, 1) to get it into [0, 1] as probabilities.
        preds_clipped = np.clip(preds, 0, 1)
        
        cv_preds[test_idx] = preds_clipped
        
        print(f"Fold {fold+1} done.")
        
    # 8. Save English predictions to predictions_vap_en.csv
    with open("predictions_vap_en.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for i, (tid, pidx, lang) in enumerate(keys):
            if lang == "english":
                w.writerow([tid, pidx, cv_preds[i]])
                
    # 9. Run score.py via subprocess and print the delay.
    print("Running score.py...")
    cmd = ["python", "score.py", "--data_dir", "../eot_data/english", "--pred", "predictions_vap_en.csv"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print("Errors:", result.stderr)

if __name__ == "__main__":
    main()
