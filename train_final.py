import os
import csv
import numpy as np
import joblib
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV

from train_v2 import extract_features_v2
from features import load_wav

def main():
    data_dirs = ["../eot_data/english", "../eot_data/hindi"]
    X, y = [], []
    cache = {}
    
    for d in data_dirs:
        labels_file = os.path.join(d, "labels.csv")
        if not os.path.exists(labels_file): continue
        rows = list(csv.DictReader(open(labels_file)))
        for r in rows:
            path = os.path.join(d, r["audio_file"])
            if path not in cache: cache[path] = load_wav(path)
            x, sr = cache[path]
            features = extract_features_v2(x, sr, float(r["pause_start"]))
            X.append(features)
            y.append(1 if r["label"] == "eot" else 0)
            
    X = np.nan_to_num(np.array(X), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.array(y)
    
    # Scale on full data
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    
    # Train SVC on full data
    svc = SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=42)
    svc.fit(X_s, y)
    
    # Calibrate using internal CV (since we are training on full data)
    calib = CalibratedClassifierCV(estimator=svc, method='sigmoid', cv=5)
    calib.fit(X_s, y)
    
    # Save the scaler and the calibrated model
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(calib, "model_final.pkl")
    print("Saved scaler.pkl and model_final.pkl")

if __name__ == "__main__":
    main()
