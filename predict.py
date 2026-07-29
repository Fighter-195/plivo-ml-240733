import os
import argparse
import csv
import numpy as np
import joblib
import warnings

# Suppress librosa warnings
warnings.filterwarnings('ignore')

from train_v2 import extract_features_v2
from features import load_wav

def main():
    parser = argparse.ArgumentParser(description="Predict EOT probabilities for a directory.")
    parser.add_argument("--data_dir", required=True, help="Path to the directory containing audio/ and labels.csv")
    parser.add_argument("--out", required=True, help="Output CSV path for predictions")
    args = parser.parse_args()
    
    # Load model artifacts (assumes they are in the same directory as predict.py)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    scaler_path = os.path.join(base_dir, "scaler.pkl")
    model_path = os.path.join(base_dir, "model_final.pkl")
    
    if not os.path.exists(scaler_path) or not os.path.exists(model_path):
        raise FileNotFoundError("scaler.pkl or model_final.pkl missing in starter directory.")
        
    scaler = joblib.load(scaler_path)
    calib_model = joblib.load(model_path)
    
    labels_path = os.path.join(args.data_dir, "labels.csv")
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"labels.csv not found in {args.data_dir}")
        
    rows = list(csv.DictReader(open(labels_path)))
    cache = {}
    
    keys = []
    features_list = []
    
    print(f"Processing {len(rows)} pauses from {args.data_dir}...")
    
    for r in rows:
        audio_path = os.path.join(args.data_dir, r["audio_file"])
        if audio_path not in cache:
            cache[audio_path] = load_wav(audio_path)
        x, sr = cache[audio_path]
        
        feat = extract_features_v2(x, sr, float(r["pause_start"]))
        features_list.append(feat)
        keys.append((r["turn_id"], r["pause_index"]))
        
    X = np.nan_to_num(np.array(features_list), nan=0.0, posinf=0.0, neginf=0.0)
    
    # Scale and predict
    X_s = scaler.transform(X)
    probs = calib_model.predict_proba(X_s)[:, 1]
    
    # Write output
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), p in zip(keys, probs):
            w.writerow([tid, pi, f"{p:.4f}"])
            
    print(f"Successfully wrote predictions to {args.out}")

if __name__ == "__main__":
    main()
