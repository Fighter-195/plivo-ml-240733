import csv
import numpy as np
import subprocess
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

def load_predictions(path):
    preds = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for r in reader:
            preds[(r['turn_id'], r['pause_index'])] = float(r['p_eot'])
    return preds

def load_labels(path):
    labels = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for r in reader:
            labels[(r['turn_id'], r['pause_index'])] = 1 if r['label'] == 'eot' else 0
    return labels

def main():
    # Load ensemble predictions
    preds = load_predictions('predictions_ensemble.csv')
    
    # Load labels
    labels_en = load_labels('../eot_data/english/labels.csv')
    labels_hi = load_labels('../eot_data/hindi/labels.csv')
    labels = {**labels_en, **labels_hi}
    
    # Sort keys for consistency
    keys = sorted(list(preds.keys()))
    X = np.array([preds[k] for k in keys]).reshape(-1, 1)
    y = np.array([labels[k] for k in keys])
    
    # We will use LogisticRegression to perform Platt scaling (sigmoid calibration)
    # in a 5-fold cross-validated manner to avoid overfitting the calibration
    from sklearn.model_selection import GroupKFold
    groups = [k[0] for k in keys]
    
    calibrated_preds = np.zeros_like(X, dtype=float)
    
    gkf = GroupKFold(n_splits=5)
    for train_idx, test_idx in gkf.split(X, y, groups):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test = X[test_idx]
        
        lr = LogisticRegression()
        lr.fit(X_train, y_train)
        calibrated_preds[test_idx] = lr.predict_proba(X_test)[:, 1].reshape(-1, 1)
        
    # Extract just the English ones to score
    en_keys = set(labels_en.keys())
    
    with open('predictions_ensemble_calibrated_en.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['turn_id', 'pause_index', 'p_eot'])
        for k, p in zip(keys, calibrated_preds):
            if k in en_keys:
                writer.writerow([k[0], k[1], p[0]])
                
    print("Running score.py on CALIBRATED ensemble...")
    subprocess.run(['python', 'score.py', '--data_dir', '../eot_data/english', '--pred', 'predictions_ensemble_calibrated_en.csv'])

if __name__ == "__main__":
    main()
