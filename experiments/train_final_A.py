import os
import csv
import numpy as np
import subprocess
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV

def load_predictions(path):
    preds = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            preds[(r['turn_id'], r['pause_index'])] = float(r['p_eot'])
    return preds

def main():
    # Load all base predictions
    cv_preds = load_predictions('predictions_cv.csv')
    zoo_preds = load_predictions('predictions_zoo.csv')
    neural_preds = load_predictions('predictions_neural_v2.csv')
    
    # Load labels
    labels = {}
    for d in ["../eot_data/english", "../eot_data/hindi"]:
        with open(os.path.join(d, 'labels.csv')) as f:
            for r in csv.DictReader(f):
                key = (r['turn_id'], r['pause_index'])
                labels[key] = (1 if r['label'] == 'eot' else 0, r['turn_id'], os.path.basename(d))
                
    keys = sorted([k for k in labels.keys() if k in cv_preds and k in zoo_preds and k in neural_preds])
    
    X = np.array([[cv_preds[k], zoo_preds[k], neural_preds[k]] for k in keys])
    y = np.array([labels[k][0] for k in keys])
    groups = np.array([f"{labels[k][2]}_{labels[k][1]}" for k in keys])
    
    # 5-fold CV
    gkf = GroupKFold(n_splits=5)
    final_preds = np.zeros(len(y))
    
    for train_idx, test_idx in gkf.split(X, y, groups):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test = X[test_idx]
        
        lr = LogisticRegression(class_weight='balanced')
        # Calibrate the meta-learner
        calib = CalibratedClassifierCV(estimator=lr, method='sigmoid', cv=2)
        calib.fit(X_train, y_train)
        
        final_preds[test_idx] = calib.predict_proba(X_test)[:, 1]
        
    pred_file = "predictions_final_A.csv"
    with open(pred_file, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for i, k in enumerate(keys):
            if labels[k][2] == "english":
                w.writerow([k[0], k[1], final_preds[i]])
                
    subprocess.run(["python", "score.py", "--data_dir", "../eot_data/english", "--pred", pred_file])

if __name__ == "__main__":
    main()
