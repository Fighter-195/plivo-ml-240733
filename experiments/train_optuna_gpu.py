import os
import csv
import numpy as np
import xgboost as xgb
import optuna
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from features import load_wav
from train_master import extract_mega_features

def main():
    print("Loading data for massive GPU/CPU Optuna sweep...")
    data_dirs = ["../eot_data/english", "../eot_data/hindi"]
    
    X, y, groups = [], [], []
    cache = {}
    
    # Load all data
    for d in data_dirs:
        labels_file = os.path.join(d, "labels.csv")
        if not os.path.exists(labels_file):
            continue
        rows = list(csv.DictReader(open(labels_file)))
        for r in rows:
            path = os.path.join(d, r["audio_file"])
            if path not in cache:
                cache[path] = load_wav(path)
            x, sr = cache[path]
            p_start = float(r["pause_start"])
            p_idx = int(r["pause_index"])
            
            features = extract_mega_features(x, sr, p_start, p_idx)
            X.append(features)
            y.append(1 if r["label"] == "eot" else 0)
            
            turn_id = f"{os.path.basename(d)}_{r['turn_id']}"
            groups.append(turn_id)
            
    X = np.array(X)
    y = np.array(y)
    groups = np.array(groups)
    
    def objective(trial):
        param = {
            'tree_method': 'hist',
            'device': 'cuda', # Use GPU
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'booster': trial.suggest_categorical('booster', ['gbtree', 'dart']),
            'lambda': trial.suggest_float('lambda', 1e-8, 10.0, log=True),
            'alpha': trial.suggest_float('alpha', 1e-8, 10.0, log=True),
            'subsample': trial.suggest_float('subsample', 0.2, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.2, 1.0),
            'max_depth': trial.suggest_int('max_depth', 2, 9),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'eta': trial.suggest_float('eta', 1e-3, 0.3, log=True),
            'scale_pos_weight': trial.suggest_float('scale_pos_weight', 0.5, 3.0)
        }
        
        gkf = GroupKFold(n_splits=5)
        aucs = []
        
        for train_idx, test_idx in gkf.split(X, y, groups):
            X_train, y_train = X[train_idx], y[train_idx]
            X_test, y_test = X[test_idx], y[test_idx]
            
            dtrain = xgb.DMatrix(X_train, label=y_train)
            dtest = xgb.DMatrix(X_test, label=y_test)
            
            bst = xgb.train(param, dtrain, num_boost_round=100, evals=[(dtest, 'test')], early_stopping_rounds=10, verbose_eval=False)
            preds = bst.predict(dtest, iteration_range=(0, bst.best_iteration + 1))
            aucs.append(roc_auc_score(y_test, preds))
            
        return np.mean(aucs)

    # Use Optuna to run 500 trials utilizing multi-threading
    study = optuna.create_study(direction='maximize')
    print("Starting hyperparameter sweep using GPU...")
    study.optimize(objective, n_trials=500, n_jobs=-1)  # n_jobs=-1 uses all CPU cores
    
    print('Number of finished trials:', len(study.trials))
    print('Best trial:', study.best_trial.params)

if __name__ == "__main__":
    main()
