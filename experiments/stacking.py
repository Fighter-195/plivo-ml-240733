import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

def main():
    # 1. Load predictions
    files = {
        'cv': 'predictions_cv.csv',
        'zoo': 'predictions_zoo.csv',
        'neural': 'predictions_neural_v2.csv',
        'v3': 'predictions_v3.csv'
    }

    preds = {}
    for name, f in files.items():
        try:
            df = pd.read_csv(f)
            df['turn_id'] = df['turn_id'].astype(str)
            df['pause_index'] = df['pause_index'].astype(int)
            df = df.rename(columns={'p_eot': name})
            df = df.set_index(['turn_id', 'pause_index'])
            preds[name] = df[[name]]
        except Exception as e:
            print(f"Error loading {f}: {e}")
            return

    # 2. Merge predictions (inner join to keep only common keys)
    meta_X = preds['cv'].join(preds['zoo'], how='inner').join(preds['neural'], how='inner').join(preds['v3'], how='inner')
    print(f"Number of common prediction rows: {len(meta_X)}")

    # Load labels
    try:
        labels_en = pd.read_csv('../eot_data/english/labels.csv')
        labels_hi = pd.read_csv('../eot_data/hindi/labels.csv')
        labels = pd.concat([labels_en, labels_hi], ignore_index=True)
    except Exception as e:
        print(f"Error loading labels: {e}")
        return
        
    labels['turn_id'] = labels['turn_id'].astype(str)
    labels['pause_index'] = labels['pause_index'].astype(int)
    labels['target'] = (labels['label'] == 'eot').astype(int)
    labels = labels.set_index(['turn_id', 'pause_index'])

    # Join labels with meta_X
    meta = meta_X.join(labels[['target']], how='inner')
    meta = meta.reset_index()
    print(f"Number of rows after joining with labels: {len(meta)}")

    if len(meta) == 0:
        print("No matching rows between predictions and labels.")
        return

    X = meta[list(files.keys())].values
    y = meta['target'].values
    groups = meta['turn_id'].values

    # 5. Train meta-learners
    models = {
        'LogisticRegression': LogisticRegression(class_weight='balanced', random_state=42),
        'HistGradientBoosting': HistGradientBoostingClassifier(max_iter=100, class_weight='balanced', random_state=42),
        'SVC': make_pipeline(StandardScaler(), SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=42))
    }

    results = {name: np.zeros(len(y)) for name in models.keys()}
    aucs = {name: [] for name in models.keys()}

    gkf = GroupKFold(n_splits=5)

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]
        
        for name, model in models.items():
            model.fit(X_train, y_train)
            preds_val = model.predict_proba(X_val)[:, 1]
            results[name][val_idx] = preds_val
            auc = roc_auc_score(y_val, preds_val)
            aucs[name].append(auc)

    best_auc = 0
    best_model_name = None

    print("\n=== Stacking Meta-Learners CV Results ===")
    for name in models.keys():
        print(f"Model: {name}")
        print(f"  Per-fold AUC: {[f'{a:.4f}' for a in aucs[name]]}")
        overall_auc = roc_auc_score(y, results[name])
        print(f"  Overall CV AUC: {overall_auc:.4f}\n")
        if overall_auc > best_auc:
            best_auc = overall_auc
            best_model_name = name

    # Save best predictions
    best_preds = results[best_model_name]
    out_df = meta[['turn_id', 'pause_index']].copy()
    out_df['p_eot'] = best_preds
    out_df.to_csv('predictions_stacking.csv', index=False)
    print(f"Saved best predictions ({best_model_name}) to predictions_stacking.csv")

if __name__ == "__main__":
    main()
