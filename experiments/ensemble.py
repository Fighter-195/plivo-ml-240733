"""Ensemble: combine predictions from multiple diverse models."""
import csv
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score

def load_predictions(path):
    preds = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            preds[(r['turn_id'], r['pause_index'])] = float(r['p_eot'])
    return preds

def load_labels(path):
    labels = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            labels[(r['turn_id'], r['pause_index'])] = 1 if r['label'] == 'eot' else 0
    return labels

def main():
    # Load all CV prediction files
    pred_files = {
        'DSP (HistGB)': 'predictions_cv.csv',
        'Model Zoo (SVC)': 'predictions_zoo.csv',
        'Neural V2 (BiGRU)': 'predictions_neural_v2.csv',
        'Temporal': 'predictions_temporal.csv',
    }
    
    all_preds = {}
    for name, path in pred_files.items():
        try:
            all_preds[name] = load_predictions(path)
            print(f"Loaded {name}: {len(all_preds[name])} predictions")
        except FileNotFoundError:
            print(f"Skipping {name}: file not found")
    
    # Load labels from both datasets
    labels = {}
    for lang in ['english', 'hindi']:
        labels.update(load_labels(f'../eot_data/{lang}/labels.csv'))
    
    # Get common keys across all prediction files
    common_keys = set.intersection(*[set(p.keys()) for p in all_preds.values()])
    common_keys = sorted(common_keys)
    print(f"\nCommon keys across all models: {len(common_keys)}")
    
    y_true = np.array([labels[k] for k in common_keys])
    
    # Individual model performance
    print("\n=== Individual Model Performance ===")
    for name, preds in all_preds.items():
        p = np.array([preds[k] for k in common_keys])
        auc = roc_auc_score(y_true, p)
        acc = accuracy_score(y_true, (p >= 0.5).astype(int))
        print(f"  {name:30s}: AUC={auc:.4f}, Acc={acc:.4f}")
    
    # Try many ensemble combinations
    print("\n=== Ensemble Combinations ===")
    model_names = list(all_preds.keys())
    model_arrays = {name: np.array([all_preds[name][k] for k in common_keys]) for name in model_names}
    
    # Pairwise ensembles
    for i in range(len(model_names)):
        for j in range(i+1, len(model_names)):
            n1, n2 = model_names[i], model_names[j]
            for w in [0.3, 0.4, 0.5, 0.6, 0.7]:
                p_ens = w * model_arrays[n1] + (1-w) * model_arrays[n2]
                auc = roc_auc_score(y_true, p_ens)
                if auc > 0.71:
                    print(f"  {n1}({w:.1f}) + {n2}({1-w:.1f}): AUC={auc:.4f}")
    
    # Triple ensembles (top 3 models)
    top3 = ['DSP (HistGB)', 'Model Zoo (SVC)', 'Neural V2 (BiGRU)']
    if all(t in model_arrays for t in top3):
        for w1 in [0.2, 0.3, 0.4, 0.5]:
            for w2 in [0.2, 0.3, 0.4]:
                w3 = 1.0 - w1 - w2
                if w3 < 0.1: continue
                p_ens = w1*model_arrays[top3[0]] + w2*model_arrays[top3[1]] + w3*model_arrays[top3[2]]
                auc = roc_auc_score(y_true, p_ens)
                if auc > 0.71:
                    print(f"  DSP({w1:.1f})+SVC({w2:.1f})+Neural({w3:.1f}): AUC={auc:.4f}")
    
    # All 4 models equal weight
    p_all = np.mean([model_arrays[n] for n in model_names], axis=0)
    auc_all = roc_auc_score(y_true, p_all)
    print(f"\n  Equal-weight all 4: AUC={auc_all:.4f}")
    
    # Find best overall combination by grid search
    print("\n=== Best Ensemble (Grid Search) ===")
    best_auc = 0
    best_combo = None
    
    if len(model_names) >= 3:
        top = ['DSP (HistGB)', 'Model Zoo (SVC)', 'Neural V2 (BiGRU)']
        if all(t in model_arrays for t in top):
            for w1 in np.arange(0.1, 0.8, 0.05):
                for w2 in np.arange(0.1, 0.8, 0.05):
                    w3 = 1.0 - w1 - w2
                    if w3 < 0.05: continue
                    p = w1*model_arrays[top[0]] + w2*model_arrays[top[1]] + w3*model_arrays[top[2]]
                    auc = roc_auc_score(y_true, p)
                    if auc > best_auc:
                        best_auc = auc
                        best_combo = (w1, w2, w3)
    
    if best_combo:
        print(f"  Best: DSP({best_combo[0]:.2f}) + SVC({best_combo[1]:.2f}) + Neural({best_combo[2]:.2f})")
        print(f"  AUC: {best_auc:.4f}")
        
        # Save best ensemble predictions
        p_best = best_combo[0]*model_arrays[top[0]] + best_combo[1]*model_arrays[top[1]] + best_combo[2]*model_arrays[top[2]]
        with open('predictions_ensemble.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['turn_id', 'pause_index', 'p_eot'])
            for k, p in zip(common_keys, p_best):
                w.writerow([k[0], k[1], f'{p:.4f}'])
        print(f"  Saved to predictions_ensemble.csv")

if __name__ == '__main__':
    main()
