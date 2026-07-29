import os
import csv
import numpy as np
import warnings
import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    GradientBoostingClassifier,
    VotingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, accuracy_score

# Suppress librosa warnings
warnings.filterwarnings('ignore', category=UserWarning)

from train_v2 import extract_features_v2
from features import load_wav

def main():
    data_dirs = ["../eot_data/english", "../eot_data/hindi"]
    
    X, y, groups, keys = [], [], [], []
    cache = {}
    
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
            features = extract_features_v2(x, sr, float(r["pause_start"]))
            X.append(features)
            y.append(1 if r["label"] == "eot" else 0)
            turn_id = f"{os.path.basename(d)}_{r['turn_id']}"
            groups.append(turn_id)
            keys.append((r["turn_id"], r["pause_index"]))
            
    X = np.array(X)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.array(y)
    groups = np.array(groups)
    
    print(f"Loaded {len(X)} samples.")
    
    gkf = GroupKFold(n_splits=5)
    
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=500, class_weight='balanced', random_state=42),
        "Extra Trees": ExtraTreesClassifier(n_estimators=500, class_weight='balanced', random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05, max_depth=4, min_samples_leaf=10, l2_regularization=1.0, class_weight='balanced', random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42)
    }
    
    voting_clf = VotingClassifier(
        estimators=[(name, clf) for name, clf in models.items()],
        voting='soft'
    )
    models["Voting Ensemble"] = voting_clf
    
    models["Logistic Regression"] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42))
    models["SVC"] = make_pipeline(StandardScaler(), SVC(probability=True, class_weight='balanced', kernel='rbf', random_state=42))
    
    best_model_name = None
    best_mean_auc = -1
    best_cv_preds = None
    
    results = []
    
    for name, clf in models.items():
        cv_preds = np.zeros(len(y))
        aucs = []
        accs = []
        
        for train_idx, test_idx in gkf.split(X, y, groups):
            X_train, y_train = X[train_idx], y[train_idx]
            X_test, y_test = X[test_idx], y[test_idx]
            
            clf.fit(X_train, y_train)
            probs = clf.predict_proba(X_test)[:, 1]
            preds = clf.predict(X_test)
            
            cv_preds[test_idx] = probs
            
            auc = roc_auc_score(y_test, probs)
            acc = accuracy_score(y_test, preds)
            
            aucs.append(auc)
            accs.append(acc)
            
        mean_auc = np.mean(aucs)
        std_auc = np.std(aucs)
        mean_acc = np.mean(accs)
        
        print(f"Model: {name}")
        print(f"  Per-fold AUC: {[round(a, 4) for a in aucs]}")
        print(f"  Mean AUC ± std: {mean_auc:.4f} ± {std_auc:.4f}")
        print(f"  Mean Accuracy: {mean_acc:.4f}\n")
        
        results.append({
            "Model": name,
            "Mean AUC": mean_auc,
            "Std AUC": std_auc,
            "Mean Acc": mean_acc
        })
        
        if mean_auc > best_mean_auc:
            best_mean_auc = mean_auc
            best_model_name = name
            best_cv_preds = cv_preds
            
    print(f"Best model was {best_model_name} with Mean AUC: {best_mean_auc:.4f}")
    
    with open("predictions_zoo.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), p in zip(keys, best_cv_preds):
            w.writerow([tid, pi, f"{p:.4f}"])
            
    print("Saved predictions to predictions_zoo.csv")
    
    print("\nSummary Table:")
    summary_df = pd.DataFrame(results).sort_values(by="Mean AUC", ascending=False)
    print(summary_df.to_string(index=False))

    # Feature importances from the best tree model
    tree_models = {
        name: clf for name, clf in models.items() 
        if hasattr(clf, "feature_importances_") and name in ["Random Forest", "Extra Trees", "Gradient Boosting"]
    }
    
    if tree_models:
        best_tree_name = max(tree_models.keys(), key=lambda n: next(r["Mean AUC"] for r in results if r["Model"] == n))
        print(f"\nFeature Importances from Best Tree Model ({best_tree_name}):")
        best_tree = tree_models[best_tree_name]
        # Train on full data for feature importance
        best_tree.fit(X, y)
        importances = best_tree.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        # 46 features expected
        feature_names = [f"Feature {i}" for i in range(46)]
        
        print("Top 15 Features:")
        for i in range(15):
            idx = indices[i]
            print(f"{i+1}. {feature_names[idx]} (Score: {importances[idx]:.4f})")

if __name__ == "__main__":
    main()
