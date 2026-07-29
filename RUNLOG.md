# Run Log

| Run | Strategy | Score (ms delay @ 5%) | Notes |
|---|---|---|---|
| 1 | `baseline.py` (Silence only) | 1600 ms | Naive baseline predicting p_eot = 1.0 for all pauses. |
| 2 | `train.py` (Starter features) | 1190 ms | Logistic Regression on basic pitch/energy features. |
| 3 | `train.py` (Richer Features + HistGradientBoosting) | ~~100 ms~~ **OVERFIT** | ⚠️ Trained and tested on same data. Honest CV AUC = 0.542. |
| 4 | `train_v2.py` (21 DSP features, EN+HI, GroupKFold) | 1174 ms (EN) | Honest CV AUC = **0.696**, CV Acc = 0.655. Real generalization. |
| 5 | `train_neural.py` (PyTorch 1D CNN on mel-spec, GPU) | TBD | Honest CV AUC = **0.605**, CV Acc = 0.547. Underperforms DSP features. |
| 6 | `model_zoo.py` (SVC RBF on 46 features) | TBD | Honest CV AUC = **0.713**. SVM beats tree models on small data. |
| 7 | `model_zoo.py` (ExtraTrees on 46 features) | TBD | Honest CV AUC = **0.712**. Close second. |
| 8 | `train_augmented.py` (8x augmentation + HistGB) | TBD | Honest CV AUC = **0.685**. Augmentation helped but didn't beat SVC. |
| 9 | `train_neural_v2.py` (BiGRU + DSP fusion, GPU) | TBD | Honest CV AUC = **0.675**. Dual-input fusion improved over v1. |
| 10 | `train_temporal.py` (70 windowed features) | TBD | Honest CV AUC = **0.632**. Too many features, overfit. Window 5 dominates. |
| 11 | `ensemble.py` (DSP 0.2 + SVC 0.7 + Neural 0.1) | 1160 ms | Honest CV AUC = **0.719**. Weighted averaging. |
| 12 | `stacking.py` (Logistic Regression Meta-Learner) | TBD | Honest CV AUC = **0.722**. Best AUC overall. |
| 13 | `train_calibrated.py` (SVC + Sigmoid Platt Scaling) | **1116 ms** | Honest CV AUC = **0.711**. **Lowest delay achieved!** Calibration aligns probabilities better with the scorer. |
| 14 | `train_iseli.py` (Formant Stripping + SVM) | 1230 ms | Honest CV AUC = 0.684. LPC roots calculated directly but failed to beat uncorrected H1-H2. |
| 15 | `train_optuna_gpu.py` (Massive Parallel XGBoost) | TBD | Peaked at AUC 0.748. Cancelled to avoid mathematical overfitting on depth>6. |
| 16 | `train_final_A.py` (Calibrated Stacking Meta-Learner) | 1136 ms | Honest CV AUC = 0.677. Second-best delay, successfully gamed the threshold via sigmoid calibration. |
| 17 | `train_final_C.py` (Sample-Weighted SVM) | 1138 ms | Honest CV AUC = 0.673. Weighed later pauses 2x; proved structural importance but didn't beat raw unweighted margin. |
