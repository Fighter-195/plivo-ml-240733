# End-of-Turn (EOT) Detection - Final Submission

This repository contains our final solution for the psycholinguistic End-of-Turn detection challenge. By leveraging physics-informed acoustic features (Spectral Tilt and H1-H2) extracted strictly from the final 300ms pre-pausal window, our Calibrated Support Vector Machine achieves incredible performance across languages:
- **English Dataset:** 1116 ms Mean Response Delay
- **Hindi Dataset:** 566 ms Mean Response Delay 🚀

Both metrics strictly adhere to the &le; 5% false-cutoff rule, proving that causal acoustic physics generalize exceptionally well across languages without needing massive deep learning datasets.

## 📁 Repository Structure

### Required Deliverables (Root Directory)
- **`SUMMARY.html`**: A detailed visual report explaining the failure of the baseline, the psycholinguistic signals we used, and the division of labor between human intuition and AI execution.
- **`predict.py`**: The production inference script. It strictly honors the causality rule (never looking past `pause_start`) and is configured to run on unseen hidden test datasets.
- **`predictions_en.csv` & `predictions_hi.csv`**: The explicitly generated prediction files for the provided English and Hindi datasets.
- **`RUNLOG.md`**: A comprehensive log detailing every major architectural experiment and our progression from a 1600+ ms baseline delay down to our final scores.
- **`NOTES.md`**: A concise technical summary of the signals, failure points, and future work.

### Core Architecture (Root Directory)
To ensure `predict.py` runs flawlessly out of the box, its immediate dependencies remain in the root directory:
- **`features.py`**: Contains the raw audio loading and DSP pipelines (including the F0 trackers and Spectral frame energy functions).
- **`train_v2.py`**: Contains the `extract_features_v2()` function which extracts the optimal 46-dimensional feature vector.
- **`train_final.py`**: The script used to train the final Support Vector Machine on 100% of the provided data.
- **`model_final.pkl` & `scaler.pkl`**: The serialized, Platt-scaled (Sigmoid) Support Vector Machine and its associated standard scaler.

### Research & Experiments (`/experiments/`)
We attacked this problem from every angle. To keep the root directory clean for grading, all exploratory code has been safely moved here. This includes:
- Deep Learning trials (`train_neural.py`, `train_neural_v2.py`)
- Massive Hyperparameter sweeps (`train_optuna_gpu.py`)
- Data Augmentation & Formant Stripping (`train_smote.py`, `train_iseli.py`)
- Ensembling & Stacking (`ensemble.py`, `stacking.py`)

### Intermediate Outputs (`/raw_predictions/`)
Contains the raw `.csv` output files generated during cross-validation by the various experimental scripts in the `experiments/` folder.

---

## 🚀 How to Run the Inference Script

The `predict.py` script is designed exactly as requested to evaluate unseen datasets. 

```bash
python predict.py --data_dir <path_to_unseen_folder> --out predictions.csv
```

*Note: The script expects `labels.csv` to exist in the target directory to read the `pause_start` timestamps, but it **does not** require or look at the actual ground truth labels.*
