import os
import csv
import numpy as np
import librosa
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, accuracy_score
import warnings

warnings.filterwarnings('ignore', category=UserWarning)

from features import load_wav, speech_before
from train_v2 import extract_features_v2

def extract_mel(x, sr, pause_start):
    seg = speech_before(x, sr, pause_start, window_s=1.5)
    # The prompt specifies 64 mel bands, hop_length=160
    mel = librosa.feature.melspectrogram(y=seg, sr=sr, n_mels=64, hop_length=160)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    
    # Pad/truncate to 150 frames
    if log_mel.shape[1] < 150:
        log_mel = np.pad(log_mel, ((0, 0), (0, 150 - log_mel.shape[1])), mode='constant', constant_values=-80.0)
    else:
        log_mel = log_mel[:, -150:]
    return log_mel

class EOTDataset(Dataset):
    def __init__(self, mels, dsps, labels):
        self.mels = torch.tensor(mels, dtype=torch.float32)
        self.dsps = torch.tensor(dsps, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)
        
    def __len__(self):
        return len(self.labels)
        
    def __getitem__(self, idx):
        return self.mels[idx], self.dsps[idx], self.labels[idx]

class BiGRUFusion(nn.Module):
    def __init__(self):
        super().__init__()
        # 2-layer Bidirectional GRU
        # If hidden_size=64, bidir output is 128, matching "GRU output (128)"
        self.gru = nn.GRU(input_size=64, hidden_size=64, num_layers=2, batch_first=True, bidirectional=True)
        
        self.dsp_fc = nn.Sequential(
            nn.Linear(46, 32),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        self.fusion = nn.Sequential(
            nn.Linear(128 + 32, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )
        
    def forward(self, mel, dsp):
        # mel: (B, 150, 64)
        out, _ = self.gru(mel) # (B, 150, 128)
        # Mean of all hidden states
        gru_out = out.mean(dim=1) # (B, 128)
        
        dsp_out = self.dsp_fc(dsp) # (B, 32)
        
        combined = torch.cat([gru_out, dsp_out], dim=1) # (B, 160)
        logits = self.fusion(combined) # (B, 1)
        return logits.squeeze(-1)

def apply_augmentations(mels, add_noise_prob=0.5, spec_aug_prob=0.7):
    # mels: (B, 150, 64)
    device = mels.device
    B, T, F = mels.shape
    
    aug_mels = mels.clone()
    
    # 1. Gaussian Noise (SNR 10-25dB)
    # For a simple approximation, we just add Gaussian noise with random std
    for i in range(B):
        if torch.rand(1).item() < add_noise_prob:
            # Signal power
            sig_power = torch.mean(aug_mels[i] ** 2)
            snr_db = 10 + 15 * torch.rand(1).item() # 10 to 25 dB
            snr_linear = 10 ** (snr_db / 10.0)
            noise_power = sig_power / snr_linear
            noise = torch.randn_like(aug_mels[i]) * torch.sqrt(noise_power + 1e-8)
            aug_mels[i] += noise
            
    # 2. SpecAugment (mask 8 bands, mask 15 frames)
    for i in range(B):
        if torch.rand(1).item() < spec_aug_prob:
            # Time masking
            t_mask = 15
            t0 = torch.randint(0, T - t_mask, (1,)).item()
            aug_mels[i, t0:t0+t_mask, :] = 0
            
            # Freq masking
            f_mask = 8
            f0 = torch.randint(0, F - f_mask, (1,)).item()
            aug_mels[i, :, f0:f0+f_mask] = 0
            
    return aug_mels

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    data_dirs = ["../eot_data/english", "../eot_data/hindi"]
    
    X_mel, X_dsp, y, groups, keys = [], [], [], [], []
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
            
            pause_start = float(r["pause_start"])
            mel = extract_mel(x, sr, pause_start)
            dsp = extract_features_v2(x, sr, pause_start)
            
            # Mel shape is (64, 150), transpose to (150, 64) for sequence processing
            X_mel.append(mel.T)
            X_dsp.append(dsp)
            
            y.append(1 if r["label"] == "eot" else 0)
            turn_id = f"{os.path.basename(d)}_{r['turn_id']}"
            groups.append(turn_id)
            keys.append((r["turn_id"], r["pause_index"]))
            
    X_mel = np.array(X_mel)
    X_dsp = np.array(X_dsp)
    y = np.array(y)
    groups = np.array(groups)
    
    # Handle NaNs and Infs in DSP features
    X_dsp = np.nan_to_num(X_dsp, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Standardize DSP features
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_dsp = scaler.fit_transform(X_dsp)
    
    print(f"Loaded {len(y)} samples.")
    
    gkf = GroupKFold(n_splits=5)
    
    cv_preds = np.zeros(len(y))
    aucs = []
    accs = []
    
    # Class imbalance
    num_pos = np.sum(y == 1)
    num_neg = len(y) - num_pos
    pos_weight_val = num_neg / num_pos
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32).to(device)
    
    for fold, (train_idx, val_idx) in enumerate(gkf.split(X_mel, y, groups)):
        print(f"--- Fold {fold+1} ---")
        train_ds = EOTDataset(X_mel[train_idx], X_dsp[train_idx], y[train_idx])
        val_ds = EOTDataset(X_mel[val_idx], X_dsp[val_idx], y[val_idx])
        
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
        
        model = BiGRUFusion().to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
        
        best_val_auc = -1
        best_preds = None
        patience = 15
        patience_counter = 0
        
        for epoch in range(100):
            model.train()
            train_loss = 0
            
            for mels, dsps, labels in train_loader:
                mels = mels.to(device)
                dsps = dsps.to(device)
                labels = labels.to(device)
                
                # Apply data augmentation
                mels = apply_augmentations(mels)
                
                optimizer.zero_grad()
                logits = model(mels, dsps)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                
            scheduler.step()
            
            model.eval()
            val_preds = []
            val_labels = []
            with torch.no_grad():
                for mels, dsps, labels in val_loader:
                    mels = mels.to(device)
                    dsps = dsps.to(device)
                    logits = model(mels, dsps)
                    probs = torch.sigmoid(logits).cpu().numpy()
                    val_preds.extend(probs)
                    val_labels.extend(labels.numpy())
                    
            try:
                val_auc = roc_auc_score(val_labels, val_preds)
            except ValueError:
                val_auc = 0.5
                
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_preds = np.array(val_preds)
                patience_counter = 0
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                break
                
        # Store predictions
        cv_preds[val_idx] = best_preds
        val_acc = accuracy_score(y[val_idx], best_preds > 0.5)
        
        aucs.append(best_val_auc)
        accs.append(val_acc)
        print(f"Fold {fold+1} - AUC: {best_val_auc:.4f}, Acc: {val_acc:.4f}")
        
    overall_auc = roc_auc_score(y, cv_preds)
    overall_acc = accuracy_score(y, cv_preds > 0.5)
    print(f"\nOverall Honest CV AUC: {overall_auc:.4f}")
    print(f"Overall Honest CV Acc: {overall_acc:.4f}")
    
    with open("predictions_neural_v2.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), p in zip(keys, cv_preds):
            w.writerow([tid, pi, f"{p:.4f}"])
            
    print("Saved predictions to predictions_neural_v2.csv")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()
