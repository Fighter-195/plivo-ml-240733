import os
import sys
import numpy as np
import pandas as pd
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, accuracy_score
import soundfile as sf
import warnings
warnings.filterwarnings('ignore')

from features import load_wav, speech_before

# Paths
DATA_DIRS = ['../eot_data/english', '../eot_data/hindi']
STARTER_DIR = os.path.dirname(os.path.abspath(__file__))

# Hyperparameters
SR = 16000
WINDOW_S = 1.5
N_MELS = 128
HOP_LENGTH = 160
TARGET_FRAMES = 150 # 1.5 seconds / (160/16000) = 150
BATCH_SIZE = 32
EPOCHS = 100
PATIENCE = 15
LR = 1e-3

class PauseDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.FloatTensor(features)
        self.labels = torch.FloatTensor(labels)
        
    def __len__(self):
        return len(self.labels)
        
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

class EOTCNN1D(nn.Module):
    def __init__(self):
        super(EOTCNN1D, self).__init__()
        self.conv1 = nn.Conv1d(128, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.drop1 = nn.Dropout(0.2)
        
        self.conv2 = nn.Conv1d(64, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(32)
        self.drop2 = nn.Dropout(0.2)
        
        self.conv3 = nn.Conv1d(32, 16, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(16)
        
        self.fc = nn.Linear(16, 1)

    def forward(self, x):
        # x shape: (Batch, 128, 150)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool1d(x, 2)
        x = self.drop1(x)
        
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool1d(x, 2)
        x = self.drop2(x)
        
        x = F.relu(self.bn3(self.conv3(x)))
        
        # Global Average Pooling over time dimension
        x = torch.mean(x, dim=2)
        
        # Output shape: (Batch, 1)
        x = self.fc(x)
        return x

def extract_features(df, audio_dir):
    features = []
    labels = []
    
    for i, row in df.iterrows():
        audio_path = os.path.join(audio_dir, row['audio_file'])
        try:
            x, sr = load_wav(audio_path)
            # Ensure 16kHz
            if sr != SR:
                x = librosa.resample(x, orig_sr=sr, target_sr=SR)
                sr = SR
            
            speech = speech_before(x, sr, row['pause_start'], window_s=WINDOW_S)
            
            if len(speech) == 0:
                speech = np.zeros(int(WINDOW_S * SR))
                
            mel = librosa.feature.melspectrogram(y=speech, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH, n_fft=512)
            log_mel = librosa.power_to_db(mel, ref=np.max)
            
            # pad or truncate
            if log_mel.shape[1] < TARGET_FRAMES:
                pad_width = TARGET_FRAMES - log_mel.shape[1]
                log_mel = np.pad(log_mel, ((0, 0), (0, pad_width)), mode='constant')
            else:
                log_mel = log_mel[:, -TARGET_FRAMES:]
                
            features.append(log_mel)
            labels.append(1 if row['label'] == 'eot' else 0)
            
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
            
    return np.array(features), np.array(labels)

def main():
    print("Loading datasets...")
    dfs = []
    all_features = []
    all_labels = []
    
    for data_dir in DATA_DIRS:
        abs_data_dir = os.path.join(STARTER_DIR, data_dir)
        df = pd.read_csv(os.path.join(abs_data_dir, 'labels.csv'))
        df['data_dir'] = abs_data_dir
        dfs.append(df)
        
        print(f"Extracting features from {data_dir}...")
        feats, lbls = extract_features(df, abs_data_dir)
        all_features.append(feats)
        all_labels.append(lbls)
        
    df = pd.concat(dfs, ignore_index=True)
    X = np.concatenate(all_features, axis=0)
    y = np.concatenate(all_labels, axis=0)
    
    print(f"Extracted features shape: {X.shape}, labels shape: {y.shape}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros(len(df))
    
    best_overall_auc = 0
    best_model_state = None
    
    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=df['turn_id'])):
        print(f"--- Fold {fold+1} ---")
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]
        
        train_dataset = PauseDataset(X_train, y_train)
        val_dataset = PauseDataset(X_val, y_val)
        
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
        
        model = EOTCNN1D().to(device)
        
        num_pos = y_train.sum()
        num_neg = len(y_train) - num_pos
        pos_weight = torch.tensor([num_neg / num_pos], dtype=torch.float32).to(device)
        
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
        
        best_val_auc = 0
        best_val_loss = float('inf')
        patience_counter = 0
        best_fold_preds = None
        
        for epoch in range(EPOCHS):
            model.train()
            train_loss = 0
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device).unsqueeze(1)
                
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                
            model.eval()
            val_loss = 0
            val_preds = []
            val_targets = []
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device).unsqueeze(1)
                    outputs = model(batch_x)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
                    
                    preds = torch.sigmoid(outputs).cpu().numpy()
                    val_preds.extend(preds)
                    val_targets.extend(batch_y.cpu().numpy())
                    
            val_loss /= len(val_loader)
            val_preds = np.array(val_preds).flatten()
            val_targets = np.array(val_targets).flatten()
            val_auc = roc_auc_score(val_targets, val_preds)
            val_acc = accuracy_score(val_targets, val_preds > 0.5)
            
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_fold_preds = val_preds
                patience_counter = 0
                if val_auc > best_overall_auc:
                    best_overall_auc = val_auc
                    best_model_state = model.state_dict().copy()
            else:
                patience_counter += 1
                
            if patience_counter >= PATIENCE:
                print(f"Early stopping at epoch {epoch+1}")
                break
                
        print(f"Fold {fold+1} Best Val AUC: {best_val_auc:.4f}, Acc: {accuracy_score(y_val, best_fold_preds > 0.5):.4f}")
        oof_preds[val_idx] = best_fold_preds
        
    overall_auc = roc_auc_score(y, oof_preds)
    overall_acc = accuracy_score(y, oof_preds > 0.5)
    print("=========================")
    print(f"OOF Overall AUC: {overall_auc:.4f}")
    print(f"OOF Overall Accuracy: {overall_acc:.4f}")
    
    df['p_eot'] = oof_preds
    df[['turn_id', 'pause_index', 'p_eot']].to_csv('predictions_neural.csv', index=False)
    
    torch.save(best_model_state, 'model_neural.pt')
    print("Saved best model to model_neural.pt")

if __name__ == "__main__":
    main()
