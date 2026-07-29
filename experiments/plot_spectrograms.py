import os
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
import sys
import librosa
import librosa.display

sys.path.append(os.path.abspath('c:/Users/aweso/Documents/plivo/eot_handout/eot_handout/starter'))
from features import load_wav, speech_before

def plot_spectrogram(wav_path, pause_start, label, out_path):
    x, sr = load_wav(wav_path)
    seg = speech_before(x, sr, pause_start, window_s=1.5)
    
    if len(seg) < sr // 10:
        return
        
    # Compute Mel spectrogram
    S = librosa.feature.melspectrogram(y=seg, sr=sr, n_mels=128, fmax=8000)
    S_dB = librosa.power_to_db(S, ref=np.max)
    
    fig, ax = plt.subplots(figsize=(8, 4))
    img = librosa.display.specshow(S_dB, x_axis='time', y_axis='mel', sr=sr, fmax=8000, ax=ax)
    fig.colorbar(img, ax=ax, format='%+2.0f dB')
    
    plt.title(f"Spectrogram: {os.path.basename(wav_path)} @ {pause_start}s\nTrue Label: {label}")
    fig.tight_layout()  
    plt.savefig(out_path)
    plt.close()

def main():
    art_dir = 'C:/Users/aweso/.gemini/antigravity/brain/fa0e5a68-9390-4448-a1e5-03dc1f5f933c'
    base_dir = 'c:/Users/aweso/Documents/plivo/eot_handout/eot_handout/eot_data/english/audio'
    
    cases = [
        ('en__090.wav', 16.4, 'HOLD (User drags/pauses)'),
        ('en__064.wav', 2.8, 'HOLD (User drags/pauses)'),
        ('en__029.wav', 14.8, 'EOT (User finished)'),
        ('en__018.wav', 11.0, 'EOT (User finished)')
    ]
    
    for wav, pause, label in cases:
        in_p = os.path.join(base_dir, wav)
        out_p = os.path.join(art_dir, f"spec_{wav.replace('.wav', '')}_{pause}.png")
        plot_spectrogram(in_p, pause, label, out_p)
        print(f"Saved {out_p}")

if __name__ == '__main__':
    main()
