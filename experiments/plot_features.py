import os
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
import sys

# Import starter features to use their extraction
sys.path.append(os.path.abspath('c:/Users/aweso/Documents/plivo/eot_handout/eot_handout/starter'))
from features import load_wav, speech_before, frame_energy_db, f0_contour, FRAME_MS, HOP_MS

def plot_pause(wav_path, pause_start, label, out_path):
    x, sr = load_wav(wav_path)
    seg = speech_before(x, sr, pause_start, window_s=1.5)
    
    if len(seg) < sr // 10:
        return
        
    e = frame_energy_db(seg, sr)
    f0 = f0_contour(seg, sr)
    
    time_axis_e = np.arange(len(e)) * (HOP_MS / 1000.0)
    time_axis_f0 = np.arange(len(f0)) * (HOP_MS / 1000.0)
    
    fig, ax1 = plt.subplots(figsize=(8, 4))
    
    color = 'tab:blue'
    ax1.set_xlabel('Time before pause (seconds)')
    ax1.set_ylabel('Energy (dB)', color=color)
    ax1.plot(time_axis_e, e, color=color, linewidth=2)
    ax1.tick_params(axis='y', labelcolor=color)
    
    ax2 = ax1.twinx()  
    color = 'tab:red'
    ax2.set_ylabel('F0 (Hz) [0 = unvoiced]', color=color)  
    ax2.plot(time_axis_f0, f0, color=color, marker='.', linestyle='none')
    ax2.tick_params(axis='y', labelcolor=color)
    
    plt.title(f"{os.path.basename(wav_path)} @ {pause_start}s - True Label: {label}")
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
        out_p = os.path.join(art_dir, f"{wav.replace('.wav', '')}_{pause}.png")
        plot_pause(in_p, pause, label, out_p)
        print(f"Saved {out_p}")

if __name__ == '__main__':
    main()
