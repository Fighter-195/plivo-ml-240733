import csv
import numpy as np

def main():
    # Load labels
    labels = {}
    with open('../eot_data/english/labels.csv') as f:
        for r in csv.DictReader(f):
            labels[(r['turn_id'], r['pause_index'])] = {
                'audio': r['audio_file'],
                'start': float(r['pause_start']),
                'end': float(r['pause_end']),
                'label': r['label']
            }
            
    # Load predictions from our new model
    preds = {}
    with open('../predictions_english.csv') as f:
        for r in csv.DictReader(f):
            preds[(r['turn_id'], r['pause_index'])] = float(r['p_eot'])
            
    correct_eot = []
    correct_hold = []
    
    for k, p_eot in preds.items():
        if k not in labels: continue
        L = labels[k]
        
        if L['label'] == 'eot' and p_eot > 0.5:
            correct_eot.append({
                'audio': L['audio'],
                'start': L['start'],
                'p_eot': p_eot
            })
        elif L['label'] == 'hold' and p_eot < 0.5:
            correct_hold.append({
                'audio': L['audio'],
                'start': L['start'],
                'p_eot': p_eot
            })
            
    # Sort to get the most confident ones
    correct_eot.sort(key=lambda x: x['p_eot'], reverse=True)
    correct_hold.sort(key=lambda x: x['p_eot']) # lowest p_eot for hold is best
    
    print("--- 5 Most Confident TRUE POSITIVES (Correctly identified EOT) ---")
    print("These are pauses where the user finished speaking, and the AI correctly responded instantly.")
    for e in correct_eot[:5]:
        print(f"File: {e['audio']}, Pause at {e['start']}s | Predicted p_eot: {e['p_eot']:.3f} (True: eot)")
        
    print("\n--- 5 Most Confident TRUE NEGATIVES (Correctly identified HOLD) ---")
    print("These are pauses where the user was dragging/thinking, and the AI correctly stayed silent.")
    for e in correct_hold[:5]:
        print(f"File: {e['audio']}, Pause at {e['start']}s | Predicted p_eot: {e['p_eot']:.3f} (True: hold)")
        
if __name__ == '__main__':
    main()
