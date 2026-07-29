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
            
    # Load predictions from train.py baseline
    preds = {}
    with open('mine.csv') as f:
        for r in csv.DictReader(f):
            preds[(r['turn_id'], r['pause_index'])] = float(r['p_eot'])
            
    # Find errors
    errors = []
    for k, p_eot in preds.items():
        if k not in labels: continue
        L = labels[k]
        true_label = 1 if L['label'] == 'eot' else 0
        error = abs(true_label - p_eot)
        
        errors.append({
            'turn_id': k[0],
            'pause_index': k[1],
            'audio': L['audio'],
            'start': L['start'],
            'label': L['label'],
            'p_eot': p_eot,
            'error': error
        })
        
    errors.sort(key=lambda x: x['error'], reverse=True)
    
    print("Top 5 False Positives (Predicted EOT, but was actually a HOLD):")
    fps = [e for e in errors if e['label'] == 'hold' and e['p_eot'] > 0.5]
    for e in fps[:5]:
        print(f"File: {e['audio']}, Pause at {e['start']}s | p_eot: {e['p_eot']:.3f}")
        
    print("\nTop 5 False Negatives (Predicted HOLD, but was actually an EOT):")
    fns = [e for e in errors if e['label'] == 'eot' and e['p_eot'] < 0.5]
    for e in fns[:5]:
        print(f"File: {e['audio']}, Pause at {e['start']}s | p_eot: {e['p_eot']:.3f}")

if __name__ == '__main__':
    main()
