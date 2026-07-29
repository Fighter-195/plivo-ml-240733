import csv
import subprocess
import json

def score_ensemble():
    # Load ensemble predictions
    preds = {}
    with open('predictions_ensemble.csv') as f:
        reader = csv.DictReader(f)
        for r in reader:
            preds[(r['turn_id'], r['pause_index'])] = r['p_eot']
    
    # We only want to score the English dataset for comparison
    # Read the English labels to know which keys to keep
    en_keys = set()
    with open('../eot_data/english/labels.csv') as f:
        reader = csv.DictReader(f)
        for r in reader:
            en_keys.add((r['turn_id'], r['pause_index']))
            
    # Write english-only predictions
    with open('predictions_ensemble_en.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['turn_id', 'pause_index', 'p_eot'])
        for k, p in preds.items():
            if k in en_keys:
                writer.writerow([k[0], k[1], p])
                
    # Run scorer
    print("Running score.py on ensemble...")
    result = subprocess.run(['python', 'score.py', '--preds', 'predictions_ensemble_en.csv', '--labels', '../eot_data/english/labels.csv'], capture_output=True, text=True)
    print(result.stdout)

if __name__ == "__main__":
    score_ensemble()
