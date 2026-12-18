"""Validation-only majority baseline; not a fine-tuned model result."""
import json
from collections import Counter
from pathlib import Path
from .data import load_split, file_hash
from .metrics import classification_metrics


def main():
    root=Path(__file__).resolve().parents[1]
    data=root/'data/processed_reviewed'
    train=load_split(data/'train.csv');validation=load_split(data/'validation.csv')
    majority=Counter(int(r['label_id']) for r in train).most_common(1)[0][0]
    report=classification_metrics([int(r['label_id']) for r in validation],[majority]*len(validation))
    report.update({'split':'validation','baseline':'training-set majority class',
        'majority_id':majority,'is_fine_tuned_model':False,
        'validation_sha256':file_hash(data/'validation.csv')})
    (root/'results/majority_baseline_validation.json').write_text(json.dumps(report,indent=2))
    print('Validation majority baseline:',report['accuracy'],report['macro_f1'])


if __name__=='__main__':
    main()
