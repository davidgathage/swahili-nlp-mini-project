"""Independently reproduce the checked-in splits and verify leakage/labels."""
import json
from collections import Counter
from pathlib import Path
from .data import load_split, check_disjoint, file_hash
from .prepare_data import reproduce


def main():
    root = Path(__file__).resolve().parents[1]
    stored = {n: load_split(root/f'data/processed/{n}.csv')
              for n in ['train','validation','test']}
    check_disjoint(stored)
    # Reproduce the old notebook literally, including its first-label choice,
    # so an audit can distinguish a faithful reproduction from a sound policy.
    expected, report = reproduce(root, conflict_policy='first')
    report['splits'] = {}
    for name, rows in stored.items():
        original = [(r['text'],r['label'],int(r['label_id'])) for r in rows]
        regenerated = list(expected[name].itertuples(index=False, name=None))
        if original != regenerated:
            raise ValueError(f'{name}: stored split differs from reproduced output')
        report['splits'][name] = {
            'rows': len(rows), 'label_counts': dict(Counter(r['label'] for r in rows)),
            'sha256': file_hash(root/f'data/processed/{name}.csv'),
            'reproduced_exact_order_and_values': True,
        }
    report['exact_text_cross_split_overlap'] = 0
    report['limitations'] = ['Exact cleaned-text overlap only; near duplicates were not assessed.',
                             'No tokenizer or neural model is run by this audit.']
    report['original_quality_finding'] = 'One cleaned article has conflicting raw labels; the legacy pipeline retained its first label.'
    reviewed_dir = root/'data/processed_reviewed'
    if reviewed_dir.exists():
        corrected, corrected_report = reproduce(root, conflict_policy='drop')
        corrected_stored = {n:load_split(reviewed_dir/f'{n}.csv') for n in stored}
        check_disjoint(corrected_stored)
        for name, rows in corrected_stored.items():
            values = [(r['text'],r['label'],int(r['label_id'])) for r in rows]
            if values != list(corrected[name].itertuples(index=False,name=None)):
                raise ValueError(f'{name}: reviewed split not reproducible')
        report['reviewed_preparation'] = corrected_report
        report['reviewed_splits'] = {n:{'rows':len(rows),
            'label_counts':dict(Counter(r['label'] for r in rows)),
            'sha256':file_hash(reviewed_dir/f'{n}.csv')} for n,rows in corrected_stored.items()}
        report['status'] = 'passed_with_documented_correction'
    else:
        report['status'] = 'original_reproduced_but_label_conflict_requires_correction'
    out = root/'results/data_audit.json'
    out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
