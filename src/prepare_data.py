"""Reproduce notebook 01's cleaning and stratified split without a notebook/GPU."""
import argparse
import json
from collections import Counter
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from .preprocess import LABEL2ID, clean_text


def prepare_frame(df, conflict_policy='error'):
    stats = {'input_rows': len(df)}
    df = df.dropna(subset=['text']).copy()
    stats['missing_text_removed'] = stats['input_rows'] - len(df)
    df['text'] = df.text.map(clean_text)
    df['label'] = df.label.str.strip().str.lower()
    before = len(df)
    df = df[df.text.str.split().str.len() >= 10]
    stats['short_text_removed'] = before - len(df)
    groups = df.groupby('text').label.nunique()
    conflicts = set(groups[groups > 1].index)
    stats['conflicting_texts'] = len(conflicts)
    stats['conflicting_rows'] = int(df.text.isin(conflicts).sum())
    stats['conflict_policy'] = conflict_policy
    if conflicts:
        if conflict_policy == 'error':
            raise ValueError('Identical cleaned texts have conflicting labels')
        if conflict_policy == 'drop':
            df = df[~df.text.isin(conflicts)]
        elif conflict_policy != 'first':
            raise ValueError('Unknown conflict policy')
    before = len(df)
    df = df.drop_duplicates(subset='text')
    stats['duplicates_removed_after_cleaning'] = before - len(df)
    df['label_id'] = df.label.map(LABEL2ID)
    if df.label_id.isna().any():
        raise ValueError('Unexpected label')
    stats['output_rows'] = len(df)
    return df[['text', 'label', 'label_id']].reset_index(drop=True), stats


def reproduce(root, conflict_policy='error'):
    train, train_stats = prepare_frame(pd.read_csv(root/'data/raw/train_v0.2.csv'), conflict_policy)
    test, test_stats = prepare_frame(pd.read_csv(root/'data/raw/test_v0.2.csv'), conflict_policy)
    before = len(train)
    train = train[~train.text.isin(set(test.text))].reset_index(drop=True)
    overlap_removed = before - len(train)
    train, val = train_test_split(train, test_size=.10, stratify=train.label, random_state=42)
    return {'train': train, 'validation': val, 'test': test}, {
        'train_preparation': train_stats, 'test_preparation': test_stats,
        'train_test_overlap_removed': overlap_removed, 'seed': 42,
        'validation_fraction': .10,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/processed_reviewed'))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    splits, report = reproduce(root, conflict_policy='drop')
    args.output.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_csv(args.output/f'{name}.csv', index=False)
        print(name, len(frame))
    (args.output/'preparation_report.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
