"""CSV loading and strict checks shared by training and evaluation."""
import csv
import hashlib
from pathlib import Path
from .preprocess import LABELS, LABEL2ID, clean_text


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_split(path):
    with open(path, encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f'Empty split: {path}')
    seen = set()
    for row in rows:
        if row.get('label') not in LABELS:
            raise ValueError(f'Unknown label in {path}')
        if str(LABEL2ID[row['label']]) != row.get('label_id'):
            raise ValueError(f'Incorrect label_id in {path}')
        text = row.get('text', '')
        if not text or text != clean_text(text) or len(text.split()) < 10:
            raise ValueError(f'Unprepared text in {path}')
        if text in seen:
            raise ValueError(f'Duplicate text in {path}')
        seen.add(text)
    return rows


def check_disjoint(splits):
    names = list(splits)
    for i, name in enumerate(names):
        left = {r['text'] for r in splits[name]}
        for other in names[i+1:]:
            overlap = left & {r['text'] for r in splits[other]}
            if overlap:
                raise ValueError(f'{len(overlap)} overlapping texts: {name}/{other}')


def small_balanced(rows, per_class):
    """Deterministic diagnostic subset; never use as a final evaluation sample."""
    if per_class < 1:
        raise ValueError('per_class must be positive')
    result = []
    for label in LABELS:
        chosen = [r for r in rows if r['label'] == label][:per_class]
        if len(chosen) != per_class:
            raise ValueError(f'Not enough rows for {label}')
        result.extend(chosen)
    return result
