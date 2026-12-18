"""Verify a downloaded model ZIP without extracting a second large copy."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def stream_hash(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
        digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding='utf-8'))
    expected = summary['test']['model_weights_sha256']
    with zipfile.ZipFile(args.archive) as bundle:
        weights = [n for n in bundle.namelist() if n.endswith('/model.safetensors')]
        if len(weights) != 1:
            raise ValueError('Expected exactly one saved model in the archive')
        prefix = weights[0].rsplit('/', 1)[0] + '/'
        with bundle.open(weights[0]) as stream:
            actual = stream_hash(stream)
        if actual != expected or actual != summary['validation']['model_weights_sha256']:
            raise ValueError('Downloaded weights differ from the evaluated model')
        manifest = json.loads(bundle.read(prefix + 'training_manifest.json'))
        if manifest != summary['manifest'] or manifest.get('diagnostic_only'):
            raise ValueError('Manifest differs from the completed training run')
        config = json.loads(bundle.read(prefix + 'config.json'))
        labels = [config['id2label'][str(i)] for i in range(6)]
        if labels != summary['test']['label_order']:
            raise ValueError('Saved label mapping differs from evaluation')
        for name in bundle.namelist():
            if name == weights[0] or name.endswith('/'):
                continue
            with bundle.open(name) as stream:
                stream_hash(stream)  # Reading to EOF checks each member's ZIP CRC.
        for required in ['tokenizer_config.json', 'tokenizer.json']:
            if prefix + required not in bundle.namelist():
                raise ValueError('Tokenizer file missing: ' + required)
    with args.archive.open('rb') as stream:
        archive_hash = stream_hash(stream)
    result = {
        'status': 'verified', 'archive': args.archive.name,
        'bytes': args.archive.stat().st_size, 'archive_sha256': archive_hash,
        'model_weights_sha256': actual, 'all_zip_member_crcs_checked': True,
        'manifest_and_label_mapping_match': True,
        'storage_note': 'Verified without extracting duplicate model weights.'
    }
    if args.output:
        args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
