"""Make an FP16 storage copy and compare CPU inference with the original."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
import torch
from safetensors.torch import load, save_file

ROOT = Path(__file__).resolve().parents[1]
BACKUP = Path('C:/Users/Aicha/Downloads/NLP_Mini_Project_Recreated_Model.zip')
MODEL = ROOT/'models/afroxlmr_fp16'
RESULT = ROOT/'results/fp16_release_checks.json'
ARCHIVE = ROOT.parent/'NLP_Mini_Project_FP16.zip'

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    torch.set_num_threads(4)
    assert digest(BACKUP)=='2be627ada58c5da865c0f344e8092121aac8b8692f692feed85e6988084fd1b9'
    assert not MODEL.exists(), 'Preserve any previous conversion'
    MODEL.mkdir(parents=True)
    with zipfile.ZipFile(BACKUP) as z:
        member=next(n for n in z.namelist() if n.endswith('/model.safetensors'))
        prefix=member.rsplit('/',1)[0]+'/'
        original=load(z.read(member))
        for n in z.namelist():
            if n.startswith(prefix) and '/' not in n[len(prefix):] and n.endswith(('.json','.model','.txt')):
                (MODEL/n[len(prefix):]).write_bytes(z.read(n))
    half={k:v.half() if v.is_floating_point() else v for k,v in original.items()}
    assert all(torch.equal(half[k],v.half()) for k,v in original.items() if v.is_floating_point())
    save_file(half,str(MODEL/'model.safetensors'),metadata={'format':'pt'})
    from safetensors import safe_open
    with safe_open(str(MODEL/'model.safetensors'),framework='pt') as f:
        for k,v in half.items():
            assert torch.equal(f.get_tensor(k),v)
    del half
    print('Converted and checked every saved tensor.',flush=True)
    import sys
    sys.path.insert(0,str(ROOT))
    from src.predict import NewsClassifier
    from src.data import load_split
    from src.metrics import classification_metrics
    rows=load_split(ROOT/'data/processed_reviewed/validation.csv')
    chosen=[]
    for label in range(6):
        chosen.extend([r for r in rows if int(r['label_id'])==label][:5])
    recorded=json.loads((ROOT/'results/colab_verified_recreated_epoch1.json').read_text())
    texts=[r['text'] for r in chosen]+[e['text'] for e in recorded['demo']['examples']]
    classifier=NewsClassifier(MODEL) # Default FP32 computation remains CPU-compatible.
    print('Checking converted model on 30 validation articles and two examples.',flush=True)
    converted=classifier.predict(texts,batch_size=1)
    classifier.model.load_state_dict(original,strict=True)
    del original
    print('Comparing original model on the same inputs.',flush=True)
    baseline=classifier.predict(texts,batch_size=1)
    agreement=sum(a['label']==b['label'] for a,b in zip(converted,baseline))/len(texts)
    max_delta=max(abs(a['probabilities'][k]-b['probabilities'][k]) for a,b in zip(converted,baseline) for k in a['probabilities'])
    assert agreement==1.0, 'Review changed predictions before publishing'
    assert max_delta<0.01, 'Review probability changes before publishing'
    assert [p['label'] for p in converted[-2:]]==['michezo','uchumi']
    # Reload the actual stored copy again before the empty-input check.
    del classifier
    classifier=NewsClassifier(MODEL)
    try:
        classifier.predict(['   '])
    except ValueError:
        pass
    else:
        raise AssertionError('Empty input accepted')
    truth=[int(r['label_id']) for r in chosen]
    report={'status':'passed','storage_dtype':'float16','tested_compute_dtype':'float32',
        'validation_sample_articles':30,'sample_selection':'First five articles per topic in the fixed validation file',
        'constructed_examples':2,'prediction_agreement':agreement,'max_probability_change':max_delta,
        'sample_metrics_fp16_storage':classification_metrics(truth,[p['label_id'] for p in converted[:30]]),
        'sample_metrics_original':classification_metrics(truth,[p['label_id'] for p in baseline[:30]]),
        'all_tensor_conversion_and_roundtrip_checks_passed':True,'empty_input_rejected':True,
        'original_backup_sha256':digest(BACKUP),'model_weights_sha256':digest(MODEL/'model.safetensors'),
        'limitation':'A compatibility sample, not a full validation/test re-evaluation. Published full-test results describe the original FP32 weights.',
        'predictions':[{'label':a['label'],'original_label':b['label']} for a,b in zip(converted,baseline)]}
    RESULT.write_text(json.dumps(report,indent=2))
    config=json.loads((MODEL/'config.json').read_text())
    config['torch_dtype']='float16'
    (MODEL/'config.json').write_text(json.dumps(config,indent=2))
    (MODEL/'conversion_manifest.json').write_text(json.dumps({k:v for k,v in report.items() if k not in ['predictions','sample_metrics_fp16_storage','sample_metrics_original']},indent=2))
    with zipfile.ZipFile(ARCHIVE,'w',zipfile.ZIP_DEFLATED) as z:
        for p in MODEL.iterdir():
            if p.is_file():
                z.write(p,'models/afroxlmr_fp16/'+p.name)
        z.write(RESULT,'results/fp16_release_checks.json')
    with zipfile.ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
    report.update(archive=ARCHIVE.name,archive_bytes=ARCHIVE.stat().st_size,archive_sha256=digest(ARCHIVE),original_backup_unchanged=digest(BACKUP)==report['original_backup_sha256'])
    RESULT.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    main()
