"""Check results copied from the visible Colab output, then save report assets."""
import argparse,csv,json,hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run',choices=['historical','recreated'],default='historical')
args=parser.parse_args()
suffix='recreated_epoch1' if args.run=='recreated' else 'epoch1'
run=json.loads((ROOT/f'results/colab_verified_{suffix}.json').read_text(encoding='utf-8'))
assert not run['manifest']['diagnostic_only']
assert run['manifest']['epochs_requested']==1
assert hashlib.sha256((ROOT/'data/processed_reviewed/train.csv').read_bytes()).hexdigest()==run['manifest']['train_sha256']
for name in ['validation','test']:
    result=run[name];matrix=result['confusion_matrix']
    assert sum(map(sum,matrix))==result['examples']
    assert abs(sum(matrix[i][i] for i in range(6))/result['examples']-result['accuracy'])<1e-12
    f1=[]
    for i,row in enumerate(result['per_class']):
        tp=matrix[i][i];support=sum(matrix[i]);predicted=sum(r[i] for r in matrix)
        precision=tp/predicted if predicted else 0;recall=tp/support
        score=2*tp/(support+predicted)
        assert row['support']==support
        assert max(abs(row['precision']-precision),abs(row['recall']-recall),abs(row['f1']-score))<1e-12
        f1.append(score)
    assert abs(sum(f1)/6-result['macro_f1'])<1e-12
    path=ROOT/f'data/processed_reviewed/{name}.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==result['data_sha256']
    out=ROOT/f'results/{name}_{suffix}';out.mkdir(exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    with (out/'per_class.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['label','precision','recall','f1','support']);w.writeheader();w.writerows(result['per_class'])
    with (out/'confusion_matrix.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['true / predicted']+result['label_order']);w.writerows([label]+row for label,row in zip(result['label_order'],matrix))
    fig,ax=plt.subplots(figsize=(8,6));ax.imshow(matrix,cmap='Blues')
    ax.set_xticks(range(6),result['label_order'],rotation=30);ax.set_yticks(range(6),result['label_order'])
    for i in range(6):
        for j in range(6):
            ax.text(j,i,str(matrix[i][j]),ha='center',va='center',color='white' if matrix[i][j]>np.max(matrix)*.5 else 'black')
    ax.set(xlabel='Predicted topic',ylabel='True topic',title=f'AfroXLMR one epoch - {name}')
    fig.tight_layout();fig.savefig(out/'confusion_matrix.png',dpi=160);plt.close(fig)
assert run['validation']['model_weights_sha256']==run['test']['model_weights_sha256']
for example in run['demo']['examples']:
    assert abs(sum(example['probabilities'].values())-1)<1e-6
    assert max(example['probabilities'],key=example['probabilities'].get)==example['label']
(ROOT/f'results/model_training_manifest_{suffix}.json').write_text(json.dumps(run['manifest'],indent=2),encoding='utf-8')
(ROOT/f'results/demo_examples_{suffix}.json').write_text(json.dumps(run['demo'],indent=2,ensure_ascii=False),encoding='utf-8')
print('Metric transcription, confusion matrices, data hashes and demo outputs verified.')
