"""Evaluate a saved model. Validation is default; final test use is explicit."""
import argparse
import csv
import json
from pathlib import Path
from datetime import datetime, timezone
from .data import load_split, check_disjoint, file_hash
from .metrics import classification_metrics
from .predict import NewsClassifier


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--split',choices=['validation','test'],default='validation')
    parser.add_argument('--data-dir',type=Path,default=Path('data/processed_reviewed'))
    parser.add_argument('--output',type=Path,default=Path('results/evaluation'))
    parser.add_argument('--batch-size',type=int,default=8)
    args=parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Choose an empty output directory to preserve earlier evaluations')
    classifier=NewsClassifier(args.model)
    if classifier.manifest['diagnostic_only'] and args.split=='test':
        parser.error('A diagnostic smoke model must not be evaluated as the final test model')
    rows=load_split(args.data_dir/f'{args.split}.csv')
    train=load_split(args.data_dir/'train.csv')
    check_disjoint({'train':train,args.split:rows})
    if file_hash(args.data_dir/'train.csv')!=classifier.manifest['train_sha256']:
        parser.error('Training CSV differs from the model training manifest')
    if args.split=='validation' and file_hash(args.data_dir/'validation.csv')!=classifier.manifest['validation_sha256']:
        parser.error('Validation CSV differs from the model training manifest')
    predictions=classifier.predict([r['text'] for r in rows],args.batch_size)
    truth=[int(r['label_id']) for r in rows]
    report=classification_metrics(truth,[p['label_id'] for p in predictions])
    report.update({'split':args.split,'examples':len(rows),
        'diagnostic_only':classifier.manifest['diagnostic_only'],
        'model_path':str(args.model),'evaluated_at_utc':datetime.now(timezone.utc).isoformat(),
        'data_sha256':file_hash(args.data_dir/f'{args.split}.csv'),
        'model_weights_sha256':file_hash(args.model/'model.safetensors')})
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with (args.output/'per_class.csv').open('w',encoding='utf-8',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=['label','precision','recall','f1','support'])
        writer.writeheader();writer.writerows(report['per_class'])
    with (args.output/'confusion_matrix.csv').open('w',encoding='utf-8',newline='') as out:
        writer=csv.writer(out);writer.writerow(['true / predicted']+report['label_order'])
        writer.writerows([label]+row for label,row in zip(report['label_order'],report['confusion_matrix']))
    with (args.output/'predictions.csv').open('w',encoding='utf-8',newline='') as out:
        writer=csv.writer(out);writer.writerow(['row','true_label','predicted_label','confidence','correct'])
        for i,(row,pred) in enumerate(zip(rows,predictions)):
            writer.writerow([i,row['label'],pred['label'],pred['confidence'],row['label']==pred['label']])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import ConfusionMatrixDisplay
    fig,ax=plt.subplots(figsize=(9,8))
    ConfusionMatrixDisplay(np.asarray(report['confusion_matrix']),display_labels=report['label_order']).plot(ax=ax,cmap='Blues')
    ax.set_title(f'{args.split}: '+('DIAGNOSTIC ONLY' if report['diagnostic_only'] else 'fine-tuned classifier'))
    plt.xticks(rotation=30);fig.tight_layout();fig.savefig(args.output/'confusion_matrix.png',dpi=160);plt.close(fig)
    print(json.dumps({k:report[k] for k in ['split','diagnostic_only','examples','accuracy','macro_f1']},indent=2))


if __name__=='__main__':
    main()
