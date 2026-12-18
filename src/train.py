"""Fine-tune a base encoder; select checkpoints using validation macro-F1 only."""
import argparse
import json
import platform
from pathlib import Path
from datetime import datetime, timezone
from .data import load_split, check_disjoint, file_hash, small_balanced
from .metrics import classification_metrics
from .preprocess import LABEL2ID, ID2LABEL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-model', default='Davlan/afro-xlmr-base')
    parser.add_argument('--output', type=Path, default=Path('models/afroxlmr'))
    parser.add_argument('--data-dir', type=Path, default=Path('data/processed_reviewed'))
    parser.add_argument('--epochs', type=float, default=3)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--accumulation', type=int, default=8)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--smoke', action='store_true', help='Two diagnostic steps on tiny subsets; not final results')
    parser.add_argument('--allow-cpu', action='store_true')
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output must be empty: choose a new directory to preserve previous runs')
    import torch
    import transformers
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer,
                              TrainingArguments, DataCollatorWithPadding, set_seed)
    if not torch.cuda.is_available() and not args.allow_cpu:
        parser.error('No CUDA GPU. Use a GPU runtime for the full run; --allow-cpu is intended for diagnostics.')
    if min(args.batch_size,args.accumulation,args.max_length,args.epochs) <= 0:
        parser.error('Training settings must be positive')
    set_seed(42)
    train_path, val_path = args.data_dir/'train.csv', args.data_dir/'validation.csv'
    train, validation = load_split(train_path), load_split(val_path)
    check_disjoint({'train':train,'validation':validation})
    if args.smoke:
        train, validation = small_balanced(train,2), small_balanced(validation,1)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=6, id2label=ID2LABEL, label2id=LABEL2ID,
        trust_remote_code=False, use_safetensors=True)
    if args.max_length > model.config.max_position_embeddings-2:
        parser.error('max-length exceeds this encoder position limit')
    class TextDataset(torch.utils.data.Dataset):
        def __init__(self, rows):
            self.rows = rows
        def __len__(self):
            return len(self.rows)
        def __getitem__(self, index):
            row = self.rows[index]
            item = tokenizer(row['text'], truncation=True, max_length=args.max_length)
            item['labels'] = int(row['label_id'])
            return item
    def metrics(prediction):
        logits = prediction.predictions
        if isinstance(logits,tuple):
            logits=logits[0]
        report=classification_metrics(prediction.label_ids,logits.argmax(axis=-1))
        return {k:report[k] for k in ['accuracy','macro_f1']}
    training_args = TrainingArguments(
        output_dir=str(args.output/'checkpoints'), num_train_epochs=args.epochs,
        max_steps=2 if args.smoke else -1,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=1 if args.smoke else args.accumulation,
        learning_rate=2e-5, weight_decay=.01, warmup_ratio=.1,
        eval_strategy='steps' if args.smoke else 'epoch',
        save_strategy='steps' if args.smoke else 'epoch', eval_steps=1, save_steps=1,
        load_best_model_at_end=True, metric_for_best_model='macro_f1', greater_is_better=True,
        save_total_limit=2, logging_steps=1 if args.smoke else 50,
        fp16=torch.cuda.is_available(), gradient_checkpointing=not args.smoke,
        dataloader_num_workers=0, seed=42, data_seed=42, report_to='none',
        use_cpu=not torch.cuda.is_available())
    trainer = Trainer(model=model,args=training_args,
        train_dataset=TextDataset(train),eval_dataset=TextDataset(validation),
        data_collator=DataCollatorWithPadding(tokenizer),processing_class=tokenizer,
        compute_metrics=metrics)
    run = trainer.train()
    validation_metrics = trainer.evaluate()
    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(str(args.output))
    manifest = {
        'completed_at_utc': datetime.now(timezone.utc).isoformat(),
        'diagnostic_only': args.smoke, 'base_model':args.base_model,
        'base_revision':getattr(model.config,'_commit_hash',None),
        'selection_split':'validation','test_used_during_training':False,
        'train_rows':len(train),'validation_rows':len(validation),'seed':42,
        'max_length':args.max_length,'batch_size':args.batch_size,
        'gradient_accumulation':1 if args.smoke else args.accumulation,
        'epochs_requested':args.epochs, 'learning_rate':2e-5,
        'training_metrics':run.metrics,'validation_metrics':validation_metrics,
        'train_sha256':file_hash(train_path),'validation_sha256':file_hash(val_path),
        'python':platform.python_version(),'torch':torch.__version__,
        'transformers':transformers.__version__, 'device':str(training_args.device),
    }
    (args.output/'training_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (args.output/'training_log.json').write_text(json.dumps(trainer.state.log_history,indent=2))
    print(json.dumps(manifest,indent=2))


if __name__ == '__main__':
    main()
