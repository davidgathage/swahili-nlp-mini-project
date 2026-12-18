"""Offline end-to-end diagnostic using a tiny RANDOM encoder, NOT AfroXLMR results."""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import torch
from transformers import XLMRobertaConfig, XLMRobertaForSequenceClassification, PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from src.data import load_split, small_balanced
from src.preprocess import LABEL2ID, ID2LABEL
from src.predict import NewsClassifier


def main():
    root=Path(__file__).resolve().parents[1]
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir=root/'outputs') as temp:
        temp=Path(temp);base=temp/'tiny-random-base';base.mkdir()
        vocab={'<unk>':0,'<pad>':1,'<s>':2,'</s>':3,'habari':4}
        engine=Tokenizer(WordLevel(vocab,unk_token='<unk>'));engine.pre_tokenizer=Whitespace()
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=engine,unk_token='<unk>',pad_token='<pad>',bos_token='<s>',eos_token='</s>')
        tokenizer.save_pretrained(base)
        config=XLMRobertaConfig(vocab_size=5,hidden_size=16,num_hidden_layers=1,
            num_attention_heads=2,intermediate_size=32,max_position_embeddings=66,
            num_labels=6,id2label=ID2LABEL,label2id=LABEL2ID,pad_token_id=1)
        XLMRobertaForSequenceClassification(config).save_pretrained(base,safe_serialization=True)
        data=temp/'data';data.mkdir()
        for name in ['train','validation']:
            rows=small_balanced(load_split(root/f'data/processed/{name}.csv'),2)
            with (data/f'{name}.csv').open('w',encoding='utf-8',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=['text','label','label_id']);writer.writeheader();writer.writerows(rows)
        model=temp/'trained'
        common=[sys.executable,'-m']
        subprocess.run(common+['src.train','--base-model',str(base),'--output',str(model),
            '--data-dir',str(data),'--smoke','--allow-cpu','--max-length','32'],cwd=root,check=True)
        assert (model/'model.safetensors').is_file()
        assert json.loads((model/'training_manifest.json').read_text())['diagnostic_only']
        classifier=NewsClassifier(model)
        result=classifier.predict(['Hii ni habari ya michezo katika mji wa Dar es Salaam'])[0]
        assert len(result['probabilities'])==6 and abs(sum(result['probabilities'].values())-1)<1e-5
        target=root/'results/smoke_evaluation'
        if target.exists():raise RuntimeError('Preserve prior smoke evaluation; choose a fresh result directory')
        subprocess.run(common+['src.evaluate','--model',str(model),'--data-dir',str(data),
            '--output',str(target)],cwd=root,check=True)
        # Test access is intentionally rejected for a smoke model.
        rejected=subprocess.run(common+['src.evaluate','--model',str(model),'--split','test',
            '--data-dir',str(data),'--output',str(temp/'rejected')],cwd=root,capture_output=True)
        assert rejected.returncode!=0 and b'diagnostic' in rejected.stderr.lower()
        print('PASS: actual two-step random-model training, reload, prediction, evaluation, test-set guard')
        print('This checks software behaviour only. No AfroXLMR training or final accuracy is claimed.')


if __name__=='__main__':
    main()
