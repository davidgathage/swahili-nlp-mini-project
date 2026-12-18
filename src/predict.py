"""Load an explicitly saved classifier and reuse the training text cleaner."""
import json
from pathlib import Path
from .preprocess import clean_text, LABELS


class NewsClassifier:
    def __init__(self, model_path):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch = torch
        path = Path(model_path)
        self.manifest = json.loads((path/'training_manifest.json').read_text(encoding='utf-8'))
        self.tokenizer = AutoTokenizer.from_pretrained(str(path),local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(path),local_files_only=True,use_safetensors=True)
        if [self.model.config.id2label[i] for i in range(6)] != LABELS:
            raise ValueError('Saved model label order does not match the project')
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device).eval()

    def predict(self, texts, batch_size=8):
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        result = []
        for offset in range(0,len(texts),batch_size):
            batch = [clean_text(t) for t in texts[offset:offset+batch_size]]
            if any(not t for t in batch):
                raise ValueError('Please enter a nonempty article')
            inputs = self.tokenizer(batch,padding=True,truncation=True,
                max_length=self.manifest['max_length'],return_tensors='pt').to(self.device)
            with self.torch.inference_mode():
                probabilities = self.model(**inputs).logits.softmax(-1).cpu().tolist()
            for probs in probabilities:
                index = max(range(len(probs)),key=probs.__getitem__)
                result.append({'label_id':index,'label':LABELS[index],
                    'confidence':probs[index],'probabilities':dict(zip(LABELS,probs))})
        return result
