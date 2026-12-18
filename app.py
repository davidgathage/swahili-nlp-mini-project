"""Local interactive demo. Does not publish a Gradio share link."""
import argparse
from functools import lru_cache
from pathlib import Path
from src.predict import NewsClassifier


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=Path('models/afroxlmr'))
    args=parser.parse_args()
    if not (args.model/'training_manifest.json').is_file():
        parser.error('No completed model at this path. Train first or pass --model PATH.')
    import json
    manifest=json.loads((args.model/'training_manifest.json').read_text())
    if manifest['diagnostic_only']:
        parser.error('Choose the actual fine-tuned model, not a smoke-test model')
    import gradio as gr
    @lru_cache(maxsize=1)
    def load():
        return NewsClassifier(args.model)
    def classify(text):
        try:
            return load().predict([text])[0]['probabilities']
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
    interface=gr.Interface(fn=classify,
        inputs=gr.Textbox(lines=10,label='Bandika habari kwa Kiswahili'),
        outputs=gr.Label(num_top_classes=6,label='Topic probabilities'),
        title='Kiswahili News Topic Classifier',
        description='Predicts one of six news topics. Long articles are truncated to the training length. Scores are not calibrated guarantees of correctness.')
    interface.launch(share=False)


if __name__=='__main__':
    main()
