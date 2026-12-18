# Swahili News Topic Classification

Group members: Aicha Mbongo (134141) and David Irungu (223405).

The [concept paper](documentation/NLP_Mini_Project_Concept_Paper.pdf) explains the methods, recorded results and limitations. Source code, reviewed data and recorded metrics are included here. The recreated model archive was verified locally and is available from the [published release](https://github.com/davidgathage/swahili-nlp-mini-project/releases/tag/v1.0-recreated-epoch1); see [model status](models/README.md).

This project fine-tunes AfroXLMR-base to assign Kiswahili news articles to six topics: national (kitaifa), sports (michezo), entertainment (burudani), international (kimataifa), economy (uchumi) and health (afya). A recreated one-epoch run on the reviewed data completed on a free Colab Tesla T4. The saved model was reloaded and evaluated. The Gradio interface was checked in a private Colab preview using football and economy articles and an empty-input test.

## Measured results

| Split | Articles | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Validation | 2,216 | 91.65% | 0.8587 |
| Final test | 7,336 | 92.83% | 0.8645 |

Training used 19,935 articles, one epoch, seed 42, learning rate 2e-5, maximum length 512, batch size 2 and gradient accumulation 8. Test data was not used during training. Health was the weakest test class: F1 0.5845 and recall 0.4977. These measurements describe one run, not an optimal configuration or a cross-validation estimate.

`results/colab_verified_recreated_epoch1.json` preserves the recreated model's manifest, metrics and constructed examples copied from visible Colab output. Run `python tools/verify_recorded_results.py --run recreated` to check the metric arithmetic and data hashes. Per-class CSVs and confusion matrices are in `results/validation_recreated_epoch1/` and `results/test_recreated_epoch1/`.

The model, tokenizer, manifest, article-level predictions and evaluation results are packaged in `NLP_Mini_Project_Recreated_Model.zip` in Colab. The final archive is 1,038,444,263 bytes with SHA-256 `2be627ada58c5da865c0f344e8092121aac8b8692f692feed85e6988084fd1b9`. Its evaluated weights have SHA-256 `e43f9175fa380c7f17164abc2c41adc27e5d795d1d64674a35db75fe092d3296`. Local verification passed, and the original FP32 model is available from the published release linked above. Its published asset digest matches the verified local backup.

An earlier run's weights were lost when its temporary runtime reset. Its recorded results remain in `results/colab_verified_epoch1.json` and the `*_epoch1` folders. They are retained as history and are not the measurements for the recreated weights.

Swahili is spoken by over 100 million people in East Africa, yet most text classification tools are built for English. Newsrooms, aggregators and media monitoring services that publish or track Swahili content still tag much of it by hand. A reliable topic classifier can tag incoming articles, route them to the right desk or feed, and make news archives searchable by subject.

## Data

The project uses the Swahili News Classification Dataset, version 0.2, published on Zenodo under a CC BY 4.0 licence (https://doi.org/10.5281/zenodo.5514203). It contains articles from Tanzanian news outlets, each labelled with a single topic. The original files are kept unchanged in `data/raw/`.

The classes are imbalanced. National news makes up about 46% of the training set and health about 3.5%, so a model that always predicted "kitaifa" would already reach 46% accuracy. Macro-F1, which weights every topic equally, is therefore the main evaluation metric.

Preparation is done in `notebooks/01_data_preparation.ipynb`, using the cleaning function in `src/preprocess.py`:

- Missing and very short articles are removed, followed by exact duplicates after cleaning. Then training articles overlapping the cleaned test set are removed. `results/data_audit.json` records each removal category and verifies the saved splits; it also distinguishes raw duplicates from duplicates introduced by normalisation.
- In about 45% of articles, sentences were joined without a space after the full stop (for example "mwaka huu.Misafara"). The missing spaces were restored.
- Text was Unicode-normalised, URLs were removed and whitespace collapsed. Case and stop words were kept, because the transformer relies on them as context, and capitalised names such as Simba, Yanga or Bunge are strong topic signals.
- A stratified 10% of the training file was held out for validation. The official test file is used only for final evaluation.

The original saved splits remain unchanged in `data/processed/`. Review found
one cleaned article with two conflicting raw labels (`kitaifa` and `uchumi`),
which the notebook silently resolved by keeping the first copy. The reviewed
pipeline excludes both ambiguous copies before deduplication and re-splitting;
it does not invent a replacement label.

| Split      | Original | Reviewed (`data/processed_reviewed/`) |
|------------|---------:|-------------------------------------:|
| Train      |   19,936 |                               19,935 |
| Validation |    2,216 |                                2,216 |
| Test       |    7,336 |                                7,336 |

Because the seed-42 split is regenerated after filtering, train/validation
membership can change even when validation's row count stays the same. Training
and evaluation default to the reviewed directory. Recheck token-length summaries
on this revised training set before reporting them as current results.

The notebook's 2,000-article sample has a median of about 450 tokens under the AfroXLMR tokenizer, and roughly 60% fits within 512 tokens. Longer articles are truncated. Opening paragraphs may carry topic information, but the effect of truncation has not been measured here and must be treated as a limitation, not a proven negligible cost.

## Model

The selected base model is `Davlan/afro-xlmr-base` (MIT licence), an XLM-RoBERTa model further pretrained on African languages including Swahili. The implementation adds a six-class head and fine-tunes using Hugging Face `transformers`. Evaluation reports macro-F1, accuracy, per-class precision, recall and F1, and a confusion matrix.

## Repository layout

```
data/raw/             original dataset files from Zenodo
data/processed/       cleaned train, validation and test CSVs
data/processed_reviewed/ reviewed splits excluding ambiguous cleaned duplicates
notebooks/            data preparation, fine-tuning and evaluation notebooks
src/preprocess.py     text cleaning shared by the notebooks and the demo
models/               trained model, or a link to it on the Hugging Face Hub
results/figures/      plots produced by the notebooks
requirements.txt      Python dependencies
```

## Installation

Python 3.10 or later is recommended.

```bash
git clone https://github.com/davidgathage/swahili-nlp-mini-project.git
cd swahili-nlp-mini-project
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Preparation and checks can run on a laptop. A GPU is strongly recommended for full fine-tuning. GPU availability and limits vary by provider. The notebooks use the source code and reviewed data in this repository. Large model weights are distributed separately when available.

## Running the project

Run the following from the repository root after installing dependencies:

```bash
python -m src.prepare_data
python -m src.audit_data
python -m src.baseline
python -m unittest discover -s tests -p "test_*.py" -v

# Full GPU run. Uses train/validation only; a nonempty output is never overwritten.
python -m src.train --epochs 1 --output models/afroxlmr_recreated_epoch1

# Inspect validation before committing to one final test evaluation.
python -m src.evaluate --model models/afroxlmr_recreated_epoch1 --split validation --output results/new_validation
python -m src.evaluate --model models/afroxlmr_recreated_epoch1 --split test --output results/new_test

# Local application; does not publish a share link.
python app.py --model models/afroxlmr_recreated_epoch1
```

The fine-tuning notebook (`02`) and evaluation notebook (`03`) call those same
entry points. Full training defaults to 3 epochs, learning rate 2e-5, 512 tokens,
batch size 2 and gradient accumulation 8 (effective batch size 16 on one device).
Dynamic padding and gradient checkpointing reduce memory use. CUDA mixed
precision is enabled on a GPU. Choose settings using validation, not test data.
The best checkpoint is selected by validation macro-F1.

For an inexpensive *software-only* smoke check without downloading base weights:

```bash
python -m tests.smoke_training
```

This trains a tiny randomly initialised encoder for two steps, saves/reloads it
and exercises evaluation. Its output is labelled diagnostic and must not be
reported as AfroXLMR performance. Smoke models are blocked from final test
evaluation and the demo. An optional diagnostic run using the actual pretrained
model can use `--smoke --allow-cpu --output outputs/afroxlmr_smoke`, but still
downloads the large base model and is not a substitute for full training.

The majority-class baseline is evaluated on reviewed validation data, and is
stored separately from any fine-tuned-model result. The saved model directory includes the tokenizer, weights, label mapping,
training log and provenance manifest. See `models/README.md` for distribution.

## Status

The reviewed code, data, report and recorded results are on GitHub. The recreated model completed training, separate validation and test evaluation, saved-model inference and browser checks. The original FP32 archive is preserved locally and published as a GitHub release. The report and PowerPoint are submitted for grading on e-learning. The smaller FP16 archive passed local checks but is not attached to the release. The private application preview expires with the Colab session.

## References

David, D. (2020). Swahili: News Classification Dataset (Version 0.2) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.5514203

Alabi, J. O., Adelani, D. I., Mosbach, M., and Klakow, D. (2022). Adapting Pre-trained Language Models to African Languages via Multilingual Adaptive Fine-Tuning. In Proceedings of COLING 2022.
