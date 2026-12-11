# Swahili News Topic Classification

This project fine-tunes a pretrained African-language transformer, AfroXLMR-base, to assign Kiswahili news articles to one of six topics: national (kitaifa), sports (michezo), entertainment (burudani), international (kimataifa), economy (uchumi) and health (afya). It was built for the NLP Mini Project 2026.

Swahili is spoken by over 100 million people in East Africa, yet most text classification tools are built for English. Newsrooms, aggregators and media monitoring services that publish or track Swahili content still tag much of it by hand. A reliable topic classifier can tag incoming articles, route them to the right desk or feed, and make news archives searchable by subject.

## Data

The project uses the Swahili News Classification Dataset, version 0.2, published on Zenodo under a CC BY 4.0 licence (https://doi.org/10.5281/zenodo.5514203). It contains articles from Tanzanian news outlets, each labelled with a single topic. The original files are kept unchanged in `data/raw/`.

The classes are imbalanced. National news makes up about 46% of the training set and health about 3.5%, so a model that always predicted "kitaifa" would already reach 46% accuracy. Macro-F1, which weights every topic equally, is therefore the main evaluation metric.

Preparation is done in `notebooks/01_data_preparation.ipynb`, using the cleaning function in `src/preprocess.py`:

- One empty article was dropped, along with 38 training articles that also appear in the test set, to prevent test data leaking into training.
- In about 45% of articles, sentences were joined without a space after the full stop (for example "mwaka huu.Misafara"). The missing spaces were restored.
- Text was Unicode-normalised, URLs were removed and whitespace collapsed. Case and stop words were kept, because the transformer relies on them as context, and capitalised names such as Simba, Yanga or Bunge are strong topic signals.
- A stratified 10% of the training file was held out for validation. The official test file is used only for final evaluation.

| Split      | Articles |
|------------|---------:|
| Train      |   19,936 |
| Validation |    2,216 |
| Test       |    7,336 |

The median article is about 450 tokens long under the AfroXLMR tokenizer, and roughly 60% of articles fit within the model's 512-token limit. Longer articles are truncated. This costs little for topic classification, since news articles state their subject in the opening paragraphs.

## Model

The base model is `Davlan/afro-xlmr-base` (MIT licence), an XLM-RoBERTa model further pretrained on 17 African languages, including Swahili. It is fine-tuned for sequence classification with the Hugging Face `transformers` library. Evaluation reports macro-F1, accuracy, per-class precision, recall and F1, and a confusion matrix.

## Repository layout

```
data/raw/             original dataset files from Zenodo
data/processed/       cleaned train, validation and test CSVs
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

Data preparation runs on an ordinary laptop. Fine-tuning needs a GPU; the free T4 GPU on Google Colab or Kaggle is sufficient. To open a notebook in Colab, choose File, Open notebook, GitHub, and paste the repository URL.

## Running the project

1. `notebooks/01_data_preparation.ipynb` writes the processed CSVs to `data/processed/` and the figures to `results/figures/`. If the raw files are missing, it downloads them from Zenodo.
2. `notebooks/02_finetune_afroxlmr.ipynb` fine-tunes the model (in progress).
3. `notebooks/03_evaluation.ipynb` evaluates the model on the test set (in progress).

## Status

Version 1 contains the dataset, the data preparation pipeline and the exploratory analysis. Fine-tuning, evaluation and a demo application will follow.

## References

David, D. (2020). Swahili: News Classification Dataset (Version 0.2) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.5514203

Alabi, J. O., Adelani, D. I., Mosbach, M., and Klakow, D. (2022). Adapting Pre-trained Language Models to African Languages via Multilingual Adaptive Fine-Tuning. In Proceedings of COLING 2022.
