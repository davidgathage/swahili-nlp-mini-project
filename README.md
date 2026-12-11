# Swahili News Topic Classification with AfroXLMR

An NLP mini project (NLP Mini Project 2026). It fine-tunes a pretrained African-language transformer to sort **Kiswahili news articles** into six topics automatically.

| Kiswahili label | English | Example content |
|---|---|---|
| kitaifa | National | Parliament, government, local events |
| michezo | Sports | Football (Simba, Yanga), Taifa Stars |
| burudani | Entertainment | Music, film, celebrities |
| kimataifa | International | World news |
| uchumi | Economy | Business, banking, trade |
| afya | Health | Disease, hospitals, public health |

## Why this problem

Swahili is spoken by over 100 million people across East Africa, but most NLP tools are built for English. Newsrooms, news aggregators and media monitors have to tag Swahili content by hand. A topic classifier can tag articles automatically, route them to the right desk or feed, and make archives searchable.

## Approach at a glance

| Step | Choice |
|---|---|
| **Dataset** | [Swahili: News Classification Dataset v0.2](https://doi.org/10.5281/zenodo.5514203) (Zenodo, CC BY 4.0): about 22k training and 7.3k test articles from Tanzanian outlets |
| **Base model** | [`Davlan/afro-xlmr-base`](https://huggingface.co/Davlan/afro-xlmr-base): XLM-RoBERTa adapted to 17 African languages, Swahili included (MIT licence) |
| **Fine-tuning** | Full fine-tuning for sequence classification with Hugging Face `transformers` |
| **Metrics** | Macro-F1 (main metric, because the classes are imbalanced), accuracy, per-class precision/recall/F1, confusion matrix |

## Repository structure

```
├── data/
│   ├── raw/                  # Original dataset files from Zenodo (unchanged)
│   └── processed/            # Cleaned train / validation / test CSVs
├── notebooks/
│   ├── 01_data_preparation.ipynb   # Exploration, cleaning, splitting
│   ├── 02_finetune_afroxlmr.ipynb  # Fine-tuning (run on a GPU)          [to do]
│   └── 03_evaluation.ipynb         # Test-set metrics and error analysis [to do]
├── src/
│   └── preprocess.py         # Text cleaning shared by all notebooks and the demo
├── models/                   # Trained model (or a link to it on the Hugging Face Hub)
├── results/
│   └── figures/              # Plots produced by the notebooks
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/davidgathage/swahili-nlp-mini-project.git
cd swahili-nlp-mini-project
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Notebook 01 runs on any laptop (CPU). Fine-tuning (notebook 02) needs a GPU. A free Google Colab or Kaggle T4 GPU is enough. To open a notebook in Colab, use **File → Open notebook → GitHub** and paste this repository's URL.

## How to run

1. `notebooks/01_data_preparation.ipynb`: writes `data/processed/{train,validation,test}.csv` and figures to `results/figures/`
2. `notebooks/02_finetune_afroxlmr.ipynb`: fine-tunes the model *(coming next)*
3. `notebooks/03_evaluation.ipynb`: evaluates on the test set *(coming next)*

## Data preparation summary

- Dropped 1 empty article and 38 training articles that also appear in the test set, to avoid leakage
- Inserted missing spaces after full stops, which affected about 45% of articles (`mwaka huu.Misafara` → `mwaka huu. Misafara`)
- Kept case and stop words, because the transformer uses them as context
- Stratified 90/10 train/validation split. The official test file is kept untouched for final evaluation.

| Split | Articles |
|---|---|
| Train | 19,936 |
| Validation | 2,216 |
| Test | 7,336 |

## Data source and citation

> David, Davis. (2020). *Swahili: News Classification Dataset* (0.2) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.5514203

> Alabi, J. O., Adelani, D. I., Mosbach, M., & Klakow, D. (2022). *Adapting Pre-trained Language Models to African Languages via Multilingual Adaptive Fine-Tuning.* COLING 2022. (AfroXLMR)
