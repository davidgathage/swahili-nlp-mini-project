# Local review and next steps

The reviewed source, data, report and results are on GitHub. The original FP32 model is published as a release asset. The report and PowerPoint are submitted for grading on e-learning.

## Data checks

Run `python -m src.audit_data` to reproduce the notebook's cleaning and the
seed-42 stratified split from the unchanged raw files. The audit checks actual
row order and values against the saved CSVs, class IDs, minimum article length,
duplicate cleaned text and exact text overlap between splits. The resulting
`results/data_audit.json` contains counts and file hashes. It does not establish
that near duplicates or related stories cannot occur in different splits.

Review found one cleaned training article appearing under both `kitaifa` and
`uchumi`. The old notebook retained whichever copy appeared first. The original
CSVs are preserved. `python -m src.prepare_data` excludes both ambiguous copies
and regenerates `data/processed_reviewed/`, which the training/evaluation scripts
use by default. The audit reproduces both versions and records the policy.
Data is not stemmed or lowercased before the cased transformer.

## Implementation provided

- `src/prepare_data.py`: reproducible preparation without a notebook.
- `src/train.py`: pretrained sequence classifier, validation-based checkpoint
  selection, reproducibility manifest, safe model/tokenizer saving.
- `src/evaluate.py`: separate validation/final-test evaluation, six-class metrics,
  per-class results, predictions and confusion matrix.
- `src/predict.py` and `app.py`: shared-cleaning inference and local Gradio demo.
- Notebooks 02 and 03: wrappers around the same Python entry points.
- `tests/test_pipeline.py`: regression checks; `tests/smoke_training.py`: an
  offline training/reload/evaluation diagnostic with a tiny **random** encoder.

## Earlier completed run (historical)

The original Colab session expired without a recoverable final model. A new
one-epoch run on all 19,935 reviewed training articles completed on a free
Tesla T4. Validation accuracy is 0.9147111913357401 and macro-F1 is
0.853723361522713. On 7,336 final test articles, accuracy is
0.9269356597600873 and macro-F1 is 0.8581836768102109. Test data was not used
during training. The saved model was reloaded; two constructed Kiswahili
examples returned the expected sports/economy topics and empty input was rejected.

Measured outputs copied from the visible notebook are preserved in
`results/colab_verified_epoch1.json`. Their confusion-matrix arithmetic and
data hashes were checked locally. A six-page concept paper and twelve-slide
presentation have been prepared and visually inspected.

## Recreated model and current delivery status

On 18 December 2026, a fresh one-epoch run completed on the reviewed data.
Reloaded-model validation accuracy is 91.65% and macro-F1 is 0.8587.
Final test accuracy is 92.83% and macro-F1 is 0.8645. The test was not used
for training or checkpoint selection. Football and economy predictions and
empty-input rejection passed through the actual browser interface in a private
Colab preview. The report and slides now use the recreated run's measurements.

The original FP32 archive passed local verification and is available from the [published release](https://github.com/davidgathage/swahili-nlp-mini-project/releases/tag/v1.0-recreated-epoch1). Its published asset digest matches the verified local backup. The backup remains unchanged. The smaller FP16 archive passed local checks but its upload failed; it is not a release download. The earlier run remains separate as historical evidence. The private application preview is temporary; no permanent public application has been deployed.

## References for the implementation

- Transformers 4.57.1 Trainer API: https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/trainer
- Base-model card: https://huggingface.co/Davlan/afro-xlmr-base
- Source repository: https://github.com/davidgathage/swahili-nlp-mini-project

The model card identifies this as a masked-language-model base. The project
attaches and trains a six-topic sequence-classification head; the base model is
not already a trained news-topic classifier.
