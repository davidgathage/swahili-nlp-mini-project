# Saved model artifacts

A real one-epoch fine-tuned AfroXLMR model was saved and reloaded in Colab.
Its directory was `models/afroxlmr_epoch1/`. The weights and completed archive
were lost when the temporary runtime reset, before a local download succeeded.
The model must be recreated. The preserved metrics describe the earlier run;
new weights require their own verification and evaluation.

The earlier run's `model.safetensors` SHA-256 (provenance only):
`ea561adede98e91e1a583dc6d7e5b8afdc4651c5700bdb492a9f3be533143e22`.

After training, `python -m src.train` saves weights (`model.safetensors`), model
configuration, tokenizer files, `training_manifest.json` and `training_log.json`
in `models/afroxlmr/` by default. This subdirectory is ignored by Git because the
weights are large. Preserve and distribute these files together, for example
through an authorised model-hosting link included in the repository README.

The assignment requires access to the actual saved fine-tuned model; an empty
folder or the base-model URL does not satisfy that deliverable. Uploading or
publishing a model is a separate step and has not been performed.
