# Trained model

The current model is `models/afroxlmr_recreated_epoch1`, trained on 18 December 2026.
It completed one epoch on 19,935 reviewed training articles. Validation macro-F1
is 0.8587; test macro-F1 is 0.8645. The saved model passed reload and browser checks.

The original FP32 archive passed local verification and is available from the
[published GitHub release](https://github.com/davidgathage/swahili-nlp-mini-project/releases/tag/v1.0-recreated-epoch1).
GitHub's asset digest matches the verified local backup SHA-256 below.

- Archive: `NLP_Mini_Project_Recreated_Model.zip`
- Size: 1,038,444,263 bytes
- Archive SHA-256: `2be627ada58c5da865c0f344e8092121aac8b8692f692feed85e6988084fd1b9`
- Weights SHA-256: `e43f9175fa380c7f17164abc2c41adc27e5d795d1d64674a35db75fe092d3296`

After downloading, check the archive without extracting duplicate weights:

```bash
python tools/verify_model_archive.py PATH_TO_ZIP --summary results/colab_verified_recreated_epoch1.json
```

To run the application, extract the model under the project root and use:

```bash
python app.py --model models/afroxlmr_recreated_epoch1
```

The earlier `afroxlmr_epoch1` weights were lost. Their old hash identifies
the historical run only. Large weights and intermediate checkpoints are excluded
from Git to keep the source repository small. Base model: Davlan/afro-xlmr-base
(MIT licence); dataset: Davis David's Swahili News Classification v0.2 (CC BY 4.0).

## Smaller 16-bit copy
NLP_Mini_Project_FP16.zip is 519,692,224 bytes. All 32 checked predictions matched the original (30 balanced validation articles and two examples). Maximum probability change: 0.000525. This is a compatibility sample, not a full test re-evaluation; original full-test metrics remain attributed to FP32 weights. CPU inference with default FP32 computation, tensor round-trips and empty-input rejection passed. Original backup is unchanged. Release attachment is pending. See results/fp16_release_checks.json.

