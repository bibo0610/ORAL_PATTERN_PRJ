# Final Model Selection - Dataset V2

## Selected model

- Architecture: ResNet50
- Dataset version: V2
- Best epoch: 9/10
- Parameters: 23,520,326

## Selection criterion

- Validation Macro F1-score.
- Test metrics were not used for ranking.
- Selected validation Macro F1: 0.925469
- Runner-up: CrossViT
- Selection margin: 2.8324 percentage points.

## Test performance

- test_accuracy: 96.1759%
- test_macro_precision: 93.8656%
- test_macro_recall: 89.5140%
- test_macro_f1: 91.2218%

- Correct predictions: 503/523
- Incorrect predictions: 20

## Weakest class

- Class: caries
- Recall: 60.7143%
- Correct predictions: 17/28

## Model ranking

1. ResNet50: 92.5469% validation Macro F1
2. CrossViT: 89.7145% validation Macro F1
3. Custom CNN: 48.6629% validation Macro F1

## Checkpoint integrity

- SHA-256: `f0e01e792a06417d3540ffa03ea6cebe571cd29425d6250d39116bb67585fcaf`
- Dataset SHA-256: `6a230fe5f382bc36e25e7d0cc55a8190085fb1ac7461ba313aa4cd7d5d808efd`
- CPU checkpoint reload: PASS
- Output tensor validation: PASS

## Limitations

- Research and educational use only.
- Not intended for clinical diagnosis.
- The model supports six dataset classes only.
- Healthy and unknown classes are not supported.
- Softmax scores are not calibrated clinical probabilities.
- Residual unverified near-duplicate candidates may remain.
- Patient-level independence has not been established.
- External clinical validation has not been performed.

## Deployment status

The selected V2 checkpoint is ready for backend integration and testing.
The existing Baseline V1 backend checkpoint has not been replaced.
