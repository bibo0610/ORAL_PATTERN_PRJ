# Oral Disease Pattern Recognition
## Dataset V2 - Final Experiment Summary

## 1. Dataset

- V1 images: 3,506
- V2 images: 3,499
- Excluded conflicting images: 7
- Groups: 2,218
- Training images: 2,450
- Validation images: 526
- Test images: 523
- Group overlap: 0
- Shared V1/V2 test images: 76

## 2. Training configuration

- Epochs: 10
- Batch size: 16
- Learning rate: 0.0001
- Random seed: 42
- Optimizer: AdamW
- Loss function: CrossEntropyLoss
- Selection metric: Validation Macro F1

## 3. V2 model comparison

| Model | Best epoch | Validation Macro F1 | Test Accuracy | Test Macro F1 | Time (s) |
|---|---:|---:|---:|---:|---:|
| ResNet50 | 9 | 92.5469% | 96.1759% | 91.2218% | 463.82 |
| CrossViT | 9 | 89.7145% | 92.5430% | 85.9075% | 314.17 |
| Custom CNN | 10 | 48.6629% | 71.8929% | 52.7490% | 219.38 |

## 4. V1 versus V2

| Model | Accuracy V1 | Accuracy V2 | Macro F1 V1 | Macro F1 V2 | F1 change (pp) |
|---|---:|---:|---:|---:|---:|
| Custom CNN | 71.6730% | 71.8929% | 49.1332% | 52.7490% | +3.6158 |
| ResNet50 | 96.3878% | 96.1759% | 94.0519% | 91.2218% | -2.8300 |
| CrossViT | 94.2966% | 92.5430% | 89.0567% | 85.9075% | -3.1492 |

## 5. Final selected model

- Model: ResNet50
- Dataset version: V2
- Best epoch: 9
- Validation Macro F1: 92.5469%
- Test Accuracy: 96.1759%
- Test Macro F1: 91.2218%
- Correct predictions: 503/523
- Weakest class: caries
- Weakest class recall: 60.7143%

## 6. Validation status

- Three model checkpoints: PASS
- Independent metric recalculation: PASS
- Confusion matrix validation: PASS
- Checkpoint compatibility: PASS
- Google Drive backup integrity: PASS
- Dataset fingerprints: VERIFIED

## 7. Limitations

- V1 and V2 use different evaluation splits.
- Performance changes are descriptive and do not establish causality.
- Residual unverified near-duplicate candidates may remain.
- Patient-level independence has not been established.
- Experiments use one random seed.
- Library and runtime equivalence between V1 and V2 has not been fully established.
- Results do not establish clinical validity.
- Healthy and unknown classes are not supported.
- Softmax scores are not calibrated clinical probabilities.
- Research and educational use only.

## 8. Deployment status

The V2 experiment is complete.
The selected checkpoint is ready for backend integration.
Backend replacement and integration testing have not been performed.

## 9. Checkpoint fingerprint

`f0e01e792a06417d3540ffa03ea6cebe571cd29425d6250d39116bb67585fcaf`
