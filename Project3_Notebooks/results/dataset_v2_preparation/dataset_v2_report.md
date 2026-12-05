# Dataset V2 Preparation Report

## 1. Objective

Reduce near-duplicate data leakage identified
in Baseline V1 while preserving the original
dataset and experimental results.

## 2. Grouping Method

- 64-bit pHash and dHash
- Dual-hash AND threshold: 8
- Union-Find connected components
- AI-assisted visual verification of selected pairs
- Targeted group quality control

## 3. Dataset Preparation

- Original images: 3506
- Original groups: 2219
- Excluded conflicting images: 7
- Retained images: 3499
- Retained groups: 2218

No raw images were deleted or relabelled.

## 4. Final Dataset Split

| Split | Images | Groups |
|---|---:|---:|
| Train | 2450 | 1550 |
| Validation | 526 | 333 |
| Test | 523 | 335 |
| Total | 3499 | 2218 |

All six classes are present in every split.

## 5. Leakage Analysis

| Metric | V1 | V2 |
|---|---:|---:|
| Cross-split OR candidates | 2056 | 578 |
| Cross-split AND candidates | 1325 | 0 |
| Cross-split confirmed duplicates | 32 | 0 |
| Confirmed exposed Test images | 20 | 0 |
| Potential Test exposure | 56.84% | 21.03% |

The comparison uses the retained image population
shared by V1 and V2, with the corresponding
split assignments.

## 6. Validation

- Group overlap: 0
- Exact SHA-256 overlap: 0
- Cross-split selected grouping edges: 0
- Cross-split confirmed duplicates: 0
- Remaining mixed-label groups: 0
- Baseline V1 manifest unchanged: True

## 7. Limitations

574 unverified cross-split candidates remain
outside the selected dual-hash grouping rule.

The absence of detected AND-rule leakage does not
establish complete dataset independence.

Related images remain within individual splits.
The Test split contains 523 images in 335 groups.

Patient-level independence and clinical label
correctness have not been established.

## 8. Dataset Fingerprints

Baseline V1 manifest SHA-256:
b5fcbd28a69ae17f6c54d127bbe9fcf48a569e487a923fbca5eef9eee30d1616

Dataset V2 manifest SHA-256:
6a230fe5f382bc36e25e7d0cc55a8190085fb1ac7461ba313aa4cd7d5d808efd

Dataset V2 group metadata SHA-256:
ef2cc3e76994b4ac0d03387ad48416c1c044f80d6cfac0cc9749801c77d92b2c

## 9. Next Step

Retrain Custom CNN, ResNet50 and CrossViT using
the frozen Dataset V2 manifest and the original
baseline training configuration.

Select the final model using Validation Macro F1.

Preserve all Baseline V1 checkpoints and results.
