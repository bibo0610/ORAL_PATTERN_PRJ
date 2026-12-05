# Dataset Quality Audit

## 1. Objective

Investigate near-duplicate images and potential data leakage
in the frozen Baseline V1 dataset.

## 2. Dataset Integrity

- Total images: 3506
- Training images: 2454
- Validation images: 526
- Testing images: 526
- Manifest SHA-256: b5fcbd28a69ae17f6c54d127bbe9fcf48a569e487a923fbca5eef9eee30d1616
- All image content hashes match the frozen manifest.

## 3. Methodology

- Exact-content SHA-256 verification
- 64-bit Perceptual Hash (pHash)
- 64-bit Difference Hash (dHash)
- Pairwise Hamming distance comparison
- Candidate search using an OR threshold of 8
- Priority-based manual visual verification

## 4. Near-duplicate Candidate Analysis

- Total checked pairs: 6,144,265
- Total candidate pairs: 4,259
- Within-split candidates: 2,203
- Cross-split candidates: 2,056

### Cross-split Distribution

- Train–Validation: 948
- Train–Test: 893
- Validation–Test: 215

## 5. Potential Test Set Exposure

- Total test images: 526
- Test images with Train candidates: 296
- Test images with Validation candidates: 163
- Test images with either candidate: 299
- Potential exposure rate: 56.84%

These values indicate suspicious image relationships,
not confirmed leakage for every candidate.

## 6. Manual Visual Verification

- Reviewed pairs: 16
- Confirmed near-duplicates: 12
- False-positive candidates: 4
- Confirmed Train–Test pairs: 12
- Confirmed unique Test images: 11
- Minimum confirmed Test exposure: 2.09%

The reviewed pairs were selected by priority rather than
random sampling. Their confirmation rate cannot be
generalised to the complete candidate population.

## 7. Limitations

- Perceptual hashes may produce false positives.
- Some transformed duplicates may remain undetected.
- Patient-level overlap has not been ruled out.
- The exact transformation history is unknown.
- Clinical label correctness has not been verified.
- Most candidate pairs have not been manually reviewed.

## 8. Impact on Baseline V1

The original ResNet50 experiment achieved:

- Validation Macro F1: 92.53%
- Test Accuracy: 96.39%
- Test Macro F1: 94.05%

Confirmed near-duplicate leakage indicates that the
independence of the original evaluation set is compromised.

These metrics remain valid records of the original
experiment but may overestimate generalisation performance.

## 9. Recommendations for Dataset V2

- Preserve the original Baseline V1 manifest and results.
- Investigate reliable near-duplicate grouping rules.
- Evaluate the risk of false-positive grouping.
- Handle conflicting labels conservatively.
- Perform group-based dataset splitting.
- Retrain and evaluate the models using the revised split.
- Treat the revised evaluation as exploratory because the
  original dataset has already been examined.
- Do not claim patient-level independence without metadata.

## 10. Conclusion

Near-duplicate data leakage was confirmed through manual
visual verification of selected Train–Test image pairs.

A revised group-based splitting strategy is recommended
to improve the reliability of subsequent experiments.
