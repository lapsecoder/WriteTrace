# Phase 3 follow-up — combining writing style with word usage

## Evaluation design

The target is fewer human false positives without sacrificing detection accuracy. To guard against hiding missed detections, check binary accuracy, machine recall, human false-positive rate, the rate of visible machine labels among human documents and the rate of visible machine labels among AI documents. Compare against both final-v1 and the previous conservative challenger, separately by benchmark. A single regression blocks automatic promotion. All percentages are sample estimates. These reused benchmarks cannot establish statistical non-inferiority on future writing.

Both experiments fit a hashed unigram and bigram logistic classifier on the 141,356 MAGE training documents with at least 50 words. Punctuation is tokenized separately. The stack combines this classifier and the prior 89-feature challenger's raw margin using logistic regression on the existing 18,716 calibration rows. The remaining 28,306 group-disjoint validation rows set recall constraints. Evaluation labels never enter training or threshold calibration. The second, exploratory training run was motivated by observed domain failures. It scales training weights by the square root of inverse within-domain class frequency, normalized to mean one. Inference needs no domain label.

- **Live** uses final-v1. **Previous** uses the conservative Phase 3 challenger.
- **Blend** and **weighted** use the live binary threshold of 0.50 and mixed range of 0.40 through 0.60. The only difference between them is the training weights and resulting fitted coefficients.
- **Strict** uses the highest validation cutoffs preserving at least the larger reference true-positive count for each of binary and displayed decisions. Cutoffs cannot exceed the previous challenger's. Meeting this constraint on validation does not guarantee it holds elsewhere.
- All rows exclude texts below 50 words. FP counts use the binary threshold, including decisions inside the mixed band. Human flagged and AI flagged measure the percentage above the upper mixed boundary within each class. Mixed uses all eligible examples. Accuracy and recall use binary decisions. Values after FP are percentages.
- GPT-4 and paraphrased GPT-4 share the same human documents. Avoid pooling these results. In the RAID paraphrase slice only 350 rows are human. Small domain counts also make individual percentages volatile.

## Reproduction

Run from the repository root with the existing data, feature caches and candidate dependencies. The first command is only necessary if the prior challenger is missing.

```powershell
python scripts/evaluate_challenger.py
python scripts/evaluate_blend.py
python scripts/evaluate_blend.py --weighted
python scripts/report_blend.py
Get-Content -Raw sample.txt | python scripts/score_blend.py
```

The scoring command reads a single document from standard input. Add `--weighted` or `--conservative` to select a variant. Local models and score arrays are under `ml/evaluation/runs/` and excluded from Git. Only use trusted locally generated model files. Neither the deployed model nor the public API changes.

## Decision

Keep production unchanged. Prioritize the weighted blend at the live cutoffs for independent validation. It improves accuracy, binary recall and displayed machine recall over both references on every benchmark. FPR falls versus both references on four of six sets. The 758 human texts shared across GPT-4 sets are the exception. False positives rise from 214 with the prior challenger and 237 with live to 253. A stricter threshold sacrifices recall on RAID and accuracy on RAID paraphrases.

Within MAGE, weighting reduced roct false positives from 62 to 42 relative to the unweighted blend, still above 25 live. On hswag, 26 of 29 human samples were flagged compared with 21 live. This is a severe failure even though total accuracy on that subset is high. Add independent, group-separated human narratives and short-form continuations to the next development corpus. Keep fresh examples locked for testing. Avoid further threshold selection on these reused benchmarks.

## Benchmark results

| Set | Model | N | Human N | FP | Accuracy | FPR | Recall | Human flagged | AI flagged | Mixed | AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| validation | live | 28306 | 9944 | 1407 | 89.99 | 14.15 | 92.23 | 10.57 | 89.75 | 5.67 | 96.48 |
| validation | previous | 28306 | 9944 | 1125 | 90.24 | 11.31 | 91.08 | 8.45 | 88.61 | 7.09 | 96.73 |
| validation | blend | 28306 | 9944 | 883 | 93.74 | 8.88 | 95.16 | 6.83 | 93.72 | 3.34 | 98.40 |
| validation | weighted | 28306 | 9944 | 861 | 93.88 | 8.66 | 95.26 | 6.80 | 93.80 | 3.15 | 98.45 |
| validation | blend strict | 28306 | 9944 | 734 | 93.62 | 7.38 | 94.16 | 5.65 | 92.56 | 4.50 | 98.40 |
| validation | weighted strict | 28306 | 9944 | 731 | 93.65 | 7.35 | 94.19 | 5.56 | 92.71 | 4.29 | 98.45 |
| test | live | 47143 | 16712 | 2219 | 90.12 | 13.28 | 91.99 | 9.80 | 89.36 | 5.81 | 96.59 |
| test | previous | 47143 | 16712 | 1731 | 90.32 | 10.36 | 90.69 | 7.48 | 88.34 | 7.09 | 96.81 |
| test | blend | 47143 | 16712 | 1459 | 93.81 | 8.73 | 95.20 | 6.85 | 93.70 | 3.16 | 98.46 |
| test | weighted | 47143 | 16712 | 1450 | 93.84 | 8.68 | 95.22 | 6.83 | 93.84 | 3.06 | 98.50 |
| test | blend strict | 47143 | 16712 | 1234 | 93.63 | 7.38 | 94.18 | 5.65 | 92.65 | 4.26 | 98.46 |
| test | weighted strict | 47143 | 16712 | 1224 | 93.72 | 7.32 | 94.29 | 5.59 | 92.79 | 4.17 | 98.50 |
| ood_gpt | live | 1518 | 758 | 237 | 61.99 | 31.27 | 55.26 | 26.25 | 45.92 | 12.98 | 68.68 |
| ood_gpt | previous | 1518 | 758 | 214 | 62.12 | 28.23 | 52.50 | 24.14 | 44.74 | 15.81 | 70.20 |
| ood_gpt | blend | 1518 | 758 | 255 | 66.67 | 33.64 | 66.97 | 29.68 | 60.92 | 9.22 | 74.23 |
| ood_gpt | weighted | 1518 | 758 | 253 | 66.86 | 33.38 | 67.11 | 29.16 | 60.92 | 9.62 | 74.62 |
| ood_gpt | blend strict | 1518 | 758 | 234 | 65.81 | 30.87 | 62.50 | 26.12 | 55.79 | 13.57 | 74.23 |
| ood_gpt | weighted strict | 1518 | 758 | 230 | 66.47 | 30.34 | 63.29 | 26.25 | 57.63 | 12.71 | 74.62 |
| ood_gpt_para | live | 2343 | 758 | 237 | 51.09 | 31.27 | 42.65 | 26.25 | 35.02 | 13.49 | 61.53 |
| ood_gpt_para | previous | 2343 | 758 | 214 | 49.51 | 28.23 | 38.86 | 24.14 | 32.18 | 16.05 | 61.56 |
| ood_gpt_para | blend | 2343 | 758 | 255 | 55.74 | 33.64 | 50.66 | 29.68 | 43.97 | 11.78 | 65.43 |
| ood_gpt_para | weighted | 2343 | 758 | 253 | 56.17 | 33.38 | 51.17 | 29.16 | 44.61 | 11.65 | 65.79 |
| ood_gpt_para | blend strict | 2343 | 758 | 234 | 53.27 | 30.87 | 45.68 | 26.12 | 39.18 | 16.18 | 65.43 |
| ood_gpt_para | weighted strict | 2343 | 758 | 230 | 54.03 | 30.34 | 46.56 | 26.25 | 39.43 | 16.09 | 65.79 |
| hc3 | live | 60771 | 34906 | 11222 | 76.07 | 32.15 | 87.16 | 25.31 | 82.97 | 11.23 | 88.31 |
| hc3 | previous | 60771 | 34906 | 9320 | 78.47 | 26.70 | 85.45 | 21.05 | 81.28 | 14.01 | 88.96 |
| hc3 | blend | 60771 | 34906 | 7585 | 84.70 | 21.73 | 93.38 | 17.60 | 91.24 | 6.53 | 94.87 |
| hc3 | weighted | 60771 | 34906 | 7602 | 84.84 | 21.78 | 93.77 | 17.77 | 91.72 | 6.42 | 95.04 |
| hc3 | blend strict | 60771 | 34906 | 6517 | 85.83 | 18.67 | 91.89 | 14.93 | 89.49 | 8.81 | 94.87 |
| hc3 | weighted strict | 60771 | 34906 | 6566 | 85.93 | 18.81 | 92.33 | 15.15 | 90.13 | 8.60 | 95.04 |
| raid_clean | live | 15768 | 7895 | 2091 | 76.17 | 26.49 | 78.84 | 21.36 | 74.72 | 9.94 | 84.88 |
| raid_clean | previous | 15768 | 7895 | 1854 | 76.66 | 23.48 | 76.81 | 18.75 | 72.73 | 12.73 | 85.11 |
| raid_clean | blend | 15768 | 7895 | 1486 | 81.08 | 18.82 | 80.97 | 15.05 | 77.99 | 6.85 | 89.32 |
| raid_clean | weighted | 15768 | 7895 | 1452 | 81.14 | 18.39 | 80.67 | 14.36 | 77.86 | 6.82 | 89.46 |
| raid_clean | blend strict | 15768 | 7895 | 1263 | 81.26 | 16.00 | 78.51 | 12.50 | 75.85 | 9.19 | 89.32 |
| raid_clean | weighted strict | 15768 | 7895 | 1221 | 81.56 | 15.47 | 78.59 | 12.15 | 75.64 | 9.04 | 89.46 |
| raid_paraphrase | live | 8064 | 350 | 147 | 69.41 | 42.00 | 69.92 | 33.14 | 63.94 | 11.83 | 71.49 |
| raid_paraphrase | previous | 8064 | 350 | 126 | 66.98 | 36.00 | 67.11 | 30.29 | 60.94 | 15.41 | 71.90 |
| raid_paraphrase | blend | 8064 | 350 | 117 | 70.81 | 33.43 | 71.00 | 23.14 | 66.27 | 9.93 | 77.82 |
| raid_paraphrase | weighted | 8064 | 350 | 104 | 71.06 | 29.71 | 71.09 | 22.00 | 66.11 | 9.76 | 78.15 |
| raid_paraphrase | blend strict | 8064 | 350 | 91 | 67.88 | 26.00 | 67.60 | 19.43 | 62.35 | 13.84 | 77.82 |
| raid_paraphrase | weighted strict | 8064 | 350 | 86 | 68.06 | 24.57 | 67.72 | 19.14 | 62.21 | 13.62 | 78.15 |

## MAGE test by domain

| Set | Model | N | Human N | FP | Accuracy | FPR | Recall | Human flagged | AI flagged | Mixed | AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cmv | live | 4033 | 1235 | 124 | 93.48 | 10.04 | 95.03 | 7.69 | 93.17 | 3.77 | 98.25 |
| cmv | previous | 4033 | 1235 | 107 | 93.01 | 8.66 | 93.75 | 6.72 | 92.10 | 4.84 | 98.27 |
| cmv | blend | 4033 | 1235 | 91 | 96.31 | 7.37 | 97.93 | 5.75 | 96.71 | 2.01 | 99.30 |
| cmv | weighted | 4033 | 1235 | 88 | 96.31 | 7.13 | 97.82 | 5.59 | 96.64 | 2.16 | 99.33 |
| eli5 | live | 6054 | 2791 | 426 | 88.40 | 15.26 | 91.54 | 11.90 | 88.88 | 6.00 | 96.13 |
| eli5 | previous | 6054 | 2791 | 330 | 89.08 | 11.82 | 89.86 | 9.03 | 87.16 | 7.95 | 96.34 |
| eli5 | blend | 6054 | 2791 | 209 | 93.38 | 7.49 | 94.12 | 6.02 | 92.31 | 3.29 | 98.43 |
| eli5 | weighted | 6054 | 2791 | 216 | 93.41 | 7.74 | 94.39 | 6.31 | 93.04 | 2.94 | 98.48 |
| hswag | live | 2748 | 29 | 21 | 95.49 | 72.41 | 96.21 | 65.52 | 94.59 | 3.02 | 91.27 |
| hswag | previous | 2748 | 29 | 27 | 95.01 | 93.10 | 95.95 | 75.86 | 94.19 | 3.68 | 86.36 |
| hswag | blend | 2748 | 29 | 27 | 97.89 | 93.10 | 98.86 | 93.10 | 98.49 | 0.55 | 85.17 |
| hswag | weighted | 2748 | 29 | 26 | 97.63 | 89.66 | 98.57 | 86.21 | 98.05 | 0.98 | 88.13 |
| roct | live | 3807 | 356 | 25 | 96.85 | 7.02 | 97.25 | 5.06 | 95.91 | 2.39 | 99.19 |
| roct | previous | 3807 | 356 | 15 | 96.61 | 4.21 | 96.70 | 3.37 | 95.65 | 2.76 | 99.18 |
| roct | blend | 3807 | 356 | 62 | 97.08 | 17.42 | 98.58 | 11.24 | 97.88 | 2.08 | 98.94 |
| roct | weighted | 3807 | 356 | 42 | 97.24 | 11.80 | 98.17 | 7.87 | 97.51 | 1.73 | 99.07 |
| sci_gen | live | 4009 | 1316 | 187 | 88.18 | 14.21 | 89.34 | 9.80 | 86.74 | 6.73 | 95.03 |
| sci_gen | previous | 4009 | 1316 | 139 | 88.20 | 10.56 | 87.60 | 7.45 | 84.40 | 9.10 | 95.42 |
| sci_gen | blend | 4009 | 1316 | 113 | 92.12 | 8.59 | 92.46 | 6.31 | 89.94 | 4.74 | 97.63 |
| sci_gen | weighted | 4009 | 1316 | 108 | 92.02 | 8.21 | 92.13 | 6.23 | 89.94 | 4.27 | 97.66 |
| squad | live | 5562 | 2761 | 312 | 88.98 | 11.30 | 89.25 | 8.00 | 86.25 | 6.72 | 95.84 |
| squad | previous | 5562 | 2761 | 250 | 89.52 | 9.05 | 88.11 | 6.12 | 85.83 | 7.59 | 96.00 |
| squad | blend | 5562 | 2761 | 213 | 93.04 | 7.71 | 93.79 | 5.61 | 92.43 | 3.38 | 98.32 |
| squad | weighted | 5562 | 2761 | 228 | 93.10 | 8.26 | 94.43 | 6.27 | 93.11 | 3.22 | 98.39 |
| tldr | live | 3766 | 900 | 277 | 86.11 | 30.78 | 91.42 | 22.56 | 88.03 | 8.98 | 92.37 |
| tldr | previous | 3766 | 900 | 208 | 86.67 | 23.11 | 89.74 | 17.11 | 86.64 | 10.70 | 93.13 |
| tldr | blend | 3766 | 900 | 241 | 91.56 | 26.78 | 97.31 | 22.67 | 95.88 | 4.38 | 96.81 |
| tldr | weighted | 3766 | 900 | 223 | 91.69 | 24.78 | 96.86 | 20.11 | 95.15 | 4.57 | 96.92 |
| wp | live | 5170 | 1763 | 145 | 93.38 | 8.22 | 94.22 | 6.30 | 92.25 | 3.68 | 98.18 |
| wp | previous | 5170 | 1763 | 108 | 93.60 | 6.13 | 93.45 | 5.05 | 91.58 | 4.45 | 98.44 |
| wp | blend | 5170 | 1763 | 89 | 95.96 | 5.05 | 96.48 | 4.03 | 95.04 | 2.07 | 99.23 |
| wp | weighted | 5170 | 1763 | 86 | 95.90 | 4.88 | 96.30 | 3.80 | 94.95 | 2.05 | 99.25 |
| xsum | live | 5404 | 1555 | 315 | 86.60 | 20.26 | 89.37 | 15.37 | 85.45 | 8.18 | 93.45 |
| xsum | previous | 5404 | 1555 | 254 | 86.44 | 16.33 | 87.56 | 11.51 | 84.31 | 9.73 | 93.83 |
| xsum | blend | 5404 | 1555 | 221 | 91.51 | 14.21 | 93.82 | 11.77 | 92.28 | 4.09 | 97.05 |
| xsum | weighted | 5404 | 1555 | 204 | 91.62 | 13.12 | 93.53 | 10.68 | 91.84 | 3.98 | 97.14 |
| yelp | live | 6590 | 4006 | 387 | 88.27 | 9.66 | 85.06 | 6.76 | 81.19 | 6.59 | 94.94 |
| yelp | previous | 6590 | 4006 | 293 | 88.88 | 7.31 | 82.97 | 4.79 | 80.26 | 7.78 | 95.21 |
| yelp | blend | 6590 | 4006 | 193 | 92.25 | 4.82 | 87.69 | 3.57 | 84.75 | 3.69 | 97.56 |
| yelp | weighted | 6590 | 4006 | 229 | 92.34 | 5.72 | 89.32 | 4.34 | 87.42 | 3.66 | 97.69 |
