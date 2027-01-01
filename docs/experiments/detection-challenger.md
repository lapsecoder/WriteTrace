# Detection challenger experiment

Keep final-v1 as the production default. The experimental model improves binary accuracy on MAGE test, HC3, clean RAID and the GPT-4 set. Paraphrased machine writing remains a weakness. The reduction in false flags comes partly from returning more mixed labels. Do not interpret scores as proof of authorship.

## Protocol

Run `python scripts/evaluate_challenger.py` from the repo root with the original processed data and Phase 2 and 3 feature caches. The local artifact and full metrics go to `ml/evaluation/runs/challenger`. Use `--reuse` only for an unchanged local training run. Load it with `Predictor(Path("ml/evaluation/runs/challenger"))` from ml.inference. No production files are replaced.

The candidate uses 141,356 MAGE training rows of at least 50 words, the same 89 features, 500 boosting iterations, feature subsampling and L2 regularization. Platt calibration uses 18,716 MAGE validation examples. A group-disjoint set of 28,306 validation examples determines the operating point. All results exclude texts under 50 words. These are existing benchmarks, not blind new data. GPT-4 and its paraphrase set share human examples. RAID paraphrase has only 350 human examples.

The binary rule maximizes validation accuracy under an FPR ceiling of 80% of baseline validation FPR. Baseline uses final-v1 at 0.5. Control changes only its threshold to 0.58274. Challenger uses new weights at 0.5. Conservative uses the new weights at 0.57312.

After examining the existing label results, I added an exploratory display rule. The upper end of the mixed band rises from 0.60 to 0.66674 using validation human scores to target a 20% relative reduction in false machine labels. The lower end stays at 0.40. This is a caution policy, not a fitted uncertainty interval. Validate on fresh, representative human samples before release.

## Results

All values after N are percentages. Binary FPR and recall use the binary threshold. Human flagged and AI flagged count scores above the mixed band within each class. Mixed is the share of all eligible documents receiving a mixed label.

| Set | Policy | N | Accuracy | FPR | Recall | Human flagged | AI flagged | Mixed | ROC AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| validation | baseline | 28306 | 89.99 | 14.15 | 92.23 | 10.57 | 89.75 | 5.67 | 96.48 |
| validation | control | 28306 | 89.74 | 11.15 | 90.22 | 10.57 | 89.75 | 5.67 | 96.48 |
| validation | challenger | 28306 | 90.40 | 13.82 | 92.68 | 10.61 | 90.46 | 5.13 | 96.73 |
| validation | conservative | 28306 | 90.24 | 11.31 | 91.08 | 8.45 | 88.61 | 7.09 | 96.73 |
| test | baseline | 47143 | 90.12 | 13.28 | 91.99 | 9.80 | 89.36 | 5.81 | 96.59 |
| test | control | 47143 | 89.85 | 10.17 | 89.86 | 9.80 | 89.36 | 5.81 | 96.59 |
| test | challenger | 47143 | 90.49 | 12.85 | 92.33 | 9.51 | 90.14 | 5.21 | 96.81 |
| test | conservative | 47143 | 90.32 | 10.36 | 90.69 | 7.48 | 88.34 | 7.09 | 96.81 |
| ood_gpt | baseline | 1518 | 61.99 | 31.27 | 55.26 | 26.25 | 45.92 | 12.98 | 68.68 |
| ood_gpt | control | 1518 | 60.41 | 26.91 | 47.76 | 26.25 | 45.92 | 12.98 | 68.68 |
| ood_gpt | challenger | 1518 | 63.83 | 30.87 | 58.55 | 27.04 | 50.66 | 11.40 | 70.20 |
| ood_gpt | conservative | 1518 | 62.12 | 28.23 | 52.50 | 24.14 | 44.74 | 15.81 | 70.20 |
| ood_gpt_para | baseline | 2343 | 51.09 | 31.27 | 42.65 | 26.25 | 35.02 | 13.49 | 61.53 |
| ood_gpt_para | control | 2343 | 48.31 | 26.91 | 36.47 | 26.25 | 35.02 | 13.49 | 61.53 |
| ood_gpt_para | challenger | 2343 | 51.77 | 30.87 | 43.47 | 27.04 | 36.47 | 12.21 | 61.56 |
| ood_gpt_para | conservative | 2343 | 49.51 | 28.23 | 38.86 | 24.14 | 32.18 | 16.05 | 61.56 |
| hc3 | baseline | 60771 | 76.07 | 32.15 | 87.16 | 25.31 | 82.97 | 11.23 | 88.31 |
| hc3 | control | 60771 | 77.93 | 26.48 | 83.87 | 25.31 | 82.97 | 11.23 | 88.31 |
| hc3 | challenger | 60771 | 76.82 | 31.49 | 88.05 | 24.95 | 84.27 | 10.50 | 88.96 |
| hc3 | conservative | 60771 | 78.47 | 26.70 | 85.45 | 21.05 | 81.28 | 14.01 | 88.96 |
| raid_clean | baseline | 15768 | 76.17 | 26.49 | 78.84 | 21.36 | 74.72 | 9.94 | 84.88 |
| raid_clean | control | 15768 | 76.70 | 22.15 | 75.55 | 21.36 | 74.72 | 9.94 | 84.88 |
| raid_clean | challenger | 15768 | 76.19 | 27.37 | 79.77 | 22.04 | 75.68 | 9.61 | 85.11 |
| raid_clean | conservative | 15768 | 76.66 | 23.48 | 76.81 | 18.75 | 72.73 | 12.73 | 85.11 |
| raid_paraphrase | baseline | 8064 | 69.41 | 42.00 | 69.92 | 33.14 | 63.94 | 11.83 | 71.49 |
| raid_paraphrase | control | 8064 | 65.03 | 34.57 | 65.01 | 33.14 | 63.94 | 11.83 | 71.49 |
| raid_paraphrase | challenger | 8064 | 70.70 | 41.71 | 71.26 | 34.00 | 65.47 | 10.93 | 71.90 |
| raid_paraphrase | conservative | 8064 | 66.98 | 36.00 | 67.11 | 30.29 | 60.94 | 15.41 | 71.90 |
