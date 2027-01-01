# Phase 7 reliability review

Keep the deployed final-v1 model and its existing thresholds. The candidate improved accuracy and recall over production on every benchmark, but flagged more human writing on the shared GPT-4 human sample. The two GPT-4 rows reuse those human examples. They represent one false-positive regression, counted twice in the table. Against the previous weighted blend the candidate regressed on at least one tracked metric in each comparison.

## Offline results

Each cell gives production / candidate in percent. Binary false positives count human scores at or above 0.5. Visible flags count human scores above 0.6 because the inclusive 0.4–0.6 band is undecided.

| Dataset | Accuracy | Binary false positives | AI recall | Visible human flags |
| --- | ---: | ---: | ---: | ---: |
| MAGE | 90.12 / 93.92 | 13.28 / 8.74 | 91.99 / 95.38 | 9.80 / 6.79 |
| HC3 | 76.07 / 84.74 | 32.15 / 22.02 | 87.16 / 93.87 | 25.31 / 17.77 |
| RAID clean | 76.17 / 81.23 | 26.49 / 18.45 | 78.84 / 80.91 | 21.36 / 14.43 |
| GPT-4 | 61.99 / 66.86 | 31.27 / 33.91 | 55.26 / 67.63 | 26.25 / 29.02 |
| GPT-4 paraphrase | 51.09 / 56.21 | 31.27 / 33.91 | 42.65 / 51.48 | 26.25 / 29.02 |
| RAID paraphrase | 69.41 / 71.11 | 42.00 / 30.86 | 69.92 / 71.20 | 33.14 / 22.57 |

The candidate uses logistic regression on the production log odds and two raw margins from the weighted style and lexical models. It fits only on the 28,306 MAGE validation examples. These evaluation sets have informed earlier model comparisons. Verify any future replacement on fresh held-out data before release.

## Reproduction

With the existing local datasets and model artifacts, prepare the caches as described in [the prior blend experiment](detection-blend.md). Run from the repository root.

~~~sh
python scripts/evaluate_challenger.py
python scripts/evaluate_blend.py --weighted
python scripts/reliability.py
~~~

Only the last command is needed with the weighted caches in place. It checks both baselines against saved metrics and writes local results to ml/evaluation/runs/reliability. Only aggregate production counts go into frontend/src/lib/benchmark-counts.json. Each pair lists human then AI counts.

## Reading the results

The interface shows how often each known class received the displayed label. For example, 695 of 16,712 human MAGE texts received the strongest machine label. This rate cannot tell you the chance that a particular submission was misclassified. The comparisons are hidden on abstention or incompatible model settings.

For texts of at least 50 words, the repetition warning appears when at least half of overlapping eight-word sequences are duplicates after case folding. Repeated refrains and templates can trigger it. It changes neither the score nor the evidence gate.
