# Phase 10 follow-up — testing two conservative corrections

Keep final-v1 in production. This experiment has two different starting points. The first correction tries to avoid losses against production. The second tries to improve [the previous Phase 10 candidate](phase10-false-positives.md) further. A gain against one baseline cannot establish a gain against the other.

## Method

A new case-sensitive word and punctuation classifier uses binary hashed unigrams and bigrams. The training set is the existing 141,356 eligible MAGE training documents. Each training domain retains its original total weight, divided equally between its human and generated examples. A repeated feature activates its bin once. Hash collisions are possible. The new model uses no evaluation examples for fitting.

- **Production correction** starts with final-v1. For ordinary prose, the new classifier needs a margin below −7 or above +7, the weighted blend must be below 0.1 or above 0.9 respectively, and the separate style model must agree outside the 0.4–0.6 mixed band. In this case the new classifier contributes 20% of the score. Short-line layouts retain the original score. Numbered multi-speaker dialogue uses a separate rule. The original score retains 90% weight, with 10% from the prior weighted model run without speaker tags. If fewer than 50 words remain, the original score is kept.
- **Extension** starts with the second Phase 10 candidate. It retains the existing rules for short lines and transcripts. For other prose the new classifier contributes 20% only when its margin is outside ±7 and the prior weighted model agrees below 0.2 or above 0.8. This version inherits errors of the second candidate.

The 50-word gate, 0.5 binary cutoff and strict machine label boundary above 0.6 remain unchanged. None of these combined scores has independent probability calibration. The production correction and extension share components, so agreement between models does not indicate independent evidence.

## Evaluation design

The existing evaluations informed exploratory comparisons of score weights, tag removal and margin thresholds. This includes all three earlier RAID samples. The held-out MAGE comparison used a seeded shuffle of the raw test CSV. It excluded texts sharing the first or last 12 whitespace-separated words, ignoring case, with the processed splits, prior evaluation texts or already selected texts. It retained English texts of 50–500 words, balancing the two classes within each domain up to 60 each. This check cannot rule out near-duplicates with changed openings and endings.

The 782 retained texts include 391 human and 391 generated documents from eight domains. The production correction was fixed before checking the additional sample. The extension was developed later, after viewing results for other scoring methods on those texts. The additional sample is from the same corpus as training and contains only two human Yelp examples. It does not independently verify medical, transcript or poetry performance.

## Outcome

Across 113 overall, domain and generator comparisons, the production correction matched or improved production on all five checks. The extension matched or improved the second candidate on those same checks. Neither passed against all baselines. Each comparison tests accuracy, binary recall, visible machine recall, binary human false-positive rate and visible human machine-label rate. Subgroups overlap. These observed results cannot guarantee future performance.

Each cell shows human false positives / correct AI detections at the binary threshold. Lower first counts and higher second counts are better. The GPT-4 rows share the same human texts.

| Sample | Production | Production correction | Second candidate | Extension |
|---|---:|---:|---:|---:|
| validation | 1407 / 16935 | 1407 / 16940 | 1036 / 17296 | 1033 / 17303 |
| MAGE | 2219 / 27992 | 2215 / 28003 | 1706 / 28659 | 1702 / 28666 |
| GPT-4 | 237 / 420 | 235 / 426 | 228 / 454 | 228 / 454 |
| GPT-4 paraphrase | 237 / 676 | 235 / 679 | 228 / 713 | 228 / 713 |
| HC3 | 11222 / 22543 | 11217 / 22568 | 9117 / 23664 | 9109 / 23691 |
| RAID clean | 2091 / 6207 | 2091 / 6212 | 1880 / 6344 | 1877 / 6347 |
| RAID paraphrase | 147 / 5394 | 147 / 5394 | 127 / 5502 | 127 / 5504 |
| 420 pairs | 137 / 323 | 137 / 323 | 127 / 342 | 127 / 342 |
| 380 pairs | 107 / 287 | 107 / 287 | 104 / 299 | 104 / 300 |
| 68 sources | 13 / 180 | 13 / 180 | 11 / 188 | 11 / 188 |
| Additional MAGE | 97 / 361 | 97 / 361 | 84 / 372 | 84 / 372 |

### Previously failing slices

- On HC3 medicine, the production correction retained 343 false positives and increased AI detections from 1,281 to 1,282. The extension reduced the second candidate from 361 to 360 false positives, still above production.
- On GPT-4 dialogue, the production correction reduced false positives from 79 to 77 and increased AI detections from 77 to 83. Four human errors were corrected but two new ones appeared. On the corresponding paraphrase set, AI detections rose from 123 to 126. The extension retained the prior 95 false positives.
- On paraphrased poetry, the production correction matched the live counts of 13 false positives and 566 detections. The extension retained 10 false positives and 538 detections, missing 28 additional AI texts compared with production.
- Both corrections matched their respective starting points on the additional MAGE sample for binary decisions in aggregate. There is no demonstrated reduction in false positives on those new texts.

## Reproduction

Prepare the [earlier Phase 10 runs](phase10-false-positives.md) first. Run these commands from the repository root with the local research dependencies and datasets.

~~~powershell
python scripts/balanced_lexical.py
python scripts/balanced_lexical.py --reuse
Get-Content -Raw sample.txt | python scripts/balanced_lexical.py --score
~~~

The first command trains and evaluates. The second repeats evaluation with the existing trained model. The last scores one document locally. The experimental score and label refer to the production correction. The extended score refers to the second correction. The generated model and aggregate metrics stay under the ignored ml/evaluation/runs/phase10/balanced directory. No production artifact or API changes.
