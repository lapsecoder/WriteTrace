# Phase 10 false-positive evaluation

**Keep final-v1 in production.** The local candidate reduced binary false positives and improved accuracy and machine recall on each benchmark overall. Some individual domains regressed. On the fresh sample the difference amounted to just two fewer false positives among 380 human documents. Four previously flagged human texts were corrected and two previously correct human texts were flagged. This small difference cannot establish a general improvement.

## First candidate

Use 75% of the production score and 25% of the [weighted style and lexical model](detection-blend.md) score. Preserve final-v1 for layouts with at least five nonempty lines averaging fewer than 12 whitespace-separated tokens per line. This precaution addresses the [prior poetry regression](paired-raid-dialogue.md). It can also capture lists and wrapped prose. Reformatting can change which model contributes. No genre or source label enters scoring. The combination is an experimental score without a separately fitted probability calibrator.

The 50-word evidence gate, binary cutoff of 0.5 and inclusive mixed band of 0.4 through 0.6 stay fixed. A machine label is displayed above 0.6. The five checks require accuracy, binary recall and displayed machine recall to hold or improve, with neither human flag rate increasing. The release check also requires fewer binary false positives in each overall comparison and checks the five measures in every available two-class domain. These are observed sample comparisons without a statistical non-inferiority guarantee.

## Results

Each cell gives final-v1 / candidate. Counts are binary false positives. The remaining columns are percentages. The last two columns measure displayed machine labels within each true class.

| Sample | FP | Accuracy | Human FP rate | AI recall | Human flagged | AI flagged |
|---|---:|---:|---:|---:|---:|---:|
| MAGE test | 2219 / 1862 | 90.12 / 91.71 | 13.28 / 11.14 | 91.99 / 93.28 | 9.80 / 7.81 | 89.36 / 90.85 |
| HC3 | 11222 / 10020 | 76.07 / 79.14 | 32.15 / 28.71 | 87.16 / 89.72 | 25.31 / 21.35 | 82.97 / 85.60 |
| GPT-4 | 237 / 234 | 61.99 / 63.77 | 31.27 / 30.87 | 55.26 / 58.42 | 26.25 / 25.46 | 45.92 / 49.61 |
| GPT-4 paraphrase | 237 / 234 | 51.09 / 52.50 | 31.27 / 30.87 | 42.65 / 44.54 | 26.25 / 25.46 | 35.02 / 35.02 |
| RAID clean | 2091 / 1961 | 76.17 / 77.59 | 26.49 / 24.84 | 78.84 / 80.03 | 21.36 / 19.33 | 74.72 / 75.74 |
| RAID paraphrase | 147 / 133 | 69.41 / 70.32 | 42.00 / 38.00 | 69.92 / 70.70 | 33.14 / 29.71 | 63.94 / 64.62 |
| Prior RAID pairs | 137 / 130 | 72.14 / 74.40 | 32.62 / 30.95 | 76.90 / 79.76 | 25.95 / 25.24 | 73.57 / 74.76 |
| Fresh RAID pairs | 107 / 105 | 73.68 / 75.26 | 28.16 / 27.63 | 75.53 / 78.16 | 23.42 / 22.11 | 70.00 / 71.58 |

The six existing benchmarks and earlier pairs informed exploration of alternative weights, score combinations and layout rules. They are development evidence. Both GPT-4 benchmarks use the same 758 human examples. Avoid pooling them.

## Fresh evaluation and remaining failures

The rule was fixed before checking new predictions. The RAID sample excludes source IDs from the original evaluation and earlier paired check. It takes up to 60 eligible clean human/GPT-4 pairs per domain in source-ID order, 50–500 words per text. Whole pairs are removed for exact normalized duplicates within the sample or overlap with prior pairs, RAID evaluation, MAGE train/validation/test and GPT-4 sets, or HC3. This left 380 of 386 pairs. Near duplicates remain possible. This is a fresh sample from a familiar corpus. It cannot establish performance for non-native writers or unseen generators.

Changes in counts below are candidate minus production. Negative human counts and positive AI counts are improvements.

| Domain | Pairs | Human FP | AI detected | Human flagged | AI flagged |
|---|---:|---:|---:|---:|---:|
| Abstracts | 60 | 0 | +1 | 0 | 0 |
| Books | 55 | −2 | 0 | −1 | +1 |
| News | 31 | −1 | +2 | +1 | 0 |
| Poetry | 55 | 0 | 0 | 0 | −1 |
| Recipes | 59 | +1 | −1 | −1 | 0 |
| Reddit | 60 | 0 | +6 | −2 | +5 |
| Wiki | 60 | 0 | +2 | −2 | +1 |

The previous benchmarks also had domain regressions. HC3 medicine had ten additional binary false positives. RAID paraphrase lost 13 binary detections on poetry and 12 on wiki. Additional failed slices include MAGE hswag and roct, clean RAID books and Reddit, paraphrased recipes and earlier paired Reddit. Preserve this evaluation as development data for future changes and reserve another untouched sample before promotion.

## Reproduce locally

Use the existing Python research environment, local datasets and artifacts from the [weighted blend](detection-blend.md) and [paired RAID evaluation](paired-raid-dialogue.md). The evaluation reads the local labelled RAID training CSV on first use. No hosted API or new dependency is required.

~~~powershell
python scripts/phase10.py --previous
python scripts/phase10.py
Get-Content -Raw sample.txt | python scripts/phase10.py --score
~~~

The first command reproduces the initial candidate in metrics.json. The second evaluates the refinement below and writes refined.json. Both print the release check and store results under the ignored ml/evaluation/runs/phase10 directory. The final command evaluates one document with all three scorers locally. No model, benchmark counts, API output or frontend behavior changes in production.


## Second candidate

**Production stays on final-v1.** The refined candidate gives the weighted classifier 40% influence on prose and 30% on numbered dialogue. It keeps the short-line exception, 50-word gate and display thresholds. The dialogue limit addresses an observed increase in human flags at a uniform 40%. The format rules can still be affected by reformatting. The blended scores have no independent calibration.

We explored both probability and log-odds combinations using the existing sets, including both earlier paired checks. They are all development data for this comparison. Each benchmark overall had fewer binary false positives and higher binary accuracy and recall than the first candidate. The release check also compares displayed machine labels and the available domain and generator slices against **both** baselines.

Each cell shows the first candidate followed by the refinement. The two GPT-4 rows share the same humans.

| Sample | Human FP | Accuracy (%) | AI recall (%) | Human flagged (%) | AI flagged (%) |
|---|---:|---:|---:|---:|---:|
| MAGE | 1862 / 1706 | 91.71 / 92.62 | 93.28 / 94.18 | 7.81 / 6.81 | 90.85 / 91.75 |
| HC3 | 10020 / 9117 | 79.14 / 81.38 | 89.72 / 91.49 | 21.35 / 19.29 | 85.60 / 87.39 |
| GPT-4 | 234 / 228 | 63.77 / 64.82 | 58.42 / 59.74 | 25.46 / 24.14 | 49.61 / 50.26 |
| GPT-4 paraphrase | 234 / 228 | 52.50 / 53.05 | 44.54 / 44.98 | 25.46 / 24.14 | 35.02 / 35.02 |
| RAID clean | 1961 / 1880 | 77.59 / 78.38 | 80.03 / 80.58 | 19.33 / 18.24 | 75.74 / 76.43 |
| RAID paraphrase | 133 / 127 | 70.32 / 70.99 | 70.70 / 71.32 | 29.71 / 27.71 | 64.62 / 64.89 |
| 420 earlier pairs | 130 / 127 | 74.40 / 75.60 | 79.76 / 81.43 | 25.24 / 23.81 | 74.76 / 75.95 |
| 380 earlier pairs | 105 / 104 | 75.26 / 75.66 | 78.16 / 78.68 | 22.11 / 20.00 | 71.58 / 73.42 |
| 68 new sources | 12 / 11 | 88.24 / 90.07 | 90.20 / 92.16 | 14.71 / 13.24 | 87.25 / 88.24 |

### New source check

After fixing the weights we used the remaining eligible clean RAID training sources, excluding IDs from the RAID subset and both previous paired samples, including discarded pairs. Each source needed a human text and one generation from each of GPT-4, Mistral and Llama Chat. We applied the same length and duplicate filters to complete groups. The 68 sources comprise 39 wiki entries, 14 Reddit posts, 13 abstracts and two poems. No medical texts or recipes were represented. These are correlated samples from a known dataset, with three generated texts per human. Overall accuracy depends on that class mix.

| Outcome | Production | First candidate | Refinement |
|---|---:|---:|---:|
| Humans incorrectly flagged at the binary threshold | 13/68 | 12/68 | 11/68 |
| GPT-4 detected | 54/68 | 55/68 | 57/68 |
| Mistral detected | 68/68 | 68/68 | 68/68 |
| Llama Chat detected | 58/68 | 61/68 | 63/68 |

All five checks held on the new sample in aggregate and within its observed domains and generators. One fewer human flag compared with the first candidate is too small to establish general improvement. Reusing these sources to tune later candidates would invalidate them as independent evidence.

### Why the release check still blocks promotion

- HC3 medicine had 361 false positives among 976 human texts, up from 353 on the first candidate and 343 in production. Accuracy fell from 83.97% to 83.93%.
- On RAID paraphrased poetry the refinement detected 538 generated texts, down from 553 on the first candidate and 566 in production. Accuracy fell from 61.08% to 59.73%.
- On the GPT-4 dialogue subset the refinement increased human false positives from 93 to 95 even as it detected seven additional AI texts. The aggregate GPT-4 comparison conceals this increase.

The evaluator records all two-class domain comparisons and individual generator comparisons for multi-generator RAID sets. Each generator comparison reuses the same human pool within its benchmark. Do not sum human counts across generators.

See [the follow-up evaluation](phase10-guarded.md) for two additional corrections and the reserved MAGE comparison.
