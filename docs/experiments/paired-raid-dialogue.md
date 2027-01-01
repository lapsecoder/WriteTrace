# Paired RAID evaluation and dialogue sensitivity

## Release decision

Keep final-v1. The weighted model from [the blend experiment](detection-blend.md) makes fewer binary false positives overall, but it misses substantially more generated poems. Its visible machine-label recall declines even though binary recall rises slightly. The only change to the current inference path is a caution for numbered multi-speaker transcripts. The warning does not alter the input, the score or the label.

## Fresh paired check

Run `python scripts/paired_raid.py` with the original labelled RAID train CSV and local challenger and weighted blend artifacts. This is evaluation-only. The script excludes all source IDs previously used in the RAID evaluation subset. It takes the first eligible clean human and GPT-4 documents per source (50–500 words, at most 30,000 characters) and up to 60 complete pairs per domain sorted by source ID. The 420 pairs cover seven domains. All 840 normalized texts were distinct and none exactly matched MAGE train, validation or test. Near duplicates were not tested. This is a new sample from a known corpus. It is not representative of all writing or generators.

| Model | Accuracy | Human false positives | AI recall | Human machine labels | AI machine labels |
|---|---:|---:|---:|---:|---:|
| final-v1 | 72.14% | 137/420 | 76.90% | 25.95% | 73.57% |
| Conservative challenger | 72.38% | 122/420 | 73.81% | 23.10% | 69.29% |
| Weighted blend | 78.45% | 86/420 | 77.38% | 17.14% | 71.19% |

The first three measures use binary decisions. The last two count displayed machine labels above the mixed band within each class. The two additional binary detections do not establish non-inferiority. Each domain below has 60 human and 60 GPT-4 samples.

| Domain | Live FP | Weighted FP | Live AI detected | Weighted AI detected |
|---|---:|---:|---:|---:|
| Abstracts | 22 | 12 | 17 | 35 |
| Books | 14 | 10 | 53 | 55 |
| News | 15 | 7 | 55 | 57 |
| Poetry | 30 | 17 | 49 | 17 |
| Recipes | 36 | 25 | 58 | 59 |
| Reddit | 8 | 6 | 33 | 47 |
| Wiki | 12 | 9 | 58 | 55 |

## Transcript sensitivity

Run `python scripts/evaluate_dialogue.py` for the exploratory MAGE GPT-4 check. The original benchmark motivated the experiment. Both test sets share human examples. Only numbered speaker prefixes at the start of a transcript with multiple distinct speakers trigger preprocessing. Restrict every comparison to the same documents with at least 50 words both before and after stripping tags. This excludes four GPT-4 and seven paraphrase cases.

| Weighted input | GPT-4 accuracy | Human FPR | GPT-4 recall | Paraphrase accuracy | Paraphrase recall |
|---|---:|---:|---:|---:|---:|
| Original | 66.78% | 33.38% | 66.93% | 56.04% | 50.95% |
| Strip tags for lexical model only | 69.09% | 27.57% | 65.74% | 53.34% | 44.17% |
| Strip tags for both models | 69.55% | 26.52% | 65.61% | 53.94% | 44.55% |

On the 162 human dialogue samples alone, false positives fall from 140 to 88 when removing tags from both inputs. However, paraphrased dialogue recall falls from 72.30% to 45.65%. Keep stripping disabled. Future evaluations should include unseen conversational writing, poetry and human-written recipes, with separate recall and false-positive checks by genre.
