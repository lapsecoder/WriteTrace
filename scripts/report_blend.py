"""Compare saved experiment runs, including class counts within MAGE domains."""
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_blend import exp, output_dir

KEYS = ("accuracy", "fpr", "recall", "human_machine_label",
        "machine_label_recall", "mixed_fraction", "auc")


def domains(out):
    frame = pd.read_parquet(exp.base.PROCESSED / "test.parquet",
                            columns=["words", "label", "domain"])
    frame = frame[frame.words >= exp.MIN_WORDS].reset_index(drop=True)
    policy = exp.base.load_json(exp.OUT / "policy.json")
    with np.load(out / "test.npz") as cache:
        y = cache["y"]
        if not np.array_equal(y, 1 - frame.label):
            raise ValueError("MAGE row mismatch")
        live, prior = cache["live"], cache["prior"]
        scores = joblib.load(out / "blend.joblib").predict_proba(cache["raw"])[:, 1]
    results = {}
    for name, group in frame.groupby("domain"):
        i = group.index
        results[name] = {
            "live": exp.measure(y[i], live[i], .5),
            "previous": exp.measure(y[i], prior[i], policy["threshold"], policy["mixed_high"]),
            "fixed": exp.measure(y[i], scores[i], .5),
        }
    return results


def table(left, right, detailed=True):
    lines = ["| Set | Model | N | Human N | FP | Accuracy | FPR | Recall | Human flagged | AI flagged | Mixed | AUC |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, rows in left.items():
        other = right[name]
        variants = {"live": rows["live"], "previous": rows["previous"],
                    "blend": rows["fixed"], "weighted": other["fixed"]}
        if detailed:
            variants.update({"blend strict": rows["blend"], "weighted strict": other["blend"]})
        for model, row in variants.items():
            values = " | ".join(f"{100 * row[key]:.2f}" for key in KEYS)
            lines.append(f"| {name} | {model} | {row['n']} | {row['humans']} | {row['fp']} | {values} |")
    return "\n".join(lines)


if __name__ == "__main__":
    runs = [output_dir(weighted) for weighted in (False, True)]
    results = [exp.base.load_json(out / "metrics.json") for out in runs]
    print("## Benchmark results\n")
    print(table(*results))
    print("\n## MAGE test by domain\n")
    print(table(*(domains(out) for out in runs), detailed=False))
