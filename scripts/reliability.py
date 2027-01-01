"""Build aggregate score-band evidence and evaluate a validation-only score stack."""
import sys
from pathlib import Path

import joblib
import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_blend import exp, output_dir, passes

CACHE = output_dir(True)
OUT = CACHE.parent / "reliability"
NAMES = {"test": "MAGE", "hc3": "HC3", "raid_clean": "RAID clean",
         "ood_gpt": "GPT-4", "ood_gpt_para": "GPT-4 paraphrase",
         "raid_paraphrase": "RAID paraphrase"}
LABELS = ("likely_human", "mostly_human", "mixed", "mostly_machine", "likely_machine")


def counts(y, p):
    """Class totals and displayed labels. Use unrounded model scores."""
    if (y.shape != p.shape or y.ndim != 1 or set(np.unique(y)) != {0, 1}
            or not np.all((p >= 0) & (p <= 1))):
        raise ValueError("Invalid predictions or labels")
    index = np.select([p < .2, p < .4, p <= .6, p <= .8], [0, 1, 2, 3], default=4)
    def by_class(mask):
        return [int(np.sum(mask & (y == k))) for k in (0, 1)]
    return {"total": by_class(np.ones(len(y), dtype=bool)),
            **{label: by_class(index == i) for i, label in enumerate(LABELS)}}


def load(name):
    with np.load(CACHE / (name + ".npz"), allow_pickle=False) as data:
        return data["y"], data["live"], data["raw"]


def inputs(live, raw):
    # Three model margins. Fit coefficients only on validation, never on test sets.
    return np.column_stack([logit(np.clip(live, 1e-6, 1 - 1e-6)), raw])


def run():
    base = exp.base
    manifest = base.load_json(base.FINAL_DIR / "manifest.json")
    gate = base.load_json(base.FINAL_DIR / "gate.json")
    if (manifest["winner"], manifest["calibrator"], manifest["threshold"],
            gate["min_words"], gate["mixed_band"]) != ("hgb_syn", "platt", .5, 50, [.4,.6]):
        raise ValueError("Revalidate label definitions before refreshing the evidence table")
    previous = base.load_json(CACHE / "metrics.json")
    weighted = joblib.load(CACHE / "blend.joblib")
    y, live, raw = load("validation")
    model = LogisticRegression(max_iter=500).fit(inputs(live, raw), y)
    OUT.mkdir(exist_ok=True, parents=True)
    joblib.dump(model, OUT / "stack.joblib")
    evidence, results = {}, {}
    for key, name in NAMES.items():
        y, live, raw = load(key)
        scores = model.predict_proba(inputs(live, raw))[:, 1]
        rows = {"live": exp.measure(y, live, .5),
                "weighted": exp.measure(y, weighted.predict_proba(raw)[:, 1], .5),
                "stack": exp.measure(y, scores, .5)}
        for row, ref in (("live","live"), ("weighted","fixed")):
            if rows[row] != previous[key][ref]:
                raise ValueError("Cached scores do not match the recorded run for " + key)
        evidence[name] = counts(y, live)
        results[name] = rows
        print(name, "accuracy / false positives / recall / human flagged / AI flagged")
        for row, values in rows.items():
            print(row, *(round(100 * values[k], 2) for k in
                          ("accuracy","fpr","recall","human_machine_label","machine_label_recall")))
    for ref in ("live","weighted"):
        print("Regressions vs",ref,[k for k,v in results.items() if not passes(v["stack"],v[ref])])
    base.dump_json(OUT / "metrics.json", results)
    base.dump_json(ROOT / "frontend/src/lib/benchmark-counts.json",
                   {"model":manifest["winner"], "version":base.FINAL_DIR.name,
                    "calibrator":manifest["calibrator"], "threshold":manifest["threshold"],
                    "minWords":gate["min_words"], "mixed":gate["mixed_band"], "sets":evidence})


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        run()
