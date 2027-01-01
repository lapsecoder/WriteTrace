"""Offline lexical + stylometric detector experiment. No changes to production."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import evaluate_challenger as exp

OUT = exp.OUT.parent / "lexical-blend"


def output_dir(weighted):
    return OUT.parent / "lexical-weighted" if weighted else OUT


def domain_weights(frame):
    """Partially balance human and machine rows within each training domain."""
    counts = frame.groupby(["domain", "label"])["label"].transform("size")
    totals = frame.groupby("domain")["label"].transform("size")
    weights = np.sqrt(totals / (2 * counts))
    return (weights / weights.mean()).to_numpy(dtype=np.float32)


def train(weighted=False):
    frame = pd.read_parquet(exp.base.PROCESSED / "train.parquet",
                            columns=["text_norm", "label", "words", "domain"])
    frame = frame[frame.words >= exp.MIN_WORDS]
    vectorizer = HashingVectorizer(
        ngram_range=(1, 2), n_features=2**21, dtype=np.float32,
        token_pattern=r"(?u)\w+|[^\w\s]", binary=False,
    )
    print("Vectorizing", len(frame), flush=True)
    matrix = vectorizer.transform(frame.text_norm)
    print("Training", matrix.shape, matrix.nnz, flush=True)
    clf = SGDClassifier(loss="log_loss", alpha=1e-6, random_state=42,
                        max_iter=60, tol=1e-4, average=True)
    clf.fit(matrix, 1 - frame.label.astype(int),
            sample_weight=domain_weights(frame) if weighted else None)
    model = make_pipeline(vectorizer, clf)
    out = output_dir(weighted)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "lexical.joblib")
    return model


def features(frame, style, lexical):
    x = frame[style["features"]].to_numpy()
    return np.column_stack((style["model"].decision_function(x),
                            lexical.decision_function(frame.text_norm)))


def cutoff(positive_scores, required, ceiling, strict=False):
    """Highest allowed threshold satisfying a minimum true-positive count."""
    scores = np.asarray(positive_scores)
    if not 0 < required <= len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid recall constraint")
    boundary = np.partition(scores, -required)[-required]
    if strict:
        boundary = np.nextafter(float(boundary), -np.inf)
    return min(float(boundary), ceiling)


def choose(y, live, prior, scores, policy):
    positive = np.asarray(y) == 1
    required = max(int((live[positive] >= .5).sum()),
                   int((prior[positive] >= policy["threshold"]).sum()))
    labels = max(int((live[positive] > .6).sum()),
                 int((prior[positive] > policy["mixed_high"]).sum()))
    threshold = cutoff(scores[positive], required, policy["threshold"])
    high = cutoff(scores[positive], labels, policy["mixed_high"], strict=True)
    if not .4 <= threshold <= high <= .8:
        raise ValueError("Incompatible binary and presentation thresholds")
    return threshold, high


def passes(candidate, reference):
    return (candidate["accuracy"] >= reference["accuracy"]
            and candidate["recall"] >= reference["recall"]
            and candidate["machine_label_recall"] >= reference["machine_label_recall"]
            and candidate["fpr"] <= reference["fpr"]
            and candidate["human_machine_label"] <= reference["human_machine_label"])


def evaluate(lexical, out=OUT):
    base = exp.base
    live = base.load_final()
    style = base.load_final(exp.OUT)
    policy = base.load_json(exp.OUT / "policy.json")
    cfg = base.load_json(ROOT / "ml/configs/phase3.json")
    val = exp.mage("val")
    tune = base._sha_groups(val.group_id, cfg["seed"], cfg["splits"]["val_tune_fraction"])
    if set(val.group_id[tune]) & set(val.group_id[~tune]):
        raise ValueError("Validation leakage")
    x = features(val, style, lexical)
    blend = LogisticRegression(max_iter=500).fit(x[~tune], val.y[~tune])
    joblib.dump(blend, out / "blend.joblib")
    validation = val[tune]
    threshold, high = choose(validation.y, base.final_predict(live, validation),
                             base.final_predict(style, validation),
                             blend.predict_proba(x[tune])[:, 1], policy)
    settings = dict(threshold=threshold, mixed_high=high, min_words=exp.MIN_WORDS,
                    weights=blend.coef_.tolist(), intercept=blend.intercept_.tolist(),
                    style_sha=base.file_sha(exp.OUT / "model.joblib"))
    base.dump_json(out / "policy.json", settings)
    print(settings, flush=True)
    results = {}

    def compare(name, frame):
        y = frame.y.to_numpy()
        old = base.final_predict(live, frame)
        raw = features(frame, style, lexical)
        prior = style["calibrator"].predict(expit(raw[:, 0]))
        np.savez(out / f"{name}.npz", y=y, live=old, prior=prior, raw=raw)
        scores = blend.predict_proba(raw)[:, 1]
        rows = dict(live=exp.measure(y, old, .5),
                    previous=exp.measure(y, prior, policy["threshold"], policy["mixed_high"]),
                    fixed=exp.measure(y, scores, .5),
                    blend=exp.measure(y, scores, threshold, high))
        results[name] = rows
        print(name, "accuracy, FPR, recall, human flagged, machine flagged", flush=True)
        for key, row in rows.items():
            print(key, *(round(row[k]*100, 2) for k in
                         ("accuracy","fpr","recall","human_machine_label","machine_label_recall")),
                  flush=True)

    compare("validation", validation)
    compare("test", exp.mage("test"))
    for name, frame in exp.external(live["state"]):
        compare(name, frame)
    base.dump_json(out / "metrics.json", results)
    for key in ("fixed", "blend"):
        failed = [name for name, rows in results.items() if name != "validation"
                  and not all(passes(rows[key], rows[ref]) for ref in ("live", "previous"))]
        print(key, "failed comparisons:", failed)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--weighted", action="store_true")
    args = parser.parse_args()
    out = output_dir(args.weighted)
    with threadpool_limits(limits=3):
        lexical = joblib.load(out / "lexical.joblib") if args.reuse else train(args.weighted)
        evaluate(lexical, out)
