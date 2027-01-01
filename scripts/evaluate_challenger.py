"""Train and evaluate a separate, false-positive-aware challenger to final-v1."""
from pathlib import Path
import argparse
import shutil
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.experiments import phase3 as base
from ml.experiments.phase2 import meta_join

OUT = ROOT / "ml/evaluation/runs/challenger"
MIN_WORDS = 50


def mage(split):
    df = meta_join((split,))[split]
    df["y"] = 1 - df["label"].astype(int)
    return attach(df, split)


def attach(df, name):
    syn = pd.read_parquet(base.SYN_DIR / f"syn_{name}.parquet")
    if len(df) != len(syn):
        raise ValueError(f"Misaligned syntactic features: {name}")
    df[syn.columns] = syn.to_numpy()
    return df.loc[df.words >= MIN_WORDS].reset_index(drop=True)


def train(features):
    df = mage("train")
    print("Training on", len(df), "eligible MAGE examples", flush=True)
    model = HistGradientBoostingClassifier(
        max_iter=500, max_leaf_nodes=63, learning_rate=0.08,
        max_features=0.75, l2_regularization=2, min_samples_leaf=30,
        early_stopping=False, random_state=42,
    )
    model.fit(df[features].to_numpy(), df.y)
    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUT / "model.joblib")
    return model

def operating_point(y, scores, cap):
    """Maximize validation accuracy with a ceiling on false positives."""
    y, scores = np.asarray(y), np.asarray(scores)
    if set(np.unique(y)) != {0, 1} or not 0 <= cap <= 1:
        raise ValueError("Need both classes and an FPR cap between zero and one")
    fpr, recall, thresholds = roc_curve(y, scores, drop_intermediate=False)
    acc = (1 - y.mean()) * (1 - fpr) + y.mean() * recall
    best = np.argmax(np.where(fpr <= cap, acc, -np.inf))
    if not np.isfinite(thresholds[best]):
        raise ValueError("No useful operating point under the FPR cap")
    return float(thresholds[best])


def measure(y, scores, threshold, mixed_high=0.6):
    y, scores = np.asarray(y), np.asarray(scores)
    machine = scores >= threshold
    human = y == 0
    fp = int(machine[human].sum())
    tp = int(machine[~human].sum())
    mixed = (scores >= 0.4) & (scores <= mixed_high)
    return dict(n=len(y), humans=int(human.sum()), fp=fp, tp=tp,
                accuracy=float((machine == y).mean()),
                human_machine_label=float((scores[human] > mixed_high).mean()),
                machine_label_recall=float((scores[~human] > mixed_high).mean()),
                mixed_fraction=float(mixed.mean()),
                fpr=float(machine[human].mean()), recall=float(machine[~human].mean()),
                auc=float(roc_auc_score(y, scores)), brier=float(base.brier_score(scores, y)))


def external(state):
    for name in ("ood_gpt", "ood_gpt_para"):
        yield name, attach(base._ood_with_features(name, state, 0), name)
    hc = base.eval_hc3().reset_index(drop=True)
    features = base.hc3_features({}, state, workers=0)
    if not hc.row_id.equals(features.row_id):
        raise ValueError("HC3 row mismatch")
    hc["y"] = hc.label.astype(int)
    yield "hc3", attach(pd.concat([hc, features.drop(columns="row_id")], axis=1), "hc3")
    raid = base.raid_frame()
    features = base.raid_features({}, raid, state, workers=0)
    raid = attach(pd.concat([raid, features], axis=1), "raid")
    yield "raid_clean", raid[(raid.attack == "none") & raid.in_policy]
    yield "raid_paraphrase", raid[(raid.attack == "paraphrase") & raid.in_policy]


def evaluate(reuse=False):
    final = base.load_final()
    names = final["features"]
    model = joblib.load(OUT / "model.joblib") if reuse else train(names)
    cfg = base.load_json(ROOT / "ml/configs/phase3.json")
    val = mage("val")
    tune = base._sha_groups(val.group_id, cfg["seed"], cfg["splits"]["val_tune_fraction"])
    fit, tune = val[~tune], val[tune]
    if set(fit.group_id) & set(tune.group_id):
        raise ValueError("Validation groups overlap")

    def raw(frame):
        return model.predict_proba(frame[names].to_numpy())[:, 1]

    cal = base.PlattCalibrator().fit(raw(fit), fit.y)
    old = base.final_predict(final, tune)
    new = cal.predict(raw(tune))
    cap = 0.8 * measure(tune.y, old, 0.5)["fpr"]
    control = operating_point(tune.y, old, cap)
    threshold = operating_point(tune.y, new, cap)
    # A second, explicitly exploratory policy for the UI's strict > boundary.
    label_cap = 0.8 * measure(tune.y, old, 0.5)["human_machine_label"]
    humans = np.sort(new[tune.y.to_numpy() == 0])
    high = max(0.6, float(humans[-1 - int(label_cap * len(humans))]))
    policy = dict(label_cap=label_cap, mixed_high=high, min_words=MIN_WORDS, cap=cap, control=control, threshold=threshold,
                  cal_n=len(fit), tune_n=len(tune))
    print(policy, flush=True)
    joblib.dump(cal, OUT / "calibrator.joblib")
    base.dump_json(OUT / "policy.json", policy)
    # Make a standalone Predictor artifact without replacing the production model.
    for file in ("feature_state.joblib", "features.json"):
        shutil.copyfile(base.FINAL_DIR / file, OUT / file)
    stats = base._ref_stats_block(mage("train"), names)
    base.dump_json(OUT / "reference.json", {"train_reference_stats": stats})
    base.dump_json(OUT / "config.json", model.get_params())
    base.dump_json(OUT / "gate.json", dict(status="active", min_words=MIN_WORDS,
                                          mixed_band=[0.4, high], threshold=threshold))
    base.dump_json(OUT / "manifest.json", dict(winner="hgb_syn_challenger",
                                               calibrator="platt", threshold=threshold,
                                               experimental=True))
    results = {}

    def compare(name, frame):
        old = base.final_predict(final, frame)
        new = cal.predict(raw(frame))
        rows = dict(baseline=measure(frame.y, old, 0.5),
                    control=measure(frame.y, old, control),
                    challenger=measure(frame.y, new, 0.5),
                    conservative=measure(frame.y, new, threshold, high))
        results[name] = rows
        print(name, len(frame), "accuracy / FPR / recall / AUC", flush=True)
        for label, row in rows.items():
            print(label, *(round(row[k], 4) for k in ("accuracy","fpr","recall","auc")), flush=True)

    compare("validation", tune)
    compare("test", mage("test"))
    for name, frame in external(final["state"]):
        compare(name, frame)
    base.dump_json(OUT / "metrics.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="Reuse local challenger model")
    with threadpool_limits(limits=4):
        evaluate(parser.parse_args().reuse)
