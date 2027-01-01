"""Offline review of a conservative detector blend. No production writes."""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.inference import Predictor, presentation_label
from ml.preprocessing.dialogue import is_numbered_dialogue
from scripts import paired_raid as paired
from scripts.evaluate_blend import exp, features, output_dir, passes
from scripts.reliability import NAMES

CACHE = output_dir(True)
OUT = CACHE.parent / "phase10"
OLD = paired.OUT / "sample.parquet"


GENERATORS = ("human", "gpt4", "mistral", "llama-chat")


def complete_sources(frame):
    """Retain one human and all three generations for the same source."""
    frame = frame[frame.model.isin(GENERATORS)].copy()
    if frame.duplicated(["source_id", "model"]).any():
        raise ValueError("Duplicate model for a source")
    size = frame.groupby(["domain", "source_id"]).model.transform("size")
    frame = frame[size == len(GENERATORS)].copy()
    frame["y"] = (frame.model != "human").astype(int)
    return frame


def fresh_sample(remaining=False):
    old = pd.read_parquet(OLD)
    path = OUT / "fresh.parquet"
    if not path.exists():
        paired.pairs(old.source_id).to_parquet(path, index=False)
    frame = pd.read_parquet(path)
    if remaining:
        old = pd.concat([old, frame], ignore_index=True)
        path = OUT / "remaining.parquet"
        if not path.exists():
            extra, _ = paired.eligible_sources(old.source_id, GENERATORS)
            extra.to_parquet(path, index=False)
        frame = complete_sources(pd.read_parquet(path))
    raid = exp.base.raid_frame()
    if frame.source_id.isin(set(old.source_id) | set(raid.source_id)).any():
        raise ValueError("Previously evaluated RAID source")
    # Remove whole pairs, including both occurrences of any duplicate.
    bad = frame.text_norm.duplicated(keep=False) | frame.text_norm.isin(old.text_norm)
    for other in (
        raid,
        exp.base.eval_hc3(),
        exp.base._ood_frame("ood_gpt"),
        exp.base._ood_frame("ood_gpt_para"),
    ):
        bad |= frame.text_norm.isin(other.text_norm)
    for split in ("train", "val", "test"):
        path = exp.base.PROCESSED / (split + ".parquet")
        bad |= frame.text_norm.isin(
            pd.read_parquet(path, columns=["text_norm"]).text_norm
        )
    frame = frame[~frame.source_id.isin(frame.source_id[bad])].reset_index(drop=True)
    groups = frame.groupby(["domain", "source_id"]).y
    size = len(GENERATORS) if remaining else 2
    if frame.empty or not (groups.size().eq(size) & groups.sum().eq(size - 1)).all():
        raise ValueError("Incomplete pairs")
    return frame


def model_bundle(live=None):
    policy = exp.base.load_json(CACHE / "policy.json")
    if exp.base.file_sha(exp.OUT / "model.joblib") != policy["style_sha"]:
        raise ValueError("Style model changed. Rebuild weighted scores.")
    for filename in ("feature_state.joblib", "features.json"):
        if exp.base.file_sha(exp.OUT / filename) != exp.base.file_sha(
            exp.base.FINAL_DIR / filename
        ):
            raise ValueError("Incompatible feature extraction")
    return (
        live or Predictor(),
        Predictor(exp.OUT),
        joblib.load(CACHE / "lexical.joblib"),
        joblib.load(CACHE / "blend.joblib"),
    )


def predict(texts, bundle, *, include_style=False):
    """Score normalized eligible documents with one shared feature extraction."""
    live, challenger, lexical, blend = bundle
    rows = pd.concat(
        [live._extract_rows(texts[i : i + 96]) for i in range(0, len(texts), 96)],
        ignore_index=True,
    )
    rows["text_norm"] = texts
    weighted = blend.predict_proba(features(rows, challenger.final, lexical))[:, 1]
    scores = np.asarray(live._score_rows(rows)), weighted
    if include_style:
        return *scores, np.asarray(challenger._score_rows(rows))
    return scores


def score(text):
    """Local experiment only. Never return the source text or persist input."""
    if len(text) > 30000:
        raise ValueError("Limit input to 30,000 characters")
    predictor = Predictor()
    normalized, stats = predictor._prepare(text)
    if stats.words < exp.MIN_WORDS:
        return {
            "words": stats.words,
            "decision": "abstain",
            "label": "insufficient_evidence",
        }
    live, weighted = predict([normalized], model_bundle(predictor))
    eligible = prose(normalized)
    value = float(refine(live, weighted, [normalized])[0])
    label = presentation_label(value, True, (0.4, 0.6))
    return {
        "words": stats.words,
        "live_score": float(live[0]),
        "experimental_score": value,
        "previous_score": float(combine(live, weighted, [eligible])[0]),
        "blended": eligible,
        "label": label,
        "warning": "Experimental only. This cannot establish authorship.",
    }


def prose(text):
    lines = [line for line in text.splitlines() if line.strip()]
    return len(lines) < 5 or len(text.split()) >= 12 * len(lines)


def datasets():
    for name in ("val", "test"):
        df = pd.read_parquet(exp.base.PROCESSED / (name + ".parquet"))
        df["y"] = 1 - df.label.astype(int)
        if name == "val":
            cfg = exp.base.load_json(exp.ROOT / "ml/configs/phase3.json")
            df = df[
                exp.base._sha_groups(
                    df.group_id, cfg["seed"], cfg["splits"]["val_tune_fraction"]
                )
            ]
        yield ("validation" if name == "val" else name), df[df.words >= exp.MIN_WORDS]
    for name in ("ood_gpt", "ood_gpt_para"):
        df = exp.base._ood_frame(name)
        df["domain"] = df.src.str.split("_").str[0]
        yield name, df[df.words >= exp.MIN_WORDS]
    df = exp.base.eval_hc3()
    df["y"] = df.label.astype(int)
    yield "hc3", df[df.words >= exp.MIN_WORDS]
    df = exp.base.raid_frame()
    for name, attack in (("raid_clean", "none"), ("raid_paraphrase", "paraphrase")):
        yield (
            name,
            df[df.in_policy & (df.attack == attack) & (df.words >= exp.MIN_WORDS)],
        )


def combine(live, weighted, eligible):
    """Limit the second model to a quarter of the score. Keep short-line formats unchanged."""
    live, weighted, eligible = map(np.asarray, (live, weighted, eligible))
    validate_scores(live, weighted, eligible)
    return np.where(eligible, 0.75 * live + 0.25 * weighted, live)


def validate_scores(live, weighted, eligible):
    live, weighted = np.asarray(live), np.asarray(weighted)
    if (
        live.shape != weighted.shape
        or live.shape != eligible.shape
        or eligible.dtype != bool
    ):
        raise ValueError("Misaligned scores or invalid routing mask")
    for values in (live, weighted):
        if not np.all((values >= 0) & (values <= 1)):
            raise ValueError("Invalid model score")


def refine(live, weighted, texts):
    """Keep the original score on short lines and limit lexical influence in dialogue."""
    eligible = np.asarray([prose(t) for t in texts], dtype=bool)
    validate_scores(live, weighted, eligible)
    weight = np.where(
        eligible, [0.30 if is_numbered_dialogue(t) else 0.40 for t in texts], 0.0
    )
    return (1 - weight) * live + weight * weighted


def compare(frame, live, weighted, *, refined=False):
    y = frame.y.to_numpy()
    previous = combine(live, weighted, frame.text_norm.map(prose).to_numpy(dtype=bool))
    new = refine(live, weighted, frame.text_norm) if refined else previous

    def metrics(mask):
        a = exp.measure(y[mask], live[mask], 0.5)
        b = exp.measure(y[mask], new[mask], 0.5)
        prior = exp.measure(y[mask], previous[mask], 0.5) if refined else None
        return {
            "live": a,
            "previous": prior,
            "candidate": b,
            "passed": bool(passes(b, a) and (prior is None or passes(b, prior))),
            "rescued": int((mask & (y == 0) & (live >= 0.5) & (new < 0.5)).sum()),
            "newly_flagged": int((mask & (y == 0) & (live < 0.5) & (new >= 0.5)).sum()),
        }

    result = metrics(np.ones(len(y), dtype=bool))
    if "domain" in frame:
        result["domains"] = {
            str(name): metrics((frame.domain == name).to_numpy())
            for name, rows in frame.groupby("domain")
            if rows.y.nunique() == 2
        }
    if refined and "model" in frame and frame.model.nunique() > 2:
        result["generators"] = {
            name: metrics(frame.model.isin(["human", name]).to_numpy())
            for name in sorted(set(frame.model) - {"human"})
        }
    return result


def release_ready(results, *, refined=False):
    expected = set(NAMES.values()) | {"old", "fresh", "validation"}
    if refined:
        expected.add("remaining")
    return expected == set(results) and all(
        row["passed"]
        and row["candidate"]["fp"] < row["live"]["fp"]
        and (not refined or row["candidate"]["fp"] <= row["previous"]["fp"])
        and all(group["passed"] for group in row.get("generators", {}).values())
        and all(domain["passed"] for domain in row.get("domains", {}).values())
        for row in results.values()
    )


def run(refined=True):
    OUT.mkdir(exist_ok=True)
    bundle = model_bundle()
    blend = bundle[-1]
    recorded = exp.base.load_json(CACHE / "metrics.json")
    results = {}
    for key, frame in datasets():
        with np.load(CACHE / (key + ".npz")) as data:
            if not np.array_equal(frame.y, data["y"]):
                raise ValueError("Misaligned labels for " + key)
            weighted = blend.predict_proba(data["raw"])[:, 1]
            row = compare(frame, data["live"], weighted, refined=refined)
            if (
                row["live"] != recorded[key]["live"]
                or exp.measure(frame.y, weighted, 0.5) != recorded[key]["fixed"]
            ):
                raise ValueError("Baseline mismatch for " + key)
            results[NAMES.get(key, key)] = row
    samples = [("old", pd.read_parquet(OLD)), ("fresh", fresh_sample())]
    if refined:
        samples.append(("remaining", fresh_sample(remaining=True)))
    for name, frame in samples:
        live, weighted = predict(frame.text_norm.tolist(), bundle)
        results[name] = compare(frame, live, weighted, refined=refined)
        if name == "old":
            prior = exp.base.load_json(paired.OUT / "results.json")["all"]
            if (
                results[name]["live"] != prior["live"]
                or exp.measure(frame.y, weighted, 0.5) != prior["weighted"]
            ):
                raise ValueError("Prior paired sample scores changed")
    exp.base.dump_json(OUT / ("refined.json" if refined else "metrics.json"), results)
    print(
        "Release check:",
        "PASS" if release_ready(results, refined=refined) else "BLOCKED",
    )
    for name, row in results.items():
        print(
            name,
            "pass" if row["passed"] else "FAIL",
            row["rescued"],
            row["newly_flagged"],
        )
        for key in (
            ("live", "previous", "candidate") if refined else ("live", "candidate")
        ):
            m = row[key]
            print(
                key,
                m["fp"],
                m["tp"],
                *(
                    round(100 * m[k], 2)
                    for k in (
                        "accuracy",
                        "fpr",
                        "recall",
                        "human_machine_label",
                        "machine_label_recall",
                    )
                ),
            )
        if "generators" in row:
            print(
                "Generator regressions",
                [k for k, v in row["generators"].items() if not v["passed"]],
            )
        print(
            "Domain regressions",
            [k for k, v in row.get("domains", {}).items() if not v["passed"]],
        )


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        if sys.argv[1:] == ["--score"]:
            import json

            print(json.dumps(score(sys.stdin.read()), indent=2))
        elif sys.argv[1:] == ["--previous"]:
            run(refined=False)
        elif len(sys.argv) == 1:
            run()
        else:
            raise SystemExit("Usage: python scripts/phase10.py [--score | --previous]")
