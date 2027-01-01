"""Local third Phase 10 experiment. Fit solely on MAGE training data."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.preprocessing.dialogue import dialogue_content
from ml.preprocessing.normalize import word_count
from scripts import phase10 as trial

OUT = trial.OUT / "balanced"


def weights(frame):
    groups = frame.groupby("domain")["label"]
    if not groups.nunique().eq(2).all():
        raise ValueError("Both classes required within each domain")
    n = frame.groupby(["domain", "label"])["label"].transform("size")
    return (groups.transform("size") / (2 * n)).to_numpy(dtype=np.float32)


def vectorizer():
    return HashingVectorizer(
        ngram_range=(1, 2),
        n_features=2**21,
        dtype=np.float32,
        token_pattern=r"(?u)\w+|[^\w\s]",
        lowercase=False,
        binary=True,
        alternate_sign=False,
    )


def train():
    frame = pd.read_parquet(
        trial.exp.base.PROCESSED / "train.parquet",
        columns=["text_norm", "label", "words", "domain"],
    )
    frame = frame[frame.words >= trial.exp.MIN_WORDS]
    print("Vectorizing", len(frame), flush=True)
    vec = vectorizer()
    x = vec.transform(frame.text_norm)
    print("Training", x.shape, x.nnz, flush=True)
    clf = SGDClassifier(
        loss="log_loss",
        alpha=1e-6,
        random_state=42,
        max_iter=60,
        tol=1e-4,
        average=True,
    )
    clf.fit(x, 1 - frame.label.astype(int), sample_weight=weights(frame))
    model = make_pipeline(vec, clf)
    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUT / "model.joblib")
    return model


def edges(text):
    """Reject shared openings and endings, including identical normalized texts."""
    words = text.casefold().split()
    return " ".join(words[:12]), " ".join(words[-12:])


def holdout():
    from ml.preprocessing.build_dataset import RAW, derive_domain
    from ml.preprocessing.normalize import looks_english, normalize_text, word_count

    blocked = set()
    for split in ("train", "val", "test", "eval_hc3"):
        df = pd.read_parquet(
            trial.exp.base.PROCESSED / (split + ".parquet"), columns=["text_norm"]
        )
        for text in df.text_norm:
            blocked.update(edges(text))
    for df in (
        trial.exp.base._ood_frame("ood_gpt"),
        trial.exp.base._ood_frame("ood_gpt_para"),
        trial.exp.base.raid_frame(),
        pd.read_parquet(trial.OLD),
        pd.read_parquet(trial.OUT / "fresh.parquet"),
        pd.read_parquet(trial.OUT / "remaining.parquet"),
    ):
        for text in df.text_norm:
            blocked.update(edges(text))
    raw = pd.read_csv(RAW / "mage" / "test.csv", engine="pyarrow")
    counts = {}
    data = []
    for row in raw.sample(frac=1, random_state=1024).itertuples():
        key = derive_domain(row.src), 1 - int(row.label)
        if counts.get(key, 0) >= 60:
            continue
        text = normalize_text(row.text)
        if not text or not 50 <= word_count(text) <= 500 or not looks_english(text):
            continue
        ends = edges(text)
        if not blocked.isdisjoint(ends):
            continue
        blocked.update(ends)
        data.append((*key, text))
        counts[key] = counts.get(key, 0) + 1
    df = pd.DataFrame(data, columns=["domain", "y", "text_norm"])
    # Keep equal counts for both classes in each domain.
    balanced = []
    for _, group in df.groupby("domain"):
        size = min((group.y == 0).sum(), (group.y == 1).sum())
        balanced.append(group.groupby("y").head(size))
    return pd.concat(balanced, ignore_index=True)


def guarded(live, weighted, style, margin, prose, transcript, cleaned):
    """Production fallback unless the secondary signals agree strongly."""
    live, weighted, style, margin, prose, transcript, cleaned = map(
        np.asarray, (live, weighted, style, margin, prose, transcript, cleaned)
    )
    trial.validate_scores(live, weighted, prose)
    trial.validate_scores(style, cleaned, transcript)
    if (
        live.ndim != 1
        or margin.shape != live.shape
        or transcript.shape != live.shape
        or not np.isfinite(margin).all()
    ):
        raise ValueError("Invalid or misaligned margins")
    human = (margin < -7) & (weighted < 0.1) & (style < 0.4)
    machine = (margin > 7) & (weighted > 0.9) & (style > 0.6)
    result = np.where(prose & (human | machine), 0.8 * live + 0.2 * expit(margin), live)
    dialogue = np.where(cleaned == live, live, 0.9 * live + 0.1 * cleaned)
    return np.where(transcript, dialogue, result)


def extend(refined, weighted, margin, texts):
    """Apply a limited correction to the second candidate, preserving its dialogue policy."""
    allow = np.array(
        [trial.prose(t) and dialogue_content(t) == t for t in texts], dtype=bool
    )
    trial.validate_scores(refined, weighted, allow)
    margin = np.asarray(margin)
    if margin.shape != allow.shape or not np.isfinite(margin).all():
        raise ValueError("Invalid or misaligned margins")
    corroborated = ((margin < -7) & (weighted < 0.2)) | (
        (margin > 7) & (weighted > 0.8)
    )
    return np.where(allow & corroborated, 0.8 * refined + 0.2 * expit(margin), refined)


def candidate(texts, bundle, margins, live, weighted, style):
    clean = [dialogue_content(t) for t in texts]
    indices = [
        i
        for i, t in enumerate(clean)
        if t != texts[i] and word_count(t) >= trial.exp.MIN_WORDS
    ]
    stripped = live.copy()
    if indices:
        _, scores = trial.predict([clean[i] for i in indices], bundle)
        stripped[indices] = scores
    return guarded(
        live,
        weighted,
        style,
        margins,
        [trial.prose(t) for t in texts],
        [a != b for a, b in zip(texts, clean, strict=True)],
        stripped,
    )


def evaluate_frame(frame, bundle, model, cached=None):
    texts = frame.text_norm.tolist()
    if cached is None:
        live, weighted, style = trial.predict(texts, bundle, include_style=True)
    else:
        with np.load(trial.CACHE / (cached + ".npz")) as data:
            if not np.array_equal(frame.y, data["y"]):
                raise ValueError("Misaligned cached scores")
            live = data["live"]
            weighted = bundle[-1].predict_proba(data["raw"])[:, 1]
            style = data["prior"]
    margins = model.decision_function(texts)
    new = candidate(texts, bundle, margins, live, weighted, style)
    old = trial.combine(
        live, weighted, frame.text_norm.map(trial.prose).to_numpy(dtype=bool)
    )
    refined = trial.refine(live, weighted, texts)
    extended = extend(refined, weighted, margins, texts)
    y = frame.y.to_numpy()

    def summary(mask):
        measures = {
            name: trial.exp.measure(y[mask], values[mask], 0.5)
            for name, values in (
                ("live", live),
                ("previous", old),
                ("candidate", refined),
                ("guarded", new),
                ("extended", extended),
            )
        }
        checks = {
            name: trial.passes(measures["guarded"], measures[name])
            for name in ("live", "previous", "candidate")
        }
        return {
            **measures,
            "extension_checks": {
                name: trial.passes(measures["extended"], measures[name])
                for name in checks
            },
            "checks": checks,
            "rescued": int(np.sum(mask & (y == 0) & (live >= 0.5) & (new < 0.5))),
            "newly_flagged": int(np.sum(mask & (y == 0) & (live < 0.5) & (new >= 0.5))),
        }

    result = summary(np.ones(len(y), dtype=bool))
    result["domains"] = {
        str(name): summary((frame.domain == name).to_numpy())
        for name, part in frame.groupby("domain")
        if part.y.nunique() == 2
    }
    if "model" in frame:
        result["generators"] = {
            name: summary(frame.model.isin(["human", name]).to_numpy())
            for name in sorted(set(frame.model) - {"human"})
        }
    return result


def evaluate(model):
    bundle = trial.model_bundle()
    prior = trial.exp.base.load_json(trial.OUT / "refined.json")
    results = {}

    def check(name, frame, cached=None):
        row = evaluate_frame(frame, bundle, model, cached)
        if name in prior and any(
            row[key] != prior[name][key] for key in ("live", "previous", "candidate")
        ):
            raise ValueError("Prior metrics changed for " + name)
        results[name] = row
        print(
            name,
            [(row[k]["fp"], row[k]["tp"]) for k in ("live", "candidate", "guarded")],
            flush=True,
        )

    for key, frame in trial.datasets():
        check(trial.NAMES.get(key, key), frame, key)
    check("old", pd.read_parquet(trial.OLD))
    check("fresh", trial.fresh_sample())
    check("remaining", trial.fresh_sample(remaining=True))
    check("unused_mage", holdout())
    trial.exp.base.dump_json(OUT / "metrics.json", results)
    for variant in ("checks", "extension_checks"):
        for baseline in ("live", "previous", "candidate"):
            failures = regressions(results, baseline, variant)
            print(variant, baseline, len(failures), "failed comparisons", failures[:10])
        print(
            "Release check:", "PASS" if release_ready(results, variant) else "BLOCKED"
        )


def regressions(results, baseline, variant="checks"):
    failures = []
    for name, row in results.items():
        if not row[variant][baseline]:
            failures.append(name)
        for field in ("domains", "generators"):
            for key, part in row.get(field, {}).items():
                if not part[variant][baseline]:
                    failures.append((name, field, key))
    return failures


def release_ready(results, variant="checks"):
    tested = "guarded" if variant == "checks" else "extended"
    expected = set(trial.NAMES.values()) | {
        "validation",
        "old",
        "fresh",
        "remaining",
        "unused_mage",
    }
    return (
        set(results) == expected
        and all(
            not regressions(results, key, variant)
            for key in ("live", "previous", "candidate")
        )
        and all(row[tested]["fp"] < row["live"]["fp"] for row in results.values())
    )


def score(text, model):
    if len(text) > 30000:
        raise ValueError("Limit input to 30,000 characters")
    predictor = trial.Predictor()
    normalized, stats = predictor._prepare(text)
    if stats.words < trial.exp.MIN_WORDS:
        return {
            "words": stats.words,
            "decision": "abstain",
            "label": "insufficient_evidence",
        }
    bundle = trial.model_bundle(predictor)
    scores = trial.predict([normalized], bundle, include_style=True)
    margins = model.decision_function([normalized])
    value = float(candidate([normalized], bundle, margins, *scores)[0])
    refined = trial.refine(scores[0], scores[1], [normalized])
    extended = extend(refined, scores[1], margins, [normalized])
    return {
        "words": stats.words,
        "live_score": float(scores[0][0]),
        "experimental_score": value,
        "second_candidate": float(refined[0]),
        "extended_score": float(extended[0]),
        "label": trial.presentation_label(value, True, (0.4, 0.6)),
        "warning": "Experimental score only. This cannot establish authorship.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reuse", action="store_true", help="Use existing local lexical model"
    )
    parser.add_argument(
        "--score",
        action="store_true",
        help="Score a document from stdin using existing models",
    )
    args = parser.parse_args()
    with threadpool_limits(limits=3):
        model = (
            joblib.load(OUT / "model.joblib") if args.reuse or args.score else train()
        )
        if args.score:
            print(json.dumps(score(sys.stdin.read(), model), indent=2))
        else:
            evaluate(model)
