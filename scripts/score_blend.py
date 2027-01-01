"""Local inference for the experimental blend. Reads one document from stdin."""
import argparse
import json
import sys
from pathlib import Path

import joblib
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.inference import Predictor, presentation_label
from scripts.evaluate_blend import output_dir, exp, features


def score(text, weighted=False, conservative=False):
    out = output_dir(weighted)
    policy = exp.base.load_json(out / "policy.json")
    if exp.base.file_sha(exp.OUT / "model.joblib") != policy["style_sha"]:
        raise ValueError("The style model changed. Rebuild the blend before scoring.")
    if not conservative:
        policy.update(threshold=.5, mixed_high=.6)
    predictor = Predictor(exp.OUT)
    normalized, stats = predictor._prepare(text)
    if stats.words < policy["min_words"]:
        return dict(words=stats.words, decision="abstain", label="insufficient_evidence")
    row = predictor._extract_row(normalized)
    row["text_norm"] = normalized
    lexical = joblib.load(out / "lexical.joblib")
    blend = joblib.load(out / "blend.joblib")
    probability = float(blend.predict_proba(features(row, predictor.final, lexical))[0, 1])
    return dict(words=stats.words, machine_probability=probability,
                decision="machine" if probability >= policy["threshold"] else "human",
                label=presentation_label(probability, True, (.4, policy["mixed_high"])),
                warning="Experimental estimate only. Authorship cannot be established.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weighted", action="store_true")
    parser.add_argument("--conservative", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=3):
        print(json.dumps(score(sys.stdin.read(), args.weighted, args.conservative), indent=2))
