"""Independent paired RAID check. Never use this sample for tuning."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pyarrow import csv
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.inference import Predictor
from ml.preprocessing.normalize import normalize_text, word_count
from scripts.evaluate_blend import exp, features, output_dir

RAW = exp.ROOT / "ml/data/raw/raid"
OUT = exp.OUT.parent / "paired-raid"
MODELS = ("human", "gpt4")
LIMIT = 60


def eligible_sources(exclude=(), models=MODELS):
    blocked = set(pd.read_csv(RAW / "raid_eval_subset.csv", usecols=["source_id"]).source_id)
    blocked.update(exclude)
    data = {}
    reader = csv.open_csv(RAW / "train.csv",
        read_options=csv.ReadOptions(block_size=16 << 20),
        parse_options=csv.ParseOptions(newlines_in_values=True),
        convert_options=csv.ConvertOptions(include_columns=[
            "domain", "source_id", "model", "attack", "generation"]))
    for batch in reader:
        df = batch.to_pandas()
        keep = (df.attack == "none") & df.model.isin(models) & ~df.source_id.isin(blocked)
        for row in df.loc[keep].itertuples():
            key = (row.domain, row.source_id, row.model)
            if key not in data:
                text = normalize_text(row.generation)
                if text and 50 <= word_count(text) <= 500 and len(text) <= 30000:
                    data[key] = text
    print("Eligible documents", len(data), flush=True)
    frame = pd.DataFrame([(*key, text) for key, text in data.items()],
                         columns=["domain", "source_id", "model", "text_norm"])
    return frame, blocked


def pairs(exclude=()):
    return select_pairs(*eligible_sources(exclude))


def select_pairs(frame, blocked):
    if frame.source_id.isin(blocked).any():
        raise ValueError("Previously evaluated source")
    wide = frame.pivot(index=["domain", "source_id"], columns="model", values="text_norm")
    wide = wide[list(MODELS)].dropna().reset_index()
    chosen = wide.sort_values(["domain", "source_id"]).groupby("domain").head(LIMIT)
    result = chosen.melt(id_vars=["domain","source_id"], value_vars=list(MODELS),
                         var_name="model", value_name="text_norm")
    result["y"] = (result.model != "human").astype(int)
    return result



def evaluate(sample):
    if sample.text_norm.duplicated().any():
        raise ValueError("Duplicate evaluation texts")
    for split in ("train", "val", "test"):
        path = exp.base.PROCESSED / f"{split}.parquet"
        if sample.text_norm.isin(pd.read_parquet(path, columns=["text_norm"]).text_norm).any():
            raise ValueError(f"Exact text overlap with MAGE {split}")
    predictor = Predictor(exp.OUT)
    live = exp.base.load_final()
    out = output_dir(True)
    lexical = joblib.load(out / "lexical.joblib")
    blend = joblib.load(out / "blend.joblib")
    policy = exp.base.load_json(out / "policy.json")
    if exp.base.file_sha(exp.OUT / "model.joblib") != policy["style_sha"]:
        raise ValueError("Rebuild blend against current style model")
    texts = sample.text_norm.tolist()
    rows = pd.concat([predictor._extract_rows(texts[i:i+96])
                      for i in range(0, len(texts), 96)], ignore_index=True)
    rows["text_norm"] = texts
    sample = sample.copy()
    sample["live"] = exp.base.final_predict(live, rows)
    sample["prior"] = exp.base.final_predict(predictor.final, rows)
    sample["weighted"] = blend.predict_proba(features(rows, predictor.final, lexical))[:, 1]
    policies = {"live": (.5, .6), "prior": (predictor.threshold, predictor.mixed_band[1]),
                "weighted": (.5, .6)}
    results = {}
    for name, group in [("all", sample), *sample.groupby("domain")]:
        results[name] = {key: exp.measure(group.y, group[key], *params)
                         for key, params in policies.items()}
        print(name, len(group), [(key, row["fp"], row["tp"]) for key, row in results[name].items()])
    exp.base.dump_json(OUT / "results.json", results)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="Reuse the local paired sample")
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "sample.parquet"
    if parser.parse_args().reuse:
        sample = pd.read_parquet(path)
    else:
        sample = pairs()
        sample.to_parquet(path, index=False)
    with threadpool_limits(limits=3):
        evaluate(sample)
