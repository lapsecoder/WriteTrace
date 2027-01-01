"""Paired benchmark of transcript preprocessing for the weighted detector."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.inference import Predictor
from ml.preprocessing.dialogue import dialogue_content
from ml.preprocessing.normalize import word_count
from scripts.evaluate_blend import output_dir, exp, features


def run():
    out = output_dir(True)
    predictor = Predictor(exp.OUT)
    lexical = joblib.load(out / "lexical.joblib")
    blend = joblib.load(out / "blend.joblib")
    frames = []
    for name in ("ood_gpt", "ood_gpt_para"):
        frame = exp.base._ood_frame(name)
        frame = frame[frame.words >= exp.MIN_WORDS].copy()
        frame["set"] = name
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    unique = data.drop_duplicates("text_norm").copy()
    unique["clean"] = unique.text_norm.map(dialogue_content)
    changed = unique[unique.clean != unique.text_norm]
    texts = list(dict.fromkeys([*unique.text_norm, *changed.clean]))
    print("Scoring", len(texts), "unique inputs,", len(changed), "affected", flush=True)
    chunks = []
    for i in range(0, len(texts), 128):
        batch = texts[i:i+128]
        rows = predictor._extract_rows(batch)
        rows["text_norm"] = batch
        chunks.append(features(rows, predictor.final, lexical))
    lookup = dict(zip(texts, np.vstack(chunks)))
    before = np.stack(data.text_norm.map(lookup))
    clean = data.text_norm.map(dialogue_content)
    after = np.stack(clean.map(lookup))
    data["eligible"] = clean.map(word_count) >= exp.MIN_WORDS
    data["changed"] = data.text_norm != clean
    for key, x in {"original":before, "lexical":np.column_stack((before[:,0], after[:,1])),
                   "both":after}.items():
        data[key] = blend.predict_proba(x)[:, 1]
    data.drop(columns="text_norm").to_csv(out / "dialogue.csv", index=False)
    print(data.groupby(["set","src"])[["eligible","changed"]].sum())
    for name, group in data.groupby("set"):
        for part in [group, group[group.src.str.startswith("dialogsum")]]:
            valid = part[part.eligible]
            for key in ("original","lexical","both"):
                row = exp.measure(valid.y, valid[key], .5)
                print(name, len(valid), key, *(round(row[m]*100,2) for m in
                      ("accuracy","fpr","recall","human_machine_label","machine_label_recall")))


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        run()
