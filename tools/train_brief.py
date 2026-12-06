"""Fit and evaluate Foldmark's compact sentence ranker on CNN/DailyMail 3.0."""
import argparse
import json
from pathlib import Path
import random
import subprocess

import numpy as np
import pyarrow.parquet as pq
from rouge_score.rouge_scorer import RougeScorer
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
REVISION = "96df5e686bee6baa90b8bee7c28b81fa3fa6223d"
FILES = {"train": ["train-00000-of-00003", "train-00002-of-00003"],
         "validation": ["validation-00000-of-00001"], "test": ["test-00000-of-00001"]}
COUNTS = {"train": 16000, "validation": 500, "test": 500}
SEED = 91


def write_sample(cache, split, seen):
    out = cache / f"{split}.jsonl"
    with out.open("w", encoding="utf8") as stream:
        for name in FILES[split]:
            path = cache / (name + ".parquet")
            if not path.exists():
                url = f"https://huggingface.co/datasets/abisee/cnn_dailymail/resolve/{REVISION}/3.0.0/{path.name}"
                tmp = path.with_suffix(".download")
                subprocess.run(["curl", "-fL", "--retry", "4", "-C", "-", "-o", str(tmp), url], check=True)
                pq.read_metadata(tmp)
                tmp.replace(path)
            data = pq.ParquetFile(path)
            indices = set(random.Random(f"{SEED}/{name}").sample(
                range(data.metadata.num_rows), COUNTS[split] // len(FILES[split])))
            offset = 0
            for batch in data.iter_batches(batch_size=2048, columns=["id", "article", "highlights"]):
                selected = [i for i in range(len(batch)) if i + offset in indices]
                for row in batch.take(selected).to_pylist() if selected else []:
                    if row["id"] in seen:
                        raise ValueError("Repeated article ID across selected examples")
                    seen.add(row["id"])
                    stream.write(json.dumps(row) + "\n")
                offset += len(batch)
    return out


def main(cache):
    cache.mkdir(exist_ok=True, parents=True)
    seen = set()
    samples = {split: write_sample(cache, split, seen) for split in FILES}
    features = cache / "features.jsonl"
    processor = ROOT / "tools/brief-corpus.mjs"
    subprocess.run(["node", processor, "train", samples["train"], features], check=True)
    with features.open(encoding="utf8") as stream:
        blocks = [np.asarray(rows, dtype=np.float32) for line in stream if (rows := json.loads(line))]
    matrix = np.concatenate(blocks)
    model = HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=12, learning_rate=0.08,
                                         min_samples_leaf=100, l2_regularization=2, early_stopping=False,
                                         random_state=SEED)
    with threadpool_limits(limits=4):
        model.fit(matrix[:, :-1], matrix[:, -1])
    trees = []
    for (predictor,) in model._predictors:
        trees.append([[float(n["value"])] if n["is_leaf"] else
                      [int(n["feature_idx"]), float(n["num_threshold"]), int(n["left"]), int(n["right"])]
                      for n in predictor.nodes])
    output = cache / "brief-ranker.json"
    output.write_text(json.dumps({"bias": model._baseline_prediction.item(), "trees": trees},
                                 separators=(",", ":")), encoding="utf8")
    report = {"dataset":"abisee/cnn_dailymail", "version":"3.0.0", "revision":REVISION, "seed":SEED,
              "articles":COUNTS, "sentence_examples": len(matrix), "mean_f1": {}}
    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    for split in ("validation", "test"):
        records = cache / f"{split}-outputs.jsonl"
        subprocess.run(["node", processor, "evaluate", samples[split], records, output], check=True)
        results = {}
        with records.open(encoding="utf8") as stream:
            rows = [json.loads(line) for line in stream]
        for index, method in enumerate(("previous", "brief"), 1):
            scores = [scorer.score(r[0], r[index]) for r in rows]
            results[method] = {key: sum(s[key].fmeasure for s in scores)/len(scores) for key in scores[0]}
        report["mean_f1"][split] = results
    dest = ROOT / "website/model"
    (dest / output.name).write_bytes(output.read_bytes())
    (dest / "brief-evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/cnn-3")
    main(parser.parse_args().cache)
