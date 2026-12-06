import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from rouge_score import rouge_scorer
import torch

from .data import detokenize, parquet_path, read_json, tokenize, write_json
from .model import Summarizer


METRICS = ("rouge1", "rouge2", "rougeL")
DIMENSIONS = ("readability", "relevance", "factual_correctness")


def first_sentence(text, budget):
    # A deterministic lead-sentence heuristic. A paragraph break also ends the lead.
    lead = re.split(r'(?<=[.!?])\s+|\n+', text.strip(), maxsplit=1)[0]
    return detokenize(tokenize(lead)[:budget])


def evaluate(run, cache=".cache", device="cpu"):
    run = Path(run)
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    summarizer = Summarizer(run / "checkpoint.pt", device)
    test_ids = read_json(run / "split_ids.json")["test"]
    review_ids = random.Random(summarizer.config.seed).sample(test_ids, min(30, len(test_ids)))
    table = pq.read_table(parquet_path("test", cache), filters=[("id", "in", test_ids)])
    rows = {row["id"]: row for row in table.to_pylist()}
    scorer = rouge_scorer.RougeScorer(METRICS, use_stemmer=True)
    totals = {system: Counter() for system in ("model", "baseline")}
    empty, stops = 0, Counter()
    review = {}
    batch_size = summarizer.config.batch_size
    with TemporaryDirectory(dir=run) as tmp:
        predictions = Path(tmp) / "predictions.jsonl"
        with predictions.open("w", encoding="utf-8") as out:
            for i in range(0, len(test_ids), batch_size):
                batch = [rows[idx] for idx in test_ids[i:i + batch_size]]
                results = summarizer.summarize_batch([r["document"] for r in batch])
                for row, result in zip(batch, results):
                    baseline = first_sentence(row["document"], summarizer.config.max_steps)
                    scores = {}
                    for system, text in (("model", result["summary"]), ("baseline", baseline)):
                        score = scorer.score(row["summary"], text)
                        scores[system] = {key: value.fmeasure for key, value in score.items()}
                        totals[system].update(scores[system])
                    empty += not result["summary"]
                    stops[result["stop_reason"]] += 1
                    record = {"id": row["id"], "reference": row["summary"], **result,
                              "baseline": baseline, "scores": scores}
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    if row["id"] in review_ids:
                        review[row["id"]] = {**record, "article": row["document"]}
        cases = [review[idx] for idx in review_ids]
        # Do not associate existing human ratings with changed predictions or articles.
        if (run / "ratings.json").exists() and cases != read_json(run / "review_cases.json"):
            raise ValueError("Review cases changed. Evaluate this checkpoint in a separate run directory.")
        predictions.replace(run / "predictions.jsonl")
        write_json(run / "review_cases.json", cases)
    report = {
        "test_count": len(test_ids), "empty_generations": empty, "stop_reasons": dict(stops),
        "metric": f"rouge-score {version('rouge-score')}, default tokenizer, Porter stemming, "
                  "mean per-article F1 on a 0–1 scale",
        "mean_f1": {s: {m: counts[m] / len(test_ids) for m in METRICS} for s, counts in totals.items()},
        "review_seed": summarizer.config.seed, "review_sample_size": len(review_ids),
    }
    write_json(run / "metrics.json", report)
    return report


def review_report(run):
    run = Path(run)
    cases = {row["id"]: row for row in read_json(run / "review_cases.json")}
    ratings = read_json(run / "ratings.json") if (run / "ratings.json").exists() else {}
    distributions = {d: {str(n): 0 for n in (1, 2, 3)} for d in DIMENSIONS}
    reviewers = set()
    for idx, row in ratings.items():
        if idx not in cases or not row["reviewer"].strip():
            raise ValueError(f"Invalid review for article {idx}")
        for dimension in DIMENSIONS:
            distributions[dimension][str(row[dimension])] += 1
        reviewers.add(row["reviewer"])
    return {"reviewed": len(ratings), "assigned": len(cases), "reviewers": len(reviewers),
            "distributions": distributions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score a trained checkpoint on its held-out test set.")
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.run), indent=2))
