import argparse
from dataclasses import asdict, replace
import math
from pathlib import Path
import platform
import random
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import (DATASET, REVISION, SPECIAL, TOKENIZER, UNK, PAD, Config, collate,
                   encode_pairs, sample_pairs, training_vocabulary, write_json)
from .model import Seq2Seq


def preset(name):
    config = Config()
    if name == "cpu":
        return replace(config, embedding=64, hidden=96, vocab_cap=6000,
                       train=5000, validation=500, test=500, max_source=150)
    if name == "smoke":
        return replace(config, train=64, validation=16, test=16, embedding=16, hidden=24,
                       vocab_cap=500, max_source=48, max_steps=16, epochs=2)
    if name != "prd":
        raise ValueError(f"Unknown configuration {name}")
    return config


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    total_loss, tokens = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for source, lengths, target in loader:
            source, target = source.to(device), target.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            scores = model(source, lengths, target[:, :-1])
            expected = target[:, 1:].reshape(-1)
            loss = F.cross_entropy(scores.flatten(0, 1), expected, ignore_index=PAD, reduction="sum")
            count = expected.ne(PAD).sum().item()
            if optimizer is not None:
                (loss / count).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            total_loss += loss.item()
            tokens += count
    mean = total_loss / tokens
    if not math.isfinite(mean):
        raise ValueError("Non-finite epoch loss")
    return mean


def train(run, config, cache=".cache", device=None):
    run = Path(run)
    run.mkdir(parents=True, exist_ok=False)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.seed)
    random.seed(config.seed)
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    splits, audit = sample_pairs(config, cache)
    words = training_vocabulary(splits["train"], config.vocab_cap)
    lookup = {word: i for i, word in enumerate(words)}
    write_json(run / "split_ids.json", {s: [r["id"] for r in rows] for s, rows in splits.items()})
    write_json(run / "config.json", {
        "dataset": DATASET, "revision": REVISION, "tokenizer": TOKENIZER, "config": asdict(config),
        "device": str(device), "torch": str(torch.__version__), "python": platform.python_version(),
        "optimizer": "Adam", "teacher_forcing": 1.0, "gradient_clip_norm": 1.0,
        "vocabulary_size": len(words), "special_tokens": {w: lookup[w] for w in SPECIAL},
        "audit": audit, "split_ids_disjoint": True,
    })
    encoded = {s: encode_pairs(splits[s], lookup, config) for s in ("train", "validation")}
    loaders = {s: DataLoader(pairs, batch_size=config.batch_size, shuffle=(s == "train"),
                             collate_fn=collate) for s, pairs in encoded.items()}
    model = Seq2Seq(len(words), config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    # Use an actually truncated target when available so EOS preservation is visible.
    idx = next((i for i, r in enumerate(splits["train"])
                if len(r["target_tokens"]) >= config.max_steps), 0)
    example = splits["train"][idx]
    source, lengths, target = collate([encoded["train"][idx]])
    with torch.no_grad():
        states = model.encode(source.to(device), lengths)
        logits = model(source.to(device), lengths, target[:, :-1].to(device))
    write_json(run / "inspection.json", {
        **example, "decoder_input": [words[i] for i in target[0, :-1]],
        "prediction_target": [words[i] for i in target[0, 1:]],
        "unseen_lookup": lookup.get("this_word_is_absent_from_the_vocabulary_87654321", UNK),
        "source_shape": list(source.shape), "hidden_shape": list(states[0].shape),
        "cell_shape": list(states[1].shape), "logit_shape": list(logits.shape),
    })
    best_loss, best_epoch = math.inf, 0
    history = []
    for epoch in range(1, config.epochs + 1):
        start = time.monotonic()
        train_loss = run_epoch(model, loaders["train"], device, optimizer)
        val_loss = run_epoch(model, loaders["validation"], device)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss,
                        "seconds": round(time.monotonic() - start, 1)})
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            torch.save({"config": asdict(config), "vocabulary": words, "tokenizer": TOKENIZER,
                        "weights": model.state_dict(), "epoch": best_epoch,
                        "validation_loss": best_loss}, run / "checkpoint.tmp")
            (run / "checkpoint.tmp").replace(run / "checkpoint.pt")
        write_json(run / "history.json", {"best_epoch": best_epoch, "best_loss": best_loss,
                                          "epochs": history})
        print(f"Epoch {epoch:2d}  train {train_loss:.3f}  validation {val_loss:.3f}  "
              f"{history[-1]['seconds']} s", flush=True)
    from matplotlib.figure import Figure
    figure = Figure(figsize=(7, 4), layout="constrained")
    ax = figure.subplots()
    for key, label in (("train_loss", "Train"), ("validation_loss", "Validation")):
        ax.plot([e["epoch"] for e in history], [e[key] for e in history], marker="o", label=label)
    ax.axvline(best_epoch, color="gray", linestyle=":", label="Selected checkpoint")
    ax.set(xlabel="Epoch", ylabel="Cross-entropy per target token", title="Training and validation loss")
    ax.legend()
    figure.savefig(run / "loss.png", dpi=140)
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a new XSum encoder–decoder model.")
    parser.add_argument("--preset", choices=("cpu", "prd", "smoke"), default="cpu")
    parser.add_argument("--run", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    train(args.run, preset(args.preset))
