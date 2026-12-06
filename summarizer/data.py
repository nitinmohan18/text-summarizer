from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import unicodedata
from urllib.request import Request, urlopen
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
import torch
from torch.nn.utils.rnn import pad_sequence


DATASET = "EdinburghNLP/xsum"
REVISION = "7d4d486c2f8ef850b1a11aead99b894ff3dd7da9"
DIGESTS = {
    "train": "0bba72d330f2a35ba20321444e54724e487b49f2eab6b26625b5f282d1c797c9",
    "validation": "b7fc808c2dd3d1340349481aeef489e6eb8c22ff5739d8bce6d0f99e5ef8044d",
    "test": "224e9dbc6fed987759c1954603b43cb280b8d475d78893779130aa707d967ed7",
}
TOKENIZER = "nfkc-lower-word-punct-v1"
SPECIAL = ["<pad>", "<unk>", "<bos>", "<eos>"]
PAD, UNK, BOS, EOS = range(4)
TOKEN = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class Config:
    seed: int = 42
    train: int = 10_000
    validation: int = 1_000
    test: int = 1_000
    vocab_cap: int = 15_000
    max_source: int = 200
    max_steps: int = 40
    embedding: int = 128
    hidden: int = 256
    batch_size: int = 32
    epochs: int = 10
    learning_rate: float = 0.002


def tokenize(text):
    return TOKEN.findall(unicodedata.normalize("NFKC", text).lower())


def detokenize(tokens):
    text = re.sub(r"\s+([,.;:!?%)\]])", r"\1", " ".join(tokens))
    return re.sub(r"([(\[])\s+", r"\1", text)


def write_json(path, value):
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parquet_path(split, cache):
    directory = Path(cache) / "xsum" / REVISION
    directory.mkdir(parents=True, exist_ok=True)
    name = f"{split}-00000-of-00001.parquet"
    path = directory / name
    if not path.exists():
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/data/{name}"
        with TemporaryDirectory(dir=directory) as tmp:
            download = Path(tmp) / name
            for attempt in range(6):
                offset = download.stat().st_size if download.exists() else 0
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                try:
                    with urlopen(Request(url, headers=headers), timeout=60) as response:
                        mode = "ab" if response.status == 206 else "wb"
                        with download.open(mode) as out:
                            shutil.copyfileobj(response, out, length=1024 * 1024)
                    with download.open("rb") as source:
                        digest = hashlib.file_digest(source, "sha256").hexdigest()
                    if digest == DIGESTS[split]:
                        break
                    raise OSError(f"Incomplete {split} file or checksum mismatch.")
                except OSError:
                    if attempt == 5:
                        raise
            download.replace(path)
    return path


def shuffled_rows(path, seed, count):
    """Read only a small batch of the archive into memory at once."""
    parquet = pq.ParquetFile(path)
    indices = list(range(parquet.metadata.num_rows))
    random.Random(seed).shuffle(indices)
    for start in range(0, len(indices), count):
        order = indices[start:start + count]
        selected = sorted(order)
        cursor, offset = 0, 0
        found = {}
        for batch in parquet.iter_batches(batch_size=2048, columns=["id", "document", "summary"]):
            end = offset + len(batch)
            first = cursor
            while cursor < len(selected) and selected[cursor] < end:
                cursor += 1
            positions = selected[first:cursor]
            if positions:
                rows = batch.take([i - offset for i in positions]).to_pylist()
                found.update(zip(positions, rows))
            if cursor == len(selected):
                break
            offset = end
        for i in order:
            yield found[i]


def sample_pairs(config, cache=".cache"):
    splits, audit, seen = {}, {}, set()
    for split in ("train", "validation", "test"):
        count = getattr(config, split)
        rows, skipped = [], 0
        for row in shuffled_rows(parquet_path(split, cache), f"{config.seed}/{split}", count):
            doc = tokenize(row["document"] or "")
            target = tokenize(row["summary"] or "")
            if not doc or not target:
                skipped += 1
                continue
            if row["id"] in seen:
                raise ValueError(f"Duplicate article ID {row['id']}")
            seen.add(row["id"])
            rows.append({**row, "source_tokens": doc, "target_tokens": target})
            if len(rows) == getattr(config, split):
                break
        if len(rows) != getattr(config, split):
            raise ValueError(f"Insufficient usable examples in {split}")
        splits[split] = rows
        audit[split] = {
            "count": len(rows), "skipped_empty": skipped,
            "source_truncated_fraction": sum(len(r["source_tokens"]) > config.max_source for r in rows) / len(rows),
            "target_truncated_fraction": sum(len(r["target_tokens"]) + 1 > config.max_steps for r in rows) / len(rows),
        }
    return splits, audit


def training_vocabulary(rows, cap):
    counts = Counter()
    for row in rows:
        counts.update(row["source_tokens"])
        counts.update(row["target_tokens"])
    return SPECIAL + [word for word, _ in counts.most_common(cap - len(SPECIAL))]


def encode_pairs(rows, lookup, config):
    pairs = []
    for row in rows:
        src = [lookup.get(t, UNK) for t in row["source_tokens"][:config.max_source]]
        tgt = [lookup.get(t, UNK) for t in row["target_tokens"][:config.max_steps - 1]]
        pairs.append((torch.tensor(src), torch.tensor([BOS, *tgt, EOS])))
    return pairs


def collate(pairs):
    src, tgt = zip(*pairs)
    return (pad_sequence(src, batch_first=True, padding_value=PAD),
            torch.tensor([len(s) for s in src]),
            pad_sequence(tgt, batch_first=True, padding_value=PAD))
