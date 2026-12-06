"""Export the CPU experiment for the static portfolio website."""
import json
from pathlib import Path
from shutil import copyfile

import torch

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts" / "cpu"
DEST = ROOT / "website" / "model"


def main():
    checkpoint = torch.load(RUN / "checkpoint.pt", map_location="cpu", weights_only=True)
    DEST.mkdir(parents=True, exist_ok=True)
    layout = {}
    with (DEST / "weights.bin").open("wb") as out:
        for name, tensor in checkpoint["weights"].items():
            array = tensor.detach().numpy().astype("<f4", copy=False)
            layout[name] = {"offset": out.tell(), "elements": array.size}
            out.write(array.tobytes())
    metadata = {key: checkpoint[key] for key in ("config", "vocabulary", "tokenizer")}
    metadata["layout"] = layout
    (DEST / "model.json").write_text(json.dumps(metadata, separators=(",", ":")), encoding="utf-8")
    results = {name: json.loads((RUN / f"{name}.json").read_text(encoding="utf-8"))
               for name in ("history", "metrics", "config")}
    (DEST / "experiment.json").write_text(json.dumps(results), encoding="utf-8")
    copyfile(RUN / "loss.png", DEST.parent / "loss.png")


if __name__ == "__main__":
    main()
