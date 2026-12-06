# Text summarization using a Seq2Seq RNN

Train an English news summarizer from scratch and explore its predictions in [the project notebook](Seq2Seq_Text_Summarization.ipynb). The bundled CPU experiment includes the LSTM weights, vocabulary, and held-out predictions. The notebook can generate a summary from a pasted article without downloading XSum or retraining.

## Results from the bundled experiment

The model trained on 5,000 XSum articles. Epoch 10 had the lowest validation loss, **4.771** across 500 validation articles. The frozen checkpoint produced a nonempty summary and emitted the end token for all 500 test articles.

| Mean F1, scale 0–1 | LSTM | First sentence |
| --- | ---: | ---: |
| ROUGE-1 | 0.1277 | 0.1536 |
| ROUGE-2 | 0.0121 | 0.0164 |
| ROUGE-L | 0.1124 | 0.1136 |

The first sentence had higher average overlap on all three measures. On individual articles the LSTM achieved higher ROUGE-L in 246 cases, tied in 9, and scored lower in 245. The decoder produced only **41 distinct summaries** across 500 articles. Every prediction contained at least one unknown-word marker. The 150-token input limit truncated 83.4% of test articles.

One concrete failure appears in article `40432062`. The reference reports failed fire-safety tests on high-rise cladding in England. The generated phrase “has been arrested” introduces an unsupported event and omits the test results. Article `22932001`, about a man surviving a fall from an apartment building, received the same arrest wording. These cases illustrate how a familiar phrase can recur across unrelated articles. The notebook's human ratings are recorded independently by its reviewers. [Held-out predictions](artifacts/cpu/predictions.jsonl) · [Review articles](artifacts/cpu/review_cases.json)

## Run the notebook on this computer

Open PowerShell in the project folder. The local virtual environment is named `.venv`.

```powershell
.\.venv\Scripts\python.exe -m notebook Seq2Seq_Text_Summarization.ipynb
```

For a new installation, use Python 3.11 or newer, run the following commands first, then launch the notebook.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For a quick demo, run **Setup** and both code cells under **Summarize an article**. Edit the article in the last cell. The output includes the summary, the number of input tokens consumed, and whether decoding ended naturally or reached the limit. **Run All** with the default settings also displays the saved experiment and evaluation results.

For Colab, place the notebook, `summarizer/`, `requirements.txt`, and `artifacts/cpu/` in the same project directory on Google Drive. Open the notebook in Colab, mount Drive, use `%cd` to change to that project directory, and run `%pip install -r requirements.txt` in a setup cell. The notebook detects a CUDA runtime when available. Keeping the active run on Drive preserves the results across sessions.

## Repeat training and scoring

In **Setup**, set `TRAIN_NEW = True` and choose a preset. Run the notebook from top to bottom. Training downloads the three pinned XSum Parquet files (about 333 MB in total) to `.cache/`. Each new notebook run saves its outputs under a fresh subdirectory of `runs/`.

| Preset | Train / validation / test | Vocabulary cap | Article / output token limits | Embedding / hidden | Epochs |
| --- | --- | --- | --- | --- | --- |
| `cpu` | 5,000 / 500 / 500 | 6,000 | 150 / 40 | 64 / 96 | 10 |
| `prd` | 10,000 / 1,000 / 1,000 | 15,000 | 200 / 40 | 128 / 256 | 10 |
| `smoke` | 64 / 16 / 16 | 500 | 48 / 16 | 16 / 24 | 2 |

The same training and evaluation functions run from the command line. Use a new directory name for each experiment.

```powershell
.\.venv\Scripts\python.exe -m summarizer.train --preset prd --run runs\experiment-1
.\.venv\Scripts\python.exe -m summarizer.evaluate --run runs\experiment-1
```

Sampling and weight initialization use seed 42. Exact floating-point results can vary by hardware and PyTorch version. The data source is the pinned [EdinburghNLP XSum revision](https://huggingface.co/datasets/EdinburghNLP/xsum/tree/7d4d486c2f8ef850b1a11aead99b894ff3dd7da9).

## Read the experiment outputs

| File in the run directory | What it contains |
| --- | --- |
| `config.json`, `split_ids.json` | Actual settings, data revision, environment, split membership, skipped pairs, and truncation rates |
| `inspection.json` | A training article, its tokens, shifted decoder input and target, and model tensor shapes |
| `history.json`, `loss.png` | Per-token training and validation loss, and the selected epoch |
| `checkpoint.pt` | Weights, vocabulary in ID order, tokenizer identifier, and configuration for standalone inference |
| `metrics.json`, `predictions.jsonl` | Aggregate and per-article ROUGE F1 scores for the model and first-sentence baseline, predictions, references, and stopping reasons |
| `review_cases.json` | Fixed review sample with the complete article, reference, and generated summary |
| `ratings.json` | Human scores, reviewer names, and evidence notes, created on the first saved review |

## Complete the human review

Run the **Human review** cells with `OPEN_REVIEW = True`. Read each assigned article and rate readability, relevance, and factual correctness from 1 to 3 using the notebook rubric. Save each case before advancing. The form resumes at the first unrated article. Rerun the final cell to see the number of reviewers, rating distributions, and annotated examples. An unreviewed run reports zero completed ratings.
