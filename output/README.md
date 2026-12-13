# `output/`: predictions, run records and analyses

Everything in this folder was produced by the code in [`code/`](../code/). Every reported number can be recomputed from these files with `code/score.py` on a CPU, without retraining. How to retrain is in the [code README](../code/README.md#5-retrain-from-scratch-gpu).

## Folders

| Folder | System | Seeds | Produced by |
|---|---|---|---|
| `simple-baseline/` | majority class (`neutral`) | – | `python code/simple-baseline.py --split {dev,test}` |
| `roberta-base/` | **B**, RoBERTa-base baseline | 13, 42, 2026 (+ 31415, 27182 in M2) | `python -m strong_baseline.train --seed S` |
| `roberta-base-ctx1/`, `roberta-base-ctx3/` | C with N = 1 or 3, used only to choose N on dev | 13 (N = 3 also 42) | `... --context-n N` |
| `roberta-base-ctx5/` | **C**, N = 5 turns of history | 13, 42, 2026 | `... --context-n 5` |
| `roberta-base+deepmoji/` | **D**, pretrained DeepMoji features | 13, 42, 2026 | `... --aux deepmoji` |
| `roberta-base+random/` | **R**, random-weight DeepMoji features | 13, 42, 2026 | `... --aux random` |
| `roberta-base-ctx5+deepmoji/` | **CD**, history + pretrained features | 13, 42, 2026 | `... --context-n 5 --aux deepmoji` |
| `roberta-base-ctx5+random/` | **CR**, history + random features | 13, 42, 2026 | `... --context-n 5 --aux random` |
| `ablation/` | inference ablation of the D and CD checkpoints | 13, 42, 2026 | `python -m deepmoji.ablate --checkpoint ... --out ...` |
| `deepmoji-probe/` | logistic regression on DeepMoji features alone (M2 features, before the hyphen split) | – | `python -m deepmoji.probe` |
| `m4-analysis/` | six-condition analysis on test and dev | – | `python -m strong_baseline.analyze_conditions` |
| `roberta-base-ctx5/analysis/` | C vs B analysis (M3) | – | `python -m strong_baseline.analyze_context` |
| `m3-checks/` | M3 dev checks that fixed the DeepMoji settings | see its [README](m3-checks/README.md) | – |
| `test_gold.jsonl` | test gold labels (`id`, `label`), in the same format as the prediction files | – | copied from `data/processed/test.jsonl` |

`test_gold.jsonl` holds the 2,610 test gold labels, as the course asks for the output folder. It is an exact copy of the `id` and `label` fields of `data/processed/test.jsonl`, so either file can be passed to `score.py --gold`.

The six conditions B, C, D, R, CD and CR are defined in [`milestone4.md`](../docs/milestone4.md). The report uses seeds 13, 42 and 2026 for all of them; the two extra B seeds were run in M2.

## Files in a run folder

Each seeded run is in `<system>/seed<N>/`:

| File | Content |
|---|---|
| `dev.jsonl`, `test.jsonl` | Predictions of the checkpoint chosen on dev, one line per utterance |
| `run.json` | Everything needed to describe and audit the run (below) |

**Prediction format** (defined in [`interface.md`](../docs/interface.md)): UTF-8 JSON Lines with exactly two fields, the gold `id` and a lowercase label name.

```json
{"id": "test:0:0", "label": "neutral"}
```

**`run.json` fields:**

| Field | Content |
|---|---|
| `system`, `config` | System name and every setting: seed, history N, `max_length`, `aux`, learning rate, batch size, epochs, patience, warmup, weight decay, … |
| `results` | Dev, test and test-without-overlap scores (W-F1, M-F1, accuracy, n) of the chosen checkpoint |
| `epochs`, `best_epoch` | Per-epoch train loss and dev scores; which epoch was kept. DeepMoji runs also record the classifier gradient ratio (`classifier_grad_norm.aux_over_s`) |
| `token_lengths` | Input lengths per split; for history runs also how many history turns were dropped to fit (0 in every run) |
| `aux_features` | D, R, CD and CR only: feature source, standardisation and the share of clipped values |
| `train_seconds`, `device`, `peak_gpu_memory_mb` | Cost of the run |
| `versions`, `model_revision`, `code` | Python, PyTorch and Transformers versions, the `roberta-base` revision, and the git commit of the code |

The B runs in `roberta-base/` were made in M2 with an earlier version of `train.py`: their `run.json` has no `code` field and a shorter `token_lengths` (max, 95th percentile, truncated).

`feature_dir` inside `aux_features` is the path on the machine that ran the job (for example a Colab path). The features themselves are not committed; `deepmoji/extract_features.py` regenerates them.

**`ablation/<system>-seed<N>.json`** is a list with one element (one ablation setting). That element holds, for one checkpoint on dev: the full-model scores (`dev_full`), the scores with the `<s>` part of the classifier input replaced by its train mean (`dev_without_s`) and with the DeepMoji part replaced by its train mean (`dev_without_deepmoji`), the share of predictions that change (`predictions_changed_pct`), and the mean size of each part's contribution to the logits (`mean_logit_contribution`).

## Scoring predictions with `score.py`

`code/score.py` is the evaluation script. It needs only the Python standard library. Run it from the project root, the folder that holds `data/`, `code/` and `output/`.

**One prediction file:**

```bash
python code/score.py --gold data/processed/test.jsonl --pred output/roberta-base/seed13/test.jsonl
```

```text
weighted_f1  63.90
macro_f1     47.07
accuracy     64.83
```

followed by per-class precision, recall and F1, and the confusion matrix.

The gold labels can also be read from this folder: `--gold output/test_gold.jsonl` gives the same scores.

**Options:**

| Option | Use |
|---|---|
| `--gold data/processed/dev.jsonl` | Score a `dev.jsonl` prediction file. The gold split must match the prediction file |
| `--exclude-ids code/eval/suspected_overlap_test_ids.json` | Leave out the 11 suspected test utterances: those on the list suspected of coming from the same scene as a training utterance (heuristic audit plus manual review, `docs/data.md`). The prediction file still covers the full test set |
| `--json <path>` | Also write all metrics, per-class scores and the confusion matrix as JSON |

`score.py` stops with an error, and prints no score, if a prediction is missing, duplicated, has an unknown id or label, or has extra fields. Metric definitions and design choices are in [`scoring.md`](../docs/scoring.md).

**All seeds of one system** (bash):

```bash
for s in 13 42 2026; do
  python code/score.py --gold data/processed/test.jsonl --pred output/roberta-base+deepmoji/seed$s/test.jsonl | sed -n 3,4p
done
```

The report gives the mean ± sample standard deviation of these three runs. `analyze_conditions` computes them for all six conditions at once.

**All tables of the report** (these need numpy, and `PYTHONPATH=code` so that Python finds the `strong_baseline` package):

```bash
export PYTHONPATH=code                                                   # PowerShell: $env:PYTHONPATH = "code"
python -m strong_baseline.analyze_conditions --context-n 5               # -> output/m4-analysis/analysis.md
python -m strong_baseline.analyze_conditions --context-n 5 --split dev   # -> output/m4-analysis/analysis_dev.md
python -m strong_baseline.analyze_context --context-n 5                  # -> output/roberta-base-ctx5/analysis/
```

`analysis.md` contains:
1. the six-condition results;
2. paired contrasts with dialogue-level bootstrap intervals;
3. per-class F1;
4. which predictions change, by gold class;
5. continuation vs emotion shift;
6. the inference ablation;
7. examples.

Run from a clean clone, the first two commands regenerate the committed files byte-for-byte. On Windows they are written with CRLF line endings; the content is the same (`git diff --ignore-cr-at-eol` shows no change).

On a Windows console that uses a non-UTF-8 code page (for example GBK on a Chinese system), `analyze_conditions` can stop with a `UnicodeEncodeError` when it prints. Set `PYTHONIOENCODING=utf-8` first (PowerShell: `$env:PYTHONIOENCODING = "utf-8"`; bash: `export PYTHONIOENCODING=utf-8`).

## What is not here

- **Model checkpoints** (about 500 MB each) are git-ignored. Retrain with the commands in [`code/README.md`](../code/README.md), or regenerate predictions from a checkpoint with `python -m strong_baseline.predict`.
- **DeepMoji features** (`features/`) are git-ignored and regenerated by `deepmoji/extract_features.py`.
- **Retrained runs differ slightly.** GPU kernels are not bit-for-bit deterministic, so a retrained run can differ from the committed predictions by a few tenths of a point. The committed files are the ones the report is based on.
