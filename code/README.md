# `code/`: step-by-step guide to running the code

This folder holds all code of the project: data preparation, the evaluation script, the simple baseline, the published baseline (RoBERTa-base, condition B), the two extensions (dialogue history and DeepMoji features), the analysis scripts and the tests. The project and its results are introduced in the [top-level README](../README.md).

This guide shows how to check the data, how to recompute every reported number from the saved predictions (no GPU needed), and how to retrain every system. The data and the saved outputs have their own documentation: [`docs/data.md`](../docs/data.md), [`docs/interface.md`](../docs/interface.md), [`docs/scoring.md`](../docs/scoring.md) and [`output/README.md`](../output/README.md).

**Where to run the commands.** Every command in this guide is run from the **project root**: the folder that holds `data/`, `code/` and `output/` (one level above this file). Paths such as `data/processed/test.jsonl` and `output/roberta-base/` are relative to it.

## Code map

```text
code/
  prepare_data.py              download MELD at a pinned commit, build data/processed/*.jsonl, verify checksums
  score.py                     the evaluation script and only scorer: weighted/macro F1, accuracy, per-class scores, confusion matrix
  simple-baseline.py           majority-class baseline (simple-baseline.ipynb runs it in Jupyter or Colab)
  strong_baseline/
    data.py                    load splits, order turns within dialogues, build "Speaker: text" inputs with history
    model.py                   RoBERTa + linear classifier on <s>, optional DeepMoji features concatenated
    train.py                   training for all six conditions (flags --context-n and --aux), dev selection, run.json
    predict.py                 regenerate predictions from a saved checkpoint
    analyze_context.py         C vs B analysis (Milestone 3)
    analyze_conditions.py      six-condition analysis, contrasts, bootstrap, per-class, examples (Milestone 4)
    colab.ipynb                Colab: condition B
    colab_context.ipynb        Colab: choose N, condition C
    colab_m4.ipynb             Colab: D, R, CD, CR and ablations
  deepmoji/
    setup_torchmoji.py         clone torchMoji at a pinned commit, apply three fixes, download and check the weights
    extract_features.py        2304-dim DeepMoji features for every utterance (pretrained, or random per seed)
    features.py                standardise with train statistics, clip to ±5, check row order
    ablate.py                  inference ablation: how much a trained model relies on each part of its input
    check_torchmoji.py, probe.py, fusion_smoke.py   feasibility checks (docs/deepmoji.md)
    colab_m3.ipynb             Colab: the Milestone 3 LayerNorm check
  eval/suspected_overlap_test_ids.json   the 11 test utterances that repeat a training scene
  tests/                       scorer, input building, history encoding, DeepMoji features
```

Each part has its own document with details and design decisions:
- [`docs/simple-baseline.md`](../docs/simple-baseline.md): the majority-class baseline.
- [`docs/strong-baseline.md`](../docs/strong-baseline.md): condition B.
- [`docs/context.md`](../docs/context.md): condition C.
- [`docs/deepmoji.md`](../docs/deepmoji.md): the DeepMoji setup and decisions.
- [`docs/milestone4.md`](../docs/milestone4.md): the six conditions, the hypotheses and the results.

## 1. Set up

Python 3.12 or later. The reported runs used Python 3.13, PyTorch 2.14.1 and Transformers 5.22.1 (recorded in every `run.json`). From the project root:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r code/strong_baseline/requirements.txt     # torch, transformers (training, prediction)
pip install -r code/deepmoji/requirements.txt            # numpy, scikit-learn, emoji (DeepMoji, analysis scripts)
export PYTHONPATH=code
```

`PYTHONPATH=code` lets Python find the two packages in this folder, so that `python -m strong_baseline.train` and `python -m deepmoji.extract_features` work from the project root. Set it once per terminal:

| Shell | Command |
|---|---|
| bash, zsh | `export PYTHONPATH=code` |
| PowerShell | `$env:PYTHONPATH = "code"` |
| Windows cmd | `set PYTHONPATH=code` |
| Colab or Jupyter | `%env PYTHONPATH=code` |

Without it, the `python -m ...` commands stop with `ModuleNotFoundError: No module named 'strong_baseline'`. Scripts called by path (`python code/score.py`) and the tests do not need it.

`score.py`, `simple-baseline.py` and `prepare_data.py` need only the Python standard library. The analysis scripts need numpy.

## 2. Check the data

The data is already in `data/`. Check that it matches the pinned MELD release:

```bash
python code/prepare_data.py --verify-only
# Verified 12 checksums and all source-to-JSONL records.
```

To download MELD again and rebuild everything: `python code/prepare_data.py --download --archive`. [`docs/data.md`](../docs/data.md) describes the source, format, split sizes and the suspected train/test overlap. `--archive` also repacks `data/` as `docs/milestones/meld_text_data.tar.gz`, the Milestone 1 data archive.

## 3. Run the tests

```bash
python -m unittest discover code/tests
# Ran 31 tests ... OK (skipped=1)
```

The skipped test compares `score.py` with scikit-learn and runs when scikit-learn is installed. The history-encoding tests need the `roberta-base` tokenizer, which is downloaded the first time (about 2 MB).

## 4. Recompute every reported number (no GPU, about a minute)

All predictions are saved under `output/` (format in [`docs/interface.md`](../docs/interface.md)). Scoring them reproduces the report's numbers without retraining.

**One system, one seed:**

```bash
python code/score.py --gold data/processed/test.jsonl --pred output/roberta-base/seed13/test.jsonl
python code/score.py --gold data/processed/test.jsonl --pred output/roberta-base/seed13/test.jsonl \
    --exclude-ids code/eval/suspected_overlap_test_ids.json
```

The first command prints:

```text
weighted_f1  63.90
macro_f1     47.07
accuracy     64.83
```

It also prints per-class precision, recall and F1, and the confusion matrix. Use `--gold data/processed/dev.jsonl` with a `dev.jsonl` prediction file for dev scores. `output/test_gold.jsonl` holds the same test gold labels and can be passed to `--gold` as well.

**All tables of the report** (six-condition results, paired contrasts with bootstrap CIs, per-class F1, noise floor, examples):

```bash
python -m strong_baseline.analyze_conditions --context-n 5                # -> output/m4-analysis/analysis.md
python -m strong_baseline.analyze_conditions --context-n 5 --split dev    # -> output/m4-analysis/analysis_dev.md
python -m strong_baseline.analyze_context --context-n 5                   # C vs B -> output/roberta-base-ctx5/analysis/
```

Run from a fresh copy, the first two commands regenerate the saved `analysis.md` and `analysis_dev.md` byte-for-byte (about 5 seconds each; on Windows the files are written with CRLF line endings, the content is the same). `--root <folder>` reads `output/` and `data/` from another copy of the project and writes there.

The output folders are:

| Folder under `output/` | System | Seeds |
|---|---|---|
| `simple-baseline/` | majority class | – |
| `roberta-base/` | B | 13, 42, 2026, 31415, 27182 |
| `roberta-base-ctx1/`, `-ctx3/` | C with N = 1, 3 (N search; chosen on dev) | 13 (N = 3 also 42, tie-break) |
| `roberta-base-ctx5/` | C, N = 5 | 13, 42, 2026 |
| `roberta-base+deepmoji/`, `roberta-base+random/` | D, R | 13, 42, 2026 |
| `roberta-base-ctx5+deepmoji/`, `roberta-base-ctx5+random/` | CD, CR | 13, 42, 2026 |
| `ablation/` | inference ablation of D and CD | 13, 42, 2026 |
| `deepmoji-probe/` | logistic regression on DeepMoji features alone | – |

Each run folder holds `dev.jsonl`, `test.jsonl` and `run.json`. `run.json` records the settings, dev scores for every epoch, the chosen epoch, dev and test scores, training time, GPU, peak memory, input-length statistics, library versions, the model revision and the git commit of the code. [`output/README.md`](../output/README.md) describes every folder and file in `output/` and how to score them.

## 5. Retrain from scratch (GPU)

Every training command below writes predictions and `run.json` to `output/<system>/seed<N>/`, following the table above. Checkpoints (about 500 MB each) go to `checkpoints/` in the project root, which is git-ignored. Settings are fixed in the code defaults (`python -m strong_baseline.train --help`):
- AdamW, learning rate 2e-5, weight decay 0.01, batch 16;
- at most 5 epochs, 10% warmup, early stopping after 2 epochs without dev improvement;
- the checkpoint is chosen by dev weighted F1.

Do not change them if you want to reproduce the reported runs. Add `--fp16` on a CUDA GPU. Without a GPU, `--limit 64 --epochs 1` runs a quick smoke test on CPU.

**Simple baseline** (seconds, CPU):

```bash
python code/simple-baseline.py --split dev && python code/simple-baseline.py --split test
```

**B, the published baseline** (about 4 minutes per seed on a T4 or L4):

```bash
for seed in 13 42 2026; do python -m strong_baseline.train --seed $seed --fp16; done
```

**C, dialogue history** (6–8 minutes per seed with N = 5). N was chosen on dev with seed 13 from {1, 3, 5}, with a seed-42 tie-break between the top two. The rule is in [`docs/context.md`](../docs/context.md).

```bash
for n in 1 3 5; do python -m strong_baseline.train --seed 13 --context-n $n --fp16 --no-checkpoint; done
for seed in 42 2026; do python -m strong_baseline.train --seed $seed --context-n 5 --fp16; done
```

**DeepMoji conditions D, R, CD and CR.** First set up torchMoji once and extract the features (CPU, about a minute). Both steps write to git-ignored folders in the project root (`third_party/` and `features/`):

```bash
python -m deepmoji.setup_torchmoji          # pinned clone, three compatibility fixes, weights with SHA-256 check
python -m deepmoji.extract_features         # pretrained features -> features/deepmoji/pretrained/
for seed in 13 42 2026; do python -m deepmoji.extract_features --random-seed $seed; done   # one random encoder per seed
```

Then train. D and R take about 5 minutes each, CD and CR about 8 minutes each (T4). Keep the D and CD checkpoints for the ablation:

```bash
for seed in 13 42 2026; do
  python -m strong_baseline.train --seed $seed --aux deepmoji --fp16                                  # D
  python -m strong_baseline.train --seed $seed --aux random --fp16 --no-checkpoint                    # R
  python -m strong_baseline.train --seed $seed --context-n 5 --aux deepmoji --fp16                    # CD
  python -m strong_baseline.train --seed $seed --context-n 5 --aux random --fp16 --no-checkpoint      # CR
  python -m deepmoji.ablate --checkpoint checkpoints/roberta-base+deepmoji/seed$seed \
      --out output/ablation/roberta-base+deepmoji-seed$seed.json
  python -m deepmoji.ablate --checkpoint checkpoints/roberta-base-ctx5+deepmoji/seed$seed \
      --out output/ablation/roberta-base-ctx5+deepmoji-seed$seed.json
done
```

Then rerun the analysis in step 4.

**On Colab.** Each notebook clones the repository, installs the pinned packages, runs the commands above and saves the outputs (zip or Google Drive):
- [`strong_baseline/colab.ipynb`](strong_baseline/colab.ipynb): B.
- [`strong_baseline/colab_context.ipynb`](strong_baseline/colab_context.ipynb): N search and C.
- [`strong_baseline/colab_m4.ipynb`](strong_baseline/colab_m4.ipynb): D, R, CD, CR and the ablations. It resumes from Google Drive after a disconnect.

Training every run in `output/` took 133 GPU minutes in total (from `run.json`), plus setup and the ablations, so plan on about 2.5–3 hours of Colab GPU time.

**Regenerating predictions from a checkpoint** without retraining:

```bash
python -m strong_baseline.predict --checkpoint checkpoints/roberta-base/seed13 --split test \
    --out output/roberta-base/seed13/test.jsonl
```

## 6. Reproducibility notes

- **Same data, settings and seeds, small numerical differences.** GPU kernels are not bit-for-bit deterministic, and our runs used two GPU types (B on L4 for seeds 13, 42 and 2026; all other conditions on T4). A retrained model can therefore differ from ours by a few tenths of a point. Compare means over seeds, not single runs. The seed-to-seed sd is 0.3–1.0 points of W-F1 and up to about 4 points of M-F1.
- **Test was used only for the final evaluation.** Every setting, the history length N and every checkpoint were chosen on dev. The analyses of the test set are post-hoc.
- **Overlap.** Every test score is also reported without the 11 suspected-overlap utterances (`--exclude-ids`). The difference is at most 0.12 points on any reported mean.
- **Pinned versions.** MELD is pinned to commit `e8cedf27`, torchMoji to commit `9dd01df` and `roberta-base` to revision `e2da8e2`. The two `requirements.txt` files pin the Python packages.
- **Run records made before the move into `code/`.** The saved `run.json` files record the git commit of the code that produced them. At those commits the same files sat one level higher (`strong_baseline/train.py` rather than `code/strong_baseline/train.py`); the code itself is unchanged apart from where it looks for `data/` and `output/`.
