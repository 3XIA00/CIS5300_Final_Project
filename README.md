# Emotion Recognition in Conversation with Dialogue History and DeepMoji Features

CIS 5300 term project. We classify each utterance of the MELD *Friends* dialogues into one of seven emotions. A speaker-aware RoBERTa-base classifier (a reproduction of EmoBERTa without context) is the baseline, and we test two extensions with matched seeds:

- **dialogue history**: the previous N turns of the same dialogue;
- **frozen DeepMoji features**: compared with a randomly initialised DeepMoji encoder of the same architecture.

This README is the step-by-step guide to the code. It shows how to check the data, how to recompute every reported number from the saved predictions (no GPU needed), and how to retrain every system. The data and the saved outputs have their own documentation: [`data.md`](data.md), [`interface.md`](interface.md) and [`scoring.md`](scoring.md).

## Results at a glance

Test scores on the official MELD test set (2,610 utterances). Scores are weighted F1 (W-F1, the main metric) and macro F1 (M-F1), mean ± sample sd over seeds 13, 42 and 2026, computed by `score.py`. The full tables, paired bootstrap intervals and per-class results are in [`output/m4-analysis/analysis.md`](output/m4-analysis/analysis.md).

| System | Dialogue history | DeepMoji | Test W-F1 | Test M-F1 |
|---|---|---|---|---|
| Majority class (`neutral`) | – | – | 31.27 | 9.28 |
| **B** RoBERTa-base (baseline) | – | – | 63.61 ± 0.35 | 46.11 ± 0.83 |
| **C** | N = 5 | – | 63.82 ± 0.75 | 45.87 ± 2.07 |
| **D** | – | pretrained | 62.87 ± 0.43 | 45.27 ± 1.13 |
| **R** | – | random | 62.07 ± 0.96 | 43.10 ± 4.24 |
| **CD** | N = 5 | pretrained | 63.74 ± 0.31 | 46.12 ± 0.94 |
| **CR** | N = 5 | random | 63.86 ± 0.46 | 46.27 ± 0.45 |

What each condition is, and how to read the differences, is in [`milestone4.md`](milestone4.md).

## Code map

```text
prepare_data.py              download MELD at a pinned commit, build data/processed/*.jsonl, verify checksums
score.py                     the only scorer: weighted/macro F1, accuracy, per-class scores, confusion matrix
simple-baseline.py           majority-class baseline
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
  check_torchmoji.py, probe.py, fusion_smoke.py   feasibility checks (deepmoji.md)
tests/                       scorer, input building, history encoding, DeepMoji features
eval/suspected_overlap_test_ids.json   the 11 test utterances that repeat a training scene
```

Each part has its own document with details and design decisions:
- [`simple-baseline.md`](simple-baseline.md): the majority-class baseline.
- [`strong-baseline.md`](strong-baseline.md): condition B.
- [`context.md`](context.md): condition C.
- [`deepmoji.md`](deepmoji.md): the DeepMoji setup and decisions.
- [`milestone4.md`](milestone4.md): the six conditions, the hypotheses and the results.

## 1. Set up

Python 3.12 or later. The reported runs used Python 3.13, PyTorch 2.14.1 and Transformers 5.22.1 (recorded in every `run.json`). From the repository root:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r strong_baseline/requirements.txt     # torch, transformers (training, prediction)
pip install -r deepmoji/requirements.txt            # numpy, scikit-learn, emoji (DeepMoji, analysis scripts)
```

`score.py`, `simple-baseline.py` and `prepare_data.py` need only the Python standard library. The analysis scripts need numpy.

## 2. Check the data

The data is already in `data/` (also packed as `meld_text_data.tar.gz`). Check that it matches the pinned MELD release:

```bash
python prepare_data.py --verify-only
# Verified 12 checksums and all source-to-JSONL records.
```

To download MELD again and rebuild everything: `python prepare_data.py --download --archive`. [`data.md`](data.md) describes the source, format, split sizes and the suspected train/test overlap.

## 3. Run the tests

```bash
python -m unittest discover tests
# Ran 31 tests ... OK (skipped=1)
```

The skipped test compares `score.py` with scikit-learn and runs when scikit-learn is installed. The history-encoding tests need the `roberta-base` tokenizer, which is downloaded the first time (about 2 MB).

## 4. Recompute every reported number (no GPU, about a minute)

All predictions are committed under `output/` (format in [`interface.md`](interface.md)). Scoring them reproduces the paper's numbers without retraining.

**One system, one seed:**

```bash
python score.py --gold data/processed/test.jsonl --pred output/roberta-base/seed13/test.jsonl
python score.py --gold data/processed/test.jsonl --pred output/roberta-base/seed13/test.jsonl \
    --exclude-ids eval/suspected_overlap_test_ids.json
```

The first command prints:

```text
weighted_f1  63.90
macro_f1     47.07
accuracy     64.83
```

It also prints per-class precision, recall and F1, and the confusion matrix. Use `--gold data/processed/dev.jsonl` with a `dev.jsonl` prediction file for dev scores.

**All tables of the report** (six-condition results, paired contrasts with bootstrap CIs, per-class F1, noise floor, examples):

```bash
python -m strong_baseline.analyze_conditions --context-n 5                # -> output/m4-analysis/analysis.md
python -m strong_baseline.analyze_conditions --context-n 5 --split dev    # -> output/m4-analysis/analysis_dev.md
python -m strong_baseline.analyze_context --context-n 5                   # C vs B -> output/roberta-base-ctx5/analysis/
```

Run from a fresh clone, the first two commands regenerate the committed `analysis.md` and `analysis_dev.md` byte-for-byte (about 5 seconds each). `--root <folder>` reads `output/` and `data/` from another copy of the repository and writes there.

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

Each run folder holds `dev.jsonl`, `test.jsonl` and `run.json`. `run.json` records the settings, dev scores for every epoch, the chosen epoch, dev and test scores, training time, GPU, peak memory, input-length statistics, library versions, the model revision and the git commit of the code. [`output/README.md`](output/README.md) describes every folder and file in `output/` and how to score them.

## 5. Retrain from scratch (GPU)

Every training command below writes predictions and `run.json` to `output/<system>/seed<N>/`, following the table above. Checkpoints (about 500 MB each) go to `checkpoints/`, which is git-ignored. Settings are fixed in the code defaults (`python -m strong_baseline.train --help`):
- AdamW, learning rate 2e-5, weight decay 0.01, batch 16;
- at most 5 epochs, 10% warmup, early stopping after 2 epochs without dev improvement;
- the checkpoint is chosen by dev weighted F1.

Do not change them if you want to reproduce the reported runs. Add `--fp16` on a CUDA GPU. Without a GPU, `--limit 64 --epochs 1` runs a quick smoke test on CPU.

**Simple baseline** (seconds, CPU):

```bash
python simple-baseline.py --split dev && python simple-baseline.py --split test
```

**B, the published baseline** (about 4 minutes per seed on a T4 or L4):

```bash
for seed in 13 42 2026; do python -m strong_baseline.train --seed $seed --fp16; done
```

**C, dialogue history** (6–8 minutes per seed with N = 5). N was chosen on dev with seed 13 from {1, 3, 5}, with a seed-42 tie-break between the top two. The rule is in `context.md`.

```bash
for n in 1 3 5; do python -m strong_baseline.train --seed 13 --context-n $n --fp16 --no-checkpoint; done
for seed in 42 2026; do python -m strong_baseline.train --seed $seed --context-n 5 --fp16; done
```

**DeepMoji conditions D, R, CD and CR.** First set up torchMoji once and extract the features (CPU, about a minute):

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
- **Pinned versions.** MELD is pinned to commit `e8cedf27`, torchMoji to commit `9dd01df` and `roberta-base` to revision `e2da8e2`. `requirements.txt` pins the Python packages.

## Milestone documents

| Milestone | Documents |
|---|---|
| M1: proposal, literature review, data | `writeup.pdf` (sources `writeup.md`, `writeup.docx`), `data.md`, `meld_text_data.tar.gz`, `experiment_plan.md` |
| M2: evaluation, simple and strong baselines | `milestone2-report.pdf`, `scoring.md`, `simple-baseline.md`, `strong-baseline.md` |
| M3: dialogue history extension | `milestone3-report.pdf`, `milestone3.md`, `context.md` |
| M4: six conditions, final report | `milestone4.md`, `report/` (report sections in LaTeX) |

`archive/` holds earlier drafts that are not part of any submission.
