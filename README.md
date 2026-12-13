# Emotion Recognition in Conversation with Dialogue History and DeepMoji Features

CIS 5300 term project. We classify each utterance of the MELD *Friends* dialogues into one of seven emotions. A speaker-aware RoBERTa-base classifier (a reproduction of EmoBERTa without context) is the baseline, and we test two extensions with matched seeds:

- **dialogue history**: the previous N turns of the same dialogue;
- **frozen DeepMoji features**: compared with a randomly initialised DeepMoji encoder of the same architecture.

## What is where

| Folder | Content | Start with |
|---|---|---|
| [`data/`](data/) | The MELD text data used by every experiment: official train / dev / test splits (raw CSV and processed JSONL), label map, statistics, checksums and the source licence | [`docs/data.md`](docs/data.md) |
| [`code/`](code/) | All code: data preparation, the scorer, the simple baseline, the RoBERTa baseline, both extensions, the analysis scripts and the tests | [`code/README.md`](code/README.md), the step-by-step guide |
| [`output/`](output/) | Predictions of every system on dev and test, the test gold labels, run records and the analysis tables | [`output/README.md`](output/README.md) |
| [`docs/`](docs/) | Design notes for each part and the documents of earlier milestones | the tables below |
| [`report/`](report/) | LaTeX source of the final report | [`report/README.md`](report/README.md) |

`data/` holds only the data files, exactly as packed for Milestone 1, so its description is kept in `docs/data.md` rather than inside the folder (the reason is in [`docs/interface.md`](docs/interface.md)).

## Results at a glance

Test scores on the official MELD test set (2,610 utterances). Scores are weighted F1 (W-F1, the main metric) and macro F1 (M-F1), mean ± sample sd over seeds 13, 42 and 2026, computed by `code/score.py`. The full tables, paired bootstrap intervals and per-class results are in [`output/m4-analysis/analysis.md`](output/m4-analysis/analysis.md).

| System | Dialogue history | DeepMoji | Test W-F1 | Test M-F1 |
|---|---|---|---|---|
| Majority class (`neutral`) | – | – | 31.27 | 9.28 |
| **B** RoBERTa-base (baseline) | – | – | 63.61 ± 0.35 | 46.11 ± 0.83 |
| **C** | N = 5 | – | 63.82 ± 0.75 | 45.87 ± 2.07 |
| **D** | – | pretrained | 62.87 ± 0.43 | 45.27 ± 1.13 |
| **R** | – | random | 62.07 ± 0.96 | 43.10 ± 4.24 |
| **CD** | N = 5 | pretrained | 63.74 ± 0.31 | 46.12 ± 0.94 |
| **CR** | N = 5 | random | 63.86 ± 0.46 | 46.27 ± 0.45 |

What each condition is, and how to read the differences, is in [`docs/milestone4.md`](docs/milestone4.md).

## Quick check (CPU, standard library only)

From this folder:

```bash
python code/prepare_data.py --verify-only
# Verified 12 checksums and all source-to-JSONL records.

python code/score.py --gold output/test_gold.jsonl --pred output/roberta-base/seed13/test.jsonl
# weighted_f1  63.90
# macro_f1     47.07
# accuracy     64.83
```

[`code/README.md`](code/README.md) continues from here: setting up the environment, recomputing every reported number from the saved predictions, and retraining every system.

## Documents

| Document | About |
|---|---|
| [`docs/data.md`](docs/data.md) | Source of the data, file formats, split sizes, label distribution, the suspected train/test overlap |
| [`docs/interface.md`](docs/interface.md) | The prediction file format shared by every system, and the layout of `output/` |
| [`docs/scoring.md`](docs/scoring.md) | The evaluation metrics and how to run `code/score.py` |
| [`docs/simple-baseline.md`](docs/simple-baseline.md) | The majority-class baseline |
| [`docs/strong-baseline.md`](docs/strong-baseline.md) | Condition B, the RoBERTa-base baseline |
| [`docs/context.md`](docs/context.md) | Condition C, the dialogue-history extension |
| [`docs/deepmoji.md`](docs/deepmoji.md) | The DeepMoji setup and the decisions behind it |
| [`docs/experiment_plan.md`](docs/experiment_plan.md) | The six-condition design, fixed before the experiments |
| [`docs/milestone4.md`](docs/milestone4.md) | The six conditions, the hypotheses and the results |

Documents of earlier milestones, in [`docs/milestones/`](docs/milestones/):

| Milestone | Documents |
|---|---|
| M1: proposal, literature review, data | `writeup.pdf` (sources `writeup.md`, `writeup.docx`), `meld_text_data.tar.gz` (the data archive), and [`docs/data.md`](docs/data.md) |
| M2: evaluation, simple and strong baselines | `milestone2-report.pdf`, and [`docs/scoring.md`](docs/scoring.md), [`docs/simple-baseline.md`](docs/simple-baseline.md), [`docs/strong-baseline.md`](docs/strong-baseline.md) |
| M3: dialogue history extension | `milestone3-report.pdf`, `milestone3.md`, and [`docs/context.md`](docs/context.md) |
| M4: six conditions, final report | [`docs/milestone4.md`](docs/milestone4.md), [`report/`](report/) |

The milestone PDFs were written before the code moved into `code/`. A command printed in them as `python score.py ...` is now `python code/score.py ...`; the Markdown documents are up to date. [`docs/archive/`](docs/archive/) holds an earlier draft that is not part of any submission.

## Submission archive

The course asks for one archive with `data/`, `code/` and `output/`. It is this repository as it is. To pack it, from this folder:

```bash
git -c core.autocrlf=false archive --format=zip --prefix=CIS5300_Final_Project/ -o ../CIS5300_Final_Project.zip HEAD
```

`core.autocrlf=false` keeps the files byte-identical to the repository on Windows, so the checksums in `data/manifest.json` still verify after unpacking.
