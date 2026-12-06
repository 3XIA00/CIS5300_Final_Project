# Extension 1: Dialogue History (Condition C)

Condition **C** of `experiment_plan.md`: the strong baseline (condition B, `strong-baseline.md`) plus the previous turns of the same dialogue. Everything else is unchanged: the same RoBERTa-base model, `<s>` classifier, training settings, seeds and model selection. Any difference between C and B therefore comes from the history alone. The DeepMoji conditions with history (CR, CD) use the same input builder and the same N.

This file describes the code and how to run it. It has **no results yet**: those come from the Colab runs below.

## Input

For target utterance $u_t$ with speaker $s_t$, let $u_{t-N}, \dots, u_{t-1}$ be the up to $N$ previous turns of the same dialogue. Each turn is written `Speaker: text`, the same format B uses. RoBERTa reads two segments, history first and target second:

```text
<s> s_{t-N}: u_{t-N} </s> ... </s> s_{t-1}: u_{t-1} </s></s> s_t: u_t </s>
```

Example: dev utterance `dev:1:5`, labelled joy, with N = 2:

```text
<s> Chandler: Now, there’s two reasons. </s> Phoebe: Hey. </s></s> All: Hey! </s>
```

The classifier still reads the final `<s>` state, and the label is always the label of the target utterance. With $N = 0$ the input is `<s> s_t: u_t </s>`, exactly as in B.

Rules:

- **Previous turns only.** Only earlier turns are used, never later ones. EmoBERTa's past-only setting is the closest published comparison (64.55 W-F1 with RoBERTa-large; Kim and Vossen, 2021).
- **Observed order.** Turns are taken in sorted order within the dialogue (`data.previous_turns`), never by arithmetic on utterance ids, because some ids are missing. The first turn of a dialogue has no history.
- **Length limit.** At most 256 tokens (128 for B, where nothing is truncated either). If an input is too long, whole turns are dropped, oldest first, until it fits (`data.fit_history`). The target is kept whole. It would be truncated, the same way as in B, only if it exceeded the limit on its own. No turn is ever cut in half.

## How often the limit is reached

Measured with the `roberta-base` tokenizer on the official splits (each `run.json` records the same statistics under `token_lengths`):

| N | Longest input (train / dev / test) | 95th percentile (train / dev / test) | Turns dropped | Targets truncated |
|---|---|---|---|---|
| 0 (B) | 94 / 66 / 67 | 34 / 32 / 35 | – | 0 |
| 1 | 117 / 89 / 97 | 56 / 56 / 56 | 0 | 0 |
| 3 | 162 / 139 / 137 | 96 / 94 / 97 | 0 | 0 |
| 5 | 211 / 185 / 186 | 132 / 129 / 133 | 0 | 0 |
| 7 | 247 / 216 / 240 | 167 / 161 / 167 | 0 | 0 |

For every N we consider, **no turn is dropped and no target is truncated**. All requested history fits in 256 tokens, so the truncation rule never changes an input. Utterances with at least one previous turn: 8,951 of 9,989 in train, 995 of 1,109 in dev, and 2,330 of 2,610 in test.

## Choosing N

Following `experiment_plan.md` and the 12/4 mentor meeting:

1. Run C with seed 13 for N = 1, 3 and 5 (and 7 if there is time).
2. Choose N by **dev weighted F1**, the same criterion used for checkpoint selection. Test scores are not used for this choice.
3. One seed is noisy: B's dev weighted F1 varies by about 0.6 between seeds (sd 0.55 over five seeds). If the best N beats the second best by at least 0.6, choose it. Otherwise run seed 42 for the top two and choose the higher two-seed mean; on an exact tie, the smaller N. The Colab notebook applies this rule.
4. Lock that N **before any CR or CD run** and do not change it afterwards. Use it for C, CR and CD, with seeds 13, 42 and 2026 (31415 and 27182 if time allows).
5. Report the N search as its own small table (dev scores for each N, and the seed-42 tie-break if it was needed), as the course asks for parameter searches.

## How to run

From the repository root, after `pip install -r strong_baseline/requirements.txt`:

```bash
python -m strong_baseline.train --seed 13 --context-n 3 --limit 64 --epochs 1   # smoke test
python -m strong_baseline.train --seed 13 --context-n 1 --fp16                  # choose N: 1, 3, 5 on seed 13
python -m strong_baseline.train --seed 42 --context-n 3 --fp16                  # chosen N, remaining seeds
python -m strong_baseline.train --seed 13 --context-n 3 --aux deepmoji --fp16   # condition CD (same N)
python -m strong_baseline.train --seed 13 --context-n 3 --aux random --fp16     # condition CR (same N)
```

- `--context-n N` sets the number of previous turns. `--history N` is an older name for the same flag.
- `--max-length` defaults to 256 when N > 0 and to 128 when N = 0.
- Outputs go to `output/roberta-base-ctx<N>/seed<S>/` (`dev.jsonl`, `test.jsonl`, `run.json`), following `interface.md`. With DeepMoji features the name becomes `roberta-base-ctx<N>+deepmoji` or `roberta-base-ctx<N>+random`.
- Checkpoints go to `checkpoints/…` (git-ignored). `python -m strong_baseline.predict --checkpoint …` rebuilds the same inputs from the checkpoint's `config.json`.
- **Keep checkpoints for CD (and CR) runs.** The Colab notebook runs C with `--no-checkpoint`. Predictions are enough for per-class F1 and the qualitative examples. The inference ablation (`python -m deepmoji.ablate`, which checks how much a trained model relies on DeepMoji) needs the saved model, so leave out `--no-checkpoint` for CD and CR if we want to test whether DeepMoji still matters once history is present.

On Colab, use [`strong_baseline/colab_context.ipynb`](https://colab.research.google.com/github/3XIA00/CIS5300_Final_Project/blob/m3-context/strong_baseline/colab_context.ipynb) (after merging, replace `m3-context` in the link with `main`). It runs the smoke test, the N search on seed 13 with a dev table, the chosen N on all seeds, and a B vs C table (mean ± sample sd), then saves the outputs by zip or Google Drive.

Score any run with the shared scorer:

```bash
python score.py --gold data/processed/test.jsonl --pred output/roberta-base-ctx3/seed13/test.jsonl
python score.py --gold data/processed/test.jsonl --pred output/roberta-base-ctx3/seed13/test.jsonl \
    --exclude-ids eval/suspected_overlap_test_ids.json
```

## What the analysis should look at

These are from the mentor meeting:

- **When history helps.** Look at identical utterances with different labels, such as "Hey" (36 occurrences with 5 different labels in the M2 error analysis): does C separate them where B cannot? Also count, per class, the B errors that C fixes and the C errors that B did not make.
- **Per-class F1**, especially fear, disgust and sadness, and whether a macro F1 change is consistent across seeds.
Run all of the above for C except the link to extension 2 (predictions only, no GPU):

```bash
python -m strong_baseline.analyze_context --context-n 5
python -m strong_baseline.analyze_context --context-n 5 --split dev   # same tables on dev -> analysis_dev.md
```

It pairs B and C by seed and writes `output/roberta-base-ctx<N>/analysis/analysis.md` (post-hoc on test; nothing is chosen from it): (a) per-class test F1 for every seed, the number of seeds on which C beats B, a paired bootstrap 95% CI for C − B on weighted and macro F1 (resampling dialogues), and per-class prediction share, precision and recall; (b) accuracy and fixed / broken counts by subset (first turn of a dialogue, where B and C get the same input, so a difference comes from the model, not the context; utterance length; speaker change; whether the previous turn has the same gold emotion; each gold class), next to a noise floor from two B runs that differ only in seed; (c) identical texts with two or more gold labels; (d) examples with their previous turns, including Joey's 7 "Hey!" utterances, and identical texts that C fixed or broke (majority vote over seeds).

- **The link to extension 2.** Compare CD − C with D − B. Does DeepMoji still help once the model has the history? This tells us whether the two extensions overlap or complement each other.

## Code

```text
strong_baseline/
  data.py               previous_turns (observed order), build_input (history, target), fit_history (drop oldest whole turns)
  train.py              Encoded: tokenizes B exactly as in Milestone 2; with N > 0 tokenizes (history, target) pairs
                        and records truncation statistics in run.json; --context-n flag
  analyze_context.py    C vs B analysis from saved predictions: per-class F1 per seed, fixed/broken by subset,
                        identical texts with different labels, examples with context
  colab_context.ipynb   Colab: choose N on dev, run the chosen N on all seeds, B vs C table, analysis
tests/
  test_strong_baseline_data.py   history order, whole-turn dropping (no torch needed)
  test_context_encoding.py       N = 0 identical to the Milestone 2 encoding; with history every input fits
                                 and ends with the whole target (needs the roberta-base tokenizer)
```

Condition B is unchanged. On a 64-utterance smoke run, this branch and `main` produce byte-identical predictions, losses and token statistics.

## References

- Taewoon Kim and Piek Vossen. 2021. [EmoBERTa: Speaker-Aware Emotion Recognition in Conversation with RoBERTa](https://arxiv.org/abs/2108.12009). *arXiv:2108.12009*.
