# Milestone 4: Six-Condition Comparison and Final Report

Milestone 4 finishes the design in `experiment_plan.md`. B and C are done (M2, M3). It trains the four DeepMoji conditions, D, R, CD and CR, with the settings locked in M3. The final report and presentation are organised around Ethan's three points from the 12/4 meeting:

1. **When does dialogue history help?**
2. **Are pretrained DeepMoji features better than random ones (D vs R)?**
3. **Do the two extensions help different kinds of emotion, and do they overlap (CD − C vs D − B)?**

## Status

| condition | history | DeepMoji | seeds | status |
|---|---|---|---|---|
| B | – | – | 13, 42, 2026 (+31415, 27182) | done, M2 (`output/roberta-base/`) |
| C | N = 5 | – | 13, 42, 2026 | done, M3 (`output/roberta-base-ctx5/`) |
| D | – | pretrained | 13, 42, 2026 | done, M4 (`output/roberta-base+deepmoji/`), T4; ablation in `output/ablation/` |
| R | – | random, one encoder per seed | 13, 42, 2026 | done, M4 (`output/roberta-base+random/`), T4 |
| CD | N = 5 | pretrained | 13, 42, 2026 | done, M4 (`output/roberta-base-ctx5+deepmoji/`), T4; ablation in `output/ablation/` |
| CR | N = 5 | random | 13, 42, 2026 | done, M4 (`output/roberta-base-ctx5+random/`), T4 |

## Results (filled in after the runs; full tables in `output/m4-analysis/analysis.md` and `analysis_dev.md`)

All four new conditions ran on a Tesla T4 (B ran on L4, C on T4). D reproduces the M3 dev check (59.63 ± 0.58 vs 59.65 ± 0.58).
Read against the hypotheses fixed above (test, paired dialogue bootstrap, 3 seeds):

- **H1, no history (D − R):** W-F1 +0.81 [+0.11, +1.50], 3/3 seeds; M-F1 +2.17 [+0.85, +3.50] → by the fixed wording, "pretrained features help".
  Caveats that must go in the report:
  - Both D and R are *below* B (D − B −0.74 [−1.48, −0.02], R − B −1.55): pretrained features hurt less than random ones; they do not beat the baseline.
  - The bootstrap resamples dialogues only, not training seeds. The M-F1 gain comes almost entirely from R seed 13 (per seed +6.27 / −0.95 / +1.19;
    R seed 13 is M-F1 −8.86 below B, best epoch 1). Without seed 13: W-F1 +0.51, M-F1 +0.12. So report M-F1 as "driven by R seed 13".
  - Net fixed − broken (+14.7) is inside the B-vs-B noise floor (mean 18.0, max 35), and on dev D − R is −0.22 (1/3 seeds).
    W-F1: small, meets the pre-set bar, but does not replicate on dev and the net count is within noise.
- **H1, with history (CD − CR):** −0.11 [−0.82, +0.61] → "no detectable benefit" (upper bound < +1).
- **H2 (interaction):** test +0.67 [−0.41, +1.81], dev −0.52. Dropping DeepMoji at inference lowers dev W-F1 by 0.17 / 0.52 / 1.06 for D
  (mean 0.58) and 2.13 / 0.84 / −1.19 for CD (mean 0.59; one seed even improves). The ablation shows no difference, so point estimate and
  ablation do not agree → no overlap / complementarity claim (inconclusive).
- **H3 (different emotions):** by the pre-set rule (sign on ≥ 2/3 seeds on test and dev, and net fixed − broken above the B-vs-B noise floor),
  only **anger** passes for C − B: net +24.7 vs floor mean 19.8 on test, +16.0 vs 9.2 on dev (both below the floor's max, 34 / 18).
  Sadness is positive on 3/3 seeds on both splits but its net count is inside the noise floor (test +6.7 vs 9.2, dev +8.7 vs 11.0), as in the
  M3 report. No class passes for D − R: disgust looks large (+7.9 test, +10.3 dev) but holds on only 2/3 seeds, n = 68, and its net (+3.7)
  is inside the floor (4.0).
- **Continuation vs shift (section 5), read within each gold class:** C − B helps continuations of sadness (+8.5, 3/3) and anger (+14.0, 3/3),
  but anger shifts also improve (+4.4, 3/3), so C's tendency to predict anger more often still contributes. Joy shifts drop (−11.2) and
  surprise drops on both continuations and shifts. The evidence for "history carries the previous emotion forward" is therefore limited
  to sadness and anger continuations, not most classes. The pooled "all non-neutral gold" row (+5.1 / −3.3) is not a within-class
  comparison. Its shift set (390 utterances with non-neutral gold) is also defined differently from M3's −2.1 (867 utterances, neutral
  targets included), so do not put the two numbers side by side.

Locked settings, not to be changed now: N = 5 (chosen on dev in M3), no LayerNorm and no scaling (decision 2 in `deepmoji.md`), z-scores clipped to ±5, hyphens split for DeepMoji's input only, ordinary cross entropy, lr 2e-5, batch 16, up to 5 epochs, patience 2, checkpoint chosen by dev weighted F1.

## How to run

On Colab: [`strong_baseline/colab_m4.ipynb`](https://colab.research.google.com/github/3XIA00/CIS5300_Final_Project/blob/m4-final-runs/strong_baseline/colab_m4.ipynb) (after merging, replace `m4-final-runs` in the link with `main`). Choose a GPU runtime, then **Run all**. The notebook:

1. installs the pinned packages, sets up torchMoji, and extracts the pretrained features plus one random encoder per seed;
2. trains D, R, CD and CR for each seed in `SEEDS`, skipping runs that already exist;
3. for D and CD, runs the inference ablation (`deepmoji.ablate`) right after training, then deletes the checkpoint;
4. copies every finished run to Google Drive (`MyDrive/CIS5300/m4`), so after a disconnect, **Run all** resumes where it stopped;
5. prints the six-condition table and writes the analysis (`output/m4-analysis/analysis.md` and `analysis_dev.md`).

Time on a T4: D / R take about 4 minutes each and CD / CR about 8–10 minutes each, so 12 runs take about 1.5–2 hours. To split the work, give each person different `SEEDS` and the same Drive folder.

Without Colab, from the repository root:

```bash
python -m deepmoji.setup_torchmoji && python -m deepmoji.extract_features
python -m deepmoji.extract_features --random-seed 13            # once per seed: 13, 42, 2026
python -m strong_baseline.train --seed 13 --aux deepmoji --fp16                                # D (keeps checkpoint)
python -m strong_baseline.train --seed 13 --aux random --fp16 --no-checkpoint                  # R
python -m strong_baseline.train --seed 13 --context-n 5 --aux deepmoji --fp16                  # CD (keeps checkpoint)
python -m strong_baseline.train --seed 13 --context-n 5 --aux random --fp16 --no-checkpoint    # CR
python -m deepmoji.ablate --checkpoint checkpoints/roberta-base-ctx5+deepmoji/seed13 \
    --out output/ablation/roberta-base-ctx5+deepmoji-seed13.json
python -m strong_baseline.analyze_conditions --context-n 5                 # -> output/m4-analysis/analysis.md
python -m strong_baseline.analyze_conditions --context-n 5 --split dev     # -> analysis_dev.md
```

## Hypotheses, fixed before the results

These follow the post-M3 discussion, so that a null result is a test rather than an after-the-fact story. Test is the main evidence. It took part in no choice. We use a paired bootstrap over test dialogues and average over the three seeds.

- **H1, pretraining helps:** tested with D − R, and with CD − CR in the same way, on weighted and macro F1. The outcome is worded in one of three ways, fixed now. M3's C − B test CI was about 2 points wide, so the first case is unlikely at this sample size:
  - the 95% CI is entirely above 0 and at least 2 of 3 seeds are positive: **"pretrained features help"**;
  - the CI spans 0 and its upper bound is below +1 point: **"no detectable benefit"**, meaning any gain is small;
  - the CI spans 0 and is wide, with an upper bound of +1 or more: **"inconclusive"**. A non-significant result is never written as "no effect".

  If R gains as much as D, a gain cannot be attributed to pretraining. Even if D > R, the report says "pretrained DeepMoji features help", not "emoji supervision helps", because DeepMoji also learned general lexical knowledge from tweets.
- **H2, overlap with history:** the interaction (CD − C) − (D − B). Below 0 means DeepMoji helps less once history is present (overlap). Around 0 means the effects add up. Above 0 means they complement each other. **We expect this test to be underpowered:** the interaction adds and subtracts four noisy scores, so its CI will be much wider than any single contrast. We therefore read mainly the point estimate together with the direction of the D and CD ablations, measured as the drop when DeepMoji is replaced by its train mean. We call the extensions overlapping or complementary only if both agree, and otherwise say the data cannot tell.
- **H3, different emotions:** compare the per-class deltas of C − B with those of D − R. A class counts only if the sign holds on at least 2 of 3 seeds on both test and dev, and the net fixed − broken count exceeds the B-vs-B noise floor.

If DeepMoji does not help, the report explains why with numbers we already have or will produce. The M3 probe shows that random features already reach 45.75 of the pretrained 48.29 dev W-F1. The ablation shows that DeepMoji contributes about a third of the `<s>` logits. Two further possible reasons are DeepMoji's lack of context and the domain gap between tweets and TV dialogue. Ethan confirmed that a well-explained null result is acceptable.

## What `analyze_conditions` reports

| section | answers |
|---|---|
| (1) six-condition table: dev, test, test without the 11 overlap ids, mean ± sample sd | presentation table |
| (2) paired contrasts C − B, D − B, R − B, **D − R**, CD − C, CR − C, **CD − CR**, CD − D, plus the interaction, each with per-seed values, seeds won and a dialogue-level bootstrap CI | points 2 and 3 |
| (3) per-class F1 for all six conditions, and per-class deltas per contrast with seed counts | point 3; "is a macro gain consistent and from rare classes?" |
| (4) fixed / broken per gold class for D − B, D − R, CD − C and CD − CR, against the B-vs-B noise floor | which 7–10% of predictions DeepMoji changes |
| (5) continuation vs shift **inside each gold class** for C − B and CD − D | point 1, without the class-balance confound noted in M3 |
| (6) ablation of the D and CD checkpoints | point 3 inside the models |
| (7) examples where D is right and both B and R are wrong | qualitative slides |

Section (5) is the within-class check promised in the M3 report. It separates "history carries the previous emotion forward" from "C predicts anger more often".

The script was checked on stand-in predictions built from the M2/M3 outputs. Rotating B's seeds to stand in for D gives D − B = 0 and an interaction of 0 exactly, CI [0, 0], and C − B reproduces the M3 numbers (+0.20 W-F1, −0.25 M-F1, 337 continuation turns).

## Final deliverables (12/17)

- **Results:** commit `output/roberta-base+deepmoji`, `+random`, `-ctx5+deepmoji`, `-ctx5+random` (predictions and `run.json`), `output/ablation/` and `output/m4-analysis/`.
- **Report:** the six-condition table, the three points above, H1–H3 with their outcome, per-class results, and examples. Keep M2's level of reproduction detail, including how to score saved predictions with `score.py`, as Ethan asked.
- **Presentation:** the six-condition table, per-emotion results, and a few concrete examples, such as the two "Hey!" turns from M3 and section (7).
