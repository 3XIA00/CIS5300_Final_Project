# Milestone 4: six conditions on dev (N = 5)

Systems: B = `roberta-base`, C = `roberta-base-ctx5`, D = `roberta-base+deepmoji`, R = `roberta-base+random`, CD = `roberta-base-ctx5+deepmoji`, CR = `roberta-base-ctx5+random`.

Seeds found: B [13, 42, 2026, 27182, 31415], C [13, 42, 2026], D [13, 42, 2026], R [13, 42, 2026], CD [13, 42, 2026], CR [13, 42, 2026].

Dev chose N and every run's checkpoint, so dev scores are optimistic. Use this file only to check which test effects also hold on dev.

## (1) Results, mean ± sample sd over seeds (from run.json)

| condition | history | DeepMoji | seeds | dev W-F1 | dev M-F1 | test W-F1 | test M-F1 | test excl. overlap W-F1 | test excl. overlap M-F1 | best epochs |
|---|---|---|---|---|---|---|---|---|---|---|
| B | – | – | [13, 42, 2026] | 59.31 ± 0.56 | 44.67 ± 2.09 | 63.61 ± 0.35 | 46.11 ± 0.83 | 63.64 ± 0.36 | 46.13 ± 0.86 | 4, 2, 2 |
| C | N=5 | – | [13, 42, 2026] | 62.21 ± 0.49 | 48.25 ± 2.32 | 63.82 ± 0.75 | 45.87 ± 2.07 | 63.89 ± 0.78 | 45.95 ± 2.14 | 4, 2, 3 |
| D | – | pretrained | [13, 42, 2026] | 59.63 ± 0.58 | 44.99 ± 1.57 | 62.87 ± 0.43 | 45.27 ± 1.13 | 62.91 ± 0.47 | 45.30 ± 1.24 | 3, 3, 4 |
| R | – | random | [13, 42, 2026] | 59.85 ± 1.04 | 43.89 ± 4.25 | 62.07 ± 0.96 | 43.10 ± 4.24 | 62.02 ± 0.92 | 42.98 ± 4.25 | 1, 4, 4 |
| CD | N=5 | pretrained | [13, 42, 2026] | 62.01 ± 1.11 | 49.01 ± 1.09 | 63.74 ± 0.31 | 46.12 ± 0.94 | 63.83 ± 0.30 | 46.18 ± 0.95 | 3, 4, 5 |
| CR | N=5 | random | [13, 42, 2026] | 61.53 ± 0.36 | 47.70 ± 1.53 | 63.86 ± 0.46 | 46.27 ± 0.45 | 63.93 ± 0.49 | 46.33 ± 0.50 | 4, 5, 4 |
| B, all five M2 seeds (footnote only) | – | – | [13, 42, 2026, 27182, 31415] | 59.57 ± 0.55 | 43.67 ± 2.03 | 63.33 ± 0.67 | 44.82 ± 1.98 | 63.34 ± 0.69 | 44.81 ± 2.03 | 4, 2, 2, 2, 2 |

The main rows use the matched plan seeds [13, 42, 2026] for every condition, as in the M3 report (B test W-F1 63.61 ± 0.35). B's five-seed row is for a footnote only. Contrasts below pair the seeds both systems have (currently the three plan seeds); the B-vs-B noise floor uses all B seeds.

## (2) Paired contrasts on dev

Per-seed differences use the same seed for both systems (same RoBERTa initialisation and data order). The CI comes from 2000 paired bootstrap resamples of the 114 dev dialogues (whole dialogues, same resample for both systems and all seeds, mean difference over seeds). With 3 seeds, winning all 3 happens by chance with probability 1/8.

| contrast | measures | seeds | W-F1 per seed | W-F1 mean | W-F1 95% CI | P(≤0) | M-F1 per seed | M-F1 mean | M-F1 95% CI | P(≤0) |
|---|---|---|---|---|---|---|---|---|---|---|
| C − B | history, no features | [13, 42, 2026] | +2.85 / +1.88 / +3.97 (3/3 > 0) | +2.90 | [+1.31, +4.57] | 0.000 | +3.18 / -0.48 / +8.05 (2/3 > 0) | +3.59 | [+0.84, +6.27] | 0.005 |
| D − B | adding pretrained DeepMoji, no history | [13, 42, 2026] | +0.93 / -0.34 / +0.36 (2/3 > 0) | +0.32 | [-0.76, +1.37] | 0.275 | +1.08 / -2.81 / +2.71 (2/3 > 0) | +0.32 | [-1.47, +2.02] | 0.336 |
| R − B | adding random DeepMoji, no history | [13, 42, 2026] | -0.57 / +0.12 / +2.06 (2/3 > 0) | +0.53 | [-0.93, +1.99] | 0.228 | -6.43 / +0.74 / +3.37 (2/3 > 0) | -0.77 | [-3.04, +1.72] | 0.709 |
| D − R | pretrained vs random DeepMoji, no history (key test) | [13, 42, 2026] | +1.50 / -0.45 / -1.70 (1/3 > 0) | -0.22 | [-1.30, +0.85] | 0.658 | +7.51 / -3.55 / -0.66 (1/3 > 0) | +1.10 | [-1.03, +3.07] | 0.174 |
| CD − C | adding pretrained DeepMoji, with history | [13, 42, 2026] | +0.52 / -1.01 / -0.11 (1/3 > 0) | -0.20 | [-1.29, +0.85] | 0.621 | -0.81 / +3.37 / -0.32 (1/3 > 0) | +0.75 | [-1.79, +3.62] | 0.286 |
| CR − C | adding random DeepMoji, with history | [13, 42, 2026] | -1.05 / +0.02 / -1.01 (1/3 > 0) | -0.68 | [-1.94, +0.72] | 0.845 | -1.48 / +3.66 / -3.84 (1/3 > 0) | -0.55 | [-2.99, +2.02] | 0.659 |
| CD − CR | pretrained vs random DeepMoji, with history (key test) | [13, 42, 2026] | +1.57 / -1.04 / +0.90 (2/3 > 0) | +0.48 | [-0.89, +1.74] | 0.241 | +0.68 / -0.29 / +3.53 (2/3 > 0) | +1.30 | [-0.85, +3.63] | 0.126 |
| CD − D | history, with pretrained DeepMoji | [13, 42, 2026] | +2.44 / +1.20 / +3.51 (3/3 > 0) | +2.38 | [+0.67, +4.04] | 0.005 | +1.29 / +5.71 / +5.03 (3/3 > 0) | +4.01 | [+1.78, +6.39] | 0.001 |

**Interaction: (CD − C) − (D − B)**, seeds [13, 42, 2026]. Near 0: DeepMoji adds the same with and without history (the extensions add up). Negative: DeepMoji helps less once history is there (they overlap). Positive: they complement each other.

| metric | observed | 95% CI | P(≤0) |
|---|---|---|---|
| weighted F1 | -0.52 | [-1.84, +0.87] | 0.762 |
| macro F1 | +0.42 | [-2.50, +3.74] | 0.384 |

Read a CI that spans 0 as "no detectable difference at this sample size", not as "no effect". D − R (and CD − CR) is the test of DeepMoji's pretraining. Even if D > R, the gain is not necessarily from emoji supervision: pretraining on tweets also taught DeepMoji other lexical knowledge.

## (3) Per-class dev F1, mean ± sd over seeds

| class | support | B | C | D | R | CD | CR |
|---|---|---|---|---|---|---|---|
| neutral | 470 | 77.1 ± 0.8 | 76.7 ± 0.8 | 76.5 ± 1.7 | 76.4 ± 0.4 | 76.3 ± 1.6 | 75.5 ± 0.7 |
| surprise | 150 | 62.9 ± 2.2 | 66.4 ± 1.4 | 61.2 ± 0.5 | 63.3 ± 1.6 | 65.4 ± 0.3 | 65.8 ± 0.6 |
| fear (rare) | 40 | 13.2 ± 11.6 | 23.7 ± 6.1 | 16.3 ± 1.7 | 15.4 ± 13.4 | 24.4 ± 5.0 | 22.3 ± 4.0 |
| sadness (rare) | 111 | 37.0 ± 6.4 | 42.4 ± 5.7 | 37.0 ± 2.2 | 37.9 ± 3.0 | 42.4 ± 0.5 | 42.8 ± 1.0 |
| joy | 163 | 57.6 ± 2.3 | 59.5 ± 2.0 | 56.2 ± 1.4 | 56.5 ± 2.3 | 56.9 ± 3.9 | 57.3 ± 1.6 |
| disgust (rare) | 22 | 19.0 ± 8.6 | 22.4 ± 7.1 | 25.0 ± 7.0 | 14.7 ± 14.6 | 28.4 ± 8.1 | 21.7 ± 6.9 |
| anger | 153 | 38.9 ± 2.6 | 46.7 ± 2.6 | 42.7 ± 2.8 | 43.0 ± 2.3 | 49.2 ± 0.8 | 48.6 ± 2.5 |

**Per-class change for each contrast** (mean over paired seeds; in brackets, seeds where it is > 0). This answers "do the two extensions help different emotions?": compare the C − B column with D − R.

| class | C − B | D − B | R − B | D − R | CD − C | CR − C | CD − CR | CD − D |
|---|---|---|---|---|---|---|---|---|
| neutral | -0.2 (2/3) | -0.4 (2/3) | -0.4 (1/3) | +0.0 (1/3) | -0.4 (2/3) | -1.2 (1/3) | +0.8 (2/3) | -0.2 (2/3) |
| surprise | +4.8 (3/3) | -0.4 (1/3) | +1.8 (2/3) | -2.2 (0/3) | -1.0 (0/3) | -0.6 (1/3) | -0.4 (0/3) | +4.2 (3/3) |
| fear | +5.0 (1/3) | -2.4 (1/3) | -3.4 (2/3) | +1.0 (1/3) | +0.7 (1/3) | -1.4 (1/3) | +2.1 (2/3) | +8.1 (3/3) |
| sadness | +6.9 (3/3) | +1.5 (2/3) | +2.4 (2/3) | -0.9 (1/3) | -0.0 (1/3) | +0.4 (1/3) | -0.4 (1/3) | +5.4 (3/3) |
| joy | +2.6 (3/3) | -0.7 (1/3) | -0.4 (2/3) | -0.2 (1/3) | -2.6 (1/3) | -2.3 (0/3) | -0.4 (1/3) | +0.7 (2/3) |
| disgust | -2.0 (2/3) | +0.6 (2/3) | -9.7 (0/3) | +10.3 (2/3) | +6.0 (2/3) | -0.7 (1/3) | +6.8 (2/3) | +3.4 (2/3) |
| anger | +7.9 (3/3) | +4.0 (2/3) | +4.3 (3/3) | -0.3 (1/3) | +2.6 (3/3) | +1.9 (2/3) | +0.7 (2/3) | +6.5 (3/3) |
| macro F1 | +3.6 (2/3) | +0.3 (2/3) | -0.8 (2/3) | +1.1 (1/3) | +0.7 (1/3) | -0.6 (1/3) | +1.3 (2/3) | +4.0 (3/3) |

A macro-F1 change only counts if it has the same sign on (almost) every seed and comes from classes with enough support; fear (50 test utterances) and disgust (68) move by several points between seeds.

## (4) Which predictions change: fixed / broken by gold class (dev)

fixed = before wrong, after right; net = fixed − broken, averaged over paired seeds. The noise floor is |net| between two B runs that differ only in seed (mean [max] over 10 pairs); a net inside it says nothing.

| gold class | n | D − B: fixed / broken / net | D − R: fixed / broken / net | CD − C: fixed / broken / net | CD − CR: fixed / broken / net | noise floor |
|---|---|---|---|---|---|---|
| all | 1109 | 64.0 / 61.3 / +2.7 | 60.3 / 64.0 / -3.7 | 62.3 / 65.0 / -2.7 | 68.0 / 63.3 / +4.7 | 12.8 [26] |
| neutral | 470 | 19.3 / 20.7 / -1.3 | 21.0 / 23.7 / -2.7 | 21.7 / 25.3 / -3.7 | 22.7 / 22.3 / +0.3 | 16.6 [38] |
| surprise | 150 | 10.7 / 6.3 / +4.3 | 10.7 / 6.0 / +4.7 | 7.3 / 9.7 / -2.3 | 9.3 / 10.7 / -1.3 | 4.8 [10] |
| fear | 40 | 1.3 / 3.0 / -1.7 | 2.3 / 2.3 / +0.0 | 2.0 / 2.0 / +0.0 | 2.7 / 2.0 / +0.7 | 4.6 [8] |
| sadness | 111 | 10.7 / 9.7 / +1.0 | 7.3 / 8.0 / -0.7 | 8.7 / 9.0 / -0.3 | 6.7 / 8.7 / -2.0 | 11.0 [23] |
| joy | 163 | 6.7 / 12.3 / -5.7 | 7.7 / 10.7 / -3.0 | 8.7 / 7.7 / +1.0 | 12.7 / 7.3 / +5.3 | 6.6 [14] |
| disgust | 22 | 1.7 / 1.3 / +0.3 | 2.7 / 1.0 / +1.7 | 2.7 / 2.0 / +0.7 | 2.3 / 1.3 / +1.0 | 2.0 [4] |
| anger | 153 | 13.7 / 8.0 / +5.7 | 8.7 / 12.3 / -3.7 | 11.3 / 9.3 / +2.0 | 11.7 / 11.0 / +0.7 | 9.2 [18] |

## (5) Continuation vs shift inside each gold class (dev)

Continuation: the previous turn is non-neutral with the same gold emotion; shift: non-neutral with a different one (gold labels used for grouping only; the models never see them). Comparing within one gold class removes the effect of C simply predicting some classes more often. Cells: accuracy change in points (seeds > 0) [n].

| gold class | C − B continuation | C − B shift | CD − D continuation | CD − D shift |
|---|---|---|---|---|
| all non-neutral gold | +12.0 (3/3) [166] | -0.2 (1/3) [211] | +10.6 (3/3) [166] | +1.4 (3/3) [211] |
| surprise | +9.2 (3/3) [29] | -2.3 (1/3) [57] | -1.1 (0/3) [29] | -4.7 (0/3) [57] |
| fear | +0.0 (1/3) [9] | +2.4 (1/3) [14] | +11.1 (2/3) [9] | +2.4 (1/3) [14] |
| sadness | +11.1 (3/3) [30] | +3.3 (3/3) [41] | +8.9 (3/3) [30] | +8.9 (3/3) [41] |
| joy | +5.3 (2/3) [38] | -2.3 (0/3) [44] | +9.6 (3/3) [38] | +0.0 (1/3) [44] |
| disgust | +33.3 (2/3) [2] | -10.3 (0/3) [13] | +0.0 (0/3) [2] | +2.6 (1/3) [13] |
| anger | +19.5 (3/3) [58] | +4.0 (2/3) [42] | +18.4 (3/3) [58] | +3.2 (1/3) [42] |

If history carries the previous emotion forward, continuation should be positive and shift negative within most classes, not only for anger. Small cells (n < 30) are not interpretable.

## (6) Inference ablation (dev, from deepmoji.ablate)

One part of the classifier input is replaced by its train mean. If CD loses less than D when DeepMoji is removed, history makes DeepMoji partly redundant.

| checkpoint | full W / M | without `<s>` W / M | without DeepMoji W / M | changed % without DeepMoji | DeepMoji ÷ `<s>` logit contribution |
|---|---|---|---|---|---|
| roberta-base+deepmoji/seed13 | 60.26 / 46.54 | 28.03 / 11.26 | 60.09 / 45.51 | 7.8 | 0.389 |
| roberta-base+deepmoji/seed2026 | 59.11 / 45.0 | 27.18 / 10.42 | 58.59 / 43.21 | 5.6 | 0.327 |
| roberta-base+deepmoji/seed42 | 59.53 / 43.42 | 29.29 / 12.57 | 58.47 / 41.75 | 7.8 | 0.406 |
| roberta-base-ctx5+deepmoji/seed13 | 62.52 / 47.73 | 28.11 / 11.22 | 60.39 / 43.2 | 6.8 | 0.39 |
| roberta-base-ctx5+deepmoji/seed2026 | 62.61 / 50.03 | 28.31 / 11.34 | 61.77 / 49.27 | 6.3 | 0.311 |
| roberta-base-ctx5+deepmoji/seed42 | 60.73 / 49.13 | 30.75 / 13.69 | 61.92 / 49.12 | 5.8 | 0.343 |

## (7) Examples: D right, B and R wrong (majority vote over seeds [13, 42, 2026], dev)

16 utterances. Opposite direction (D wrong, B and R right): 19. Up to 12 shown, rare classes first:

| id | speaker: text | gold | B | R | D |
|---|---|---|---|---|---|
| dev:112:1 | Phoebe: “Good-bye Phoebe and Ursula. I’ll miss you. P.S. Your Mom lives in Montauk.” You | sadness | joy | anger | sadness |
| dev:20:4 | Rachel: Oh, y'know Joey, you are sick! | disgust | anger | anger | disgust |
| dev:23:12 | Ross: I mean we’ve been together seven years, she’s the only woman who’s ever loved me | sadness | joy | joy | sadness |
| dev:34:7 | Ross: Uh, this is too weird. | disgust | sadness | neutral | disgust |
| dev:56:2 | Joey: I mean, I’ll go to the airport with ya, I-I wanna say good bye. | sadness | neutral | neutral | sadness |
| dev:93:3 | Phoebe: I'm not gonna lie to you, Ross, it doesn't look good. | sadness | neutral | neutral | sadness |
| dev:5:6 | Ross: It, it's too late, I'm with somebody else, I'm happy. | anger | sadness | neutral | anger |
| dev:65:10 | Joanna: Kidding! God, I feel wild today! | joy | anger | anger | joy |
| dev:70:5 | Chandler: Hey, look, we're on that TV thing! | surprise | joy | joy | surprise |
| dev:77:1 | Ross: Look at Emma! | surprise | joy | joy | surprise |
| dev:1:0 | Ross: Or! Or, we could go to the bank, close our accounts and cut them off at the sour | neutral | anger | anger | neutral |
| dev:4:14 | Ross: Well I uh, I skipped forth grade. | neutral | sadness | sadness | neutral |

