# Milestone 4: six conditions on test (N = 5)

Systems: B = `roberta-base`, C = `roberta-base-ctx5`, D = `roberta-base+deepmoji`, R = `roberta-base+random`, CD = `roberta-base-ctx5+deepmoji`, CR = `roberta-base-ctx5+random`.

Seeds found: B [13, 42, 2026, 27182, 31415], C [13, 42, 2026], D [13, 42, 2026], R [13, 42, 2026], CD [13, 42, 2026], CR [13, 42, 2026].

Post-hoc analysis on test; dev chose N, the settings and every checkpoint. Nothing here is used to choose anything.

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

## (2) Paired contrasts on test

Per-seed differences use the same seed for both systems (same RoBERTa initialisation and data order). The CI comes from 2000 paired bootstrap resamples of the 280 test dialogues (whole dialogues, same resample for both systems and all seeds, mean difference over seeds). With 3 seeds, winning all 3 happens by chance with probability 1/8.

| contrast | measures | seeds | W-F1 per seed | W-F1 mean | W-F1 95% CI | P(≤0) | M-F1 per seed | M-F1 mean | M-F1 95% CI | P(≤0) |
|---|---|---|---|---|---|---|---|---|---|---|
| C − B | history, no features | [13, 42, 2026] | +0.52 / +0.83 / -0.75 (2/3 > 0) | +0.20 | [-0.78, +1.18] | 0.343 | +1.15 / -0.49 / -1.39 (1/3 > 0) | -0.25 | [-1.68, +1.20] | 0.636 |
| D − B | adding pretrained DeepMoji, no history | [13, 42, 2026] | -1.47 / -0.33 / -0.43 (0/3 > 0) | -0.74 | [-1.48, -0.02] | 0.980 | -2.59 / -0.78 / +0.84 (1/3 > 0) | -0.84 | [-2.26, +0.60] | 0.885 |
| R − B | adding random DeepMoji, no history | [13, 42, 2026] | -2.86 / -1.00 / -0.78 (0/3 > 0) | -1.55 | [-2.26, -0.86] | 1.000 | -8.86 / +0.16 / -0.35 (1/3 > 0) | -3.01 | [-4.34, -1.70] | 1.000 |
| D − R | pretrained vs random DeepMoji, no history (key test) | [13, 42, 2026] | +1.40 / +0.67 / +0.35 (3/3 > 0) | +0.81 | [+0.11, +1.50] | 0.013 | +6.27 / -0.95 / +1.19 (2/3 > 0) | +2.17 | [+0.85, +3.50] | 0.002 |
| CD − C | adding pretrained DeepMoji, with history | [13, 42, 2026] | -0.33 / -0.53 / +0.64 (1/3 > 0) | -0.07 | [-0.95, +0.77] | 0.553 | -3.09 / +1.93 / +1.90 (2/3 > 0) | +0.24 | [-1.28, +1.85] | 0.395 |
| CR − C | adding random DeepMoji, with history | [13, 42, 2026] | -1.03 / +0.26 / +0.90 (2/3 > 0) | +0.04 | [-0.80, +0.93] | 0.463 | -2.24 / +1.73 / +1.68 (2/3 > 0) | +0.39 | [-1.01, +1.79] | 0.303 |
| CD − CR | pretrained vs random DeepMoji, with history (key test) | [13, 42, 2026] | +0.70 / -0.78 / -0.26 (1/3 > 0) | -0.11 | [-0.82, +0.61] | 0.634 | -0.86 / +0.20 / +0.21 (2/3 > 0) | -0.15 | [-1.56, +1.21] | 0.597 |
| CD − D | history, with pretrained DeepMoji | [13, 42, 2026] | +1.66 / +0.64 / +0.32 (3/3 > 0) | +0.87 | [-0.23, +2.06] | 0.056 | +0.64 / +2.22 / -0.34 (2/3 > 0) | +0.84 | [-1.10, +2.83] | 0.199 |

**Interaction: (CD − C) − (D − B)**, seeds [13, 42, 2026]. Near 0: DeepMoji adds the same with and without history (the extensions add up). Negative: DeepMoji helps less once history is there (they overlap). Positive: they complement each other.

| metric | observed | 95% CI | P(≤0) |
|---|---|---|---|
| weighted F1 | +0.67 | [-0.41, +1.81] | 0.119 |
| macro F1 | +1.09 | [-0.80, +2.94] | 0.132 |

Read a CI that spans 0 as "no detectable difference at this sample size", not as "no effect". D − R (and CD − CR) is the test of DeepMoji's pretraining. Even if D > R, the gain is not necessarily from emoji supervision: pretraining on tweets also taught DeepMoji other lexical knowledge.

## (3) Per-class test F1, mean ± sd over seeds

| class | support | B | C | D | R | CD | CR |
|---|---|---|---|---|---|---|---|
| neutral | 1256 | 79.2 ± 0.6 | 78.9 ± 0.7 | 79.2 ± 0.5 | 78.3 ± 0.9 | 79.1 ± 0.6 | 78.6 ± 0.6 |
| surprise | 281 | 57.0 ± 1.1 | 55.1 ± 1.1 | 55.2 ± 0.5 | 55.3 ± 0.8 | 56.2 ± 0.6 | 55.8 ± 0.5 |
| fear (rare) | 50 | 13.9 ± 7.8 | 17.6 ± 10.8 | 20.8 ± 3.2 | 15.7 ± 13.6 | 19.7 ± 2.2 | 17.2 ± 3.0 |
| sadness (rare) | 208 | 35.3 ± 1.6 | 37.7 ± 4.0 | 35.7 ± 2.0 | 33.4 ± 3.3 | 37.8 ± 1.7 | 38.8 ± 1.6 |
| joy | 402 | 60.2 ± 1.9 | 61.3 ± 0.9 | 58.5 ± 0.5 | 59.0 ± 1.3 | 60.4 ± 1.7 | 60.7 ± 0.6 |
| disgust (rare) | 68 | 21.6 ± 5.5 | 20.6 ± 2.2 | 22.4 ± 2.7 | 14.5 ± 12.8 | 21.3 ± 6.0 | 22.2 ± 3.6 |
| anger | 345 | 46.6 ± 1.8 | 49.9 ± 0.9 | 45.0 ± 1.6 | 45.5 ± 2.2 | 48.5 ± 0.3 | 50.6 ± 0.9 |

**Per-class change for each contrast** (mean over paired seeds; in brackets, seeds where it is > 0). This answers "do the two extensions help different emotions?": compare the C − B column with D − R.

| class | C − B | D − B | R − B | D − R | CD − C | CR − C | CD − CR | CD − D |
|---|---|---|---|---|---|---|---|---|
| neutral | -0.3 (2/3) | +0.1 (2/3) | -0.9 (0/3) | +1.0 (3/3) | +0.2 (2/3) | -0.3 (1/3) | +0.5 (2/3) | -0.2 (2/3) |
| surprise | -1.4 (0/3) | -1.3 (0/3) | -1.2 (0/3) | -0.1 (1/3) | +1.1 (3/3) | +0.7 (2/3) | +0.4 (2/3) | +1.0 (3/3) |
| fear | -1.9 (1/3) | +1.3 (1/3) | -3.8 (2/3) | +5.1 (1/3) | +2.1 (2/3) | -0.4 (2/3) | +2.5 (2/3) | -1.1 (1/3) |
| sadness | +2.4 (3/3) | +0.4 (2/3) | -1.9 (1/3) | +2.3 (2/3) | +0.1 (1/3) | +1.1 (1/3) | -1.0 (0/3) | +2.1 (2/3) |
| joy | +0.3 (2/3) | -2.4 (0/3) | -2.0 (1/3) | -0.5 (1/3) | -0.9 (1/3) | -0.5 (0/3) | -0.4 (1/3) | +1.8 (3/3) |
| disgust | -3.8 (1/3) | -2.0 (1/3) | -9.9 (0/3) | +7.9 (2/3) | +0.6 (1/3) | +1.6 (2/3) | -1.0 (1/3) | -1.2 (1/3) |
| anger | +2.9 (3/3) | -2.0 (1/3) | -1.5 (1/3) | -0.5 (2/3) | -1.5 (0/3) | +0.7 (3/3) | -2.1 (0/3) | +3.4 (3/3) |
| macro F1 | -0.2 (1/3) | -0.8 (1/3) | -3.0 (1/3) | +2.2 (2/3) | +0.2 (2/3) | +0.4 (2/3) | -0.1 (2/3) | +0.8 (2/3) |

A macro-F1 change only counts if it has the same sign on (almost) every seed and comes from classes with enough support; fear (50 test utterances) and disgust (68) move by several points between seeds.

## (4) Which predictions change: fixed / broken by gold class (test)

fixed = before wrong, after right; net = fixed − broken, averaged over paired seeds. The noise floor is |net| between two B runs that differ only in seed (mean [max] over 10 pairs); a net inside it says nothing.

| gold class | n | D − B: fixed / broken / net | D − R: fixed / broken / net | CD − C: fixed / broken / net | CD − CR: fixed / broken / net | noise floor |
|---|---|---|---|---|---|---|
| all | 2610 | 131.3 / 146.0 / -14.7 | 147.0 / 132.3 / +14.7 | 150.3 / 148.7 / +1.7 | 130.7 / 133.0 / -2.3 | 18.0 [35] |
| neutral | 1256 | 58.0 / 44.7 / +13.3 | 61.3 / 47.3 / +14.0 | 61.3 / 56.3 / +5.0 | 52.3 / 55.0 / -2.7 | 39.6 [82] |
| surprise | 281 | 17.7 / 17.3 / +0.3 | 24.7 / 11.3 / +13.3 | 19.3 / 19.0 / +0.3 | 16.0 / 14.3 / +1.7 | 11.0 [25] |
| fear | 50 | 2.0 / 2.3 / -0.3 | 3.3 / 1.3 / +2.0 | 4.0 / 3.0 / +1.0 | 3.7 / 2.0 / +1.7 | 5.0 [9] |
| sadness | 208 | 12.3 / 11.7 / +0.7 | 13.7 / 10.0 / +3.7 | 9.7 / 12.7 / -3.0 | 9.3 / 13.3 / -4.0 | 9.2 [19] |
| joy | 402 | 13.7 / 37.0 / -23.3 | 15.0 / 31.0 / -16.0 | 32.0 / 17.3 / +14.7 | 29.3 / 14.0 / +15.3 | 24.8 [49] |
| disgust | 68 | 2.0 / 3.7 / -1.7 | 5.0 / 1.3 / +3.7 | 4.7 / 3.3 / +1.3 | 2.0 / 2.0 / +0.0 | 4.0 [9] |
| anger | 345 | 25.7 / 29.3 / -3.7 | 24.0 / 30.0 / -6.0 | 19.3 / 37.0 / -17.7 | 18.0 / 32.3 / -14.3 | 19.8 [34] |

## (5) Continuation vs shift inside each gold class (test)

Continuation: the previous turn is non-neutral with the same gold emotion; shift: non-neutral with a different one (gold labels used for grouping only; the models never see them). Comparing within one gold class removes the effect of C simply predicting some classes more often. Cells: accuracy change in points (seeds > 0) [n].

| gold class | C − B continuation | C − B shift | CD − D continuation | CD − D shift |
|---|---|---|---|---|
| all non-neutral gold | +5.1 (3/3) [337] | -3.3 (0/3) [390] | +6.6 (3/3) [337] | -0.5 (1/3) [390] |
| surprise | -1.0 (1/3) [34] | -6.3 (0/3) [101] | -4.9 (0/3) [34] | -7.9 (0/3) [101] |
| fear | +0.0 (0/3) [3] | +5.1 (2/3) [13] | +0.0 (0/3) [3] | +10.3 (3/3) [13] |
| sadness | +8.5 (3/3) [55] | -2.7 (0/3) [61] | +2.4 (3/3) [55] | +1.1 (2/3) [61] |
| joy | -2.2 (0/3) [123] | -11.2 (0/3) [83] | +8.7 (3/3) [123] | +0.4 (1/3) [83] |
| disgust | -4.2 (1/3) [8] | -2.0 (0/3) [33] | +0.0 (0/3) [8] | +8.1 (3/3) [33] |
| anger | +14.0 (3/3) [114] | +4.4 (3/3) [99] | +10.5 (3/3) [114] | +1.0 (2/3) [99] |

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

## (7) Examples: D right, B and R wrong (majority vote over seeds [13, 42, 2026], test)

32 utterances. Opposite direction (D wrong, B and R right): 53. Up to 12 shown, rare classes first:

| id | speaker: text | gold | B | R | D |
|---|---|---|---|---|---|
| test:124:1 | Chandler: Well, I-I guess I gotta go. | sadness | neutral | neutral | sadness |
| test:156:10 | Doug: Good God Bing I…well I can’t say I’m altogether surprised, I saw the way she loo | sadness | surprise | surprise | sadness |
| test:160:11 | Joey: It’s like the end of an era! | sadness | anger | anger | sadness |
| test:254:11 | Chandler: Okay, hating this. | disgust | sadness | sadness | disgust |
| test:28:9 | Man: Car accident. | sadness | neutral | neutral | sadness |
| test:33:5 | Rachel: Oh  oh no just stopped to throw up a little bit. | sadness | neutral | neutral | sadness |
| test:4:6 | Monica: Oh wait, Joey, you can’t go like that! You stink! | disgust | anger | anger | disgust |
| test:56:0 | Rachel: I know, I lied! I didn’t want her to think I was a terrible mother! I can’t even | sadness | anger | anger | sadness |
| test:105:0 | Phoebe: Ow! My ass. Okay. Okay.  Oh, shhh! | anger | disgust | sadness | anger |
| test:112:6 | Phoebe: The universe said I was going to meet a nice guy and that’s what they gave me? | anger | surprise | surprise | anger |
| test:120:5 | Chandler: Well, I like that idea. | joy | neutral | neutral | joy |
| test:126:10 | Rachel: I came with Paul! | anger | joy | joy | anger |

