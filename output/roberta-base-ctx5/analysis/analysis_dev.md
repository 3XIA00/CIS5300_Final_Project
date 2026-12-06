# C (N=5) vs B: post-hoc analysis on dev

Dev was used to choose N and each run's checkpoint epoch, so dev numbers are optimistic for C. Use this only to check which test effects also hold on dev. Paired seeds: [13, 42, 2026].

## (a) Per-class dev F1 per seed: B vs C (N=5)

| class | support | B s13 | C s13 | B s42 | C s42 | B s2026 | C s2026 | B mean ± sd | C mean ± sd | seeds with C > B |
|---|---|---|---|---|---|---|---|---|---|---|
| neutral | 470 | 75.9 | 76.6 | 76.8 | 77.5 | 77.8 | 76.0 | 76.8 ± 0.9 | 76.7 ± 0.8 | 2/3 |
| surprise | 150 | 59.9 | 68.0 | 63.0 | 65.6 | 61.7 | 65.5 | 61.5 ± 1.5 | 66.4 ± 1.4 | 3/3 |
| fear **(rare)** | 40 | 27.1 | 21.9 | 24.7 | 18.8 | 4.4 | 30.5 | 18.7 ± 12.4 | 23.7 ± 6.1 | 1/3 |
| sadness **(rare)** | 111 | 42.2 | 47.3 | 26.7 | 36.1 | 37.7 | 43.8 | 35.5 ± 8.0 | 42.4 ± 5.7 | 3/3 |
| joy | 163 | 54.8 | 57.2 | 60.1 | 61.1 | 55.8 | 60.2 | 56.9 ± 2.8 | 59.5 ± 2.0 | 3/3 |
| disgust **(rare)** | 22 | 19.4 | 25.6 | 30.3 | 14.3 | 23.5 | 27.3 | 24.4 ± 5.5 | 22.4 ± 7.1 | 2/3 |
| anger | 153 | 39.0 | 44.0 | 42.1 | 46.8 | 35.0 | 49.1 | 38.7 ± 3.6 | 46.7 ± 2.6 | 3/3 |
| macro F1 | 1109 | 45.5 | 48.7 | 46.2 | 45.8 | 42.3 | 50.3 | 44.7 ± 2.1 | 48.3 ± 2.3 | 2/3 |
| weighted F1 | 1109 | 59.3 | 62.2 | 59.9 | 61.7 | 58.8 | 62.7 | 59.3 ± 0.6 | 62.2 ± 0.5 | 3/3 |

Same seed = same RoBERTa initialisation and data order for B and C, so per-seed C − B is a paired difference. With 3 seeds, C > B on all of them happens by chance with probability 1/8, so read this column together with the bootstrap below.

Per class, mean over seeds: share of predictions, precision and recall (a lower recall with a higher precision means C predicts the class less often, not that it is worse at it):

| class | gold share | B pred share | C pred share | B precision | C precision | B recall | C recall | B F1 | C F1 |
|---|---|---|---|---|---|---|---|---|---|
| neutral | 42.4 | 48.3 | 46.8 | 72.2 | 73.2 | 82.2 | 80.7 | 76.8 | 76.7 |
| surprise | 13.5 | 16.7 | 15.9 | 55.6 | 61.7 | 68.9 | 72.2 | 61.5 | 66.4 |
| fear | 3.6 | 1.7 | 2.0 | 29.8 | 33.8 | 15.0 | 18.3 | 18.7 | 23.7 |
| sadness | 10.0 | 5.7 | 7.0 | 50.2 | 52.5 | 28.5 | 36.3 | 35.5 | 42.4 |
| joy | 14.7 | 16.4 | 14.6 | 54.6 | 59.8 | 60.1 | 59.3 | 56.9 | 59.5 |
| disgust | 2.0 | 1.0 | 1.4 | 37.4 | 30.0 | 18.2 | 19.7 | 24.4 | 22.4 |
| anger | 13.8 | 10.1 | 12.3 | 46.6 | 49.5 | 33.8 | 44.2 | 38.7 | 46.7 |

Paired bootstrap of C − B (mean over the 3 seeds), 2000 resamples of the 114 dev dialogues; B and C always share the resampled set:

| metric | C − B (observed) | 95% CI | share of resamples with C − B ≤ 0 |
|---|---|---|---|
| macro F1 | +3.59 | [+0.84, +6.27] | 0.005 |
| weighted F1 | +2.90 | [+1.31, +4.57] | 0.000 |

## (b) When does context help? (dev, averaged over 3 seeds)

| subset | n | B acc | C acc | C − B acc | seeds with C > B | fixed (B✗→C✓) | broken (B✓→C✗) | net C vs B | noise: net B vs B, mean abs [max abs] over 20 seed pairs |
|---|---|---|---|---|---|---|---|---|---|
| all | 1109 | 61.4 | 63.5 | +2.1 | 3/3 | 83.0 | 60.0 | +23.0 | 12.8 [26] |
| first turn of dialogue (same input in B and C) | 114 | 66.1 | 67.5 | +1.5 | 2/3 | 5.7 | 4.0 | +1.7 | 2.4 [5] |
| later turns (has context) | 995 | 60.9 | 63.0 | +2.1 | 3/3 | 77.3 | 56.0 | +21.3 | 10.4 [21] |
| short (1-3 words) | 316 | 70.8 | 73.4 | +2.6 | 3/3 | 19.7 | 11.3 | +8.3 | 3.4 [7] |
| medium (4-10 words) | 460 | 61.4 | 63.5 | +2.0 | 3/3 | 36.3 | 27.0 | +9.3 | 2.6 [5] |
| long (>10 words) | 333 | 52.5 | 54.1 | +1.6 | 3/3 | 27.0 | 21.7 | +5.3 | 7.8 [19] |
| same speaker as previous turn | 212 | 58.8 | 62.7 | +3.9 | 3/3 | 21.3 | 13.0 | +8.3 | 5.0 [10] |
| speaker changed | 783 | 61.4 | 63.1 | +1.7 | 3/3 | 56.0 | 43.0 | +13.0 | 7.6 [15] |
| previous turn: same emotion as current | 388 | 66.8 | 71.2 | +4.5 | 3/3 | 36.0 | 18.7 | +17.3 | 7.6 [16] |
| previous turn: different emotion | 607 | 57.1 | 57.8 | +0.7 | 2/3 | 41.3 | 37.3 | +4.0 | 4.4 [8] |
| previous non-neutral, current same emotion | 166 | 43.4 | 55.4 | +12.0 | 3/3 | 28.3 | 8.3 | +20.0 | 1.6 [4] |
| previous non-neutral, current different emotion | 405 | 62.6 | 60.9 | -1.7 | 0/3 | 21.7 | 28.7 | -7.0 | 3.8 [9] |
| gold = non-neutral | 639 | 46.1 | 50.8 | +4.7 | 3/3 | 64.0 | 34.0 | +30.0 | 7.0 [14] |
| gold = neutral | 470 | 82.2 | 80.7 | -1.5 | 2/3 | 19.0 | 26.0 | -7.0 | 16.6 [38] |
| gold = surprise | 150 | 68.9 | 72.2 | +3.3 | 2/3 | 13.3 | 8.3 | +5.0 | 4.8 [10] |
| gold = fear | 40 | 15.0 | 18.3 | +3.3 | 1/3 | 3.3 | 2.0 | +1.3 | 4.6 [8] |
| gold = sadness | 111 | 28.5 | 36.3 | +7.8 | 3/3 | 14.7 | 6.0 | +8.7 | 11.0 [23] |
| gold = joy | 163 | 60.1 | 59.3 | -0.8 | 2/3 | 7.3 | 8.7 | -1.3 | 6.6 [14] |
| gold = disgust | 22 | 18.2 | 19.7 | +1.5 | 2/3 | 2.3 | 2.0 | +0.3 | 2.0 [4] |
| gold = anger | 153 | 33.8 | 44.2 | +10.5 | 3/3 | 23.0 | 7.0 | +16.0 | 9.2 [18] |

acc in a 'gold = X' row is the recall of X. fixed / broken are counts per seed, averaged over seeds; net = fixed − broken. The noise column applies the same count to two B runs that differ only in seed (on test, about 400 of 2,610 predictions change between B seeds), so a net C − B is only meaningful when it is clearly larger than that floor. First turns get the same input in B and C: a difference there comes from C being a different trained model, not from the context itself. The 'previous turn' rows split by the gold emotion of the previous turn; the models never see gold labels, this grouping is for analysis only.

## (c) Identical utterances with different gold labels (dev)

| text | n | gold labels | distinct preds B (mean over seeds) | distinct preds C | B acc | C acc |
|---|---|---|---|---|---|---|
| what? | 11 | {'neutral': 6, 'surprise': 5} | 1.0 | 1.3 | 45 | 55 |
| hey! | 9 | {'joy': 6, 'surprise': 2, 'anger': 1} | 1.0 | 2.3 | 67 | 78 |
| yeah. | 7 | {'neutral': 6, 'joy': 1} | 1.0 | 1.0 | 86 | 86 |
| ow! | 5 | {'anger': 4, 'surprise': 1} | 1.3 | 1.7 | 13 | 53 |
| i know! | 3 | {'sadness': 1, 'fear': 1, 'joy': 1} | 1.0 | 2.0 | 11 | 33 |
| no. | 3 | {'neutral': 2, 'sadness': 1} | 1.0 | 1.0 | 67 | 67 |
| yeah! | 3 | {'neutral': 1, 'surprise': 1, 'joy': 1} | 1.0 | 1.0 | 33 | 33 |

All 7 such texts together (41 utterances): B acc 51.2, C acc 62.6

## (d) Examples with context (majority vote over seeds)

### Joey's "Hey!" (1 utterances)

**dev:73:1**  gold = anger | B = joy | C = joy
> Ross: And shame on you! You should know better, Joey needs to work.  Now come on!  _(gold anger)_
> **Joey: Hey!**

### Other identical texts where C fixed B (up to 8)

**dev:108:5**  gold = anger | B = surprise | C = anger
> Joey: Ross! Get a shot of this. (He's carrying an issue of the  _(gold surprise)_
> Phoebe: Oh, okay, I'm having another one!  _(gold fear)_
> Phoebe: This one doesn't hurt either—Ooh, yes it does!  _(gold surprise)_
> Phoebe: Ow!  _(gold anger)_
> Phoebe: Ow!  _(gold anger)_
> **Phoebe: Ow!**

**dev:108:6**  gold = anger | B = surprise | C = anger
> Phoebe: Oh, okay, I'm having another one!  _(gold fear)_
> Phoebe: This one doesn't hurt either—Ooh, yes it does!  _(gold surprise)_
> Phoebe: Ow!  _(gold anger)_
> Phoebe: Ow!  _(gold anger)_
> Phoebe: Ow!  _(gold anger)_
> **Phoebe: Ow!**

**dev:113:13**  gold = sadness | B = surprise | C = sadness
> Rachel: I mean we’re not, we’re not gonna live together anymore?  _(gold sadness)_
> Monica: No.  _(gold sadness)_
> Rachel: What? Oh my God! I’m gonna miss you so much!  _(gold sadness)_
> Monica: I’m gonna miss you!  _(gold sadness)_
> Rachel: I mean it’s the end of an era!  _(gold sadness)_
> **Monica: I know!**

**dev:58:4**  gold = surprise | B = joy | C = surprise
> Chandler: So uh, man, are you gonna go to the play with me tonight?  _(gold neutral)_
> Ross: Y’know what, I don’t know how comfortable I am going to see how hot the sex is between some guy and your girlfriend.  _(gold disgust)_
> Chandler: Yeah, I know but  _(gold neutral)_
> Ross: Oh no-no-no, I’m there.  _(gold neutral)_
> **Monica: Hey!**

**dev:97:18**  gold = surprise | B = joy | C = surprise
> Phoebe: No, no, that’s the ghost for the attic.  _(gold neutral)_
> Monica: I don’t want a ghost.  _(gold fear)_
> Phoebe: Well, nobody wants a ghost. But you’ve got one, because the house is sitting on an ancient Indian burial ground.  _(gold neutral)_
> Ross: Wait a minute, the house was built on radioactive waste, and an ancient Indian burial ground? That would never happen.  _(gold surprise)_
> Phoebe: Okay, obviously you don’t know much about the U.S. government.  _(gold neutral)_
> **Rachel: Hey!**

### Other identical texts where C broke B (up to 4)
