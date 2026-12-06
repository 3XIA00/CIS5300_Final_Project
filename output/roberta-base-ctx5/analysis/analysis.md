# C (N=5) vs B: post-hoc analysis on test

Post-hoc analysis on test predictions; no choice (N or settings) was made from it. Paired seeds: [13, 42, 2026].

## (a) Per-class test F1 per seed: B vs C (N=5)

| class | support | B s13 | C s13 | B s42 | C s42 | B s2026 | C s2026 | B mean ± sd | C mean ± sd | seeds with C > B |
|---|---|---|---|---|---|---|---|---|---|---|
| neutral | 1256 | 78.9 | 78.9 | 78.6 | 79.6 | 80.1 | 78.2 | 79.2 ± 0.8 | 78.9 ± 0.7 | 2/3 |
| surprise | 281 | 57.7 | 55.9 | 55.7 | 55.5 | 56.0 | 53.8 | 56.5 ± 1.1 | 55.1 ± 1.1 | 0/3 |
| fear **(rare)** | 50 | 21.4 | 29.5 | 17.9 | 14.7 | 19.0 | 8.5 | 19.4 ± 1.8 | 17.6 ± 10.8 | 1/3 |
| sadness **(rare)** | 208 | 36.2 | 42.0 | 32.8 | 34.1 | 36.8 | 37.0 | 35.3 ± 2.2 | 37.7 ± 4.0 | 3/3 |
| joy | 402 | 62.3 | 61.7 | 60.7 | 61.9 | 60.0 | 60.2 | 61.0 ± 1.2 | 61.3 ± 0.9 | 2/3 |
| disgust **(rare)** | 68 | 26.4 | 20.4 | 24.2 | 18.6 | 22.7 | 23.0 | 24.4 ± 1.9 | 20.6 ± 2.2 | 1/3 |
| anger | 345 | 46.6 | 49.1 | 49.0 | 51.0 | 45.4 | 49.6 | 47.0 ± 1.8 | 49.9 ± 0.9 | 3/3 |
| macro F1 | 2610 | 47.1 | 48.2 | 45.6 | 45.1 | 45.7 | 44.3 | 46.1 ± 0.8 | 45.9 ± 2.1 | 1/3 |
| weighted F1 | 2610 | 63.9 | 64.4 | 63.2 | 64.1 | 63.7 | 63.0 | 63.6 ± 0.4 | 63.8 ± 0.8 | 2/3 |

Same seed = same RoBERTa initialisation and data order for B and C, so per-seed C − B is a paired difference. With 3 seeds, C > B on all of them happens by chance with probability 1/8, so read this column together with the bootstrap below.

Per class, mean over seeds: share of predictions, precision and recall (a lower recall with a higher precision means C predicts the class less often, not that it is worse at it):

| class | gold share | B pred share | C pred share | B precision | C precision | B recall | C recall | B F1 | C F1 |
|---|---|---|---|---|---|---|---|---|---|
| neutral | 48.1 | 50.8 | 50.4 | 77.1 | 77.2 | 81.4 | 80.8 | 79.2 | 78.9 |
| surprise | 10.8 | 13.7 | 13.6 | 50.6 | 49.9 | 64.2 | 62.2 | 56.5 | 55.1 |
| fear | 1.9 | 1.4 | 1.3 | 29.6 | 21.4 | 16.7 | 15.3 | 19.4 | 17.6 |
| sadness | 8.0 | 4.9 | 5.4 | 47.2 | 47.3 | 28.5 | 31.7 | 35.3 | 37.7 |
| joy | 15.4 | 17.4 | 14.9 | 57.8 | 62.5 | 64.8 | 60.2 | 61.0 | 61.3 |
| disgust | 2.6 | 1.3 | 1.4 | 37.8 | 32.6 | 18.1 | 16.2 | 24.4 | 20.6 |
| anger | 13.2 | 10.6 | 13.0 | 53.2 | 50.5 | 42.4 | 49.6 | 47.0 | 49.9 |

Paired bootstrap of C − B (mean over the 3 seeds), 2000 resamples of the 280 test dialogues; B and C always share the resampled set:

| metric | C − B (observed) | 95% CI | share of resamples with C − B ≤ 0 |
|---|---|---|---|
| macro F1 | -0.25 | [-1.68, +1.20] | 0.636 |
| weighted F1 | +0.20 | [-0.78, +1.18] | 0.343 |

## (b) When does context help? (test, averaged over 3 seeds)

| subset | n | B acc | C acc | C − B acc | seeds with C > B | fixed (B✗→C✓) | broken (B✓→C✗) | net C vs B | noise: net B vs B, mean abs [max abs] over 20 seed pairs |
|---|---|---|---|---|---|---|---|---|---|
| all | 2610 | 64.7 | 64.6 | -0.1 | 2/3 | 163.3 | 165.7 | -2.3 | 18.0 [35] |
| first turn of dialogue (same input in B and C) | 280 | 69.3 | 69.4 | +0.1 | 1/3 | 13.7 | 13.3 | +0.3 | 3.0 [6] |
| later turns (has context) | 2330 | 64.2 | 64.1 | -0.1 | 2/3 | 149.7 | 152.3 | -2.7 | 17.4 [32] |
| short (1-3 words) | 715 | 72.0 | 72.1 | +0.1 | 1/3 | 35.0 | 34.3 | +0.7 | 7.8 [16] |
| medium (4-10 words) | 1116 | 65.2 | 65.2 | +0.0 | 2/3 | 73.7 | 73.7 | +0.0 | 5.6 [11] |
| long (>10 words) | 779 | 57.4 | 57.0 | -0.4 | 2/3 | 54.7 | 57.7 | -3.0 | 5.2 [11] |
| same speaker as previous turn | 565 | 62.9 | 64.1 | +1.1 | 2/3 | 39.7 | 33.3 | +6.3 | 6.2 [11] |
| speaker changed | 1765 | 64.6 | 64.1 | -0.5 | 2/3 | 110.0 | 119.0 | -9.0 | 17.6 [33] |
| previous turn: same emotion as current | 977 | 71.9 | 72.8 | +0.9 | 2/3 | 60.0 | 51.7 | +8.3 | 17.0 [33] |
| previous turn: different emotion | 1353 | 58.6 | 57.8 | -0.8 | 1/3 | 89.7 | 100.7 | -11.0 | 14.4 [34] |
| previous non-neutral, current same emotion | 337 | 52.9 | 58.1 | +5.1 | 3/3 | 35.0 | 17.7 | +17.3 | 8.2 [16] |
| previous non-neutral, current different emotion | 867 | 65.6 | 63.6 | -2.1 | 1/3 | 47.0 | 65.0 | -18.0 | 9.0 [18] |
| gold = non-neutral | 1354 | 49.3 | 49.7 | +0.4 | 1/3 | 106.3 | 101.3 | +5.0 | 34.2 [80] |
| gold = neutral | 1256 | 81.4 | 80.8 | -0.6 | 2/3 | 57.0 | 64.3 | -7.3 | 39.6 [82] |
| gold = surprise | 281 | 64.2 | 62.2 | -2.0 | 1/3 | 18.0 | 23.7 | -5.7 | 11.0 [25] |
| gold = fear | 50 | 16.7 | 15.3 | -1.3 | 1/3 | 2.0 | 2.7 | -0.7 | 5.0 [9] |
| gold = sadness | 208 | 28.5 | 31.7 | +3.2 | 3/3 | 16.7 | 10.0 | +6.7 | 9.2 [19] |
| gold = joy | 402 | 64.8 | 60.2 | -4.6 | 0/3 | 20.7 | 39.3 | -18.7 | 24.8 [49] |
| gold = disgust | 68 | 18.1 | 16.2 | -2.0 | 1/3 | 2.7 | 4.0 | -1.3 | 4.0 [9] |
| gold = anger | 345 | 42.4 | 49.6 | +7.1 | 3/3 | 46.3 | 21.7 | +24.7 | 19.8 [34] |

acc in a 'gold = X' row is the recall of X. fixed / broken are counts per seed, averaged over seeds; net = fixed − broken. The noise column applies the same count to two B runs that differ only in seed (on test, about 400 of 2,610 predictions change between B seeds), so a net C − B is only meaningful when it is clearly larger than that floor. First turns get the same input in B and C: a difference there comes from C being a different trained model, not from the context itself. The 'previous turn' rows split by the gold emotion of the previous turn; the models never see gold labels, this grouping is for analysis only.

## (c) Identical utterances with different gold labels (test)

| text | n | gold labels | distinct preds B (mean over seeds) | distinct preds C | B acc | C acc |
|---|---|---|---|---|---|---|
| hey! | 26 | {'joy': 15, 'neutral': 5, 'surprise': 3, 'anger': 2, 'sadness': 1} | 1.0 | 3.0 | 58 | 54 |
| hi! | 19 | {'joy': 13, 'neutral': 5, 'sadness': 1} | 1.0 | 1.0 | 68 | 68 |
| what? | 16 | {'neutral': 8, 'surprise': 7, 'joy': 1} | 1.0 | 1.3 | 44 | 46 |
| yeah. | 15 | {'neutral': 14, 'sadness': 1} | 1.0 | 1.0 | 93 | 93 |
| yeah! | 11 | {'joy': 10, 'anger': 1} | 1.0 | 2.0 | 91 | 85 |
| okay. | 9 | {'neutral': 8, 'joy': 1} | 1.0 | 1.0 | 89 | 89 |
| oh. | 8 | {'neutral': 7, 'joy': 1} | 1.0 | 1.0 | 88 | 88 |
| no! | 7 | {'surprise': 4, 'anger': 2, 'neutral': 1} | 1.0 | 1.7 | 29 | 29 |
| yeah? | 7 | {'neutral': 4, 'surprise': 2, 'joy': 1} | 1.3 | 1.7 | 52 | 67 |
| no. | 5 | {'neutral': 3, 'disgust': 1, 'joy': 1} | 1.0 | 1.0 | 60 | 60 |
| okay! | 4 | {'joy': 2, 'surprise': 2} | 1.7 | 1.3 | 33 | 50 |
| huh? | 3 | {'anger': 2, 'neutral': 1} | 1.3 | 1.3 | 11 | 0 |
| i know! | 3 | {'anger': 2, 'joy': 1} | 1.3 | 2.0 | 0 | 11 |

All 13 such texts together (133 utterances): B acc 63.4, C acc 63.7

## (d) Examples with context (majority vote over seeds)

### Joey's "Hey!" (7 utterances)

**test:131:1**  gold = joy | B = joy | C = joy
> Rachel: Hi.  _(gold neutral)_
> **Joey: Hey!**

**test:137:1**  gold = neutral | B = joy | C = joy
> Chandler: I’m full, and yet I know if I stop eating this, I’ll regret it.  _(gold neutral)_
> **Joey: Hey!**

**test:160:8**  gold = anger | B = joy | C = anger
> Monica: I mean what?  _(gold anger)_
> Monica: Are-are-are Rachel and I not as close as you guys?!  _(gold anger)_
> Monica: I mean do we not have as much fun?!  _(gold anger)_
> Monica: Don’t I deserve a few tears?!!  _(gold sadness)_
> Monica: I mean we-we told Joey, he cried his eyes out!  _(gold sadness)_
> **Joey: Hey!**

**test:189:3**  gold = joy | B = joy | C = joy
> Joey: All right!  _(gold joy)_
> Joey: Westminster Abbey!  _(gold joy)_
> Joey: Hands down, best Abbey I’ve ever seen.  _(gold joy)_
> **Joey: Hey!**

**test:214:6**  gold = joy | B = joy | C = surprise
> Joey: Come on Treeger, don’t say that.  _(gold sadness)_
> Joey: You just ahh, you just need more practice.  _(gold neutral)_
> Joey: Here, come on, let’s ahh, let’s try it again.  _(gold neutral)_
> Joey: Plus, it was, it was probably mostly my fault, anyway.  _(gold sadness)_
> Joey: I mean, y’know, I’m not really that comfortable dancing with a— We-he!!  _(gold joy)_
> **Joey: Hey!**

**test:231:5**  gold = surprise | B = joy | C = joy
> Chandler: I know.  _(gold neutral)_
> Chandler: See, yes.  _(gold neutral)_
> Chandler: That’s Yasmine Bleeth, she’s a completely different kind of chick.  _(gold neutral)_
> Chandler: I love you both.  _(gold neutral)_
> Chandler: But in very different ways.  _(gold neutral)_
> **Joey: Hey!**

**test:51:0**  gold = joy | B = joy | C = joy
> **Joey: Hey!**

### Other identical texts where C fixed B (up to 8)

**test:15:2**  gold = joy | B = neutral | C = joy
> Phoebe: Yeah! Sure! Yep!  Oh, y'know what? If I heard a shot right now, I'd throw my body on you.  _(gold joy)_
> Gary: Oh yeah? Well maybe you and I should take a walk through a bad neighborhood.  _(gold joy)_
> **Phoebe: Okay!**

### Other identical texts where C broke B (up to 4)

**test:199:15**  gold = joy | B = joy | C = surprise
> Rachel: And I-I am just trying to figure out why.  _(gold sadness)_
> Phoebe: Any luck?  _(gold sadness)_
> Rachel: Well, yeah, y’know how Ross and I were on again, off again, on again, off again?  _(gold sadness)_
> Rachel: I guess I just figured that somewhere down the road, we would be on again.  _(gold sadness)_
> Monica: Again. Y’know what? I think we all did.  _(gold sadness)_
> **Ross: Hey!**

**test:49:9**  gold = joy | B = joy | C = neutral
> Joey: But it's dark out.  _(gold neutral)_
> Monica: Well that's because you always sleep to noon, silly! This is what 9 looks like.  _(gold neutral)_
> Joey: I guess I'll get washed up then. Watch that sunrise.  _(gold neutral)_
> Monica: I'm  _(gold neutral)_
> Chandler: I know, me too.  _(gold neutral)_
> **Chandler: Hey!**

**test:261:1**  gold = joy | B = joy | C = surprise
> Joey: Really? You'd-you'd do that for me?!  _(gold surprise)_
> **Ross: Yeah!**
