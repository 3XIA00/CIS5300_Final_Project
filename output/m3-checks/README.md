# Milestone 3 DeepMoji setting checks

These are the runs behind the M3 decisions in [`deepmoji.md`](../../docs/deepmoji.md), "Decisions for Milestone 3": whether to add LayerNorm, whether to scale the DeepMoji features, how much the trained model relies on DeepMoji, and the probe with random-weight features.

**These runs are not the final D and R results.** The final D, R, CD and CR runs are in `output/roberta-base+deepmoji/`, `output/roberta-base+random/`, `output/roberta-base-ctx5+deepmoji/` and `output/roberta-base-ctx5+random/` (M4, Tesla T4). These checks ran earlier, on a local RTX 5080 laptop GPU on 2026-12-04. They were used only to choose settings on dev. PR #9 left them out of the repository for that reason. They are added now because the final report cites their numbers, and every cited number should be traceable to a file.

## Contents

| Folder | Seeds | What it is | Used for |
|---|---|---|---|
| `roberta-base+deepmoji/` | 13, 42, 2026 | D, no LayerNorm, no scaling (the setting that was kept) | baseline of the LayerNorm and scaling checks |
| `roberta-base+deepmoji-ln/` | 13, 42, 2026 | D with LayerNorm on each part (`--aux-norm layernorm`) | decision 2: LayerNorm or not |
| `roberta-base+deepmoji-x0.5/` | 13, 42, 2026 | D with the features multiplied by 0.5 (`--aux-scale 0.5`) | equalised-gradient check |
| `roberta-base+deepmoji-ckpt/` | 13, 42, 2026 | D rerun with checkpoints kept, for the inference ablation | ablation (`python -m deepmoji.ablate`) |
| `roberta-base+random/` | 13 | R, no LayerNorm | seed-13 comparison for decision 2 |
| `roberta-base+random-ln/` | 13 | R with LayerNorm | seed-13 comparison for decision 2 |
| `probe-pretrained/` | – | logistic-regression probe on pretrained DeepMoji features (M3 features, hyphens split) | random-weight control for the probe |
| `probe-random-seed13/` | – | the same probe on random-weight DeepMoji features (seed 13) | random-weight control for the probe |

Each `seed*/` folder has `dev.jsonl` and `test.jsonl` (predictions in the format of [`interface.md`](../../docs/interface.md)) and `run.json` (settings, per-epoch dev scores, final scores, device and code commit). The probe folders have predictions only.

## Scores

All scores come from `score.py`. Dev means are mean ± sample sd over seeds 13, 42 and 2026. They match the tables in `deepmoji.md`.

| Run | Dev W-F1 | Dev M-F1 |
|---|---|---|
| D | 59.65 ± 0.58 | 44.51 ± 2.10 |
| D + LayerNorm | 59.78 ± 1.00 | 44.87 ± 2.14 |
| D × 0.5 | 59.43 ± 0.98 | 44.02 ± 1.69 |
| D, rerun with checkpoints | 59.65 ± 0.58 | 44.51 ± 2.10 |
| R, seed 13 | 58.44 | 43.14 |
| R + LayerNorm, seed 13 | 58.93 | 41.46 |
| Probe, pretrained features | 48.29 | 34.28 |
| Probe, random features (seed 13) | 45.75 | 29.38 |

The M3 decisions used dev only. The test predictions were saved by the same runs, but no test score was looked at when the settings were chosen. Their test scores were first computed on 2026-12-12, for this README:

| Run | Test W-F1 | Test M-F1 |
|---|---|---|
| D (seeds 13 / 42 / 2026) | 62.06 / 62.67 / 63.03 | 41.69 / 45.85 / 45.25 |
| D + LayerNorm | 62.04 / 62.41 / 62.56 | 42.22 / 46.45 / 44.03 |
| D × 0.5 | 62.27 / 62.64 / 62.56 | 42.22 / 46.49 / 42.69 |
| R, seed 13 | 62.31 | 45.10 |
| R + LayerNorm, seed 13 | 60.88 | 40.44 |
| Probe, pretrained features | 48.43 | 32.73 |
| Probe, random features (seed 13) | 51.01 | 31.57 |

On test, the random-feature probe has a higher weighted F1 than the pretrained one (51.01 vs 48.43). Its macro F1 is lower (31.57 vs 32.73). On dev, pretrained is ahead on both. With one random seed and the ±0.5 probe noise noted in `deepmoji.md`, this does not change the M3 reading, but the report should not claim the probe gap holds on test.

To score any run yourself, from the project root (the folder that holds `data/`, `code/` and `output/`):

```bash
python code/score.py --gold data/processed/dev.jsonl --pred output/m3-checks/roberta-base+deepmoji-ln/seed13/dev.jsonl
python code/score.py --gold data/processed/test.jsonl --pred output/m3-checks/roberta-base+deepmoji-ln/seed13/test.jsonl --exclude-ids code/eval/suspected_overlap_test_ids.json
```

## Notes on the files

- **Same predictions, two runs.** `roberta-base+deepmoji-ckpt/` has byte-identical `dev.jsonl` and `test.jsonl` to `roberta-base+deepmoji/` on all three seeds. Only the run time and the logged settings differ. Training on this GPU was deterministic for a given seed.
- **Code version.** Each `run.json` records the commit it ran from:
  - 4fe4280: the seed-13 D, D + LayerNorm, R and R + LayerNorm runs.
  - cd8041c: D and D + LayerNorm on seeds 42 and 2026.
  - 58b38b9: the `-ckpt` and `× 0.5` runs. These have `"uncommitted_changes": true`. At that point `--aux-scale` and the ablation script were being added, and they were committed later in PR #9.
- **Edited field.** `feature_dir` originally held an absolute path on the local machine. It was changed to the repository-relative path (`features/deepmoji/pretrained` or `features/deepmoji/random-seed13`). No other field was changed.
- **Ablation numbers.** The inference ablation of the `-ckpt` and `× 0.5` checkpoints was printed, not saved, in M3. Its numbers are in `deepmoji.md`. The M4 ablations of the final D and CD runs are saved in `output/ablation/`.
- **Hardware.** These runs used an RTX 5080 laptop GPU with `--fp16`. The final M4 runs used a Tesla T4. Compare across the two sets only roughly.
