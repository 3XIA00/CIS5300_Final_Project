# Final report: drafted sections

LaTeX for the parts of the final report drafted so far (Sihan: design, baseline and dialogue history; 3XIA00: DeepMoji extension), following the M4 split. They are written to be `\input` into the main ACL report.

| File | Report section | Content |
|---|---|---|
| `sections/experimental_design.tex` | Experimental Design | Data (Table: split sizes and label distribution; Table: an example dialogue), evaluation metric (equation, citations), simple baseline (Table: scores) |
| `sections/published_baseline.tex` | Experimental Results, first subsection | RoBERTa-base reproduction of EmoBERTa without context: model equation, training settings, Table: per-seed and mean scores, comparison with the published 63.46 |
| `sections/ext_history.tex` | Extensions, dialogue-history subsection | Motivation, input format (equation and a real example), which turns are used, length limit and cost, choosing N, differences from EmoBERTa. Method only: the scores are in the Results section |
| `sections/ext_deepmoji.tex` | Extensions, DeepMoji subsection (3XIA00) | Features, fusion equation, random-weight control, settings fixed on dev, Table: DeepMoji contrasts, H1/H2 reading with caveats, why the features do not help (probe, ablation, scale checks) |
| `sections/appendix_deepmoji.tex` | Appendix, DeepMoji details (3XIA00) | torchMoji fixes and vocabulary, gradient-ratio and scale checks, dev-vs-test and per-seed caveats, per-class and interaction results, probe, inference ablation, possible explanations |
| `references.bib` | Bibliography | The 8 entries these sections cite. Merge them into the main `.bib`. |
| `preview.tex` | – | Builds these sections alone in a two-column layout: `latexmk -pdf preview.tex` |

## For the person assembling the report

- **Section labels used here:** `sec:design`, `sec:data`, `sec:metric`, `sec:simple-baseline` and `sec:published-baseline`, plus the tables `tab:data-size`, `tab:data-example`, `tab:simple-baseline` and `tab:published-baseline`. `ext_deepmoji.tex` defines `sec:ext-deepmoji`, `eq:deepmoji` and `tab:deepmoji-contrasts` and refers to `app:deepmoji`, which `appendix_deepmoji.tex` defines; and uses `eq:baseline` and `sec:published-baseline` from `published_baseline.tex`.
- **Labels the main report must define:**
  - `sec:extensions`: the extensions section;
  - (`sec:ext-history` and `sec:ext-deepmoji` are defined by `ext_history.tex` and `ext_deepmoji.tex`; input both inside the extensions section.)
- **Dialogue history:** `ext_history.tex` defines `sec:ext-history` and `eq:history`; input it inside the extensions section. It uses `tab:data-example` and `eq:baseline` from the sections above, and `tab:n-search` from Yuxin's `sections/results.tex` (PR #20).
- **Packages:** `amsmath`, `amssymb` and `booktabs`. The ACL template already loads natbib (`\citet`, `\citep`).
- **Length:** about 1,600 words for both sections together, counting the 4 tables. The course suggests 300–500 words for Experimental Design, so the data paragraph on overlap and the scorer details are the first candidates to cut. Tables 1 and 2 can be merged or moved to an appendix if space is tight. The DeepMoji subsection is about 650 words with one table; its details (about 550 words) are in `appendix_deepmoji.tex`, input after `\appendix`.

## Where every number comes from

All numbers were recomputed on 2026-12-11 from the files in this repository, not copied from earlier reports:

| Numbers | Source |
|---|---|
| Split sizes, words, speakers, label percentages, 76 dialogues with id gaps, example dialogue `train:45` | `data/processed/*.jsonl` |
| Majority baseline scores | `output/simple-baseline/` scored with `score.py` (same as `simple-baseline.md`) |
| Per-seed B scores, means and sds (3 and 5 seeds) | `output/roberta-base/seed*/run.json` (`score.py` results) |
| Per-class F1 ranges over the 5 seeds (fear 3.6–21.4, disgust 12.2–26.4, neutral 78.6–80.1) | recomputed from `output/roberta-base/seed*/test.jsonl` |
| Longest training input, 94 tokens | `roberta-base` tokenizer on train, `Speaker: text` |
| Overlap effect, at most 0.12 points on any reported mean (R, macro F1) | `output/m4-analysis/analysis.md`, table (1) |
| DeepMoji contrasts, CIs, per-class D − R, fixed/broken vs noise floor | `output/m4-analysis/analysis.md` (test) and `analysis_dev.md` (dev), tables (2)–(4) |
| M4 ablation (0.17–1.06 drop, 5.6–7.8% changed, ratio 0.33–0.41; D vs CD means 0.58 / 0.59) | `output/ablation/*.json`, table (6) of `analysis.md` |
| Gradient ratio 1.96–2.11, clipping about 0.5% | `classifier_grad_norm` and `aux_features.clipped_pct` in the M4 `run.json` files |
| LayerNorm and ×0.5 checks, probe 48.29 / 45.75 dev and 48.43 / 51.01 test | `output/m3-checks/` (scored with `score.py`), `deepmoji.md` |
| Unknown-token rates 1.49% / 0.73% | `deepmoji.md`, "Unknown words" |
| EmoBERTa 63.46 (RoBERTa-large, no context, 5 seeds) | Kim and Vossen (2021), Table 2, as checked in `experiment_plan.md` |
| History with N = 5: 89% of test utterances have some (2,330 of 2,610), 52% have all five turns (1,360) | `previous_turns` in `strong_baseline/data.py` on `data/processed/test.jsonl`, 2026-12-12 |
| Longest input with N = 5 (211 tokens), no turn dropped | `token_lengths` in `output/roberta-base-ctx5/seed*/run.json` |
| Cost on a T4: C 371–472 s and 3.0 GB, B 235 s and 2.4 GB | `train_seconds` and `peak_gpu_memory_mb` in `output/roberta-base-ctx5/seed*/run.json` and `output/roberta-base/seed{31415,27182}/run.json` (the T4 runs of B) |
| EmoBERTa 64.55 (past turns only) and 65.61 (past and future), its input format | Kim and Vossen (2021), Table 2, Section 3.2 and Algorithm 1, checked 2026-12-12 |
