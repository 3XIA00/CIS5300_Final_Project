# M4 ACL report draft

The full report entry point is `main.tex`. It includes Zihao's introduction, related work, and conclusions, Sihan's design, baseline, and dialogue history, 3XIA00's DeepMoji extension, and Yuxin's results and error analysis.

## Build the report

Run from the repository root:

```sh
cd report
latexmk -pdf main.tex
```

For Overleaf, upload the contents of this directory and select `main.tex` as the main document. The ACL style and bibliography style are included.

## Source files

| File | Report section | Content |
|---|---|---|
| `main.tex` | Full report | ACL preamble, abstract, concise model summaries, section order and acknowledgments |
| `sections/introduction.tex`, `sections/related_work.tex`, `sections/conclusion.tex` | Introduction, related work and conclusions | Task and examples, prior work, and interpretation |
| `sections/experimental_design.tex` | Experimental Design | Data (Table: split sizes and label distribution; Table: an example dialogue), evaluation metric (equation, citations), simple baseline (Table: scores) |
| `sections/published_baseline.tex` | Appendix, published baseline | RoBERTa-base reproduction of EmoBERTa without context: model equation, training settings, Table: per-seed and mean scores, comparison with the published 63.46 |
| `sections/ext_history.tex` | Appendix, dialogue history | Motivation, input format (equation and a real example), which turns are used, length limit and cost, choosing N, differences from EmoBERTa. Method only: the scores are in the Results section |
| `sections/ext_deepmoji.tex` | Appendix, DeepMoji extension (3XIA00) | Features, fusion equation, random-weight control, settings fixed on dev, Table: DeepMoji contrasts, H1/H2 reading with caveats, what the features add (probe, ablation) |
| `sections/appendix_deepmoji.tex` | Appendix, DeepMoji details (3XIA00) | torchMoji fixes and vocabulary, gradient-ratio and scale checks, dev-vs-test and per-seed caveats, per-class and interaction results, probe, inference ablation, possible explanations |
| `sections/results.tex` (Yuxin) | Experimental Results: Extensions and Error analysis, after the published baseline | Table: baseline and all extensions; one paragraph per extension; Table: choosing N on dev; error analysis of C (three error types with shares, history-induced errors, examples). About 500 words of text |
| `sections/appendix_results.tex` (Yuxin) | Appendix, after `\appendix` | Per-class table and the per-class rule (applied retrospectively to C − B), continuation vs shift table, the two "Hey!" dialogues, D-only wins and losses |
| `references.bib` | Bibliography | References used by the full report and section preview. |
| `preview.tex` | – | Builds these sections alone in a two-column layout: `latexmk -pdf preview.tex` |

## For the person assembling the report

- **Section labels used here:** `sec:design`, `sec:data`, `sec:metric`, `sec:simple-baseline` and `sec:published-baseline`, plus the tables `tab:data-size`, `tab:data-example`, `tab:simple-baseline` and `tab:published-baseline`. `ext_deepmoji.tex` defines `sec:ext-deepmoji`, `eq:deepmoji` and `tab:deepmoji-contrasts` and refers to `app:deepmoji`, which `appendix_deepmoji.tex` defines; and uses `eq:baseline` and `sec:published-baseline` from `published_baseline.tex`. `results.tex` defines `sec:results-main`, `sec:error-analysis`, `tab:six-conditions` and `tab:n-search`, and refers to `sec:ext-history`, `sec:ext-deepmoji` and `app:results`; `appendix_results.tex` defines `app:results`, `tab:per-class` and `tab:continuation`.
- **Labels the main report must define:**
  - `sec:extensions`: the extensions section;
  - (`sec:ext-history` and `sec:ext-deepmoji` are defined by `ext_history.tex` and `ext_deepmoji.tex`; both are included in the model implementation appendix.)
- **Dialogue history:** `ext_history.tex` defines `sec:ext-history` and `eq:history`; it is included with the other model details. It uses `tab:data-example` and `eq:baseline` from the sections above, and `tab:n-search` from Yuxin's `sections/results.tex`.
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
| Six-condition table, all contrasts and CIs, per-class F1 and deltas, fixed/broken and noise floors, continuation vs shift (results.tex, appendix_results.tex) | `output/m4-analysis/analysis.md` and `analysis_dev.md` |
| First-turn control (+1.5 dev / +0.1 test), the 26 "Hey!" turns (vote: C 4 labels, 58% → 50%; recomputed from the test predictions), test:160:8 and test:199:15 (appendix_results.tex) | `output/roberta-base-ctx5/analysis/analysis.md` and `analysis_dev.md` |
| Error analysis: share of non-neutral errors predicted neutral (44.2–47.3%), neutral prediction share (50.4–52.0%), sadness confusions, 59 of 208 sad turns called neutral by all six (most frequent label over seeds, seed 13 breaks ties; 56 if ≥2 seeds must agree), D-only wins 32 / losses 53 (25 / 39 if D, B and R each need ≥2 seeds to agree) (results.tex, appendix_results.tex) | recomputed from `output/*/seed{13,42,2026}/test.jsonl` and `data/processed/test.jsonl`, 2026-12-12 |
| N search (61.62 / 61.91 / 62.17 seed 13; 61.55 / 61.75 seed 42) (results.tex) | `output/roberta-base-ctx{1,3,5}/seed*/run.json` |
| Error types of C (33 / 41 / 26%, error rate 35.4%), neutral→anger 53 vs 34 and anger→surprise 51 per seed, previous-emotion copies 12.3% vs 9.4% (mean over seeds), example test:259:14 (results.tex) | recomputed from `output/roberta-base{,-ctx5}/seed{13,42,2026}/test.jsonl` and `data/processed/test.jsonl`, 2026-12-12 |
| Per-class B F1 over seeds 13/42/2026 in the appendix table (79.2 / 56.5 / 19.4 / 35.3 / 61.0 / 24.4 / 47.0) | recomputed from `output/roberta-base/seed{13,42,2026}/test.jsonl`; table (3) of `analysis.md` averages all five B seeds instead |
