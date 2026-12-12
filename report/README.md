# Final report: Sihan's sections (draft)

LaTeX for the parts of the final report assigned to Sihan in the M4 split. They are written to be `\input` into the main ACL report.

| File | Report section | Content |
|---|---|---|
| `sections/experimental_design.tex` | Experimental Design | Data (Table: split sizes and label distribution; Table: an example dialogue), evaluation metric (equation, citations), simple baseline (Table: scores) |
| `sections/published_baseline.tex` | Experimental Results, first subsection | RoBERTa-base reproduction of EmoBERTa without context: model equation, training settings, Table: per-seed and mean scores, comparison with the published 63.46 |
| `sections/results.tex` (Yuxin) | Experimental Results: Extensions and Error analysis, after the published baseline | Table: baseline and all extensions; one paragraph per extension; Table: choosing N on dev; error analysis of C (three error types with shares, history-induced errors, examples). About 500 words of text |
| `sections/appendix_results.tex` (Yuxin) | Appendix, after `\appendix` | Per-class table and the pre-registered per-class rule, continuation vs shift table, the two "Hey!" dialogues, D-only wins and losses |
| `references.bib` | Bibliography | The 7 entries these sections cite. Merge them into the main `.bib`. |
| `preview.tex` | – | Builds these sections alone in a two-column layout: `latexmk -pdf preview.tex` |

## For the person assembling the report

- **Section labels used here:** `sec:results-main`, `sec:error-analysis`, tables `tab:six-conditions`, `tab:n-search` (results.tex); `app:results`, `tab:per-class`, `tab:continuation` (appendix_results.tex); `sec:design`, `sec:data`, `sec:metric`, `sec:simple-baseline` and `sec:published-baseline`, plus the tables `tab:data-size`, `tab:data-example`, `tab:simple-baseline` and `tab:published-baseline`.
- **Labels the main report must define:**
  - `sec:extensions`: the extensions section;
  - `sec:ext-history`: the dialogue-history subsection;
  - `sec:ext-deepmoji`: the DeepMoji subsection.
- **Packages:** `amsmath`, `amssymb` and `booktabs`. The ACL template already loads natbib (`\citet`, `\citep`).
- **Length:** about 1,600 words for both sections together, counting the 4 tables. The course suggests 300–500 words for Experimental Design, so the data paragraph on overlap and the scorer details are the first candidates to cut. Tables 1 and 2 can be merged or moved to an appendix if space is tight.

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
| EmoBERTa 63.46 (RoBERTa-large, no context, 5 seeds) | Kim and Vossen (2021), Table 2, as checked in `experiment_plan.md` |
| Six-condition table, all contrasts and CIs, per-class F1 and deltas, fixed/broken and noise floors, continuation vs shift (results.tex, appendix_results.tex) | `output/m4-analysis/analysis.md` and `analysis_dev.md` |
| First-turn control (+1.5 dev / +0.1 test), the 26 "Hey!" turns, test:160:8 and test:199:15 (appendix_results.tex) | `output/roberta-base-ctx5/analysis/analysis.md` and `analysis_dev.md` |
| Error analysis: share of non-neutral errors predicted neutral (44.2–47.3%), neutral prediction share (50.4–52.0%), sadness confusions, 59 of 208 sad turns called neutral by all six, D-only wins 32 / losses 53 (results.tex, appendix_results.tex) | recomputed from `output/*/seed{13,42,2026}/test.jsonl` and `data/processed/test.jsonl`, 2026-12-12 |
| N search (61.62 / 61.91 / 62.17 seed 13; 61.55 / 61.75 seed 42) (results.tex) | `output/roberta-base-ctx{1,3,5}/seed*/run.json` |
| Error types of C (33 / 41 / 26%, error rate 35.4%), neutral→anger 53 vs 34 and anger→surprise 51 per seed, previous-emotion copies 12.3% vs 9.4% (mean over seeds), example test:259:14 (results.tex) | recomputed from `output/roberta-base{,-ctx5}/seed{13,42,2026}/test.jsonl` and `data/processed/test.jsonl`, 2026-12-12 |
| Per-class B F1 over seeds 13/42/2026 in the appendix table (79.2 / 56.5 / 19.4 / 35.3 / 61.0 / 24.4 / 47.0) | recomputed from `output/roberta-base/seed{13,42,2026}/test.jsonl`; table (3) of `analysis.md` averages all five B seeds instead |
