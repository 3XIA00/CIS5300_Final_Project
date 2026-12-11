# Final report: Sihan's sections (draft)

LaTeX for the parts of the final report assigned to Sihan in the M4 split. They are written to be `\input` into the main ACL report.

| File | Report section | Content |
|---|---|---|
| `sections/experimental_design.tex` | Experimental Design | Data (Table: split sizes and label distribution; Table: an example dialogue), evaluation metric (equation, citations), simple baseline (Table: scores) |
| `sections/published_baseline.tex` | Experimental Results, first subsection | RoBERTa-base reproduction of EmoBERTa without context: model equation, training settings, Table: per-seed and mean scores, comparison with the published 63.46 |
| `references.bib` | Bibliography | The 7 entries these sections cite. Merge them into the main `.bib`. |
| `preview.tex` | – | Builds these sections alone in a two-column layout: `latexmk -pdf preview.tex` |

## For the person assembling the report

- **Section labels used here:** `sec:design`, `sec:data`, `sec:metric`, `sec:simple-baseline` and `sec:published-baseline`, plus the tables `tab:data-size`, `tab:data-example`, `tab:simple-baseline` and `tab:published-baseline`.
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
