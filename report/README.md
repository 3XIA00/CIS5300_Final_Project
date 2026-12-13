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
| `main.tex` | Full report | ACL preamble, abstract, published baseline summary, section order and acknowledgments |
| `sections/introduction.tex`, `sections/related_work.tex`, `sections/conclusion.tex` | Introduction, related work and conclusions | Task and examples, prior work, and interpretation |
| `sections/experimental_design.tex` | Experimental Design | Data (Table: split sizes and label distribution; Table: an example dialogue), evaluation metric (equation, citations), simple baseline (Table: scores) |
| `sections/published_baseline.tex` | Appendix, published baseline | RoBERTa-base reproduction of EmoBERTa without context: model equation, training settings, Table: per-seed and mean scores, comparison with the published 63.46 |
| `sections/ext_history.tex` | Appendix, dialogue history | Motivation, input format (equation and a real example), which turns are used, length limit and cost, choosing N, differences from EmoBERTa. Method only: the scores are in the Results section |
| `sections/ext_deepmoji.tex` | Appendix, DeepMoji extension (3XIA00) | Features, fusion equation, random-weight control, settings fixed on dev, Table: DeepMoji contrasts, H1/H2 reading with caveats, what the features add (probe, ablation) |
| `sections/appendix_deepmoji.tex` | Appendix, DeepMoji details (3XIA00) | torchMoji fixes and vocabulary, gradient-ratio and scale checks, dev-vs-test and per-seed caveats, per-class and interaction results, probe, inference ablation, possible explanations |
| `sections/results.tex` | Extensions and error analysis | Methods and outcomes for both extensions, six-condition table, history length selection, and errors of the dev-selected model C |
| `sections/appendix_results.tex` (Yuxin) | Appendix, after `\appendix` | First-turn control, error patterns for C and CR, per-class rule applied retrospectively to C − B, continuation vs shift, the two "Hey!" dialogues, D-only wins and losses |
| `references.bib` | Bibliography | References used by the full report and section preview. |
| `preview.tex` | – | Builds these sections alone in a two-column layout: `latexmk -pdf preview.tex` |

## Reading the comparisons

The main table pairs seeds 13, 42 and 2026. Its means and sample standard deviations use the per-seed F1 scores saved to two decimals in `run.json`. The five-seed comparison with published EmoBERTa also includes 27182 and 31415. We compute paired differences from the predictions at full precision, so a difference can vary slightly from the subtraction of the displayed means.

Development weighted F1 selected the history window and each checkpoint. We use C for the main error analysis because it led on dev. Appendix C also describes CR, the highest observed test score. Test rankings did not drive model selection.

## Where every number comes from

The table links the reported results to the saved runs, predictions and original publications.

| Numbers | Source |
|---|---|
| Split sizes, words, speakers, label percentages, 76 dialogues with id gaps, example dialogue `train:45` | `data/processed/*.jsonl` |
| Majority baseline scores | `output/simple-baseline/` scored with `code/score.py` (same as `docs/simple-baseline.md`) |
| Per-seed B scores, means and sds (3 and 5 seeds) | `output/roberta-base/seed*/run.json` (`code/score.py` results) |
| Per-class F1 ranges over the 5 seeds (fear 3.6–21.4, disgust 12.2–26.4, neutral 78.6–80.1) | recomputed from `output/roberta-base/seed*/test.jsonl` |
| Longest training input, 94 tokens | `roberta-base` tokenizer on train, `Speaker: text` |
| Overlap sensitivity, at most 0.12 points for the six neural conditions and 0.18 for majority weighted F1 | `output/m4-analysis/analysis.md`, table (1), and `docs/simple-baseline.md` |
| DeepMoji contrasts, CIs, per-class D − R, fixed/broken vs noise floor | `output/m4-analysis/analysis.md` (test) and `analysis_dev.md` (dev), tables (2)–(4) |
| M4 ablation (0.17–1.06 drop, 5.6–7.8% changed, ratio 0.33–0.41; D vs CD means 0.58 / 0.59) | `output/ablation/*.json`, table (6) of `analysis.md` |
| Gradient ratio 1.96–2.11, clipping about 0.5% | `classifier_grad_norm` and `aux_features.clipped_pct` in the M4 `run.json` files |
| LayerNorm and ×0.5 checks, probe 48.29 / 45.75 dev and 48.43 / 51.01 test | `output/m3-checks/` (scored with `code/score.py`), `docs/deepmoji.md` |
| Unknown-token rates 1.49% / 0.73% | `docs/deepmoji.md`, "Unknown words" |
| MELD seven-class DialogueRNN, text 57.03 and text plus audio 60.25 | [Poria et al. (2019), Table 11](https://aclanthology.org/P19-1050.pdf#page=8) |
| DeepMoji transfer to eight benchmarks | [Felbo et al. (2017)](https://aclanthology.org/D17-1169/) |
| CoM 64.90 and CoMPM 66.52, gap of 2.66 to CR | [Lee and Lee (2022), Table 2](https://aclanthology.org/2022.naacl-main.416.pdf#page=6) |
| PERC 70.25, gap of 6.39 to CR | [Abdur Rakib et al. (2026), Table 1](https://aclanthology.org/2026.findings-eacl.172.pdf#page=8) |
| EmoBERTa 63.46 (RoBERTa-large, no context, 5 seeds) | Kim and Vossen (2021), Table 2, as checked in `docs/experiment_plan.md` |
| History with N = 5: 89% of test utterances have some (2,330 of 2,610), 52% have all five turns (1,360) | `previous_turns` in `code/strong_baseline/data.py` on `data/processed/test.jsonl`, 2026-12-12 |
| Longest input with N = 5 (211 tokens), no turn dropped | `token_lengths` in `output/roberta-base-ctx5/seed*/run.json` |
| Cost on a T4: C 371–472 s and 3.0 GB, B 235 s and 2.4 GB | `train_seconds` and `peak_gpu_memory_mb` in `output/roberta-base-ctx5/seed*/run.json` and `output/roberta-base/seed{31415,27182}/run.json` (the T4 runs of B) |
| EmoBERTa 64.55 (past turns only) and 65.61 (past and future), its input format | Kim and Vossen (2021), Table 2, Section 3.2 and Algorithm 1, checked 2026-12-12 |
| Six-condition table, all contrasts and CIs, per-class F1 and deltas, fixed/broken and noise floors, continuation vs shift (results.tex, appendix_results.tex) | `output/m4-analysis/analysis.md` and `analysis_dev.md` |
| First-turn control (+1.5 dev / +0.1 test), the 26 "Hey!" turns (vote: C 4 labels, 58% → 50%), test:160:8 and test:199:15 | `output/roberta-base-ctx5/analysis/analysis.md` and `analysis_dev.md` |
| Table 1 and the opening example | Filter `data/processed/test.jsonl` for exact text `Hey!` (26 rows). Among the seven for Joey, the gold labels are joy (4), anger, neutral and surprise (1 each). Read the preceding turns for `test:131:1`, `test:160:8` and `test:199:15`. All five B runs predict joy throughout. |
| Votes and per-run accuracy for "Hey!" and the two DeepMoji examples | Join by ID with `output/*/seed{13,42,2026}/test.jsonl` for B, C, D and R. B gets 15/26 on every run. C gets 15, 15 and 12 right, or 13 by vote. Use the most frequent label with seed 13 breaking three-way ties, including R on `test:254:11`. Also check `test:160:11`. |
| Error analysis: share of non-neutral errors predicted neutral (44.2–47.3%), neutral prediction share (50.4–52.0%), sadness confusions, 59 of 208 sad turns called neutral by all six (most frequent label over seeds, seed 13 breaks ties; 56 if ≥2 seeds must agree), D-only wins 32 / losses 53 (25 / 39 if D, B and R each need ≥2 seeds to agree) (results.tex, appendix_results.tex) | recomputed from `output/*/seed{13,42,2026}/test.jsonl` and `data/processed/test.jsonl`, 2026-12-12 |
| N search (61.62 / 61.91 / 62.17 seed 13; 61.55 / 61.75 seed 42) (results.tex) | `output/roberta-base-ctx{1,3,5}/seed*/run.json` |
| Error types of C (33 / 41 / 26%, error rate 35.4%), neutral→anger 53 vs 34 and anger→surprise 51 per seed, previous-emotion copies 12.3% vs 9.4% (mean over seeds), example test:259:14 (results.tex) | recomputed from `output/roberta-base{,-ctx5}/seed{13,42,2026}/test.jsonl` and `data/processed/test.jsonl`, 2026-12-12 |
| CR error rate 35.2%, error shares 35.3 / 39.3 / 25.4%, previous-emotion matches 12.3%, example test:259:14 | Compare `output/roberta-base-ctx5+random/seed{13,42,2026}/test.jsonl` to `data/processed/test.jsonl` by ID. Average rates across seeds. The match denominator includes all wrong predictions of a non-neutral class, including first turns. |
| Per-class B F1 over seeds 13/42/2026 in the appendix table (79.2 / 56.5 / 19.4 / 35.3 / 61.0 / 24.4 / 47.0) | recomputed from `output/roberta-base/seed{13,42,2026}/test.jsonl`; table (3) of `analysis.md` averages all five B seeds instead |
