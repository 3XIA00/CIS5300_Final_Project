"""Milestone 4: compare all six conditions (B, C, D, R, CD, CR) from saved predictions.

No training and no GPU. It answers Ethan's three questions for the final report:

  1. When does dialogue history help?             C - B, CD - D, continuation vs shift within each class
  2. Is pretrained DeepMoji better than random?  D - R and CD - CR (not only D - B)
  3. Do the two extensions help different emotions, and do they overlap?
                                                 per-class deltas, and the interaction (CD - C) - (D - B)

Sections of the report:
  (1) results table: dev / test / test without the 11 overlap ids, mean +- sample sd (from run.json)
  (2) paired contrasts: per-seed differences, seeds won, and a paired bootstrap 95% CI that resamples
      whole test dialogues (both systems and every seed always use the same resampled dialogues)
  (3) per-class F1 for the six conditions, and per-class deltas for each contrast with seed consistency
  (4) fixed / broken by gold class for D vs B and D vs R, against a B-vs-B noise floor
  (5) continuation vs shift inside each gold class (C vs B, CD vs D): separates "history carries the
      previous emotion forward" from "C just predicts anger more often" (planned in Milestone 3)
  (6) inference ablation summary (deepmoji.ablate JSON files in output/ablation/, if present)
  (7) examples where pretrained DeepMoji (D) is right and both B and R are wrong

Usage (from the project root, with PYTHONPATH=code; see code/README.md):
    python -m strong_baseline.analyze_conditions --context-n 5
    python -m strong_baseline.analyze_conditions --context-n 5 --split dev
Writes output/m4-analysis/analysis.md (analysis_dev.md for dev). Post-hoc analysis on test: no
choice (N, settings, checkpoints) is made from it.
"""
import argparse
import itertools
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from strong_baseline.analyze_context import LABELS, RARE, f1_from_arrays, read_jsonl, weighted_and_macro

ALL_SEEDS = [13, 42, 2026, 31415, 27182]
PLAN_SEEDS = [13, 42, 2026]
CONTRASTS = [  # (name, minuend, subtrahend, what it measures)
    ("C − B", "C", "B", "history, no features"),
    ("D − B", "D", "B", "adding pretrained DeepMoji, no history"),
    ("R − B", "R", "B", "adding random DeepMoji, no history"),
    ("D − R", "D", "R", "pretrained vs random DeepMoji, no history (key test)"),
    ("CD − C", "CD", "C", "adding pretrained DeepMoji, with history"),
    ("CR − C", "CR", "C", "adding random DeepMoji, with history"),
    ("CD − CR", "CD", "CR", "pretrained vs random DeepMoji, with history (key test)"),
    ("CD − D", "CD", "D", "history, with pretrained DeepMoji"),
]


def systems(n):
    return {"B": "roberta-base", "C": f"roberta-base-ctx{n}", "D": "roberta-base+deepmoji",
            "R": "roberta-base+random", "CD": f"roberta-base-ctx{n}+deepmoji", "CR": f"roberta-base-ctx{n}+random"}


def ms(values, digits=2):
    if not values:
        return "–"
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{statistics.mean(values):.{digits}f} ± {statistics.stdev(values):.{digits}f}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--context-n", type=int, default=5, help="N used by C, CR and CD (locked at 5 in M3)")
    p.add_argument("--split", default="test", choices=["test", "dev"])
    p.add_argument("--bootstrap", type=int, default=2000, help="resamples (0 to skip)")
    p.add_argument("--root", default=".", help="project root (output/ and data/ are read from here)")
    args = p.parse_args(argv)
    root = Path(args.root)
    split = args.split
    out_dir = root / "output" / "m4-analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    SYS = systems(args.context_n)

    def run_json(cond, seed):
        path = root / "output" / SYS[cond] / f"seed{seed}" / "run.json"
        if not path.exists():
            return None
        run = json.loads(path.read_text(encoding="utf-8"))
        return None if run.get("limit") else run

    def preds(cond, seed):
        path = root / "output" / SYS[cond] / f"seed{seed}" / f"{split}.jsonl"
        if not path.exists() or run_json(cond, seed) is None:
            return None
        return {r["id"]: r["label"] for r in read_jsonl(path)}

    gold = {r["id"]: r for r in read_jsonl(root / "data" / "processed" / f"{split}.jsonl")}
    ids = sorted(gold)
    lab_idx = {lab: k for k, lab in enumerate(LABELS)}
    g = np.array([lab_idx[gold[i]["label"]] for i in ids])
    P = {c: {s: preds(c, s) for s in ALL_SEEDS} for c in SYS}
    P = {c: {s: v for s, v in d.items() if v} for c, d in P.items()}
    A = {c: {s: np.array([lab_idx[v[i]] for i in ids]) for s, v in d.items()} for c, d in P.items()}
    present = [c for c in SYS if P[c]]
    print("seeds found:", {c: sorted(P[c]) for c in SYS})

    report = []

    def emit(text=""):
        print(text)
        report.append(text)

    emit(f"# Milestone 4: six conditions on {split} (N = {args.context_n})\n")
    emit("Systems: " + ", ".join(f"{c} = `{SYS[c]}`" for c in SYS) + ".\n")
    emit("Seeds found: " + ", ".join(f"{c} {sorted(P[c]) or 'none'}" for c in SYS) + ".\n")
    if split == "test":
        emit("Post-hoc analysis on test; dev chose N, the settings and every checkpoint. Nothing here is used to "
             "choose anything.\n")
    else:
        emit("Dev chose N and every run's checkpoint, so dev scores are optimistic. Use this file only to check "
             "which test effects also hold on dev.\n")

    # ---------- (1) results table ----------
    emit("## (1) Results, mean ± sample sd over seeds (from run.json)\n")
    cols = [("dev", "weighted_f1"), ("dev", "macro_f1"), ("test", "weighted_f1"), ("test", "macro_f1"),
            ("test_excluding_suspected_overlap", "weighted_f1"), ("test_excluding_suspected_overlap", "macro_f1")]
    emit("| condition | history | DeepMoji | seeds | dev W-F1 | dev M-F1 | test W-F1 | test M-F1 | "
         "test excl. overlap W-F1 | test excl. overlap M-F1 | best epochs |")
    emit("|---|---|---|---|---|---|---|---|---|---|---|")
    desc = {"B": ("–", "–"), "C": (f"N={args.context_n}", "–"), "D": ("–", "pretrained"), "R": ("–", "random"),
            "CD": (f"N={args.context_n}", "pretrained"), "CR": (f"N={args.context_n}", "random")}
    def table_row(label, c, seeds):
        runs = {s: run_json(c, s) for s in seeds}
        runs = {s: r for s, r in runs.items() if r}
        cells = [ms([r["results"][sp][m] for r in runs.values() if sp in r["results"]]) for sp, m in cols]
        epochs = ", ".join(str(r["best_epoch"]) for r in runs.values())
        emit(f"| {label} | {desc[c][0]} | {desc[c][1]} | {sorted(runs) or '–'} | " + " | ".join(cells) + f" | {epochs} |")

    for c in SYS:
        table_row(c, c, PLAN_SEEDS)
    if any(run_json("B", s) for s in ALL_SEEDS if s not in PLAN_SEEDS):
        table_row("B, all five M2 seeds (footnote only)", "B", ALL_SEEDS)
    emit(f"\nThe main rows use the matched plan seeds {PLAN_SEEDS} for every condition, as in the M3 report "
         "(B test W-F1 63.61 ± 0.35). B's five-seed row is for a footnote only. Contrasts below pair the seeds both "
         "systems have (currently the three plan seeds); the B-vs-B noise floor uses all B seeds.\n")

    # ---------- (2) paired contrasts ----------
    by_dialogue = defaultdict(list)
    for k, i in enumerate(ids):
        by_dialogue[gold[i]["dialogue_id"]].append(k)
    groups = [np.array(v) for v in by_dialogue.values()]
    rng = np.random.default_rng(0)
    resamples = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
                 for _ in range(args.bootstrap)]

    def paired(x, y):
        return sorted(set(A[x]) & set(A[y]))

    def boot(diff_fn, seeds):
        """diff_fn(idx, seed) -> (dW, dM); returns observed (dW, dM), and per-metric CI and P(diff <= 0)."""
        obs = np.mean([diff_fn(None, s) for s in seeds], axis=0)
        if not resamples:
            return obs, None
        d = np.array([np.mean([diff_fn(idx, s) for s in seeds], axis=0) for idx in resamples])
        return obs, [(np.percentile(d[:, m], [2.5, 97.5]), (d[:, m] <= 0).mean()) for m in (0, 1)]

    def wm(cond, seed, idx):
        a = A[cond][seed]
        return np.array(weighted_and_macro(g, a) if idx is None else weighted_and_macro(g[idx], a[idx]))

    emit(f"## (2) Paired contrasts on {split}\n")
    emit(f"Per-seed differences use the same seed for both systems (same RoBERTa initialisation and data order). "
         f"The CI comes from {args.bootstrap} paired bootstrap resamples of the {len(groups)} {split} dialogues "
         f"(whole dialogues, same resample for both systems and all seeds, mean difference over seeds). "
         f"With 3 seeds, winning all 3 happens by chance with probability 1/8.\n")
    emit("| contrast | measures | seeds | W-F1 per seed | W-F1 mean | W-F1 95% CI | P(≤0) | "
         "M-F1 per seed | M-F1 mean | M-F1 95% CI | P(≤0) |")
    emit("|---|---|---|---|---|---|---|---|---|---|---|")
    contrast_rows = {}
    for name, x, y, what in CONTRASTS:
        seeds = paired(x, y)
        if not seeds:
            emit(f"| {name} | {what} | – | not run yet | | | | | | | |")
            continue
        per = {s: wm(x, s, None) - wm(y, s, None) for s in seeds}
        obs, ci = boot(lambda idx, s: wm(x, s, idx) - wm(y, s, idx), seeds)
        contrast_rows[name] = (seeds, per, obs, ci)
        cells = []
        for m in (0, 1):
            wins = sum(per[s][m] > 0 for s in seeds)
            cells.append(" / ".join(f"{per[s][m]:+.2f}" for s in seeds) + f" ({wins}/{len(seeds)} > 0)")
            cells.append(f"{obs[m]:+.2f}")
            if ci:
                (lo, hi), p0 = ci[m]
                cells += [f"[{lo:+.2f}, {hi:+.2f}]", f"{p0:.3f}"]
            else:
                cells += ["–", "–"]
        emit(f"| {name} | {what} | {seeds} | " + " | ".join(cells) + " |")

    seeds_i = sorted(set(A["CD"]) & set(A["C"]) & set(A["D"]) & set(A["B"]))
    if seeds_i:
        def inter(idx, s):
            return (wm("CD", s, idx) - wm("C", s, idx)) - (wm("D", s, idx) - wm("B", s, idx))
        obs, ci = boot(inter, seeds_i)
        emit(f"\n**Interaction: (CD − C) − (D − B)**, seeds {seeds_i}. Near 0: DeepMoji adds the same with and "
             f"without history (the extensions add up). Negative: DeepMoji helps less once history is there "
             f"(they overlap). Positive: they complement each other.\n")
        emit("| metric | observed | 95% CI | P(≤0) |")
        emit("|---|---|---|---|")
        for m, name in ((0, "weighted F1"), (1, "macro F1")):
            ci_txt = f"[{ci[m][0][0]:+.2f}, {ci[m][0][1]:+.2f}] | {ci[m][1]:.3f}" if ci else "– | –"
            emit(f"| {name} | {obs[m]:+.2f} | {ci_txt} |")
    emit("\nRead a CI that spans 0 as \"no detectable difference at this sample size\", not as \"no effect\". "
         "D − R (and CD − CR) is the test of DeepMoji's pretraining. Even if D > R, the gain is not necessarily "
         "from emoji supervision: pretraining on tweets also taught DeepMoji other lexical knowledge.\n")

    # ---------- (3) per-class F1 ----------
    support = Counter(gold[i]["label"] for i in ids)
    F = {c: {s: f1_from_arrays(g, a)[0] for s, a in A[c].items()} for c in present}
    emit(f"## (3) Per-class {split} F1, mean ± sd over seeds\n")
    emit("| class | support | " + " | ".join(present) + " |")
    emit("|---|---|" + "---|" * len(present))
    for k, lab in enumerate(LABELS):
        mark = " (rare)" if lab in RARE else ""
        emit(f"| {lab}{mark} | {support[lab]} | " + " | ".join(ms([F[c][s][k] for s in F[c]], 1) for c in present) + " |")
    emit("")
    emit("**Per-class change for each contrast** (mean over paired seeds; in brackets, seeds where it is > 0). "
         "This answers \"do the two extensions help different emotions?\": compare the C − B column with D − R.\n")
    names = [n for n, *_ in CONTRASTS if n in contrast_rows]
    emit("| class | " + " | ".join(names) + " |")
    emit("|---|" + "---|" * len(names))
    for k, lab in enumerate(LABELS + ["macro F1"]):
        cells = []
        for name, x, y, _ in CONTRASTS:
            if name not in contrast_rows:
                continue
            seeds = contrast_rows[name][0]
            d = [(F[x][s][k] - F[y][s][k]) if k < len(LABELS) else (F[x][s].mean() - F[y][s].mean()) for s in seeds]
            cells.append(f"{statistics.mean(d):+.1f} ({sum(v > 0 for v in d)}/{len(d)})")
        emit(f"| {lab} | " + " | ".join(cells) + " |")
    emit("\nA macro-F1 change only counts if it has the same sign on (almost) every seed and comes from classes "
         "with enough support; fear (50 test utterances) and disgust (68) move by several points between seeds.\n")

    # ---------- (4) fixed / broken by gold class ----------
    def fixed_broken(mask, before, after):
        ok_b, ok_a = before == g, after == g
        return int((mask & ~ok_b & ok_a).sum()), int((mask & ok_b & ~ok_a).sum())

    b_pairs = list(itertools.combinations(sorted(A["B"]), 2))
    emit(f"## (4) Which predictions change: fixed / broken by gold class ({split})\n")
    emit("fixed = before wrong, after right; net = fixed − broken, averaged over paired seeds. The noise floor is "
         f"|net| between two B runs that differ only in seed (mean [max] over {len(b_pairs)} pairs); a net inside "
         "it says nothing.\n")
    pairs_fb = [(n, x, y) for n, x, y, _ in CONTRASTS if n in ("D − B", "D − R", "CD − C", "CD − CR")
                and n in contrast_rows]
    if pairs_fb:
        emit("| gold class | n | " + " | ".join(f"{n}: fixed / broken / net" for n, _, _ in pairs_fb)
             + " | noise floor |")
        emit("|---|---|" + "---|" * len(pairs_fb) + "---|")
        masks = [("all", np.ones_like(g, dtype=bool))] + [(lab, g == k) for k, lab in enumerate(LABELS)]
        for lab, mask in masks:
            cells = []
            for name, x, y in pairs_fb:
                fb = [fixed_broken(mask, A[y][s], A[x][s]) for s in contrast_rows[name][0]]
                f_, b_ = statistics.mean(v[0] for v in fb), statistics.mean(v[1] for v in fb)
                cells.append(f"{f_:.1f} / {b_:.1f} / {f_ - b_:+.1f}")
            noise = [abs(f_ - b_) for f_, b_ in (fixed_broken(mask, A["B"][s1], A["B"][s2]) for s1, s2 in b_pairs)]
            noise_txt = f"{statistics.mean(noise):.1f} [{max(noise)}]" if noise else "–"
            emit(f"| {lab} | {int(mask.sum())} | " + " | ".join(cells) + f" | {noise_txt} |")
        emit("")

    # ---------- (5) continuation vs shift within each gold class ----------
    dialog = defaultdict(list)
    for r in gold.values():
        dialog[r["dialogue_id"]].append(r)
    prev = {}
    for turns in dialog.values():
        turns.sort(key=lambda r: r["utterance_id"])
        for k, r in enumerate(turns):
            prev[r["id"]] = turns[k - 1]["label"] if k > 0 else None
    cont = np.array([prev[i] not in (None, "neutral") and prev[i] == gold[i]["label"] for i in ids])
    shift = np.array([prev[i] not in (None, "neutral") and prev[i] != gold[i]["label"] for i in ids])
    emit(f"## (5) Continuation vs shift inside each gold class ({split})\n")
    emit("Continuation: the previous turn is non-neutral with the same gold emotion; shift: non-neutral with a "
         "different one (gold labels used for grouping only; the models never see them). Comparing within one "
         "gold class removes the effect of C simply predicting some classes more often. Cells: accuracy change "
         "in points (seeds > 0) [n].\n")
    hist_pairs = [(n, x, y) for n, x, y in (("C − B", "C", "B"), ("CD − D", "CD", "D")) if n in contrast_rows]
    if hist_pairs:
        emit("| gold class | " + " | ".join(f"{n} continuation | {n} shift" for n, _, _ in hist_pairs) + " |")
        emit("|---|" + "---|---|" * len(hist_pairs))
        for k, lab in enumerate(["all non-neutral gold"] + LABELS[1:]):
            cls = (g != 0) if k == 0 else (g == lab_idx[lab])
            cells = []
            for name, x, y in hist_pairs:
                for sub in (cont, shift):
                    mask = cls & sub
                    n = int(mask.sum())
                    if n == 0:
                        cells.append("– [0]")
                        continue
                    d = [100 * ((A[x][s][mask] == g[mask]).mean() - (A[y][s][mask] == g[mask]).mean())
                         for s in contrast_rows[name][0]]
                    cells.append(f"{statistics.mean(d):+.1f} ({sum(v > 0 for v in d)}/{len(d)}) [{n}]")
            emit(f"| {lab} | " + " | ".join(cells) + " |")
        emit("\nIf history carries the previous emotion forward, continuation should be positive and shift "
             "negative within most classes, not only for anger. Small cells (n < 30) are not interpretable.\n")

    # ---------- (6) ablation ----------
    abl_files = sorted((root / "output" / "ablation").glob("*.json"))
    if abl_files:
        emit("## (6) Inference ablation (dev, from deepmoji.ablate)\n")
        emit("One part of the classifier input is replaced by its train mean. If CD loses less than D when "
             "DeepMoji is removed, history makes DeepMoji partly redundant.\n")
        emit("| checkpoint | full W / M | without `<s>` W / M | without DeepMoji W / M | changed % without DeepMoji "
             "| DeepMoji ÷ `<s>` logit contribution |")
        emit("|---|---|---|---|---|---|")
        for f in abl_files:
            for r in json.loads(f.read_text(encoding="utf-8")):
                name = "/".join(Path(r["checkpoint"]).parts[-2:])
                emit(f"| {name} | {r['dev_full']['weighted_f1']} / {r['dev_full']['macro_f1']} | "
                     f"{r['dev_without_s']['weighted_f1']} / {r['dev_without_s']['macro_f1']} | "
                     f"{r['dev_without_deepmoji']['weighted_f1']} / {r['dev_without_deepmoji']['macro_f1']} | "
                     f"{r['predictions_changed_pct']['without_deepmoji']} | "
                     f"{r['mean_logit_contribution']['deepmoji_over_s']} |")
        emit("")

    # ---------- (7) examples ----------
    seeds_ex = sorted(set(A["D"]) & set(A["B"]) & set(A["R"]))
    if seeds_ex:
        def vote(c, k):
            return Counter(int(A[c][s][k]) for s in seeds_ex).most_common(1)[0][0]
        emit(f"## (7) Examples: D right, B and R wrong (majority vote over seeds {seeds_ex}, {split})\n")
        rows = [k for k in range(len(ids)) if vote("D", k) == g[k] and vote("B", k) != g[k] and vote("R", k) != g[k]]
        emit(f"{len(rows)} utterances. Opposite direction (D wrong, B and R right): "
             f"{sum(vote('D', k) != g[k] and vote('B', k) == g[k] and vote('R', k) == g[k] for k in range(len(ids)))}. "
             "Up to 12 shown, rare classes first:\n")
        emit("| id | speaker: text | gold | B | R | D |")
        emit("|---|---|---|---|---|---|")
        rows.sort(key=lambda k: (LABELS[g[k]] not in RARE, LABELS[g[k]] == "neutral", ids[k]))
        for k in rows[:12]:
            r = gold[ids[k]]
            text = r["text"].replace("|", "/")[:80]
            emit(f"| {ids[k]} | {r['speaker']}: {text} | {r['label']} | {LABELS[vote('B', k)]} | "
                 f"{LABELS[vote('R', k)]} | {LABELS[vote('D', k)]} |")
        emit("")

    out_file = out_dir / ("analysis.md" if split == "test" else f"analysis_{split}.md")
    out_file.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nsaved to {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
