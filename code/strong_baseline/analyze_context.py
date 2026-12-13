"""Qualitative and per-class analysis of condition C against B (Milestone 3).

Uses only saved test predictions (no training, no GPU). This is a post-hoc
analysis on test: no choice (N, settings) is made from it. It covers the
questions from the 12/4 mentor meeting that apply to condition C:

  (a) per-class test F1 for every paired seed, on how many seeds C beats B,
      and a paired bootstrap 95% CI for C - B on weighted and macro F1
      (resampling dialogues; B and C always use the same resampled set)
      plus prediction share, precision and recall per class
  (b) when context helps: accuracy and fixed / broken counts by subset (first
      turn, utterance length, speaker change, whether the previous turn has the
      same gold emotion, each gold class), next to a noise floor: the same
      counts between two B runs that differ only in seed
  (c) identical texts with different gold labels (e.g. "Hey!")
  (d) concrete examples with their previous turns, incl. Joey's "Hey!"

Usage (from the project root, with PYTHONPATH=code; see code/README.md):
    python -m strong_baseline.analyze_context --context-n 5
    python -m strong_baseline.analyze_context --context-n 5 --split dev
Writes output/roberta-base-ctx<N>/analysis/analysis.md (analysis_dev.md for
dev). Dev chose N and the checkpoints, so it is only a check of which test
effects also hold there.
"""
import argparse
import itertools
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

LABELS = ["neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger"]
RARE = ["fear", "disgust", "sadness"]
ALL_SEEDS = [13, 42, 2026, 31415, 27182]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_preds(system, seed, split="test"):
    path = Path("output") / system / f"seed{seed}" / f"{split}.jsonl"
    return {r["id"]: r["label"] for r in read_jsonl(path)} if path.exists() else None


def f1_from_arrays(gold_idx, pred_idx, k=len(LABELS)):
    """Per-class F1 (0-100) from integer label arrays. A class with no gold and no prediction gets 0."""
    tp = np.bincount(gold_idx[gold_idx == pred_idx], minlength=k).astype(float)
    n_pred = np.bincount(pred_idx, minlength=k).astype(float)
    n_gold = np.bincount(gold_idx, minlength=k).astype(float)
    denom = n_pred + n_gold
    f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)
    return 100 * f1, n_gold


def weighted_and_macro(gold_idx, pred_idx):
    f1, n_gold = f1_from_arrays(gold_idx, pred_idx)
    return float((f1 * n_gold).sum() / n_gold.sum()), float(f1.mean())


def ms(values):
    return f"{statistics.mean(values):.1f} ± {statistics.stdev(values):.1f}" if len(values) > 1 else f"{values[0]:.1f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--context-n", type=int, required=True, help="N of condition C to analyse")
    parser.add_argument("--b-system", default="roberta-base", help="output/ folder of condition B")
    parser.add_argument("--bootstrap", type=int, default=2000, help="bootstrap resamples (0 to skip)")
    parser.add_argument("--split", default="test", choices=["test", "dev"],
                        help="test (default, analysis.md) or dev (analysis_dev.md, to compare with test)")
    args = parser.parse_args()
    split = args.split

    n_ctx = args.context_n
    c_sys = f"roberta-base-ctx{n_ctx}"
    out_dir = Path("output") / c_sys / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    gold = {r["id"]: r for r in read_jsonl(f"data/processed/{split}.jsonl")}
    all_ids = sorted(gold)
    seeds = [s for s in ALL_SEEDS if load_preds(c_sys, s, split) and load_preds(args.b_system, s, split)]
    if not seeds:
        raise SystemExit(f"no seed has both output/{args.b_system} and output/{c_sys} {split} predictions")
    B = {s: load_preds(args.b_system, s, split) for s in seeds}
    C = {s: load_preds(c_sys, s, split) for s in seeds}
    b_all = {s: load_preds(args.b_system, s, split) for s in ALL_SEEDS if load_preds(args.b_system, s, split)}
    print("paired seeds (both B and C):", seeds)

    lab_idx = {lab: k for k, lab in enumerate(LABELS)}
    g_arr = np.array([lab_idx[gold[i]["label"]] for i in all_ids])
    pos_of = {i: k for k, i in enumerate(all_ids)}

    def arr(preds):
        return np.array([lab_idx[preds[i]] for i in all_ids])

    b_arr = {s: arr(B[s]) for s in seeds}
    c_arr = {s: arr(C[s]) for s in seeds}

    report = []

    def emit(text=""):
        print(text)
        report.append(text)

    emit(f"# C (N={n_ctx}) vs B: post-hoc analysis on {split}\n")
    if split == "test":
        emit("Post-hoc analysis on test predictions; no choice (N or settings) was made from it. "
             f"Paired seeds: {seeds}.\n")
    else:
        emit("Dev was used to choose N and each run's checkpoint epoch, so dev numbers are optimistic for C. "
             f"Use this only to check which test effects also hold on dev. Paired seeds: {seeds}.\n")

    # --- (a) per-class F1 per seed, consistency, paired bootstrap ---
    emit(f"## (a) Per-class {split} F1 per seed: B vs C (N={n_ctx})\n")
    emit("| class | support | " + " | ".join(f"B s{s} | C s{s}" for s in seeds)
         + " | B mean ± sd | C mean ± sd | seeds with C > B |")
    emit("|---|---|" + "---|---|" * len(seeds) + "---|---|---|")
    fb = {s: f1_from_arrays(g_arr, b_arr[s])[0] for s in seeds}
    fc = {s: f1_from_arrays(g_arr, c_arr[s])[0] for s in seeds}
    support = Counter(gold[i]["label"] for i in all_ids)
    rows = [(lab, [fb[s][k] for s in seeds], [fc[s][k] for s in seeds], support[lab]) for k, lab in enumerate(LABELS)]
    rows.append(("macro F1", [fb[s].mean() for s in seeds], [fc[s].mean() for s in seeds], len(all_ids)))
    rows.append(("weighted F1", [weighted_and_macro(g_arr, b_arr[s])[0] for s in seeds],
                 [weighted_and_macro(g_arr, c_arr[s])[0] for s in seeds], len(all_ids)))
    for lab, vb, vc, n in rows:
        wins = sum(c > b for b, c in zip(vb, vc))
        mark = " **(rare)**" if lab in RARE else ""
        cells = " | ".join(f"{b:.1f} | {c:.1f}" for b, c in zip(vb, vc))
        emit(f"| {lab}{mark} | {n} | {cells} | {ms(vb)} | {ms(vc)} | {wins}/{len(seeds)} |")
    emit("\nSame seed = same RoBERTa initialisation and data order for B and C, so per-seed C − B is a paired "
         f"difference. With {len(seeds)} seeds, C > B on all of them happens by chance with probability "
         f"1/{2 ** len(seeds)}, so read this column together with the bootstrap below.\n")

    emit(f"Per class, mean over seeds: share of predictions, precision and recall (a lower recall with a higher "
         f"precision means C predicts the class less often, not that it is worse at it):\n")
    emit("| class | gold share | B pred share | C pred share | B precision | C precision | B recall | C recall | B F1 | C F1 |")
    emit("|---|---|---|---|---|---|---|---|---|---|")
    n_all = len(all_ids)
    for k, lab in enumerate(LABELS):
        def prf(p_arr):
            n_pred = int((p_arr == k).sum())
            tp = int(((p_arr == k) & (g_arr == k)).sum())
            return 100 * n_pred / n_all, (100 * tp / n_pred if n_pred else 0.0), 100 * tp / max(1, int((g_arr == k).sum()))
        pb = [prf(b_arr[s]) for s in seeds]
        pc = [prf(c_arr[s]) for s in seeds]
        mean = lambda xs, j: statistics.mean(x[j] for x in xs)
        emit(f"| {lab} | {100 * support[lab] / n_all:.1f} | {mean(pb, 0):.1f} | {mean(pc, 0):.1f} | {mean(pb, 1):.1f} | "
             f"{mean(pc, 1):.1f} | {mean(pb, 2):.1f} | {mean(pc, 2):.1f} | {statistics.mean(fb[s][k] for s in seeds):.1f} | "
             f"{statistics.mean(fc[s][k] for s in seeds):.1f} |")
    emit("")

    if args.bootstrap > 0:
        rng = np.random.default_rng(0)
        by_dialogue = defaultdict(list)
        for i in all_ids:
            by_dialogue[gold[i]["dialogue_id"]].append(pos_of[i])
        groups = [np.array(v) for v in by_dialogue.values()]
        diffs = {"weighted F1": [], "macro F1": []}
        for _ in range(args.bootstrap):
            pick = rng.integers(0, len(groups), len(groups))
            idx = np.concatenate([groups[p] for p in pick])
            dw, dm = [], []
            for s in seeds:
                bw, bm = weighted_and_macro(g_arr[idx], b_arr[s][idx])
                cw, cm = weighted_and_macro(g_arr[idx], c_arr[s][idx])
                dw.append(cw - bw)
                dm.append(cm - bm)
            diffs["weighted F1"].append(np.mean(dw))
            diffs["macro F1"].append(np.mean(dm))
        emit(f"Paired bootstrap of C − B (mean over the {len(seeds)} seeds), {args.bootstrap} resamples of "
             f"the {len(groups)} {split} dialogues; B and C always share the resampled set:\n")
        emit("| metric | C − B (observed) | 95% CI | share of resamples with C − B ≤ 0 |")
        emit("|---|---|---|---|")
        for metric, (_, vb, vc, _) in zip(("macro F1", "weighted F1"), rows[-2:]):
            d = np.array(diffs[metric])
            obs = statistics.mean(c - b for b, c in zip(vb, vc))
            lo, hi = np.percentile(d, [2.5, 97.5])
            emit(f"| {metric} | {obs:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {(d <= 0).mean():.3f} |")
        emit("")

    # --- (b) when does context help, against a B-vs-B noise floor ---
    emit(f"## (b) When does context help? ({split}, averaged over {len(seeds)} seeds)\n")
    dialog = defaultdict(list)
    for r in gold.values():
        dialog[r["dialogue_id"]].append(r)
    position, prev_same, prev_label = {}, {}, {}
    for turns in dialog.values():
        turns.sort(key=lambda r: r["utterance_id"])
        for k, r in enumerate(turns):
            position[r["id"]] = k
            prev_same[r["id"]] = k > 0 and turns[k - 1]["speaker"] == r["speaker"]
            prev_label[r["id"]] = turns[k - 1]["label"] if k > 0 else None

    def n_words(i):
        return len(gold[i]["text"].split())

    buckets = {
        "all": all_ids,
        "first turn of dialogue (same input in B and C)": [i for i in all_ids if position[i] == 0],
        "later turns (has context)": [i for i in all_ids if position[i] > 0],
        "short (1-3 words)": [i for i in all_ids if n_words(i) <= 3],
        "medium (4-10 words)": [i for i in all_ids if 4 <= n_words(i) <= 10],
        "long (>10 words)": [i for i in all_ids if n_words(i) > 10],
        "same speaker as previous turn": [i for i in all_ids if prev_same[i]],
        "speaker changed": [i for i in all_ids if position[i] > 0 and not prev_same[i]],
        "previous turn: same emotion as current": [i for i in all_ids if prev_label[i] == gold[i]["label"]],
        "previous turn: different emotion": [i for i in all_ids if prev_label[i] not in (None, gold[i]["label"])],
        "previous non-neutral, current same emotion": [
            i for i in all_ids if prev_label[i] not in (None, "neutral") and prev_label[i] == gold[i]["label"]],
        "previous non-neutral, current different emotion": [
            i for i in all_ids if prev_label[i] not in (None, "neutral") and prev_label[i] != gold[i]["label"]],
        "gold = non-neutral": [i for i in all_ids if gold[i]["label"] != "neutral"],
        **{f"gold = {lab}": [i for i in all_ids if gold[i]["label"] == lab] for lab in LABELS},
    }

    def fixed_broken(ids, before, after):
        fixed = sum(before[i] != gold[i]["label"] and after[i] == gold[i]["label"] for i in ids)
        broken = sum(before[i] == gold[i]["label"] and after[i] != gold[i]["label"] for i in ids)
        return fixed, broken

    def acc(ids, pred):
        return 100 * sum(pred[i] == gold[i]["label"] for i in ids) / len(ids)

    b_pairs = list(itertools.permutations(sorted(b_all), 2))
    emit("| subset | n | B acc | C acc | C − B acc | seeds with C > B | fixed (B✗→C✓) | broken (B✓→C✗) | net C vs B "
         f"| noise: net B vs B, mean abs [max abs] over {len(b_pairs)} seed pairs |")
    emit("|---|---|---|---|---|---|---|---|---|---|")
    for name, ids in buckets.items():
        if not ids:
            continue
        ab = [acc(ids, B[s]) for s in seeds]
        ac = [acc(ids, C[s]) for s in seeds]
        wins = sum(c > b for b, c in zip(ab, ac))
        fb_ = [fixed_broken(ids, B[s], C[s]) for s in seeds]
        fixed = statistics.mean(f for f, _ in fb_)
        broken = statistics.mean(b for _, b in fb_)
        noise = [abs(f - b) for f, b in (fixed_broken(ids, b_all[s1], b_all[s2]) for s1, s2 in b_pairs)]
        noise_txt = f"{statistics.mean(noise):.1f} [{max(noise)}]" if noise else "-"
        emit(f"| {name} | {len(ids)} | {statistics.mean(ab):.1f} | {statistics.mean(ac):.1f} | "
             f"{statistics.mean(ac) - statistics.mean(ab):+.1f} | {wins}/{len(seeds)} | {fixed:.1f} | {broken:.1f} | "
             f"{fixed - broken:+.1f} | {noise_txt} |")
    emit("\nacc in a 'gold = X' row is the recall of X. fixed / broken are counts per seed, averaged over seeds; "
         "net = fixed − broken. The noise column applies the same count to two B runs that differ only in seed "
         "(on test, about 400 of 2,610 predictions change between B seeds), so a net C − B is only meaningful when it "
         "is clearly larger than that floor. First turns get the same input in B and C: a difference there comes "
         "from C being a different trained model, not from the context itself. The 'previous turn' rows split by "
         "the gold emotion of the previous turn; the models never see gold labels, this grouping is for analysis only.\n")

    # --- (c) identical utterances with different gold labels ---
    emit(f"## (c) Identical utterances with different gold labels ({split})\n")

    def norm(t):
        return " ".join(t.lower().replace("’", "'").split())

    groups_txt = defaultdict(list)
    for i in all_ids:
        groups_txt[norm(gold[i]["text"])].append(i)
    amb = {t: ids for t, ids in groups_txt.items() if len(ids) >= 3 and len({gold[i]["label"] for i in ids}) >= 2}
    emit("| text | n | gold labels | distinct preds B (mean over seeds) | distinct preds C | B acc | C acc |")
    emit("|---|---|---|---|---|---|---|")
    for t, ids in sorted(amb.items(), key=lambda kv: -len(kv[1]))[:15]:
        golds = dict(Counter(gold[i]["label"] for i in ids).most_common())
        db = statistics.mean(len({B[s][i] for i in ids}) for s in seeds)
        dc = statistics.mean(len({C[s][i] for i in ids}) for s in seeds)
        emit(f"| {t[:40]} | {len(ids)} | {golds} | {db:.1f} | {dc:.1f} | "
             f"{statistics.mean(acc(ids, B[s]) for s in seeds):.0f} | {statistics.mean(acc(ids, C[s]) for s in seeds):.0f} |")
    all_amb = [i for ids in amb.values() for i in ids]
    if all_amb:
        emit(f"\nAll {len(amb)} such texts together ({len(all_amb)} utterances): "
             f"B acc {statistics.mean(acc(all_amb, B[s]) for s in seeds):.1f}, "
             f"C acc {statistics.mean(acc(all_amb, C[s]) for s in seeds):.1f}\n")

    # --- (d) examples with their previous turns ---
    emit("## (d) Examples with context (majority vote over seeds)\n")

    def vote(preds, i):
        return Counter(preds[s][i] for s in seeds).most_common(1)[0][0]

    def show(i):
        r = gold[i]
        k = position[i]
        ctx = dialog[r["dialogue_id"]][max(0, k - n_ctx):k]
        emit(f"**{i}**  gold = {r['label']} | B = {vote(B, i)} | C = {vote(C, i)}")
        for t in ctx:
            emit(f"> {t['speaker']}: {t['text']}  _(gold {t['label']})_")
        emit(f"> **{r['speaker']}: {r['text']}**\n")

    hey = [i for i in all_ids if norm(gold[i]["text"]) == "hey!" and gold[i]["speaker"] == "Joey"]
    emit(f"### Joey's \"Hey!\" ({len(hey)} utterances)\n")
    for i in hey:
        show(i)
    for title, want_fixed, limit in (("C fixed B", True, 8), ("C broke B", False, 4)):
        emit(f"### Other identical texts where {title} (up to {limit})\n")
        shown = 0
        for i in all_amb:
            if i in hey or shown >= limit:
                continue
            b_ok = vote(B, i) == gold[i]["label"]
            c_ok = vote(C, i) == gold[i]["label"]
            if (want_fixed and not b_ok and c_ok) or (not want_fixed and b_ok and not c_ok):
                show(i)
                shown += 1

    out_file = out_dir / ("analysis.md" if split == "test" else f"analysis_{split}.md")
    out_file.write_text("\n".join(report), encoding="utf-8")
    print(f"\nsaved to {out_file}")


if __name__ == "__main__":
    main()
