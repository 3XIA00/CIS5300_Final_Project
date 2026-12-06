"""Qualitative and per-class analysis of condition C against B (Milestone 3).

Uses only saved test predictions (no training, no GPU). Answers the three
questions from the 12/4 mentor meeting that apply to condition C:

  (a) per-class test F1 for every paired seed, and on how many seeds C beats B
      (is a macro F1 gain consistent, and does it come from rare classes?)
  (b) when context helps: accuracy / weighted F1 and fixed vs broken counts by
      subset (first turn, utterance length, gold neutral, speaker change)
  (c) identical texts with different gold labels (e.g. "Hey!")
  (d) concrete examples with their previous turns, incl. Joey's "Hey!"

Usage:
    python -m strong_baseline.analyze_context --context-n 3
Writes output/roberta-base-ctx{N}/analysis/analysis.md.
"""
import argparse
import json, statistics
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ["neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger"]
RARE = ["fear", "disgust", "sadness"]
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--context-n", type=int, required=True, help="N of condition C to analyse")
parser.add_argument("--b-system", default="roberta-base")
args = parser.parse_args()
N_CHOSEN = args.context_n
C_SYS = f"roberta-base-ctx{N_CHOSEN}"
OUT = Path("output") / C_SYS / "analysis"
OUT.mkdir(parents=True, exist_ok=True)

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

gold = {r["id"]: r for r in read_jsonl("data/processed/test.jsonl")}

def load_preds(system, seed):
    path = Path("output") / system / f"seed{seed}" / "test.jsonl"
    return {r["id"]: r["label"] for r in read_jsonl(path)} if path.exists() else None

seeds = [s for s in [13, 42, 2026, 31415, 27182] if load_preds(C_SYS, s) and load_preds(args.b_system, s)]
B = {s: load_preds(args.b_system, s) for s in seeds}
C = {s: load_preds(C_SYS, s) for s in seeds}
print("paired seeds (both B and C):", seeds)

def per_class_f1(ids, pred):
    out = {}
    for lab in LABELS:
        tp = sum(1 for i in ids if pred[i] == lab and gold[i]["label"] == lab)
        fp = sum(1 for i in ids if pred[i] == lab and gold[i]["label"] != lab)
        fn = sum(1 for i in ids if pred[i] != lab and gold[i]["label"] == lab)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        out[lab] = 100 * 2 * p * r / (p + r) if p + r else 0.0
    return out

def weighted_f1(ids, pred):
    f1 = per_class_f1(ids, pred)
    support = Counter(gold[i]["label"] for i in ids)
    return sum(f1[l] * support[l] for l in LABELS) / len(ids)

def acc(ids, pred):
    return 100 * sum(pred[i] == gold[i]["label"] for i in ids) / len(ids)

def ms(values):
    return f"{statistics.mean(values):.1f} ± {statistics.stdev(values):.1f}" if len(values) > 1 else f"{values[0]:.1f}"

all_ids = sorted(gold)
report = []
def emit(text=""):
    print(text); report.append(text)

# --- (a) per-class F1 x seed, and is C's gain consistent across seeds? ---
emit(f"## (a) Per-class test F1 per seed: B vs C (N={N_CHOSEN})\n")
emit("| class | support | " + " | ".join(f"B s{s} | C s{s}" for s in seeds) + " | B mean ± sd | C mean ± sd | seeds with C > B |")
emit("|---|---|" + "---|---|" * len(seeds) + "---|---|---|")
support = Counter(gold[i]["label"] for i in all_ids)
fb = {s: per_class_f1(all_ids, B[s]) for s in seeds}
fc = {s: per_class_f1(all_ids, C[s]) for s in seeds}
for lab in LABELS + ["macro F1", "weighted F1"]:
    if lab == "macro F1":
        vb = [statistics.mean(fb[s].values()) for s in seeds]; vc = [statistics.mean(fc[s].values()) for s in seeds]
    elif lab == "weighted F1":
        vb = [weighted_f1(all_ids, B[s]) for s in seeds]; vc = [weighted_f1(all_ids, C[s]) for s in seeds]
    else:
        vb = [fb[s][lab] for s in seeds]; vc = [fc[s][lab] for s in seeds]
    wins = sum(c > b for b, c in zip(vb, vc))
    mark = " **(rare)**" if lab in RARE else ""
    cells = " | ".join(f"{b:.1f} | {c:.1f}" for b, c in zip(vb, vc))
    emit(f"| {lab}{mark} | {support.get(lab, len(all_ids)) if lab in LABELS else len(all_ids)} | {cells} | {ms(vb)} | {ms(vc)} | {wins}/{len(seeds)} |")
emit("\nSame seed = same RoBERTa init and data order for B and C, so per-seed C − B is a paired difference.")

# --- (b) when does context help? fixed vs broken, by utterance type ---
emit(f"\n## (b) When does context help? (test, averaged over {len(seeds)} seeds)\n")
dialog = defaultdict(list)
for r in gold.values():
    dialog[r["dialogue_id"]].append(r)
position, prev_speaker_same = {}, {}
for turns in dialog.values():
    turns.sort(key=lambda r: r["utterance_id"])
    for k, r in enumerate(turns):
        position[r["id"]] = k
        prev_speaker_same[r["id"]] = k > 0 and turns[k - 1]["speaker"] == r["speaker"]
def n_words(i):
    return len(gold[i]["text"].split())
buckets = {
    "all": all_ids,
    "first turn of dialogue (no context)": [i for i in all_ids if position[i] == 0],
    "later turns (has context)": [i for i in all_ids if position[i] > 0],
    "short (1-3 words)": [i for i in all_ids if n_words(i) <= 3],
    "medium (4-10 words)": [i for i in all_ids if 4 <= n_words(i) <= 10],
    "long (>10 words)": [i for i in all_ids if n_words(i) > 10],
    "gold = non-neutral": [i for i in all_ids if gold[i]["label"] != "neutral"],
    **{f"gold = {lab}": [i for i in all_ids if gold[i]["label"] == lab] for lab in LABELS},
    "same speaker as previous turn": [i for i in all_ids if prev_speaker_same[i]],
    "speaker changed": [i for i in all_ids if position[i] > 0 and not prev_speaker_same[i]],
}
emit("| subset | n | B acc | C acc | C − B acc | seeds with C > B | fixed (B✗→C✓) | broken (B✓→C✗) |")
emit("|---|---|---|---|---|---|---|---|")
for name, ids in buckets.items():
    if not ids:
        continue
    ab = [acc(ids, B[s]) for s in seeds]; ac = [acc(ids, C[s]) for s in seeds]
    wins = sum(c > b for b, c in zip(ab, ac))
    fixed = statistics.mean(sum(B[s][i] != gold[i]["label"] and C[s][i] == gold[i]["label"] for i in ids) for s in seeds)
    broken = statistics.mean(sum(B[s][i] == gold[i]["label"] and C[s][i] != gold[i]["label"] for i in ids) for s in seeds)
    emit(f"| {name} | {len(ids)} | {statistics.mean(ab):.1f} | {statistics.mean(ac):.1f} | "
         f"{statistics.mean(ac) - statistics.mean(ab):+.1f} | {wins}/{len(seeds)} | {fixed:.1f} | {broken:.1f} |")
emit("\nacc in a 'gold = X' row is the recall of X. fixed / broken are counts per seed, averaged over seeds. "
     "First turns get the same input in B and C, so their difference is only seed/training noise (a built-in control).")

# --- (c) identical utterances with different gold labels ---
emit(f"\n## (c) Identical utterances with different gold labels (test)\n")
def norm(t):
    return " ".join(t.lower().replace("’", "'").split())
groups = defaultdict(list)
for i in all_ids:
    groups[norm(gold[i]["text"])].append(i)
amb = {t: ids for t, ids in groups.items() if len(ids) >= 3 and len({gold[i]["label"] for i in ids}) >= 2}
emit("| text | n | gold labels | distinct preds B (mean over seeds) | distinct preds C | B acc | C acc |")
emit("|---|---|---|---|---|---|---|")
for t, ids in sorted(amb.items(), key=lambda kv: -len(kv[1]))[:15]:
    golds = dict(Counter(gold[i]["label"] for i in ids).most_common())
    db = statistics.mean(len({B[s][i] for i in ids}) for s in seeds)
    dc = statistics.mean(len({C[s][i] for i in ids}) for s in seeds)
    emit(f"| {t[:40]} | {len(ids)} | {golds} | {db:.1f} | {dc:.1f} | {statistics.mean(acc(ids, B[s]) for s in seeds):.0f} | {statistics.mean(acc(ids, C[s]) for s in seeds):.0f} |")
all_amb = [i for ids in amb.values() for i in ids]
if all_amb:
    emit(f"\nAll {len(amb)} such texts together ({len(all_amb)} utterances): "
         f"B acc {statistics.mean(acc(all_amb, B[s]) for s in seeds):.1f}, C acc {statistics.mean(acc(all_amb, C[s]) for s in seeds):.1f}")

# --- (d) concrete examples: Joey's "Hey!" and other identical texts, with the previous turns ---
emit(f"\n## (d) Examples with context (majority vote over seeds)\n")
def vote(preds, i):
    return Counter(preds[s][i] for s in seeds).most_common(1)[0][0]
def show(i):
    r = gold[i]; k = position[i]; turns = dialog[r["dialogue_id"]]
    ctx = turns[max(0, k - N_CHOSEN):k]
    emit(f"**{i}**  gold = {r['label']} | B = {vote(B, i)} | C = {vote(C, i)}")
    for t in ctx:
        emit(f"> {t['speaker']}: {t['text']}  _(gold {t['label']})_")
    emit(f"> **{r['speaker']}: {r['text']}**\n")
hey = [i for i in all_ids if norm(gold[i]["text"]) == "hey!" and gold[i]["speaker"] == "Joey"]
emit(f"### Joey's \"Hey!\" ({len(hey)} utterances)\n")
for i in hey:
    show(i)
emit("### Other identical texts where C fixed B (up to 8)\n")
shown = 0
for i in all_amb:
    if i in hey or shown >= 8:
        continue
    if vote(B, i) != gold[i]["label"] and vote(C, i) == gold[i]["label"]:
        show(i); shown += 1
emit("### Other identical texts where C broke B (up to 4)\n")
shown = 0
for i in all_amb:
    if i in hey or shown >= 4:
        continue
    if vote(B, i) == gold[i]["label"] and vote(C, i) != gold[i]["label"]:
        show(i); shown += 1

(OUT / "analysis.md").write_text("\n".join(report), encoding="utf-8")
print(f"\nsaved to {OUT / 'analysis.md'}")
