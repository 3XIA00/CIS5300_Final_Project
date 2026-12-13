"""Fine-tune RoBERTa-base on the current utterance (condition B), optionally with dialogue history and DeepMoji features.

Run from the project root, with PYTHONPATH=code; see code/README.md:

    python -m strong_baseline.train --seed 13
    python -m strong_baseline.train --seed 13 --limit 64 --epochs 1   # quick smoke test

Training follows experiment_plan.md: AdamW, lr 2e-5, batch 16, weight decay 0.01,
at most 5 epochs, linear decay after 10% warmup, unweighted cross entropy. After
every epoch the model is scored on dev; the checkpoint with the best dev weighted
F1 is kept (ties keep the earlier epoch) and training stops after 2 epochs
without improvement. The best checkpoint then predicts dev and test, and the
predictions are scored with score.py on the full test set and with the
suspected-overlap ids excluded.

Milestone 3 dialogue history (condition C; N previous turns of the same dialogue, 256 tokens):

    python -m strong_baseline.train --seed 13 --context-n 3                     # condition C
    python -m strong_baseline.train --seed 13 --context-n 3 --aux deepmoji      # condition CD

Milestone 3 DeepMoji conditions (experiment_plan.md; features from python -m deepmoji.extract_features):

    python -m strong_baseline.train --seed 13 --aux deepmoji                    # condition D
    python -m strong_baseline.train --seed 13 --aux random                      # condition R
    python -m strong_baseline.train --seed 13 --aux deepmoji --aux-norm layernorm

--aux random reads features/deepmoji/random-seed<aux seed>, one random encoder per training seed
(the aux seed defaults to --seed). Features are standardised with train statistics and z-scores are
clipped to +-5 (deepmoji/features.py). Without --system, the output name is built from the condition,
e.g. roberta-base+deepmoji-ln; plain condition B keeps roberta-base.

Writes (paths per interface.md):
    output/roberta-base/seed<N>/{dev,test}.jsonl   predictions
    output/roberta-base/seed<N>/run.json           config, per-epoch dev scores, test scores,
                                                   wall-clock time, peak GPU memory, versions
    checkpoints/roberta-base/seed<N>/              best weights (git-ignored)
"""

import argparse
import json
import math
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
import transformers
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from strong_baseline.data import (ROOT, build_input, fit_history, history_text, label_names, load_label_map,
                                  load_split, previous_turns)
from strong_baseline.model import AUX_NORMS, UtteranceClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/, where score.py lives
import score  # noqa: E402  (the project's only scorer; see docs/interface.md)

OVERLAP_IDS = Path(__file__).resolve().parents[1] / "eval" / "suspected_overlap_test_ids.json"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="roberta-base", help="Hugging Face model name or local path")
    p.add_argument("--system", help="name used under output/ and checkpoints/ (default: from the condition)")
    p.add_argument("--seed", type=int, default=13, help="plan seeds: 13, 42, 2026 (then 31415, 27182)")
    p.add_argument("--train-split", default="train", choices=["train", "train_clean"],
                   help="train = official split (main protocol); train_clean = sensitivity check")
    p.add_argument("--context-n", "--history", dest="history", type=int, default=0,
                   help="previous turns of the dialogue to include (0: condition B; C/CR/CD use the N chosen on dev)")
    p.add_argument("--max-length", type=int,
                   help="max RoBERTa tokens per input (default: 128 without history, 256 with history)")
    p.add_argument("--aux", default="none", choices=["none", "deepmoji", "random"],
                   help="auxiliary features: none (B/C), pretrained DeepMoji (D/CD) or random DeepMoji (R/CR)")
    p.add_argument("--aux-seed", type=int, help="random encoder seed for --aux random (default: --seed)")
    p.add_argument("--aux-norm", default="none", choices=AUX_NORMS,
                   help="layernorm: normalise <s> and the features separately before concatenating")
    p.add_argument("--feature-root", default="features/deepmoji", help="where extract_features wrote features")
    p.add_argument("--z-clip", type=float, default=5.0, help="clip standardised features to +-this (0: off)")
    p.add_argument("--aux-scale", type=float, default=1.0,
                   help="multiply the standardised features by this before concatenation (e.g. 0.5)")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--patience", type=int, default=2, help="stop after this many epochs without dev gain")
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--fp16", action="store_true", help="mixed precision on CUDA (faster, less memory)")
    p.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    p.add_argument("--limit", type=int, help="use only the first N records of each split (smoke tests)")
    p.add_argument("--output-dir", help="default: output/<system>/seed<N>")
    p.add_argument("--checkpoint-dir", help="default: checkpoints/<system>/seed<N>")
    p.add_argument("--no-checkpoint", action="store_true", help="do not save weights to disk")
    return p.parse_args(argv)


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Encoded(torch.utils.data.Dataset):
    """Tokenized inputs for one split; tokenization happens once, up front.

    Without history (condition B) each input is <s> Speaker: text </s>, truncated to
    max_length as in Milestone 2. With history (C, CR, CD) each input is
    <s> previous turns </s></s> Speaker: text </s>; whole turns are dropped, oldest
    first, until the input fits, and the target is truncated only if it is too long
    on its own (data.fit_history).
    """

    def __init__(self, records, tokenizer, label_map, max_length, n_history):
        history = previous_turns(records, n_history)
        self.ids = [r["id"] for r in records]
        self.labels = [label_map[r["label"]] for r in records]
        if not n_history:  # condition B: exactly the Milestone 2 encoding
            targets = [build_input(r)[1] for r in records]
            self.enc = tokenizer(targets, truncation=True, max_length=max_length)
            lengths = sorted(len(x) for x in tokenizer(targets)["input_ids"])
            self.length_stats = {
                "max": lengths[-1],
                "p95": lengths[int(0.95 * (len(lengths) - 1))],
                "truncated": sum(n > max_length for n in lengths),
            }
            return

        def count_tokens(history_text, target):
            return len(tokenizer(history_text, target)["input_ids"])

        input_ids, attention_mask, kept, full_lengths, target_truncated = [], [], [], [], 0
        for record in records:
            turns = history[record["id"]]
            context, target, n_kept = fit_history(record, turns, count_tokens, max_length)
            if turns:
                full_lengths.append(count_tokens(history_text(turns), target))
            if context is None:
                full = tokenizer(target)
                target_truncated += len(full["input_ids"]) > max_length
                enc = tokenizer(target, truncation=True, max_length=max_length)
            else:
                enc = tokenizer(context, target)
            input_ids.append(enc["input_ids"])
            attention_mask.append(enc["attention_mask"])
            kept.append((len(turns), n_kept))
        self.enc = {"input_ids": input_ids, "attention_mask": attention_mask}
        lengths = sorted(len(x) for x in input_ids)
        full_lengths.sort()
        with_history = [k for k in kept if k[0]]
        self.length_stats = {
            "max": lengths[-1],
            "p95": lengths[int(0.95 * (len(lengths) - 1))],
            # before dropping turns: how long the inputs with any history would be
            "max_before_fitting": full_lengths[-1] if full_lengths else None,
            "p95_before_fitting": full_lengths[int(0.95 * (len(full_lengths) - 1))] if full_lengths else None,
            "utterances_with_history": len(with_history),
            "utterances_with_turns_dropped": sum(n < available for available, n in with_history),
            "turns_available": sum(available for available, _ in kept),
            "turns_kept": sum(n for _, n in kept),
            "target_truncated": target_truncated,
        }

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return {"input_ids": self.enc["input_ids"][i], "attention_mask": self.enc["attention_mask"][i],
                "labels": self.labels[i], "index": i}


def make_collate(pad_id):
    def collate(batch):
        width = max(len(item["input_ids"]) for item in batch)
        ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, item in enumerate(batch):
            n = len(item["input_ids"])
            ids[row, :n] = torch.tensor(item["input_ids"])
            mask[row, :n] = 1
        return {"input_ids": ids, "attention_mask": mask,
                "labels": torch.tensor([item["labels"] for item in batch]),
                "index": torch.tensor([item["index"] for item in batch])}
    return collate


def aux_batch(aux, batch, device):
    """Rows of a split's auxiliary feature tensor for this batch (None without features)."""
    return None if aux is None else aux[batch["index"]].to(device)


@torch.no_grad()
def predict(model, loader, device, names, fp16, aux=None):
    """Return predicted label names in dataset order."""
    model.eval()
    out = [None] * len(loader.dataset)
    for batch in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device),
                           aux_batch(aux, batch, device))
        for i, k in zip(batch["index"].tolist(), logits.argmax(-1).tolist()):
            out[i] = names[k]
    return out


def evaluate(records, predicted, names, exclude=frozenset()):
    gold = {r["id"]: r["label"] for r in records}
    pred = {r["id"]: label for r, label in zip(records, predicted)}
    g, p = score.align(gold, pred, exclude)
    return score.compute_metrics(g, p, names)


def model_revision(model_name):
    """Commit hash of the downloaded Hugging Face checkpoint (None for a local folder)."""
    try:
        from huggingface_hub import try_to_load_from_cache
        path = try_to_load_from_cache(model_name, "config.json")
    except Exception:
        return None
    if isinstance(path, str) and "/snapshots/" in path:
        return path.split("/snapshots/")[1].split("/")[0]
    return None


def code_version():
    """Git commit of this code and whether it had uncommitted changes (None outside a git checkout)."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "code/strong_baseline", "code/deepmoji", "code/score.py"],
                               cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip() != ""
    except (OSError, subprocess.CalledProcessError):
        return None
    return {"commit": commit, "uncommitted_changes": dirty}


def system_name(args):
    """Default output name: roberta-base, plus context and auxiliary features when used."""
    name = args.model.rstrip("/").split("/")[-1]
    if args.history:
        name += f"-ctx{args.history}"
    if args.aux != "none":
        name += f"+{args.aux}"
        if args.aux_norm == "layernorm":
            name += "-ln"
        if args.aux_scale != 1.0:
            name += f"-x{args.aux_scale:g}"
    return name


def feature_dir(args):
    if args.aux == "deepmoji":
        sub = "pretrained"
    else:
        sub = f"random-seed{args.seed if args.aux_seed is None else args.aux_seed}"
    root = Path(args.feature_root)
    return (root if root.is_absolute() else ROOT / root) / sub


def summary(metrics):
    return {k: round(100 * metrics[k], 2) for k in ("weighted_f1", "macro_f1", "accuracy")} | {"n": metrics["n"]}


def write_predictions(path, records, predicted):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record, label in zip(records, predicted):
            handle.write(json.dumps({"id": record["id"], "label": label}) + "\n")


def main(argv=None):
    args = parse_args(argv)
    if args.history < 0:
        raise SystemExit("--context-n must be >= 0")
    if args.max_length is None:
        args.max_length = 256 if args.history else 128
    if args.aux == "none" and (args.aux_norm != "none" or args.aux_seed is not None or args.aux_scale != 1.0):
        raise SystemExit("--aux-norm, --aux-seed and --aux-scale need --aux deepmoji or --aux random")
    if args.aux_seed is not None and args.aux != "random":
        raise SystemExit("--aux-seed only applies to --aux random")
    args.system = args.system or system_name(args)
    run_name = f"seed{args.seed}"
    output_dir = Path(args.output_dir or ROOT / "output" / args.system / run_name)
    checkpoint_dir = Path(args.checkpoint_dir or ROOT / "checkpoints" / args.system / run_name)
    device = pick_device(args.device)
    fp16 = args.fp16 and device.type == "cuda"
    set_seed(args.seed)

    label_map = load_label_map()
    names = label_names(label_map)
    splits = {name: load_split(name) for name in (args.train_split, "dev", "test")}
    if args.limit:
        splits = {name: records[:args.limit] for name, records in splits.items()}
    train_records, dev_records, test_records = splits[args.train_split], splits["dev"], splits["test"]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    data = {name: Encoded(records, tokenizer, label_map, args.max_length, args.history)
            for name, records in splits.items()}
    for name, dataset in data.items():
        print(f"{name}: {len(dataset)} utterances, tokens {dataset.length_stats}", flush=True)

    aux, aux_info, aux_dim = {name: None for name in splits}, None, 0
    if args.aux != "none":
        from deepmoji.features import standardized_features  # numpy only; no torchMoji needed here
        arrays, aux_info = standardized_features(feature_dir(args), splits, z_clip=args.z_clip or None)
        aux = {name: torch.from_numpy(a) * args.aux_scale for name, a in arrays.items()}
        aux_info["aux_scale"] = args.aux_scale
        aux_dim = arrays[args.train_split].shape[1]
        expected = "pretrained" if args.aux == "deepmoji" else "random"
        if aux_info["meta"].get("encoder") != expected:
            raise SystemExit(f"{aux_info['feature_dir']} holds {aux_info['meta'].get('encoder')} features, "
                             f"expected {expected}")
        print(f"aux features: {aux_info['feature_dir']} ({aux_dim} dims, norm {args.aux_norm}), "
              f"clipped values % {aux_info['clipped_pct']}", flush=True)

    collate = make_collate(tokenizer.pad_token_id)
    shuffle_gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(data[args.train_split], batch_size=args.batch_size, shuffle=True,
                              generator=shuffle_gen, collate_fn=collate)
    dev_loader = DataLoader(data["dev"], batch_size=args.eval_batch_size, collate_fn=collate)
    test_loader = DataLoader(data["test"], batch_size=args.eval_batch_size, collate_fn=collate)

    model = UtteranceClassifier(args.model, len(names), aux_dim=aux_dim, dropout=args.dropout,
                                aux_norm=args.aux_norm).to(device)
    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=args.lr)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup_ratio * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    loss_fn = torch.nn.CrossEntropyLoss()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history, best_f1, best_epoch, best_state, bad_epochs = [], -1.0, None, None, 0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start, total_loss, part_norms = time.time(), 0.0, []
        for batch in train_loader:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
                logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device),
                               aux_batch(aux[args.train_split], batch, device))
                loss = loss_fn(logits.float(), batch["labels"].to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norms = model.part_grad_norms()  # unscaled; None without auxiliary features
            if norms is not None and all(map(math.isfinite, norms)):
                part_norms.append(norms)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            total_loss += loss.item() * len(batch["labels"])

        dev = summary(evaluate(dev_records, predict(model, dev_loader, device, names, fp16, aux["dev"]), names))
        improved = dev["weighted_f1"] > best_f1  # strict: ties keep the earlier checkpoint
        history.append({"epoch": epoch, "train_loss": round(total_loss / len(data[args.train_split]), 4),
                        "dev": dev, "seconds": round(time.time() - epoch_start, 1), "best": improved})
        if part_norms:
            mean_h = sum(n[0] for n in part_norms) / len(part_norms)
            mean_a = sum(n[1] for n in part_norms) / len(part_norms)
            history[-1]["classifier_grad_norm"] = {"s_part": round(mean_h, 4), "aux_part": round(mean_a, 4),
                                                   "aux_over_s": round(mean_a / mean_h, 2) if mean_h else None}
            print(f"  classifier grad norm (epoch mean): <s> {mean_h:.3f}, aux {mean_a:.3f}, "
                  f"ratio {history[-1]['classifier_grad_norm']['aux_over_s']}", flush=True)
        print(f"epoch {epoch}: loss {history[-1]['train_loss']}  dev weighted F1 {dev['weighted_f1']}  "
              f"macro F1 {dev['macro_f1']}{'  (best)' if improved else ''}", flush=True)
        if improved:
            best_f1, best_epoch, bad_epochs = dev["weighted_f1"], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"stopping: no dev improvement for {bad_epochs} epochs", flush=True)
                break
    train_seconds = time.time() - started

    model.load_state_dict(best_state)
    if not args.no_checkpoint:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, checkpoint_dir / "model.pt")
        (checkpoint_dir / "config.json").write_text(json.dumps(
            {"model": args.model, "num_labels": len(names), "labels": names, "dropout": args.dropout,
             "max_length": args.max_length, "history": args.history, "aux": args.aux, "aux_dim": aux_dim,
             "aux_norm": args.aux_norm, "aux_feature_dir": aux_info and aux_info["feature_dir"],
             "z_clip": args.z_clip, "aux_scale": args.aux_scale}, indent=2) + "\n", encoding="utf-8")

    dev_pred = predict(model, dev_loader, device, names, fp16, aux["dev"])
    test_pred = predict(model, test_loader, device, names, fp16, aux["test"])
    write_predictions(output_dir / "dev.jsonl", dev_records, dev_pred)
    write_predictions(output_dir / "test.jsonl", test_records, test_pred)

    exclude = score.load_exclude_ids(OVERLAP_IDS) & {r["id"] for r in test_records}
    results = {
        "dev": summary(evaluate(dev_records, dev_pred, names)),
        "test": summary(evaluate(test_records, test_pred, names)),
        "test_excluding_suspected_overlap": summary(evaluate(test_records, test_pred, names, exclude)),
    }
    run = {
        "system": args.system,
        "config": vars(args),
        "best_epoch": best_epoch,
        "epochs": history,
        "results": results,
        "train_seconds": round(train_seconds, 1),
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated(device) / 2**20) if device.type == "cuda" else None,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
        "token_lengths": {name: d.length_stats for name, d in data.items()},
        "aux_features": aux_info,
        "model_revision": model_revision(args.model),
        "code": code_version(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__},
        "limit": args.limit,
    }
    (output_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")

    print(f"\nbest epoch {best_epoch}; trained {train_seconds / 60:.1f} min")
    for name, r in results.items():
        print(f"{name:<34} weighted F1 {r['weighted_f1']:6.2f}  macro F1 {r['macro_f1']:6.2f}  n={r['n']}")
    print(f"predictions and run.json in {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
