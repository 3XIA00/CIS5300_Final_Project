"""Which part does a trained RoBERTa + DeepMoji model rely on? Inference-time ablation on dev.

    python -m deepmoji.ablate --checkpoint checkpoints/roberta-base+deepmoji/seed13 [--checkpoint ...]

For each checkpoint (saved by strong_baseline.train with --aux), the classifier input is [h; a]:
h = the <s> state (768) and a = the standardised DeepMoji features (2304), after LayerNorm if the
model has it. The logits split exactly into two parts plus the bias:

    logits = W_h h + W_a a + b

The script reports, on dev (test is not touched):
- the scores of the full model, and with one part replaced by its train mean (so the classifier still
  sees a typical input for that part, not an out-of-range zero vector);
- how many dev predictions change when each part is replaced;
- the average size of each part's logit contribution, ||W_h (h - mean h)|| and ||W_a (a - mean a)||,
  i.e. how far each part moves the logits away from its typical value.

Run it on the GPU when you can: it encodes train once to get the mean <s> state.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from deepmoji.common import CODE_DIR
from deepmoji.features import standardized_features

sys.path.insert(0, str(CODE_DIR))
from strong_baseline.data import label_names, load_label_map, load_split  # noqa: E402
from strong_baseline.model import UtteranceClassifier  # noqa: E402
from strong_baseline.train import Encoded, evaluate, make_collate, pick_device, summary  # noqa: E402


@torch.no_grad()
def classifier_inputs(model, loader, aux, device):
    """Return (h, a) as the classifier sees them (after LayerNorm if any), in dataset order."""
    model.eval()
    hs, as_ = [None] * len(loader.dataset), [None] * len(loader.dataset)
    for batch in loader:
        states = model.encoder(input_ids=batch["input_ids"].to(device),
                               attention_mask=batch["attention_mask"].to(device)).last_hidden_state
        h = states[:, 0].float()
        a = aux[batch["index"]].to(device).float()
        if model.aux_norm == "layernorm":
            h, a = model.norm_h(h), model.norm_aux(a)
        for k, i in enumerate(batch["index"].tolist()):
            hs[i], as_[i] = h[k].cpu(), a[k].cpu()
    return torch.stack(hs), torch.stack(as_)


def ablate(checkpoint, device, batch_size, names, label_map):
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    if not config.get("aux_dim"):
        raise SystemExit(f"{checkpoint} has no auxiliary features")
    model = UtteranceClassifier(config["model"], config["num_labels"], aux_dim=config["aux_dim"],
                                dropout=config["dropout"], aux_norm=config.get("aux_norm", "none"))
    model.load_state_dict(torch.load(checkpoint / "model.pt", map_location="cpu"))
    model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    collate = make_collate(tokenizer.pad_token_id)

    records = {s: load_split(s) for s in ("train", "dev")}
    arrays, _ = standardized_features(config["aux_feature_dir"], records, z_clip=config.get("z_clip") or None)
    scale = config.get("aux_scale", 1.0)
    inputs = {}
    for split in ("train", "dev"):
        data = Encoded(records[split], tokenizer, label_map, config["max_length"], config["history"])
        loader = DataLoader(data, batch_size=batch_size, collate_fn=collate)
        inputs[split] = classifier_inputs(model, loader, torch.from_numpy(arrays[split]) * scale, device)

    hidden = model.hidden
    weight = model.classifier.weight.detach().float().cpu()
    bias = model.classifier.bias.detach().float().cpu()
    w_h, w_a = weight[:, :hidden], weight[:, hidden:]
    mean_h, mean_a = inputs["train"][0].mean(0), inputs["train"][1].mean(0)
    h, a = inputs["dev"]

    def scores(hh, aa):
        logits = hh @ w_h.T + aa @ w_a.T + bias
        predicted = [names[k] for k in logits.argmax(-1).tolist()]
        return predicted, summary(evaluate(records["dev"], predicted, names))

    full_pred, full = scores(h, a)
    no_h_pred, no_h = scores(mean_h.expand_as(h), a)
    no_a_pred, no_a = scores(h, mean_a.expand_as(a))
    changed = lambda p: round(100 * sum(x != y for x, y in zip(p, full_pred)) / len(p), 1)
    contribution_h = ((h - mean_h) @ w_h.T).norm(dim=-1).mean().item()
    contribution_a = ((a - mean_a) @ w_a.T).norm(dim=-1).mean().item()
    return {
        "checkpoint": str(checkpoint), "aux_norm": config.get("aux_norm", "none"), "aux_scale": scale,
        "dev_full": full, "dev_without_s": no_h, "dev_without_deepmoji": no_a,
        "predictions_changed_pct": {"without_s": changed(no_h_pred), "without_deepmoji": changed(no_a_pred)},
        "mean_logit_contribution": {"s": round(contribution_h, 3), "deepmoji": round(contribution_a, 3),
                                    "deepmoji_over_s": round(contribution_a / contribution_h, 3)},
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", action="append", required=True, help="repeat for several checkpoints")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", help="write all results as JSON here")
    args = p.parse_args(argv)
    device = pick_device(args.device)
    label_map = load_label_map()
    names = label_names(label_map)
    results = []
    for checkpoint in args.checkpoint:
        r = ablate(Path(checkpoint), device, args.batch_size, names, label_map)
        results.append(r)
        print(f"{checkpoint}: full W/M {r['dev_full']['weighted_f1']}/{r['dev_full']['macro_f1']}  "
              f"without <s> {r['dev_without_s']['weighted_f1']}/{r['dev_without_s']['macro_f1']}  "
              f"without DeepMoji {r['dev_without_deepmoji']['weighted_f1']}/{r['dev_without_deepmoji']['macro_f1']}  "
              f"changed % {r['predictions_changed_pct']}  contribution {r['mean_logit_contribution']}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
