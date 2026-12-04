"""RoBERTa encoder with a linear classifier on the final-layer <s> hidden state.

    h = RoBERTa(x)[<s>]            (768-dim for roberta-base)
    p = softmax(W [h; a] + b)      a = optional auxiliary features (DeepMoji in M3)

For the Milestone 2 baseline aux_dim = 0, so p = softmax(W h + b).

With auxiliary features, aux_norm="layernorm" normalises each part on its own before concatenation:

    p = softmax(W [LN_h(h); LN_a(a)] + b)

Each LayerNorm has its own learnable gain and bias, so the model can learn how much weight each part
gets, instead of the 2304 standardised DeepMoji dimensions dominating the 768 <s> dimensions at the
start of training (deepmoji.md, Milestone 3 decision 2). The same choice applies to the pretrained
and random-feature branches, so D / R and CD / CR keep identical shapes and parameter counts.
"""

import torch
from torch import nn
from transformers import AutoModel

AUX_NORMS = ("none", "layernorm")


class UtteranceClassifier(nn.Module):
    def __init__(self, model_name, num_labels, aux_dim=0, dropout=0.1, aux_norm="none"):
        super().__init__()
        if aux_norm not in AUX_NORMS:
            raise ValueError(f"aux_norm must be one of {AUX_NORMS}")
        if aux_norm != "none" and not aux_dim:
            raise ValueError("aux_norm needs auxiliary features (aux_dim > 0)")
        # The pooler is not used: classification reads the raw <s> state (experiment_plan.md).
        self.encoder = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
        hidden = self.encoder.config.hidden_size
        self.hidden = hidden
        self.aux_dim = aux_dim
        self.aux_norm = aux_norm
        if aux_norm == "layernorm":
            self.norm_h = nn.LayerNorm(hidden)
            self.norm_aux = nn.LayerNorm(aux_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden + aux_dim, num_labels)

    def forward(self, input_ids, attention_mask, aux_features=None):
        states = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = states[:, 0]  # <s> token
        if self.aux_dim:
            if aux_features is None:
                raise ValueError(f"model expects {self.aux_dim}-dim aux_features")
            if aux_features.shape[-1] != self.aux_dim:
                raise ValueError(f"aux_features have {aux_features.shape[-1]} dims, expected {self.aux_dim}")
            aux = aux_features.to(h.dtype)
            if self.aux_norm == "layernorm":
                h, aux = self.norm_h(h), self.norm_aux(aux)
            h = torch.cat([h, aux], dim=-1)
        elif aux_features is not None:
            raise ValueError("model was built with aux_dim=0 but aux_features were given")
        return self.classifier(self.dropout(h))

    def part_grad_norms(self):
        """Gradient norms of the classifier weight on the <s> part and on the auxiliary part."""
        grad = self.classifier.weight.grad
        if grad is None or not self.aux_dim:
            return None
        return grad[:, :self.hidden].norm().item(), grad[:, self.hidden:].norm().item()
