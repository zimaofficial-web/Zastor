"""Zastor baseline: a GRU language model (milestone 2).

Embedding -> stacked GRU -> LayerNorm -> output layer sharing the embedding's weights. A GRU keeps a small
fixed-size state, so generating costs the same for the 1st and the 1000th token and no cache grows: good
for a phone. It is the baseline the MoE-GRU variant (zastor/moe.py) is compared against.
"""

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class LanguageModel(nn.Module):
    """What every Zastor model offers: counting parameters and generating text one token at a time.

    A subclass's forward(ids, hidden=None, targets=None) returns (logits, hidden, loss); `hidden` is opaque
    (whatever the model needs to continue), and `loss` is plain cross-entropy or None."""

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())   # tied weights are counted once

    def active_parameters(self):
        """Parameters used for each token (equal to the total unless some are sparse experts)."""
        return self.num_parameters()

    @torch.no_grad()
    def generate(self, prompt_ids, max_new_tokens, temperature=0.8, top_k=40, stop_id=None, generator=None):
        """Continue `prompt_ids` (a non-empty list of ints). Returns only the new ids.

        The prompt is read once, then each new token costs one step of the recurrent state."""
        if not prompt_ids:
            raise ValueError("the prompt must have at least one token")
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        logits, hidden, _ = self(ids)
        new = []
        for _ in range(max_new_tokens):
            last = logits[0, -1].float()
            if temperature <= 0:
                nxt = int(last.argmax())
            else:
                last = last / temperature
                if top_k and top_k < last.numel():
                    cutoff = torch.topk(last, top_k).values[-1]
                    last = last.masked_fill(last < cutoff, float("-inf"))
                probs = torch.softmax(last, dim=-1)
                nxt = int(torch.multinomial(probs, 1, generator=generator))
            if stop_id is not None and nxt == stop_id:
                break
            new.append(nxt)
            logits, hidden, _ = self(torch.tensor([[nxt]], dtype=torch.long, device=device), hidden)
        self.train(was_training)
        return new


@dataclass
class GRUConfig:
    vocab_size: int
    d_model: int = 256
    n_layers: int = 2
    dropout: float = 0.1
    tie_embeddings: bool = True
    arch: str = "gru"

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


class GRULM(LanguageModel):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.d_model
        self.embed = nn.Embedding(config.vocab_size, d)
        self.drop = nn.Dropout(config.dropout)
        self.gru = nn.GRU(d, d, num_layers=config.n_layers, batch_first=True,
                          dropout=config.dropout if config.n_layers > 1 else 0.0)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.head.weight = self.embed.weight
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)

    def forward(self, ids, hidden=None, targets=None):
        """ids: (batch, time) token ids. Returns (logits, hidden, loss); loss is None without targets."""
        x = self.drop(self.embed(ids))
        out, hidden = self.gru(x, hidden)
        logits = self.head(self.norm(self.drop(out)))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, hidden, loss
