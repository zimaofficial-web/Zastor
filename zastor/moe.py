"""MoE-GRU (milestone 3): a GRU with a feed-forward block after every recurrent layer.

Each layer is   x = x + GRU(norm(x))        (the recurrent part: it carries the state)
                x = x + FFN(norm(x))        (the "thinking" part)

The FFN is either
  * dense (`n_experts = 0`): one MLP, or
  * a mixture of experts (`n_experts >= 2`): a router sends each token to its `top_k` best experts out of
    `n_experts` small MLPs and mixes their answers. Only those experts run for that token, so the model can
    hold many more parameters than it uses per token.

A fair test therefore has three models (same data, same steps): the plain GRU, the GRU with a dense FFN
whose compute matches the MoE's (`dense_matching`), and the MoE-GRU. Without the dense control, a gain could
come just from adding an FFN rather than from the experts.

Experts can collapse (the router sends everything to one). The load-balancing loss (Switch Transformer
style, equal to 1 when balanced and up to `n_experts` when collapsed) is added to the training loss with a
small weight; reported losses are always the plain cross-entropy.
"""

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import LanguageModel


@dataclass
class HybridConfig:
    vocab_size: int
    d_model: int = 256
    n_layers: int = 2
    dropout: float = 0.1
    tie_embeddings: bool = True
    ffn_hidden: int = 512          # hidden size of ONE expert (or of the dense FFN)
    n_experts: int = 0             # 0 = dense FFN; otherwise the number of experts
    top_k: int = 2                 # experts used per token
    arch: str = "gru_ffn"

    def __post_init__(self):
        if self.n_experts < 0 or self.n_experts == 1:
            raise ValueError("n_experts must be 0 (dense) or at least 2")
        if self.n_experts and not 1 <= self.top_k <= self.n_experts:
            raise ValueError("top_k must be between 1 and n_experts")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


def dense_matching(moe_config):
    """The dense config that uses the same compute per token as `moe_config` (the control model)."""
    d = moe_config.to_dict()
    d.update(n_experts=0, ffn_hidden=moe_config.ffn_hidden * moe_config.top_k)
    return HybridConfig.from_dict(d)


class FFN(nn.Module):
    def __init__(self, d_model, hidden):
        super().__init__()
        self.up = nn.Linear(d_model, hidden)
        self.down = nn.Linear(hidden, d_model)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class MoEFFN(nn.Module):
    def __init__(self, d_model, hidden, n_experts, top_k):
        super().__init__()
        self.n_experts, self.top_k = n_experts, top_k
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList(FFN(d_model, hidden) for _ in range(n_experts))
        self.aux = None            # balance loss of the last forward pass
        self.load = None           # fraction of the token slots each expert got in the last pass
        self.counts = None         # how many token slots each expert got in the last pass

    def forward(self, x):
        batch, time, d = x.shape
        flat = x.reshape(-1, d)
        probs = torch.softmax(self.router(flat).float(), dim=-1)            # (N, E)
        top_p, top_i = probs.topk(self.top_k, dim=-1)                       # (N, k)
        gates = top_p / top_p.sum(dim=-1, keepdim=True)                     # mix weights add up to 1
        out = torch.zeros_like(flat)
        counts = []
        for e, expert in enumerate(self.experts):
            rows, slot = (top_i == e).nonzero(as_tuple=True)
            counts.append(rows.numel())
            if rows.numel():                                                # only the chosen tokens run
                y = expert(flat[rows])
                out.index_add_(0, rows, y * gates[rows, slot].unsqueeze(-1).to(y.dtype))
        assigned = F.one_hot(top_i, self.n_experts).float().sum(dim=1)      # (N, E)
        load = assigned.mean(dim=0) / self.top_k                            # adds up to 1
        self.aux = self.n_experts * (load * probs.mean(dim=0)).sum()
        self.load = load.detach()
        self.counts = counts
        return out.reshape(batch, time, d)


class GRUFFNLM(LanguageModel):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.d_model
        self.embed = nn.Embedding(config.vocab_size, d)
        self.drop = nn.Dropout(config.dropout)
        self.grus = nn.ModuleList(nn.GRU(d, d, batch_first=True) for _ in range(config.n_layers))
        self.norm_a = nn.ModuleList(nn.LayerNorm(d) for _ in range(config.n_layers))
        self.norm_b = nn.ModuleList(nn.LayerNorm(d) for _ in range(config.n_layers))
        self.ffns = nn.ModuleList(
            MoEFFN(d, config.ffn_hidden, config.n_experts, config.top_k) if config.n_experts
            else FFN(d, config.ffn_hidden)
            for _ in range(config.n_layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.head.weight = self.embed.weight
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        self.last_aux = torch.zeros(())

    @property
    def moe_layers(self):
        return [f for f in self.ffns if isinstance(f, MoEFFN)]

    def active_parameters(self):
        c = self.config
        if not c.n_experts:
            return self.num_parameters()
        per_expert = sum(p.numel() for p in self.moe_layers[0].experts[0].parameters())
        unused = (c.n_experts - c.top_k) * per_expert * c.n_layers
        return self.num_parameters() - unused

    def expert_loads(self):
        """Per MoE layer, the share of token slots each expert got in the last pass (None when dense)."""
        return [m.load for m in self.moe_layers] or None

    def forward(self, ids, hidden=None, targets=None):
        """Returns (logits, hidden, loss). `hidden` is one GRU state per layer. After a pass,
        `self.last_aux` holds the mean expert-balance loss (zero when dense)."""
        x = self.drop(self.embed(ids))
        states = []
        for i, (gru, na, nb, ffn) in enumerate(zip(self.grus, self.norm_a, self.norm_b, self.ffns)):
            y, h = gru(na(x), None if hidden is None else hidden[i])
            states.append(h)
            x = x + self.drop(y)
            x = x + self.drop(ffn(nb(x)))
        logits = self.head(self.norm(x))
        aux = [m.aux for m in self.moe_layers]
        self.last_aux = torch.stack(aux).mean() if aux else torch.zeros((), device=x.device)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, states, loss
