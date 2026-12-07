"""Training loop: small, deterministic and resumable (free GPU sessions get cut off).

    result = train(model, train_ids, val_ids, TrainConfig(steps=2000), checkpoint="checkpoints/run.pt")

* Every step's batch and dropout depend only on (seed, step), so stopping and resuming gives the same
  model as running straight through.
* Checkpoints are written atomically and hold only tensors and plain numbers; they are read back with
  `weights_only=True`, so a downloaded checkpoint cannot run code when loaded.
* `max_seconds` stops cleanly before a session limit and saves.
"""

import math
import os
import time
from dataclasses import asdict, dataclass

import torch

from .factory import build_model


@dataclass
class TrainConfig:
    steps: int = 1000
    batch_size: int = 16
    block_size: int = 128
    lr: float = 3e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 50
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    seed: int = 1337
    eval_every: int = 100
    eval_batches: int = 8
    checkpoint_every: int = 100
    aux_weight: float = 0.01          # weight of the expert-balance loss (only used by MoE models)
    max_seconds: float = 0.0          # 0 = no time limit


def pick_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def lr_at(step, cfg):
    """Linear warm-up, then cosine decay to min_lr_ratio * lr."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    cosine = 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * cosine)


def _windows(data, starts, block):
    x = torch.stack([data[s:s + block] for s in starts])
    y = torch.stack([data[s + 1:s + block + 1] for s in starts])
    return x, y


def get_batch(data, cfg, step, device):
    """The training batch for `step`: random windows chosen from (seed, step) only."""
    g = torch.Generator().manual_seed(cfg.seed * 1_000_003 + step)
    starts = torch.randint(0, len(data) - cfg.block_size - 1, (cfg.batch_size,), generator=g).tolist()
    x, y = _windows(data, starts, cfg.block_size)
    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate(model, data, cfg, device):
    """Mean loss over fixed, evenly spaced windows (the same ones every time)."""
    if len(data) < cfg.block_size + 2:
        raise ValueError("not enough validation tokens for one block")
    model.eval()
    span = len(data) - cfg.block_size - 1
    n = min(cfg.eval_batches * cfg.batch_size, span)
    starts = [int(i * span / n) for i in range(n)]
    total = 0.0
    for i in range(0, n, cfg.batch_size):
        x, y = _windows(data, starts[i:i + cfg.batch_size], cfg.block_size)
        _, _, loss = model(x.to(device), targets=y.to(device))
        total += float(loss) * len(starts[i:i + cfg.batch_size])
    model.train()
    return total / n


def save_checkpoint(path, model, optimizer, step, train_cfg):
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "model_config": model.config.to_dict(),
        "train_config": asdict(train_cfg),
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=True)


def load_model(path, device="cpu"):
    state = load_checkpoint(path, device)
    model = build_model(state["model_config"]).to(device)
    model.load_state_dict(state["model"])
    return model.eval()


def train(model, train_ids, val_ids, cfg, checkpoint=None, device=None, log=print, until=None):
    """Train `model` on token-id tensors. Returns {"step", "train_loss", "val_loss", "history"}.

    `until` stops at that step while keeping the learning-rate schedule of the full `cfg.steps` run, so a
    long run can be cut into sessions (resume with the same cfg) and still equal one straight run."""
    device = device or pick_device()
    model.to(device).train()
    train_ids = torch.as_tensor(train_ids, dtype=torch.long)
    val_ids = torch.as_tensor(val_ids, dtype=torch.long)
    if len(train_ids) < cfg.block_size + 2:
        raise ValueError("not enough training tokens for one block")
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr)
    step = 0
    if checkpoint and os.path.exists(checkpoint):
        state = load_checkpoint(checkpoint, device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        log(f"resumed from {checkpoint} at step {step}")

    started = time.time()
    history, train_loss, val_loss = [], float("nan"), float("nan")
    stop = min(cfg.steps, until) if until else cfg.steps
    while step < stop:
        torch.manual_seed(cfg.seed * 1_000_003 + step)         # dropout depends on (seed, step) only
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, cfg)
        x, y = get_batch(train_ids, cfg, step, device)
        _, _, loss = model(x, targets=y)
        total = loss                                            # `loss` stays the plain cross-entropy for reports
        if cfg.aux_weight and getattr(model, "moe_layers", None):
            total = loss + cfg.aux_weight * model.last_aux      # keeps the experts balanced
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        step += 1
        train_loss = float(loss)
        if step % cfg.eval_every == 0 or step == stop:
            val_loss = evaluate(model, val_ids, cfg, device)
            history.append((step, train_loss, val_loss))
            extra = ""
            loads = getattr(model, "expert_loads", lambda: None)()
            if loads:
                share = torch.stack(loads).mean(dim=0)           # average over layers (last training pass)
                extra = f"  experts min/max share {float(share.min()):.2f}/{float(share.max()):.2f}"
            log(f"step {step:5d}  train {train_loss:.3f}  val {val_loss:.3f}  ppl {math.exp(min(val_loss, 20)):.1f}{extra}")
        out_of_time = cfg.max_seconds and time.time() - started > cfg.max_seconds
        if checkpoint and (step % cfg.checkpoint_every == 0 or step == stop or out_of_time):
            save_checkpoint(checkpoint, model, optimizer, step, cfg)
        if out_of_time and step < stop:
            log(f"time limit reached at step {step}; checkpoint saved, run again to continue")
            break
    return {"step": step, "train_loss": train_loss, "val_loss": val_loss, "history": history}
