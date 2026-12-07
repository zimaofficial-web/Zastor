"""The evaluation set: held-out documents, scored per language in bits per byte.

Bits per byte (the model's total surprise, divided by the number of UTF-8 bytes of text) does not depend on
the tokenizer, so models can be compared fairly; lower is better. A model that knew nothing would score
about 8 (every byte equally likely); a good small model on Wikipedia text is far lower.

Windows are fixed blocks of the stream with a fresh state, the same way the model is trained.
"""

import math

import torch


@torch.no_grad()
def stream_nll(model, ids, block, batch, device):
    """(sum of negative log-likelihood in nats, number of predicted tokens) over a token stream."""
    ids = torch.as_tensor(ids, dtype=torch.long)
    model.eval()
    total, count = 0.0, 0
    starts = list(range(0, len(ids) - 1, block))
    full = [s for s in starts if s + block + 1 <= len(ids)]
    tail = [s for s in starts if s + block + 1 > len(ids)]
    for i in range(0, len(full), batch):
        chunk = full[i:i + batch]
        x = torch.stack([ids[s:s + block] for s in chunk]).to(device)
        y = torch.stack([ids[s + 1:s + block + 1] for s in chunk]).to(device)
        _, _, loss = model(x, targets=y)
        total += float(loss) * y.numel()
        count += y.numel()
    for s in tail:                                   # the short last window, scored on its own
        piece = ids[s:]
        if len(piece) < 2:
            continue
        x, y = piece[:-1].unsqueeze(0).to(device), piece[1:].unsqueeze(0).to(device)
        _, _, loss = model(x, targets=y)
        total += float(loss) * y.numel()
        count += y.numel()
    return total, count


def evaluate_languages(model, tokenizer, docs_by_lang, block=256, batch=32, device="cpu"):
    """docs_by_lang: {"en": [text, ...], "fr": [...]}. Returns {lang: metrics}, plus "all" when several."""
    sep = tokenizer.special_ids["<|end|>"]
    results, grand_nll, grand_tokens, grand_bytes = {}, 0.0, 0, 0
    for lang, texts in sorted(docs_by_lang.items()):
        ids, n_bytes = [], 0
        for text in texts:
            ids.extend(tokenizer.encode(text))
            ids.append(sep)
            n_bytes += len(text.encode("utf-8"))
        if len(ids) < 2 or not n_bytes:
            continue
        nll, tokens = stream_nll(model, ids, block, batch, device)
        results[lang] = {
            "documents": len(texts), "tokens": tokens, "bytes": n_bytes,
            "loss_per_token": nll / tokens,
            "perplexity": math.exp(min(nll / tokens, 50)),
            "bits_per_byte": nll / (n_bytes * math.log(2)),
        }
        grand_nll += nll
        grand_tokens += tokens
        grand_bytes += n_bytes
    if len(results) > 1:
        results["all"] = {
            "documents": sum(r["documents"] for r in results.values()), "tokens": grand_tokens, "bytes": grand_bytes,
            "loss_per_token": grand_nll / grand_tokens,
            "perplexity": math.exp(min(grand_nll / grand_tokens, 50)),
            "bits_per_byte": grand_nll / (grand_bytes * math.log(2)),
        }
    return results
