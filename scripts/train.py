"""Train a Zastor model: the GRU baseline, the GRU with a dense FFN, or the MoE-GRU.

    python scripts/train.py --data data --out checkpoints/gru                       # baseline GRU
    python scripts/train.py --data data --out checkpoints/dense --arch dense        # GRU + dense FFN (control)
    python scripts/train.py --data data --out checkpoints/moe --arch moe --experts 8 --top-k 2
    python scripts/train.py --text tests/fixtures/smoke_corpus.txt --steps 300 --block 16 --out checkpoints/smoke

Trains the tokenizer once (kept in --out), trains the model, then scores the held-out documents per language
and writes results.json. Re-running the same command resumes from the checkpoint (free-GPU sessions are cut
off); --max-seconds stops cleanly before a session limit.

Held-out data: about 5% of the DOCUMENTS (chosen by a hash of their id, so both languages are in it), never
trained on. The open corpus is the default; the private corpus is only read with --private, and then the
output must stay on your own machine.

`--arch dense` uses an FFN of hidden size (ffn-hidden x top-k): the same compute per token as the MoE with
the same --ffn-hidden and --top-k, so the three models can be compared fairly.
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from zastor.data import Corpus, doc_id, is_heldout  # noqa: E402
from zastor.evaluate import evaluate_languages  # noqa: E402
from zastor.factory import build_model, normalize  # noqa: E402
from zastor.model import GRUConfig  # noqa: E402
from zastor.moe import HybridConfig, dense_matching  # noqa: E402
from zastor.tokenizer import Tokenizer  # noqa: E402
from zastor.train import TrainConfig, load_checkpoint, pick_device, train  # noqa: E402


def load_documents(args):
    """[(text, lang, held_out)]: from the corpus, or from text files (one document per non-empty line)."""
    docs = []
    if args.text:
        for path in args.text:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        docs.append((line.strip(), "mixed", is_heldout(doc_id(line.strip()), args.val_percent)))
    else:
        corpus = Corpus(args.data)
        for private in ((False, True) if args.private else (False,)):
            for record in corpus.documents(private=private):
                docs.append((record["text"], record["lang"], is_heldout(record["id"], args.val_percent)))
    if docs and not any(h for _, _, h in docs):          # tiny corpora: keep the last document for validation
        docs[-1] = (docs[-1][0], docs[-1][1], True)
    return docs


def make_config(args, vocab_size):
    common = dict(vocab_size=vocab_size, d_model=args.d_model, n_layers=args.layers, dropout=args.dropout)
    if args.arch == "gru":
        return GRUConfig(**common)
    moe = HybridConfig(**common, ffn_hidden=args.ffn_hidden, n_experts=args.experts, top_k=args.top_k)
    return dense_matching(moe) if args.arch == "dense" else moe


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data", help="folder holding open/docs.jsonl (and private/docs.jsonl)")
    p.add_argument("--text", nargs="*", help="plain text files instead of the corpus (for smoke tests)")
    p.add_argument("--private", action="store_true", help="also train on the private corpus (keep the output private)")
    p.add_argument("--out", default="checkpoints/baseline")
    p.add_argument("--arch", choices=("gru", "dense", "moe"), default="gru")
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--tokenizer-chars", type=int, default=20_000_000, help="max characters used to train the tokenizer")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--ffn-hidden", type=int, default=512, help="hidden size of one expert")
    p.add_argument("--experts", type=int, default=8)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--aux-weight", type=float, default=0.01, help="weight of the expert-balance loss")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--max-seconds", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--val-percent", type=int, default=5)
    p.add_argument("--prompt", default="Zima is")
    args = p.parse_args()

    docs = load_documents(args)
    if not docs:
        sys.exit("no text found: fetch data first (scripts/fetch_wikipedia.py) or pass --text FILE")
    os.makedirs(args.out, exist_ok=True)
    train_docs = [d for d in docs if not d[2]]
    val_docs = [d for d in docs if d[2]]
    tok_path = os.path.join(args.out, "tokenizer.json")
    if os.path.exists(tok_path):
        tok = Tokenizer.load(tok_path)
    else:
        sample, used = [], 0
        for text, _, _ in train_docs:                      # the tokenizer never sees held-out documents
            if used >= args.tokenizer_chars:
                break
            sample.append(text)
            used += len(text)
        print(f"training the tokenizer on {used:,} characters...")
        tok = Tokenizer.train(sample, vocab_size=args.vocab)
        tok.save(tok_path)

    sep = tok.special_ids["<|end|>"]

    def encode(items):
        ids = []
        for text, _, _ in items:
            ids.extend(tok.encode(text))
            ids.append(sep)
        return torch.tensor(ids, dtype=torch.long)

    train_ids, val_ids = encode(train_docs), encode(val_docs)
    need = args.block + 2
    if len(val_ids) < need or len(train_ids) < need:
        sys.exit(f"too little text for --block {args.block}: {len(train_ids)} train and {len(val_ids)} validation "
                 f"tokens, each needs at least {need}. Use more text or a smaller --block.")
    print(f"{len(train_docs):,} training and {len(val_docs):,} held-out documents; "
          f"{len(train_ids):,} / {len(val_ids):,} tokens; vocabulary {tok.vocab_size}")

    config = make_config(args, tok.vocab_size)
    model = build_model(config.to_dict())
    print(f"{args.arch}: {model.num_parameters():,} parameters ({model.active_parameters():,} used per token) "
          f"on {pick_device()}")
    cfg = TrainConfig(steps=args.steps, batch_size=args.batch, block_size=args.block, lr=args.lr,
                      seed=args.seed, max_seconds=args.max_seconds, aux_weight=args.aux_weight)
    ckpt = os.path.join(args.out, "checkpoint.pt")
    if os.path.exists(ckpt) and normalize(load_checkpoint(ckpt)["model_config"]) != config.to_dict():
        sys.exit(f"{ckpt} was made with a different model: use another --out or delete it")
    started = time.time()
    result = train(model, train_ids, val_ids, cfg, checkpoint=ckpt)

    by_lang = {}
    for text, lang, _ in val_docs:
        by_lang.setdefault(lang, []).append(text)
    scores = evaluate_languages(model, tok, by_lang, block=args.block, batch=args.batch, device=pick_device())
    report = {
        "arch": args.arch, "model_config": config.to_dict(), "parameters": model.num_parameters(),
        "active_parameters": model.active_parameters(), "steps_done": result["step"], "steps_planned": args.steps,
        "seconds_this_session": round(time.time() - started, 1), "held_out": scores,
        "data": {"train_documents": len(train_docs), "held_out_documents": len(val_docs),
                 "train_tokens": len(train_ids), "held_out_tokens": len(val_ids)},
    }
    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("--- held-out score (bits per byte: lower is better) ---")
    for lang, r in scores.items():
        print(f"{lang:>6}: {r['bits_per_byte']:.3f} bits/byte   loss {r['loss_per_token']:.3f}   ppl {r['perplexity']:.1f}")
    out = model.generate(tok.encode(args.prompt), 60, temperature=0.8, stop_id=sep)
    print("--- sample ---")
    print(args.prompt + tok.decode(out))


if __name__ == "__main__":
    main()
