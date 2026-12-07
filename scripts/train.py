"""Train the Zastor GRU baseline.

    python scripts/train.py --data data --out checkpoints/baseline          # the open corpus (data/open)
    python scripts/train.py --text tests/fixtures/smoke_corpus.txt --steps 300 --out checkpoints/smoke

Trains the tokenizer, encodes the text, trains the model, saves tokenizer.json and checkpoint.pt in --out,
then prints a short sample. Re-running the same command resumes from the checkpoint (free-GPU sessions are
cut off), and --max-seconds stops cleanly before a session limit. The open corpus is the default: the
private corpus is only read with --private, and then the output must stay on your own machine.
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from zastor.data import Corpus  # noqa: E402
from zastor.model import GRUConfig, GRULM  # noqa: E402
from zastor.tokenizer import Tokenizer  # noqa: E402
from zastor.train import TrainConfig, load_checkpoint, pick_device, train  # noqa: E402


def read_texts(args):
    if args.text:
        for path in args.text:
            with open(path, "r", encoding="utf-8") as f:
                yield f.read()
        return
    corpus = Corpus(args.data)
    yield from corpus.texts(private=False)
    if args.private:
        yield from corpus.texts(private=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data", help="folder holding open/docs.jsonl (and private/docs.jsonl)")
    p.add_argument("--text", nargs="*", help="plain text files instead of the corpus (for smoke tests)")
    p.add_argument("--private", action="store_true", help="also train on the private corpus (keep the output private)")
    p.add_argument("--out", default="checkpoints/baseline")
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--tokenizer-chars", type=int, default=20_000_000, help="max characters used to train the tokenizer")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--max-seconds", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--prompt", default="Zima is")
    args = p.parse_args()

    texts = list(read_texts(args))
    if not texts:
        sys.exit("no text found: fetch data first (scripts/fetch_wikipedia.py) or pass --text FILE")
    os.makedirs(args.out, exist_ok=True)
    tok_path = os.path.join(args.out, "tokenizer.json")
    if os.path.exists(tok_path):
        tok = Tokenizer.load(tok_path)
    else:
        sample, used = [], 0
        for t in texts:
            if used >= args.tokenizer_chars:
                break
            sample.append(t)
            used += len(t)
        print(f"training the tokenizer on {used:,} characters...")
        tok = Tokenizer.train(sample, vocab_size=args.vocab)
        tok.save(tok_path)
    ids = []
    sep = tok.special_ids["<|end|>"]
    for t in texts:
        ids.extend(tok.encode(t))
        ids.append(sep)
    ids = torch.tensor(ids, dtype=torch.long)
    cut = int(len(ids) * 0.95)                     # last 5% held out, never trained on
    train_ids, val_ids = ids[:cut], ids[cut:]
    need = args.block + 2
    if len(val_ids) < need or len(train_ids) < need:
        sys.exit(f"too little text for --block {args.block}: {len(train_ids)} train and {len(val_ids)} validation "
                 f"tokens, each needs at least {need}. Use more text or a smaller --block.")
    print(f"{len(ids):,} tokens ({len(train_ids):,} train, {len(val_ids):,} validation), vocabulary {tok.vocab_size}")

    model = GRULM(GRUConfig(tok.vocab_size, d_model=args.d_model, n_layers=args.layers, dropout=args.dropout))
    print(f"{model.num_parameters():,} parameters on {pick_device()}")
    cfg = TrainConfig(steps=args.steps, batch_size=args.batch, block_size=args.block, lr=args.lr,
                      seed=args.seed, max_seconds=args.max_seconds)
    ckpt = os.path.join(args.out, "checkpoint.pt")
    if os.path.exists(ckpt) and load_checkpoint(ckpt)["model_config"] != model.config.to_dict():
        sys.exit(f"{ckpt} was made with a different model size: use another --out or delete it")
    train(model, train_ids, val_ids, cfg, checkpoint=ckpt)
    out = model.generate(tok.encode(args.prompt), 60, temperature=0.8, stop_id=sep)
    print("--- sample ---")
    print(args.prompt + tok.decode(out))


if __name__ == "__main__":
    main()
