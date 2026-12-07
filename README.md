# Zastor

Zastor is **Zima's own language model**, built from scratch: tokenizer, architecture, training, evaluation,
retrieval (RAG) and inference. It is a general assistant in English and French. It is not a wrapper around
another company's model.

> **Status: milestone 1 of 6.** There is no model yet. What exists is the foundation: repository safeguards,
> a from-scratch tokenizer, and a data pipeline that tracks every document's licence. Nothing here has been
> trained or run on a GPU.

## Honest expectations

Zastor will be a **small** model (about 20 to 150 million parameters), trained on free GPUs. It will not match
Claude or Gemini. RAG (facts come from retrieved documents) and an optional, off-by-default fallback to an
external model cover what a small model cannot know. See [docs/DESIGN.md](docs/DESIGN.md).

## Rules (this repository is public)

- **No API keys, tokens or passwords in Git.** Keys live in a `.env` kept out of Git (see `.env.example`).
  CI runs `scripts/check_secrets.py`; the data pipeline also refuses text that looks like a credential.
- **Private data never enters this repository**, and weights trained on it are never published.
  See [docs/DATA.md](docs/DATA.md).
- **Never run AI-generated commands.** The model only *proposes*; an allowlist decides what can happen, and
  sensitive actions only open a prefilled screen that the user confirms.
- Servers bind to `127.0.0.1` unless reviewed.
- Never train Zastor on another model's outputs (provider terms forbid it).
- Work happens on branches. No pull requests or releases without the owner's approval.
- Licence of this repository: **not chosen yet** (owner's decision).

## Layout

| Path | What |
|---|---|
| `zastor/tokenizer.py` | byte-level BPE tokenizer, standard library only |
| `zastor/data.py` | corpus with per-document source and licence; open and private kept apart |
| `zastor/secrets.py` | credential patterns (repository scan and data filter) |
| `scripts/check_secrets.py` | fails CI if a file looks like it holds a key |
| `tests/` | `python -m unittest discover -s tests` (no network, no GPU, no dependencies) |
| `docs/` | design and data policy |

## Try it

```bash
python -m unittest discover -s tests
python scripts/check_secrets.py
```

```python
from zastor.tokenizer import Tokenizer
tok = Tokenizer.train(["Bonjour le monde", "Hello world"] * 50, vocab_size=300)
tok.decode(tok.encode("Bonjour Zima")) == "Bonjour Zima"
```
