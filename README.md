# Zastor

Zastor is **Zima's own language model**, built from scratch: tokenizer, architecture, training, evaluation,
retrieval (RAG) and inference. It is a general assistant in English and French. It is not a wrapper around
another company's model.

> **Status: milestone 3 of 6.** The code for a GRU baseline, a GRU with a dense feed-forward block, and the MoE-GRU
> exists, with a fair evaluation (bits per byte per language) and a Kaggle notebook to compare them. **There is
> no trained model worth using and no comparison result yet**: it needs real open data and a GPU. Nothing has
> run on a GPU, and only tiny smoke tests have run here.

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
| `zastor/model.py` | GRU baseline language model (PyTorch) |
| `zastor/moe.py` | GRU + dense FFN, and the MoE-GRU (router, experts, balance loss) |
| `zastor/evaluate.py` | held-out evaluation per language, in bits per byte |
| `zastor/train.py` | deterministic, resumable training loop; safe checkpoints |
| `zastor/data.py` | corpus with per-document source and licence; open and private kept apart |
| `zastor/secrets.py` | credential patterns (repository scan and data filter) |
| `scripts/check_secrets.py` | fails CI if a file looks like it holds a key |
| `scripts/fetch_wikipedia.py` | small CC-BY-SA sample of Wikipedia intros (run where the network allows it) |
| `scripts/train.py` | tokenizer + training from the corpus or a text file; re-run to resume |
| `tests/` | `python -m unittest discover -s tests` (no network, no GPU; PyTorch tests need torch) |
| `docs/` | design and data policy |

## Try it

```bash
python -m unittest discover -s tests        # PyTorch tests are skipped if torch is not installed
python scripts/check_secrets.py

# with PyTorch installed:
python scripts/fetch_wikipedia.py --lang en --articles 2000   # and --lang fr
python scripts/train.py --data data --out checkpoints/gru                      # baseline
python scripts/train.py --data data --out checkpoints/moe --arch moe --experts 8   # MoE-GRU
```

```python
from zastor.tokenizer import Tokenizer
tok = Tokenizer.train(["Bonjour le monde", "Hello world"] * 50, vocab_size=300)
tok.decode(tok.encode("Bonjour Zima")) == "Bonjour Zima"
```
