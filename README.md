# Zastor

Zastor is **Zima's own language model**, built from scratch: tokenizer, architecture, training, evaluation,
retrieval (RAG) and inference. It is a general assistant in English and French. It is not a wrapper around
another company's model.

> **Status: milestone 6 of 6 (server, actions, Telegram, terminal chat; Android client drafted but not compiled).** There is code for the GRU / MoE-GRU models, their evaluation, a Kaggle comparison
> notebook, **retrieval (RAG)** and an **off-by-default fallback interface**. **There is no trained model worth
> using and no comparison result yet**: that needs real open data and a GPU. The fallback providers have never
> talked to a real service. Only tiny smoke tests have run here.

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
| `zastor/rag.py` | passages and BM25 search with sources and licences (standard library) |
| `zastor/assistant.py` | the policy: answer from sources, else (only if allowed) the fallback |
| `zastor/fallback.py` | fallback providers (Gemini, Anthropic); off by default |
| `zastor/server.py` | local-only API: `/v1/ask`, `/v1/action` (token, loopback only) |
| `zastor/actions.py` | action allow-list: proposals for prefilled screens, nothing is run |
| `zastor/telegram.py` | Telegram bot, owner only, text only |
| `clients/android/` | Kotlin client and intent helper for the phone launcher (uncompiled draft, USB tunnel) |
| `zastor/config.py` | settings from the environment or an untracked `.env` |
| `zastor/evaluate.py` | held-out evaluation per language, in bits per byte |
| `zastor/train.py` | deterministic, resumable training loop; safe checkpoints |
| `zastor/data.py` | corpus with per-document source and licence; open and private kept apart |
| `zastor/secrets.py` | credential patterns (repository scan and data filter) |
| `scripts/check_secrets.py` | fails CI if a file looks like it holds a key |
| `scripts/fetch_wikipedia.py` | small CC-BY-SA sample of Wikipedia intros (run where the network allows it) |
| `scripts/build_index.py` | build the search index from the corpus (open and private kept in separate files) |
| `scripts/chat.py` | terminal chat with Zima (desktop front end) |
| `scripts/serve.py` | run the local API (and the Telegram bot) |
| `scripts/ask.py` | ask a question; shows the sources and whether anything left this machine |
| `scripts/train.py` | tokenizer + training from the corpus or a text file; re-run to resume |
| `tests/` | `python -m unittest discover -s tests` (no network, no GPU; PyTorch tests need torch) |
| `docs/` | design and data policy |

## Try it

```bash
python -m unittest discover -s tests        # PyTorch tests are skipped if torch is not installed
python scripts/check_secrets.py

python scripts/build_index.py --data data
python scripts/ask.py "What is the capital of France?"       # sources only; nothing leaves this machine
python scripts/ask.py "..." --allow-fallback                 # this one question may go to the fallback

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
