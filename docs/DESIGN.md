# Zastor design and decisions

Decisions are the owner's, from the planning conversation of 7 December 2026. Status words: **done**,
**planned**, **open**.

## Decisions

| Decision | Detail |
|---|---|
| Standalone model | Zastor is its own model, built from scratch, not an API wrapper |
| Architecture | MoE and GRU. Start from a small baseline and measure; keep what scores best |
| Scope | General assistant, English and French |
| Data | Open-licence datasets plus private data, kept apart ([DATA.md](DATA.md)) |
| Compute | Free GPUs (Kaggle, Colab) in small restartable runs; CPU for tiny tests |
| Fallback | An external model (Claude or Gemini) may answer when Zastor is unsure. Off by default, behind one swappable interface, never receives private data without approval, and its answers are **never** used as training data |
| Integration | Later: the Zima layer (allowlist, `/v1/ask`) connects phone, desktop and Telegram |

## Architecture notes

- A **GRU** is recurrent: cheap, constant memory per token, good for a phone, weaker than attention at
  recalling facts. **MoE** adds capacity for similar compute, since only some experts run per token.
- Plan: GRU baseline (about 20 to 60M parameters), then a MoE-GRU variant, then possibly a hybrid with a few
  attention layers. Compare on one evaluation set; do not choose by hunch.
- Facts should come from **RAG**, not from the weights of a tiny model.
- The model proposes; the allowlist decides. The existing allowlist and `/v1/ask` contract of the Android
  backend (`zima-launcher/backend`) will be reused for the Zima layer.

## Milestones

| # | What | Status |
|---|---|---|
| 0 | Repository skeleton, secret scan in CI, `.gitignore`, licence policy | **done** |
| 1 | Own BPE tokenizer, data pipeline with licence tracking | **done** (tokenizer training is the simple version: fine for a sampled corpus, will need a faster implementation or sampling for very large data) |
| 2 | GRU baseline model in PyTorch, tiny CPU training run | **done as code** (model, resumable loop, tests, scripts). **Not yet trained on real data**: the cloud session cannot reach any dataset host, so only a smoke test on a few-KB fixture was run |
| 3 | MoE-GRU variant, evaluation set, comparison table | planned |
| 4 | Free-GPU notebooks with checkpoints | planned |
| 5 | RAG over documents, fallback interface | planned |
| 6 | The Zima layer: allowlist, `/v1/ask`, phone, desktop, Telegram | planned |

## Environment note

The cloud session's network allows package registries only. Dataset hosts (Hugging Face, Wikipedia,
Gutenberg) are blocked there, and a request to allow `en`/`fr.wikipedia.org` was declined. Real data has to
be fetched where the network allows it: the owner's computer, Kaggle or Colab.

## Open

- Which open datasets exactly, and a licence check for each.
- What the private data is and where it lives.
- Licence for this repository.
- Whether the fallback is Claude, Gemini, or both.
- Evaluation: which benchmarks, in English and in French.
