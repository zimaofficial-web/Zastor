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
| 3 | MoE-GRU variant, evaluation set, comparison table | **done as code** (`zastor/moe.py`, `zastor/evaluate.py`, `notebooks/kaggle_compare.ipynb`, 57 tests). **No comparison result yet**: it needs real data and a GPU, see [RESULTS.md](RESULTS.md) |
| 4 | Free-GPU notebooks with checkpoints | planned |
| 5 | RAG over documents, fallback interface | planned |
| 6 | The Zima layer: allowlist, `/v1/ask`, phone, desktop, Telegram | planned |

## Milestone 3 design

- **Model:** every layer is a GRU (carries the state) followed by a feed-forward block (dense, or a mixture of experts
  with top-k routing). Residual connections and pre-norm around both. The recurrent state stays small and fixed.
- **Three models, compared fairly:** `gru` (baseline), `dense` (GRU + dense FFN with the compute of the MoE, the
  control) and `moe`. Same data, same tokenizer, same steps, same seed.
- **Evaluation set:** about 5% of the *documents*, chosen by a hash of the document id (both languages included,
  never trained on, never used for the tokenizer). Scored per language in **bits per byte**, which does not depend on
  the tokenizer. A first version of the training script held out the last 5% of the token stream instead, which was
  French only; that was fixed in milestone 3, and scores from before it are not comparable.
- **Expert collapse:** a load-balancing loss (weight 0.01) keeps experts in use, and the training log shows the
  smallest and largest expert share. Reported losses never include it.
- **Limits:** experts run in a Python loop (fine for research, not fast); no capacity limit or token dropping; a
  single seed per comparison. MoE keeps all experts in memory, which matters on a phone.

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
