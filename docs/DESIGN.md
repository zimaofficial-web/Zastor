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
| 5 | RAG over documents, fallback interface | **done as code** (`zastor/rag.py`, `zastor/fallback.py`, `zastor/assistant.py`, scripts, tests). The fallback providers have **never talked to a real service** (no key, no network here): see "Milestone 5 design" |
| 6 | The Zima layer: allowlist, `/v1/ask`, phone, desktop, Telegram | **server, actions and Telegram done as code**; the phone and desktop apps are not built (see "Milestone 6 design") |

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

## Milestone 5 design

- **RAG** (`zastor/rag.py`, standard library only): documents are cut into passages (paragraph and sentence
  borders, small overlap) and ranked with BM25. Each passage keeps its source and licence, so every answer can
  cite where it came from. No model is involved, so it works offline on the phone. `coverage` (0 to 1, how much of the
  question a passage covers, weighting rare words more) is the signal for "I have a source" or "I don't".
- **Answering from sources** (`zastor/assistant.py`): by default *extractive*: the answer is the matching
  sentences quoted with [n] citations, so it cannot invent anything. When Zastor's own model is good enough, a
  `generator` can write the answer from the passages instead.
- **Fallback** (`zastor/fallback.py`): one interface, Gemini (standard library, ported from the launcher) and
  Anthropic (the official SDK, imported only when used). **Off by default.** It is used only when (1) the owner
  set `ZASTOR_FALLBACK` in an untracked `.env`, (2) the user allowed it for *that* question, and (3) Zastor has no
  source. Private passages are not sent unless allowed separately; text that looks like a credential is never
  sent; the answer reports what was sent as counts, never text.
- **No training on outside answers:** `Corpus.add` refuses text labelled as fallback or model output, in both
  corpora. The assistant has no path that writes to a corpus.
- **Prompt injection:** retrieved text is treated as data: control tokens and tags that could close the quoted
  block are stripped, and the fallback's system prompt says passages are untrusted. The answer is text only.
  Actions stay behind the allowlist (milestone 6).
- **Known limits:** BM25 matches words, not meaning (no stemming across languages: "capital" does not match
  "capitale"); a question in French finds French passages. The extractive answer quotes sentences, it does not
  summarise. Coverage thresholds (0.6) are a first guess, not tuned on data. The Anthropic adapter defaults to
  `claude-opus-5-5` and the server-side refusal fallback (`ZASTOR_ANTHROPIC_REFUSAL_FALLBACK=0` turns it off);
  `ZASTOR_ANTHROPIC_MODEL` can name a cheaper model.

## Milestone 6 design

- **`zastor/server.py`** (standard library): `POST /v1/ask`, `POST /v1/action`, `GET /v1/health`. It refuses any
  address except 127.0.0.1 / ::1 (no override: opening it up needs a review), needs `ZASTOR_TOKEN` (16+ characters,
  constant-time compare), rejects requests with an `Origin` header or a non-loopback `Host` (browser pages, DNS
  rebinding), sends no CORS headers, caps bodies at 16 KB and logs no request lines. Private search and
  private-to-fallback are available only if the server was started with `--allow-private` *and* the request asks.
- **`zastor/actions.py`**: the allow-list is `/call`, `/sms`, `/email`, `/open`. Each returns a *proposal*
  (`tel:`, `sms:`, `mailto:`, `https:` URI, `needs_confirmation` always true) for a prefilled screen; the module
  has no way to run, send or fetch anything (a test checks that). Proposals come only from a command the user typed:
  answers, retrieved text and fallback output are never parsed for actions. `/open` is off until the owner lists
  hosts in `ZASTOR_OPEN_HOSTS`. Control characters are rejected so a subject cannot smuggle mail headers.
- **`zastor/telegram.py`**: answers only the owner's id in a private chat; everyone else is ignored silently.
  Text only, no markup. Plain text never uses the fallback; `/outside <question>` does, for that question.
  Actions are written out as text for the owner to open on their phone. The bot token is read from the
  environment or the untracked `.env`.
- **Run it:** `ZASTOR_TOKEN=... python scripts/serve.py [--telegram]`.
- **Phone client:** drafted in `clients/android/` (Kotlin: `ZastorClient`, `ProposalIntents`) and reached over a USB
  `adb reverse` tunnel, so nothing is exposed to the network. **Never compiled** and not yet copied into the launcher;
  `tests/test_android_client.py` only checks its field names and rules against the real API. See `clients/android/README.md`,
  which also lists where the launcher's current `perform()` differs from the confirm-first rule.
- **Desktop:** `zastor/chat.py` and `scripts/chat.py`, a terminal chat against the local API (token from the environment or `.env`).
  Plain text stays on Zastor's sources; `/outside` allows the fallback for that question; action proposals are shown
  and only `mailto:` / `https:` can be opened on the computer, after a `y`. Not built: a windowed or web UI (a web page
  would need the server to accept an `Origin` header, which needs a review).
  The action allow-list is new: the launcher backend's list (and its docs) was not available in this
  environment, so it was not reused. Compare it with that list before relying on it.
- **Limits:** one shared token, no per-device keys, no rate limiting, no TLS (loopback only); Telegram traffic
  passes through Telegram's servers, so use it for questions you would accept sending there.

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
