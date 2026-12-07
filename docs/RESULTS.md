# Results

Nothing here has been measured on real data yet. This page is filled in from `results.json` files and the table
printed by `notebooks/kaggle_compare.ipynb`. Numbers are never written here from memory or from smoke tests.

## Milestone 3: GRU vs GRU + dense FFN vs MoE-GRU

Held-out Wikipedia introductions, English and French, in **bits per byte** (lower is better). Same data, same
tokenizer, same steps and seed for all rows.

| model | parameters | used per token | steps | en | fr | all |
|---|---|---|---|---|---|---|
| gru | not run | | | | | |
| dense | not run | | | | | |
| moe | not run | | | | | |

How to read it: compare `moe` with `dense` (equal compute per token) first, then with `gru`. One seed: treat
differences under about 0.02 bits/byte as noise. If the experts collapsed (one expert takes nearly every token), say so
here.

## Smoke tests (not results)

Runs on a 786-token fixture only check that the code works. Their scores say nothing about the models.
