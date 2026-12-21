# Qwen4 35B-A3B on Strix Point (gfx1150, Radeon 890M)

As of December 7, 2026, on **Strix Point — Radeon 890M (`gfx1150`), 32 GB of
unified memory**, built from source for `gfx1150` (ROCm toolchain, not the Nix
build above). These are a separate data point; compare within this section, not
against the Strix Halo tables.

The PLE n-gram table is read from disk per token, so the weights sit in GTT while
the table stays on SSD. That lets **112k context × 1 session fit a 32 GiB GTT**:
GTT stays flat at ~31.4 GiB regardless of context (≈1.4 GiB headroom). 256k needs
a ≥40 GiB cap (`ttm.pages_limit`).

`gufo bench --n-prompt … --n-gen 128` with MTP, context sized to the sweep:

| Prompt (tokens) | Prompt (tok/s) | Prompt (tokens) | Prompt (tok/s) |
| ---: | ---: | ---: | ---: |
| 512 | 591 | 16,384 | 859 |
| 1,024 | 912 | 32,768 | 812 |
| 2,048 | 943 | 49,152 | 776 |
| 4,096 | 951 | 65,536 | 750 |
| 8,192 | 901 | 98,304 | 705 |

`tg128` is 28.1 tok/s; MTP keeps 67.7% of drafts. Raw prefill peaks ~950 at 2–4k
and declines to ~705 at 98k.

Real prose through the HTTP server (112k context, 1 session), fresh prompts:

| Prompt (tokens) | Prompt (tok/s) | Generation (tok/s) | MTP kept |
| ---: | ---: | ---: | ---: |
| 605 | 382 | 26.1 | 52.8% |
| 8,374 | 540 | 31.0 | 64.9% |
| 33,679 | 754 | 32.3 | 67.0% |
| 65,742 | 690 | 30.0 | 64.3% |
| 101,470 | 655 | 28.6 | 62.3% |

A fresh 112k prompt costs ~3 min of prefill; appended turns reuse the KV and stay
cheap (~33 s even at 100k total context).
