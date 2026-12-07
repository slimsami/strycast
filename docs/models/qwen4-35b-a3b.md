# Qwen4 35B-A3B

Qwen4 35B-A3B is a mixture-of-experts model that reads text and images and
writes text: 40 layers, a 2048-wide stream and 256 experts, 8 of them per
token. Gufo runs its Q4 GGUF, optionally with the model's own multi-token
prediction (MTP) head.

> All performance figures on this page are on **Strix Halo (`gfx1151`, 128 GB)**
> unless a section is explicitly labeled **Strix Point (`gfx1150`, Radeon 890M)**.

## Files

| File | Needed for |
| --- | --- |
| `UD-Q4_K_XL/*` (two shards) | Text, and the model's MTP head |
| `mmproj-BF16.gguf` | Images |
| `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | A separate MTP head (optional; see [Two MTP heads](#two-mtp-heads)) |

```sh
gufo model install qwen4-35b-a3b-q4
```

It installs the weights and the image projector.

## Run

Pass the model ID, or the path of the first shard; Gufo finds the other.
The weights carry the model's multi-token prediction (MTP) head, so
`--speculative mtp` needs no other file:

```sh
gufo chat --model qwen4-35b-a3b-q4
gufo serve llm --model qwen4-35b-a3b-q4 --speculative mtp \
  --sessions 2 --context 32768
```

`gufo bench` and `gufo prompt` take the head from `--mtp-model`: pass the
model's first shard to use its own.

## Two MTP heads

Qwen4 35B-A3B can draft with either of two MTP heads, with the same results:
the model checks every drafted token, so greedy output matches AR with both.

| Head | Where | Option | Generation (tok/s) | Drafts kept |
| --- | --- | --- | ---: | ---: |
| Built in (recommended) | `blk.40` of the weights | none, or `--mtp-model` set to the first shard | 82.1 | 56% |
| Separate | `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | `--mtp-model PATH` | 75.9 | 51% |

As of December 4, 2026, `gufo bench -p 2048 -n 128` on Strix Halo (`gfx1151`, 128 GB). The built-in
head is Q5_K in the GGUF; Gufo converts it to Q8_0 at load, so both heads cost
the same per draft, and the built-in one proposes tokens the model keeps more
often. The separate file is only needed by tools that cannot read the head
from the weights.

## Decoding and thinking

Qwen4 has no DFlash2 drafter yet; use AR or MTP. Its chat format differs from
Qwen3.8's: the reasoning effort is `low`, `high` (the default) or `xhigh`,
and turning thinking off sets it to `off`. Gufo maps `--reasoning-effort
minimal` and `low` to `low`, `medium` and `high` to `high`, and higher
efforts to `xhigh`.

## Performance

As of December 4, 2026, on Strix Halo (`gfx1151`, 128 GB), one user, 2,048-token prompts:

| Cached prefix (tokens) | Prompt (tok/s) | Generation, AR (tok/s) |
| ---: | ---: | ---: |
| 0 | 3,336 | 58.2 |
| 8,192 | 3,280 | 56.3 |
| 32,768 | 3,123 | 56.2 |

With MTP see [Two MTP heads](#two-mtp-heads). For llama.cpp comparisons and
quality measurements see the [benchmarks](../internal/models/qwen4-35b-a3b/BENCHMARKS.md)
and [quality notes](../internal/models/qwen4-35b-a3b/QUALITY.md).

## Strix Point (gfx1150, Radeon 890M)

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
