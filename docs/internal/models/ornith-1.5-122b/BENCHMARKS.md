# Ornith 1.5 122B benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory. Gufo versus llama.cpp
`68d9053a`, the revision Strycast pins, on `Ornith-1.5-122B-Q4_K_M.gguf`
([files and revisions](README.md)). HTTP through `tools/bench/model-bench.py`,
greedy, thinking off.

The Gufo rows were measured on December 21, 2026 with the rebase onto Gufo
v0.44.0 (`5ba20182`), on the prompts of v0.44's model-bench, so the MTP rows
are not comparable with the October 29 ones (Strycast `03ba946d`, on Gufo
v0.26.0). The llama.cpp rows are the October 28 measurements, compiled with
host ROCm 7.2.2 and the pinned recipe's `--amdgpu-unroll-threshold-local=600`
HIP flag ([builds](artifacts/model-identities.json)).

Gufo drafts 2 MTP tokens from the GGUF's own MTP layer. llama.cpp's
`draft-mtp` loads the whole 72 GiB GGUF a second time as its draft model,
which does not fit in 128 GB, so its MTP cells are N/A.

Positive gain favors Gufo.
[Quality and measurement details](QUALITY.md)

## Single user, autoregressive

Approximately pp2048 / tg128; depth is the cached prefix in tokens. Depth
131,072 is not measured yet.

<!-- bench:single-ar-q4km -->
| Ornith 122B Q4_K_M AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1149.65 | 368.06 | +212.4% | 29.92 | 26.70 | +12.1% |
| 4,096 | 1054.74 | 344.41 | +206.2% | 29.16 | 25.92 | +12.5% |
| 8,192 | 986.87 | 327.77 | +201.1% | 28.49 | 25.18 | +13.1% |
| 16,384 | 872.53 | 298.75 | +192.1% | 27.20 | 23.75 | +14.5% |
| 32,768 | 720.10 | 252.70 | +185.0% | 24.98 | 21.48 | +16.3% |
| 65,536 | 529.01 | 193.55 | +173.3% | 21.28 | 18.00 | +18.2% |
| 131,072 | TODO | TODO | TODO | TODO | TODO | TODO |
| 258,048 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar-q4km.svg)

## Single user, MTP

Same workload as above with 2 MTP draft tokens. The mixed rows decode prose,
the repetitive rows copy text. On repetitive text MTP stops paying off
with depth: it is behind AR from 16,384 (20.54 against 21.28 tok/s at
65,536), while mixed decode stays ahead (22.41 at 65,536). llama.cpp's cells
are N/A because its `draft-mtp` loads the whole GGUF again as the draft model,
which does not fit.

<!-- bench:single-drafter-mtp-q4km -->
| Ornith 122B Q4_K_M MTP<br>Depth (tokens) | Gufo pp (tok/s) | Gufo tg mixed (tok/s) | llama.cpp AR tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp AR tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1142.49 | 32.34 | N/A | N/A | 32.54 | N/A | N/A |
| 4,096 | 1029.50 | 31.29 | N/A | N/A | 28.56 | N/A | N/A |
| 8,192 | 962.06 | 32.76 | N/A | N/A | 33.81 | N/A | N/A |
| 16,384 | 857.69 | 27.38 | N/A | N/A | 32.78 | N/A | N/A |
| 32,768 | 711.45 | 26.07 | N/A | N/A | 22.75 | N/A | N/A |
| 65,536 | 520.82 | 20.72 | N/A | N/A | 19.92 | N/A | N/A |
| 131,072 | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| 258,048 | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, MTP](artifacts/charts/single-drafter-mtp-q4km.svg)

## Loading time

<!-- bench:loading -->
| Ornith 122B<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Q4_K_M | 31.75 | 19.85 | -37.5% |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

Gufo holds 10 to 12 GiB more than llama.cpp at these context settings.

<!-- bench:memory-q4km -->
| Ornith 122B Q4_K_M AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 81.55 | 71.15 | -12.8% |
| 16K prefix, pp4096 + tg128 | 83.67 | 71.15 | -15.0% |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory-q4km.svg)

## Earlier measurements

The sections below were measured October 21 to 23, 2026 on the gufo-org
#299 base, before the rebase onto Strycast, and are kept for the MTP and
weight-placement results they record.

### MTP draft depth

Fresh server per arm, six prompts of 256 tokens at temperature 0, thinking
off, 4 GiB RAM cache.

| Draft tokens | Median 256-token decode | Accepted |
| ---: | ---: | ---: |
| 2 | 8364 ms (30.6 t/s) | 1218 / 2162 (56.3%) |
| 3 | 8629 ms (29.7 t/s) | 1286 / 2614 (49.2%) |

Replies were identical across all arms. MTP-off tg128 on the same build was
about 27.3 t/s.

### Sampled requests with MTP

Six prompts of 256 tokens at temperature 0.6, top-p 0.95, top-k 20, fixed
seeds, thinking off; the 12-token first prompt is excluded. Median decode rate
after the first token.

| Build | Draft tokens | Decode (t/s) | Drafts accepted |
| --- | ---: | ---: | ---: |
| Without sampled proposals (no drafts) | 2 | 26.7 | none |
| With sampled proposals | 2 | 31.4 | 637 / 1102 (58%) |
| MTP off | | 27.8 | |

### First token after load

Three fresh loads per arm, eight chat requests each (six distinct prompts of
16 to 19 tokens, two exact repeats), MTP depth 2.

| Weights | Load | Uncached first token, median / p90 / max | Over 1 s |
| --- | ---: | ---: | ---: |
| Registered host copy | 29 to 35 s | 282 / 633 / 1077 ms | 2 of 18 |
| Device memory | 21 to 23 s | 285 / 356 / 497 ms | 0 of 18 |

With the registered copy, each slow request coincided with kernel compaction
migrating pages (up to 2.4 million pages in one 6 s stall). In those windows
one routed-expert GEMM that normally takes about 1 ms ran for 2 to 7 s. The
device-memory runs had 1.1 million pages migrated during their uncached
requests and no stall. Cache hits answered in 3 to 5 ms in both arms.

## Not measured

- Depth 131,072, single user.
- Concurrency above one session.
