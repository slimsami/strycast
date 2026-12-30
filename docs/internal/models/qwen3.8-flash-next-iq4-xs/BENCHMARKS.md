# Qwen3.8 Flash-Next UD-IQ4_XS benchmarks

[Quality and measurement details](QUALITY.md#benchmark-method) · [Model identities](artifacts/model-identities.json)

## Current stack: 128 GB Halo, December 30, 2026 (Gufo-only)

Gufo-only current-stack snapshot on a 128 GB Halo host (`memoryTotalBytes`
131,203,813,376 bytes), measured with the deployed Gufo binary `298b838` from
Strycast `0.44.0-strycast.1`, the four-shard Hugging Face main Unsloth
Dynamic 3.1 `UD-IQ4_XS` build (93,672,359,738 bytes, 87.24 GiB total; not the
pinned three-shard revision `38bb39ee9782`), greedy thinking-off requests,
context capacity 262,144, and greedy repeats. The shared Q8_0 MTP predictor is
unchanged; DFlash2 is the experimental `incoai` Q4_K_M override.

Changed variables against the historical 96 GB tables, listed separately and
not treated as a controlled causal "128 GB vs 96 GB" comparison:

- **Host:** 128 GB Halo vs 96 GB GMKtec Evo-X2; recorded `memoryTotalBytes`
  131,203,813,376 vs 99,804,033,024; kernel `7.0.0-48-generic` vs
  `7.0.0-38-generic`; compiler GCC 16.2.0 vs GCC 15.3.0; recorded GPU compute
  units 40 vs 20.
- **Engine:** Gufo `298b838` (Strycast image `0.44.0-strycast.1`) vs Gufo
  `274e0ba0`; no llama.cpp rerun for these tables (llama.cpp reference cells
  appear only in the historical snapshot).
- **Model:** four-shard Hugging Face main Dynamic 3.1 `UD-IQ4_XS` vs pinned
  three-shard revision `38bb39ee9782`; same shared-Q8_0 MTP file; DFlash2
  `Q4_K_M` added as an experimental override.
- **Method:** 3 repetitions per single/multi point (mean ± sample sd for single
  user; 3-round mean for multi-user), cold loading eviction with unprivileged
  `posix_fadvise(DONTNEED)` on the model/drafter/mmproj files, and AR
  memory-table runs with `GUFO_HIP_LIBRARY=/opt/rocm/lib/libamdhip64.so`.
  Memory monitoring sampled device-global HIP `hipMemGetInfo` used memory and
  host `MemTotal - MemAvailable` used memory every 0.05 s per printed pass;
  worst overall peaks were 93.683 GiB HIP and 101.33 GiB system, with swap 0.

Caveats:

- **Support status is unchanged.** The repository documentation still
  describes the Dynamic 3.1 `UD-IQ4_XS` build as unsupported and rejected when
  probing; this `0.44.0` stack loaded and ran the four-shard HF main build for
  these measurements, and that evidence does not flip the documented support
  status.
- **DFlash2 is experimental here.** It is an override in these runs, not the
  canonical `bench.json` configuration (which sets MTP). Strycast's repetition
  workload did not collapse with MTP or DFlash2; an earlier 30× repeated-sentence
  collapse was not reproduced.
- **Quality evidence is separate.** The quantization, kernel and functional
  evidence in [Quality](QUALITY.md) remains for the pinned three-shard build and
  was not re-run on the four-shard Dynamic 3.1 build.
- Depth `258,048` is the deepest 4K-aligned cached prefix that fits the native
  262,144 context with the measured turn and depth tolerance.

### Single user, autoregressive

Approximately pp2048 / tg128; depth is the cached prefix in tokens; context
capacity 262,144. Values are mean ± sample sd over 3 repetitions.

<!-- bench:single-128gb-ar -->
| Depth (tokens) | Prefill (tok/s) | Decode (tok/s) |
| ---: | ---: | ---: |
| 0 | 1,650.79 ± 118.55 | 32.68 ± 0.04 |
| 4,096 | 1,520.66 ± 6.83 | 32.63 ± 0.01 |
| 8,192 | 1,498.48 ± 13.22 | 32.61 ± 0.01 |
| 12,288 | 1,501.38 ± 15.56 | 32.60 ± 0.02 |
| 16,384 | 1,496.48 ± 21.43 | 32.61 ± 0.04 |
| 32,768 | 1,484.22 ± 11.65 | 32.53 ± 0.03 |
| 65,536 | 1,418.13 ± 8.45 | 32.38 ± 0.02 |
| 131,072 | 1,414.85 ± 12.93 | 32.10 ± 0.01 |
| 196,608 | 1,378.12 ± 14.17 | 31.85 ± 0.01 |
| 258,048 | 1,357.31 ± 9.00 | 31.63 ± 0.01 |
<!-- /bench -->

### Single user, MTP

Same pp2048 / tg128 shape with the shared-Q8_0 MTP predictor; mixed is prose
and repetitive is the repetition workload. Values are mean ± sample sd over 3
repetitions.

<!-- bench:single-128gb-mtp -->
| Depth (tokens) | mixed Prefill (tok/s) | mixed Decode (tok/s) | repetitive Prefill (tok/s) | repetitive Decode (tok/s) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1,639.89 ± 67.55 | 47.35 ± 1.62 | 1,720.05 ± 87.80 | 148.25 ± 3.01 |
| 4,096 | 1,533.26 ± 2.00 | 50.52 ± 3.15 | 1,533.86 ± 3.00 | 135.28 ± 5.75 |
| 8,192 | 1,506.22 ± 6.32 | 45.93 ± 3.11 | 1,510.15 ± 7.96 | 137.85 ± 5.62 |
| 12,288 | 1,489.29 ± 2.75 | 50.52 ± 3.27 | 1,497.15 ± 4.74 | 132.39 ± 5.53 |
| 16,384 | 1,483.12 ± 6.47 | 52.56 ± 1.60 | 1,490.42 ± 9.82 | 135.18 ± 2.52 |
| 32,768 | 1,441.13 ± 11.12 | 51.19 ± 5.07 | 1,445.49 ± 8.57 | 130.86 ± 3.87 |
| 65,536 | 1,387.01 ± 11.73 | 48.46 ± 0.80 | 1,396.21 ± 31.01 | 130.86 ± 4.65 |
| 131,072 | 1,378.53 ± 4.02 | 51.79 ± 0.22 | 1,385.95 ± 12.07 | 129.05 ± 4.17 |
| 196,608 | 1,351.98 ± 6.98 | 50.62 ± 2.00 | 1,349.67 ± 7.78 | 132.48 ± 0.69 |
| 258,048 | 1,322.59 ± 1.81 | 50.16 ± 3.13 | 1,330.92 ± 5.19 | 128.01 ± 0.89 |
<!-- /bench -->

### Single user, DFlash2

Same pp2048 / tg128 shape with the experimental DFlash2 Q4_K_M override; mixed
is prose and repetitive is the repetition workload. Values are mean ± sample
sd over 3 repetitions.

<!-- bench:single-128gb-dflash2 -->
| Depth (tokens) | mixed Prefill (tok/s) | mixed Decode (tok/s) | repetitive Prefill (tok/s) | repetitive Decode (tok/s) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1,660.70 ± 59.27 | 49.88 ± 2.79 | 1,724.05 ± 90.67 | 141.76 ± 5.08 |
| 4,096 | 1,559.20 ± 1.67 | 49.59 ± 2.57 | 1,544.51 ± 1.77 | 135.72 ± 3.69 |
| 8,192 | 1,533.58 ± 9.66 | 50.04 ± 0.45 | 1,519.79 ± 7.46 | 135.13 ± 2.77 |
| 12,288 | 1,523.49 ± 10.67 | 51.48 ± 2.15 | 1,519.10 ± 3.75 | 135.38 ± 2.77 |
| 16,384 | 1,506.94 ± 11.78 | 51.54 ± 0.63 | 1,500.19 ± 9.48 | 135.73 ± 1.51 |
| 32,768 | 1,475.98 ± 18.27 | 50.72 ± 1.89 | 1,460.92 ± 13.18 | 136.99 ± 8.05 |
| 65,536 | 1,409.54 ± 10.08 | 50.16 ± 3.41 | 1,405.51 ± 15.48 | 132.38 ± 13.78 |
| 131,072 | 1,402.01 ± 15.36 | 54.52 ± 3.10 | 1,386.19 ± 11.94 | 129.16 ± 0.43 |
| 196,608 | 1,366.52 ± 9.64 | 49.52 ± 2.77 | 1,354.16 ± 9.27 | 129.78 ± 6.86 |
| 258,048 | 1,334.78 ± 15.95 | 49.56 ± 1.38 | 1,315.05 ± 15.57 | 127.03 ± 4.08 |
<!-- /bench -->

### Multiple users, autoregressive

Same pp2048 prose prompt, tg128, context 4,096 per user. All sessions are
prefilled before timed decoding; aggregate decode sums individual request decode
rates and is averaged over 3 rounds per concurrency level. Batched-wN execution
plans were used (`batched-w8` at C8); completions matched the AR reference
(`exactRate=1.0`) at every concurrency.

<!-- bench:multi-128gb-ar -->
| Concurrent requests | Aggregate decode (tok/s) |
| ---: | ---: |
| 1 | 32.79 |
| 2 | 56.95 |
| 4 | 90.47 |
| 6 | 109.39 |
| 8 | 121.18 |
<!-- /bench -->

### Multiple users, MTP

Same pp2048 mixed/repetitive prompts, tg128, context 4,096 per user. Aggregate
decode sums individual request decode rates and is averaged over 3 rounds per
concurrency level; completion exactness matched the AR reference at every
concurrency.

<!-- bench:multi-128gb-mtp -->
| Concurrent requests | mixed Aggregate decode (tok/s) | repetitive Aggregate decode (tok/s) |
| ---: | ---: | ---: |
| 1 | 49.44 | 149.52 |
| 2 | 79.06 | 153.99 |
| 4 | 108.65 | 178.65 |
| 6 | 125.12 | 182.37 |
| 8 | 135.09 | 186.18 |
<!-- /bench -->

### Multiple users, DFlash2

Same pp2048 mixed/repetitive prompts, tg128, context 4,096 per user. Aggregate
decode sums individual request decode rates and is averaged over 3 rounds per
concurrency level; completion exactness matched the AR reference at every
concurrency.

<!-- bench:multi-128gb-dflash2 -->
| Concurrent requests | mixed Aggregate decode (tok/s) | repetitive Aggregate decode (tok/s) |
| ---: | ---: | ---: |
| 1 | 52.73 | 146.66 |
| 2 | 79.51 | 154.33 |
| 4 | 110.02 | 177.56 |
| 6 | 122.04 | 179.97 |
| 8 | 135.48 | 181.91 |
<!-- /bench -->

### Loading time

C1, context capacity 262,144. Cold target and sidecar/drafter files to HTTP
readiness; page cache was evicted with unprivileged
`posix_fadvise(DONTNEED)` on the model, drafter and mmproj files (method
difference from the historical drop-caches loading row). One sample per drafter.

<!-- bench:loading-128gb -->
| Drafter | Ready (s) |
| --- | ---: |
| mtp | 15.92 |
| dflash2 | 15.78 |
<!-- /bench -->

### Memory occupation

C1, context capacity 262,144, AR. Values are the table's in-request peak
device-global HIP `hipMemGetInfo` used memory (GiB). Per-pass monitoring peaks
were: `pp2048 + tg128` 75.82 GiB HIP / 78.57 GiB system used;
`16K prefix, pp4096 + tg128` 76.94 GiB HIP / 84.12 GiB system used; swap 0.

<!-- bench:memory-128gb -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| pp2048 + tg128 | 71.20 |
| 16K prefix, pp4096 + tg128 | 76.94 |
<!-- /bench -->

## Historical pinned snapshot: 96 GB host, November 9, 2026

> **Historical snapshot (not an error).** The tables in this section are the
> originally published 96 GB pinned three-shard snapshot, kept unchanged for
> provenance. They predate the current-stack 128 GB Gufo-only tables above and
> differ in host memory, host software, engine revision, model build, available
> drafters and measurement method. Compare within a snapshot; do not read the
> differences as a controlled causal effect of 128 GB vs 96 GB alone.

GMKtec Evo-X2, AMD Strix Halo `gfx1151` with 96 GB unified memory (about 92
GiB usable), Ubuntu 24.04, `powersave` governor. Unsloth `UD-IQ4_XS` target
at revision `38bb39ee9782` with the shared-Q8_0 MTP predictor; adaptive
drafting. HTTP, greedy, thinking off, one sample per point.
Strycast `274e0ba0` (November 9, 2026); llama.cpp `68d9053a` AR and `6fcaa16f`
MTP (November 2), each from Strycast's pinned recipe with one fix (see
[Quality](QUALITY.md#benchmark-method)). Positive gain favors Strycast.
llama.cpp cells are host-limited on this machine: AR used up to 5.7 GiB of
swap at 128K, and MTP used swap at every depth and filled the 8 GiB swap at
64K and 128K. A machine with more memory may differ most there.

## Single user, autoregressive

Approximately pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar -->
| Flash-Next IQ4_XS AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1876.70 | 542.70 | +245.8% | 30.97 | 22.46 | +37.9% |
| 4,096 | 1786.60 | 502.28 | +255.7% | 30.94 | 21.69 | +42.6% |
| 8,192 | 1770.33 | 472.54 | +274.6% | 30.89 | 21.04 | +46.8% |
| 12,288 | 1714.22 | 437.07 | +292.2% | 30.95 | 20.33 | +52.2% |
| 16,384 | 1699.29 | 411.06 | +313.4% | 30.90 | 19.65 | +57.3% |
| 32,768 | 1647.00 | 335.69 | +390.6% | 30.38 | 17.66 | +72.0% |
| 65,536 | 1573.71 | 245.56 | +540.9% | 30.75 | 12.68 | +142.5% |
| 131,072 | 1476.13 | 158.31 | +832.4% | 30.48 | 8.77 | +247.5% |
| 258,048 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar.svg)

## Single user, MTP

pp is the highest measured rate per engine and depth across mixed/repetitive
text, including Strycast's predictor catch-up. llama.cpp's MTP text matches
its AR text only at depth 0.

<!-- bench:single-drafter-mtp -->
| Flash-Next IQ4_XS MTP<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1769.81 | 490.56 | +260.8% | 42.08 | 30.27 | +39.0% | 161.75 | 44.00 | +267.6% |
| 4,096 | 1696.43 | 454.03 | +273.6% | 50.58 | 31.82 | +59.0% | 150.92 | 42.21 | +257.5% |
| 8,192 | 1661.84 | 428.20 | +288.1% | 47.62 | 29.93 | +59.1% | 150.09 | 42.30 | +254.8% |
| 12,288 | 1607.35 | 403.16 | +298.7% | 46.44 | 27.47 | +69.1% | 142.66 | 40.36 | +253.5% |
| 16,384 | 1589.96 | 380.28 | +318.1% | 49.26 | 29.72 | +65.7% | 145.85 | 40.41 | +260.9% |
| 32,768 | 1562.18 | 312.20 | +400.4% | 46.33 | 26.26 | +76.4% | 146.80 | 37.47 | +291.8% |
| 65,536 | 1494.17 | 224.84 | +564.5% | 46.97 | 18.19 | +158.2% | 143.70 | 29.33 | +389.9% |
| 131,072 | 1421.02 | 147.68 | +862.2% | 48.32 | 15.81 | +205.6% | 141.65 | 21.67 | +553.7% |
| 258,048 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, MTP](artifacts/charts/single-drafter-mtp.svg)

## Multiple users, autoregressive

Same pp2048 prose prompt as single-user d0, tg128, context 4096 per user.
All sessions prefilled before timed decoding; throughput sums individual rates.

<!-- bench:multi-ar -->
| Flash-Next IQ4_XS AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 30.99 | 23.10 | +34.2% |
| 2 | 55.51 | 36.48 | +52.2% |
| 4 | 93.49 | 56.78 | +64.7% |
| 6 | 119.97 | 61.84 | +94.0% |
| 8 | 136.49 | 73.69 | +85.2% |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar.svg)

## Multiple users, MTP

Same pp2048 mixed/repetitive prompts as single-user d0, tg128, context 4096
per user. All sessions prefilled before timed decoding; rates sum individual
request decode rates.

<!-- bench:multi-drafter-mtp -->
| Flash-Next IQ4_XS MTP<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 41.86 | 31.03 | +34.9% | 162.49 | 44.07 | +268.7% |
| 2 | 70.70 | 40.60 | +74.1% | 172.69 | 50.89 | +239.3% |
| 4 | 108.36 | 45.97 | +135.7% | 217.27 | 49.86 | +335.8% |
| 6 | 128.08 | 53.66 | +138.7% | 236.63 | 51.15 | +362.6% |
| 8 | 142.68 | 65.76 | +117.0% | 252.61 | 57.53 | +339.1% |
<!-- /bench -->

![Multiple users, MTP](artifacts/charts/multi-drafter-mtp.svg)

## Loading time

C1, context capacity 262144. Cold target and sidecar files to HTTP
readiness. Strycast loads with MTP; llama.cpp with MTP was OOM-killed while
loading at this capacity, so its cell is AR, without the sidecar.

<!-- bench:loading -->
| Flash-Next IQ4_XS<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| IQ4_XS | 11.79 | 32.15 | +172.7% |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

C1, context capacity 133121, AR. Peak memory reported by HIP. llama.cpp also
held about 28.6 GiB of anonymous host memory, which this counter does not
include.

<!-- bench:memory -->
| Flash-Next IQ4_XS AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 75.29 | 71.76 | -4.7% |
| 16K prefix, pp4096 + tg128 | 77.03 | 72.09 | -6.4% |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory.svg)
