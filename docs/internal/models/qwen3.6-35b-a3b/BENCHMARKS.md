# Qwen3.6 35B-A3B benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory. Gufo (Strycast on Gufo
v0.44.0, ROCm 10.1 toolchain) versus llama.cpp `b11069` (`68d9053a`,
pinned ROCm 7.2.3 toolchain).
Targets are the Unsloth UD-Q4_K_XL / UD-Q6_K_XL / UD-Q8_K_XL files and the
lmstudio-community Q4_K_M; DFlash2 uses the aminya Q8_0 draft and MTP uses each
Unsloth target's own head (Q4_K_M has none) ([files and
revisions](README.md)). HTTP, greedy, thinking off.

The Gufo rows were measured on December 21, 2026 with the rebase onto Gufo
v0.44.0 (`5ba20182`), on the prompts of v0.44's `tools/bench/model-bench.py`:
every depth up to 65,536 on every target and 131,072 on UD-Q6_K_XL. The other
targets' 131,072 rows are still the October 29 measurements on Gufo v0.26.0
(Strycast `03ba946d`). The new prompts change what the drafters accept, so the
speculative rows are not comparable with the October ones. The llama.cpp rows
are the October 25 and 27 measurements
([builds](artifacts/model-identities.json)).

Gufo drafts up to 7 DFlash2 tokens with its adaptive controller and 2 MTP
tokens; llama.cpp uses its default of 3 for both modes. Its repetitive MTP
rows therefore accept up to 2.88 tokens per step against Gufo's 1.91.

Every multi-user Gufo DFlash2 and MTP completion matches the same prompt
decoded alone with AR. Single-user rows are not compared that way: a
speculative run caches one token less of the prefix than AR, and on v0.44's
prompts the two prefill splits round apart from 8,192 tokens of depth on (the
Strycast build before the rebase gives the same completions; see
[Quality](QUALITY.md#benchmark-output-consistency)).

Positive gain favors Gufo.
[Quality and measurement details](QUALITY.md) · [Model identities](artifacts/model-identities.json)

## Single user, autoregressive

Approximately pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar-q4 -->
| Qwen35B-A3B Q4 AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3460.88 | 1406.89 | +146.0% | 60.90 | 52.88 | +15.2% |
| 4,096 | 3185.06 | 1292.78 | +146.4% | 59.34 | 51.45 | +15.3% |
| 8,192 | 2926.57 | 1198.97 | +144.1% | 58.12 | 50.44 | +15.2% |
| 12,288 | 2725.47 | 1116.84 | +144.0% | 56.81 | 49.38 | +15.0% |
| 16,384 | 2552.61 | 1049.84 | +143.1% | 55.99 | 48.43 | +15.6% |
| 32,768 | 2034.12 | 846.06 | +140.4% | 51.81 | 45.13 | +14.8% |
| 65,536 | 1441.42 | 611.04 | +135.9% | 45.03 | 39.44 | +14.2% |
| 131,072 | 890.15 | 395.50 | +125.1% | 35.84 | 31.57 | +13.5% |
| 258,048 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar-q4.svg)

---

<!-- bench:single-ar-q6 -->
| Qwen35B-A3B Q6 AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3253.43 | 1244.48 | +161.4% | 55.86 | 47.99 | +16.4% |
| 4,096 | 3044.46 | 1175.64 | +159.0% | 54.56 | 47.49 | +14.9% |
| 8,192 | 2795.21 | 1100.87 | +153.9% | 53.62 | 46.87 | +14.4% |
| 12,288 | 2614.58 | 1034.19 | +152.8% | 52.46 | 45.94 | +14.2% |
| 16,384 | 2440.76 | 976.90 | +149.8% | 51.68 | 45.13 | +14.5% |
| 32,768 | 1957.11 | 797.00 | +145.6% | 47.99 | 42.17 | +13.8% |
| 65,536 | 1398.24 | 583.86 | +139.5% | 42.14 | 37.11 | +13.6% |
| 131,072 | 882.52 | 385.23 | +129.1% | 34.05 | 30.13 | +13.0% |
| 258,048 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar-q6.svg)

---

<!-- bench:single-ar-q8 -->
| Qwen35B-A3B Q8 AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2977.07 | 1285.34 | +131.6% | 52.08 | 45.77 | +13.8% |
| 4,096 | 2792.84 | 1156.16 | +141.6% | 50.87 | 45.04 | +12.9% |
| 8,192 | 2607.84 | 1096.24 | +137.9% | 50.11 | 44.23 | +13.3% |
| 12,288 | 2451.78 | 1002.01 | +144.7% | 49.17 | 44.06 | +11.6% |
| 16,384 | 2301.92 | 950.59 | +142.2% | 48.41 | 43.32 | +11.7% |
| 32,768 | 1860.15 | 774.25 | +140.3% | 45.28 | 40.57 | +11.6% |
| 65,536 | 1360.83 | 574.61 | +136.8% | 40.00 | 35.80 | +11.7% |
| 131,072 | 856.64 | 377.60 | +126.9% | 32.55 | 29.32 | +11.0% |
| 258,048 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar-q8.svg)

---

<!-- bench:single-ar-q4km -->
| Qwen35B-A3B Q4_K_M AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3321.60 | 1344.48 | +147.1% | 74.85 | 62.61 | +19.5% |
| 4,096 | 3067.43 | 1239.47 | +147.5% | 72.42 | 61.34 | +18.1% |
| 8,192 | 2836.17 | 1152.16 | +146.2% | 70.62 | 60.29 | +17.1% |
| 12,288 | 2645.54 | 1084.03 | +144.0% | 68.53 | 58.67 | +16.8% |
| 16,384 | 2453.09 | 1020.81 | +140.3% | 67.15 | 57.42 | +16.9% |
| 32,768 | 1927.01 | 827.87 | +132.8% | 61.21 | 52.52 | +16.5% |
| 65,536 | 1373.77 | 599.07 | +129.3% | 52.11 | 45.13 | +15.5% |
| 131,072 | 879.49 | 393.85 | +123.3% | 40.15 | 35.15 | +14.2% |
| 258,048 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar-q4km.svg)

## Single user, DFlash2

pp is the highest measured rate per engine and depth across mixed/repetitive
text.

<!-- bench:single-drafter-q4 -->
| Qwen35B-A3B Q4 DFlash2<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3195.14 | 1307.78 | +144.3% | 96.50 | 71.68 | +34.6% | 264.73 | 110.69 | +139.2% |
| 4,096 | 2898.07 | 1194.36 | +142.6% | 81.29 | 66.59 | +22.1% | 247.07 | 105.10 | +135.1% |
| 8,192 | 2665.31 | 1113.55 | +139.4% | 86.59 | 70.38 | +23.0% | 229.62 | 106.50 | +115.6% |
| 12,288 | 2484.43 | 1041.80 | +138.5% | 77.60 | 75.74 | +2.5% | 237.51 | 101.82 | +133.3% |
| 16,384 | 2354.42 | 981.11 | +140.0% | 77.09 | 66.16 | +16.5% | 200.97 | 102.91 | +95.3% |
| 32,768 | 1864.98 | 808.49 | +130.7% | 71.28 | 58.36 | +22.1% | 205.89 | 98.85 | +108.3% |
| 65,536 | 1359.82 | 589.76 | +130.6% | 62.89 | 58.65 | +7.2% | 178.79 | 79.62 | +124.6% |
| 131,072 | 856.69 | 383.37 | +123.5% | 50.04 | 46.40 | +7.8% | 120.69 | 59.31 | +103.5% |
| 258,048 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, DFlash2](artifacts/charts/single-drafter-q4.svg)

---

<!-- bench:single-drafter-q6 -->
| Qwen35B-A3B Q6 DFlash2<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3031.65 | 1188.48 | +155.1% | 76.83 | 66.03 | +16.4% | 219.55 | 98.96 | +121.9% |
| 4,096 | 2747.28 | 1088.76 | +152.3% | 73.41 | 62.49 | +17.5% | 204.81 | 93.12 | +119.9% |
| 8,192 | 2472.86 | 1024.31 | +141.4% | 69.98 | 55.28 | +26.6% | 190.36 | 94.95 | +100.5% |
| 12,288 | 2354.67 | 963.31 | +144.4% | 74.35 | 61.68 | +20.5% | 198.58 | 91.62 | +116.7% |
| 16,384 | 2252.64 | 907.46 | +148.2% | 66.56 | 59.35 | +12.1% | 169.84 | 90.74 | +87.2% |
| 32,768 | 1793.26 | 760.81 | +135.7% | 55.76 | 53.51 | +4.2% | 175.33 | 90.82 | +93.1% |
| 65,536 | 1320.57 | 563.69 | +134.3% | 58.05 | 47.62 | +21.9% | 156.22 | 73.87 | +111.5% |
| 131,072 | 850.52 | 373.09 | +128.0% | 51.43 | 43.47 | +18.3% | 120.96 | 55.46 | +118.1% |
| 258,048 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, DFlash2](artifacts/charts/single-drafter-q6.svg)

---

<!-- bench:single-drafter-q8 -->
| Qwen35B-A3B Q8 DFlash2<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2811.04 | 1212.36 | +131.9% | 71.38 | 63.24 | +12.9% | 202.05 | 90.83 | +122.4% |
| 4,096 | 2571.01 | 1110.30 | +131.6% | 60.92 | 61.97 | -1.7% | 191.52 | 86.48 | +121.5% |
| 8,192 | 2393.90 | 1024.27 | +133.7% | 69.49 | 56.42 | +23.2% | 178.12 | 86.62 | +105.6% |
| 12,288 | 2268.90 | 965.17 | +135.1% | 58.38 | 63.03 | -7.4% | 185.62 | 83.94 | +121.1% |
| 16,384 | 2139.52 | 908.96 | +135.4% | 62.03 | 58.73 | +5.6% | 159.70 | 85.59 | +86.6% |
| 32,768 | 1752.51 | 755.08 | +132.1% | 60.76 | 52.81 | +15.1% | 165.38 | 83.36 | +98.4% |
| 65,536 | 1282.65 | 561.23 | +128.5% | 59.63 | 47.03 | +26.8% | 136.20 | 68.52 | +98.8% |
| 131,072 | 822.22 | 371.68 | +121.2% | 46.90 | 41.63 | +12.7% | 105.71 | 52.15 | +102.7% |
| 258,048 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, DFlash2](artifacts/charts/single-drafter-q8.svg)

---

<!-- bench:single-drafter-q4km -->
| Qwen35B-A3B Q4_K_M DFlash2<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3078.41 | 1266.45 | +143.1% | 96.24 | 82.15 | +17.2% | 273.73 | 120.43 | +127.3% |
| 4,096 | 2787.90 | 1167.48 | +138.8% | 84.43 | 66.06 | +27.8% | 230.50 | 108.15 | +113.1% |
| 8,192 | 2536.70 | 1080.28 | +134.8% | 83.16 | 66.09 | +25.8% | 239.79 | 108.83 | +120.3% |
| 12,288 | 2352.28 | 1013.29 | +132.1% | 89.93 | 73.40 | +22.5% | 247.15 | 102.92 | +140.1% |
| 16,384 | 2283.03 | 958.40 | +138.2% | 82.00 | 68.65 | +19.4% | 221.84 | 105.18 | +110.9% |
| 32,768 | 1819.23 | 793.40 | +129.3% | 77.51 | 65.11 | +19.0% | 213.12 | 101.86 | +109.2% |
| 65,536 | 1329.35 | 581.57 | +128.6% | 72.31 | 61.47 | +17.6% | 170.80 | 78.58 | +117.4% |
| 131,072 | 844.01 | 381.70 | +121.1% | 63.32 | 47.25 | +34.0% | 126.83 | 65.09 | +94.9% |
| 258,048 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, DFlash2](artifacts/charts/single-drafter-q4km.svg)

## Single user, MTP

The GGUF's own MTP head on both engines. pp is the highest measured rate per
engine and depth across mixed/repetitive text.

<!-- bench:single-drafter-mtp-q4 -->
| Qwen35B-A3B Q4 MTP<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3449.73 | 1353.27 | +154.9% | 85.92 | 71.58 | +20.0% | 119.92 | 106.80 | +12.3% |
| 4,096 | 3106.85 | 1215.60 | +155.6% | 80.77 | 70.78 | +14.1% | 119.91 | 103.84 | +15.5% |
| 8,192 | 2843.62 | 1108.04 | +156.6% | 92.50 | 71.83 | +28.8% | 113.47 | 101.56 | +11.7% |
| 12,288 | 2668.73 | 1032.26 | +158.5% | 80.32 | 67.19 | +19.5% | 110.38 | 99.91 | +10.5% |
| 16,384 | 2495.78 | 966.42 | +158.3% | 69.16 | 69.09 | +0.1% | 109.51 | 98.58 | +11.1% |
| 32,768 | 1974.76 | 780.33 | +153.1% | 65.59 | 56.30 | +16.5% | 98.22 | 91.41 | +7.4% |
| 65,536 | 1404.75 | 558.58 | +151.5% | 62.45 | 51.16 | +22.1% | 82.83 | 77.66 | +6.7% |
| 131,072 | 868.25 | 358.22 | +142.4% | 40.24 | 42.46 | -5.2% | 55.36 | 62.78 | -11.8% |
| 258,048 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, MTP](artifacts/charts/single-drafter-mtp-q4.svg)

---

<!-- bench:single-drafter-mtp-q6 -->
| Qwen35B-A3B Q6 MTP<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3256.19 | 1229.36 | +164.9% | 75.48 | 55.92 | +35.0% | 107.42 | 95.74 | +12.2% |
| 4,096 | 2897.28 | 1103.94 | +162.4% | 70.51 | 64.00 | +10.2% | 105.94 | 92.96 | +14.0% |
| 8,192 | 2702.09 | 1018.04 | +165.4% | 75.75 | 64.82 | +16.9% | 102.11 | 90.98 | +12.2% |
| 12,288 | 2523.83 | 958.12 | +163.4% | 77.29 | 57.52 | +34.4% | 99.61 | 88.10 | +13.1% |
| 16,384 | 2378.05 | 895.61 | +165.5% | 67.11 | 63.87 | +5.1% | 99.07 | 88.42 | +12.0% |
| 32,768 | 1887.79 | 736.49 | +156.3% | 62.41 | 56.45 | +10.6% | 89.43 | 82.56 | +8.3% |
| 65,536 | 1359.02 | 536.13 | +153.5% | 55.39 | 46.05 | +20.3% | 76.65 | 72.56 | +5.6% |
| 131,072 | 869.43 | 346.69 | +150.8% | 40.70 | 36.02 | +13.0% | 57.96 | 57.91 | +0.1% |
| 258,048 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, MTP](artifacts/charts/single-drafter-mtp-q6.svg)

---

<!-- bench:single-drafter-mtp-q8 -->
| Qwen35B-A3B Q8 MTP<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3002.72 | 1254.59 | +139.3% | 67.83 | 59.00 | +15.0% | 98.65 | 88.43 | +11.6% |
| 4,096 | 2742.75 | 1138.95 | +140.8% | 64.43 | 60.48 | +6.5% | 99.31 | 86.43 | +14.9% |
| 8,192 | 2543.77 | 1020.49 | +149.3% | 67.88 | 59.78 | +13.5% | 94.28 | 85.00 | +10.9% |
| 12,288 | 2396.44 | 956.13 | +150.6% | 64.56 | 53.75 | +20.1% | 91.96 | 83.53 | +10.1% |
| 16,384 | 2250.61 | 894.66 | +151.6% | 58.51 | 58.97 | -0.8% | 92.24 | 82.95 | +11.2% |
| 32,768 | 1827.95 | 731.51 | +149.9% | 57.63 | 54.15 | +6.4% | 83.45 | 77.29 | +8.0% |
| 65,536 | 1326.00 | 528.60 | +150.9% | 52.24 | 45.34 | +15.2% | 72.19 | 67.10 | +7.6% |
| 131,072 | 841.08 | 346.35 | +142.8% | 38.08 | 36.09 | +5.5% | 49.98 | 54.62 | -8.5% |
| 258,048 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

![Single user, MTP](artifacts/charts/single-drafter-mtp-q8.svg)

## Multiple users, autoregressive

Same pp2048 prose prompt as single-user d0, tg128, context 4096 per user.
Every session is prefilled before timed decoding; throughput sums individual
request decode rates.

<!-- bench:multi-ar-q4 -->
| Qwen35B-A3B Q4 AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 60.85 | 52.81 | +15.2% |
| 2 | 106.95 | 85.42 | +25.2% |
| 4 | 174.16 | 136.37 | +27.7% |
| 6 | 222.26 | 150.53 | +47.7% |
| 8 | 261.75 | 170.00 | +54.0% |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar-q4.svg)

---

<!-- bench:multi-ar-q6 -->
| Qwen35B-A3B Q6 AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 55.95 | 48.24 | +16.0% |
| 2 | 96.77 | 81.70 | +18.4% |
| 4 | 154.98 | 124.43 | +24.6% |
| 6 | 191.07 | 138.28 | +38.2% |
| 8 | 214.91 | 148.36 | +44.9% |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar-q6.svg)

---

<!-- bench:multi-ar-q8 -->
| Qwen35B-A3B Q8 AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 52.05 | 46.52 | +11.9% |
| 2 | 90.92 | 71.36 | +27.4% |
| 4 | 154.16 | 106.06 | +45.4% |
| 6 | 198.82 | 125.10 | +58.9% |
| 8 | 234.49 | 142.36 | +64.7% |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar-q8.svg)

---

<!-- bench:multi-ar-q4km -->
| Qwen35B-A3B Q4_K_M AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 74.86 | 62.69 | +19.4% |
| 2 | 125.46 | 104.16 | +20.4% |
| 4 | 197.39 | 147.29 | +34.0% |
| 6 | 241.96 | 150.19 | +61.1% |
| 8 | 267.86 | 166.23 | +61.1% |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar-q4km.svg)

## Multiple users, DFlash2

Same pp2048 mixed/repetitive prompts as single-user d0, tg128, context 4096
per user. Every session is prefilled before timed decoding.

The repetitive columns give each user its own prompt: eight passages from the
same generator, rotated so that no two users in a batch share one, and C1 is
the median over all eight. llama.cpp was measured on November 21, 2026, and
Gufo on December 21 (above). Until then every user sent the same prompt.
Identical greedy requests decode in step and read the same experts. That
made Gufo's 2-8 user rows 4-34% faster than with distinct prompts and
llama.cpp's DFlash2 rows 6-43% faster, while llama.cpp's MTP rows moved
between -19% and +20%. It also let one Gufo request that drafted before the
others joined move a whole run between levels.

<!-- bench:multi-drafter-q4 -->
| Qwen35B-A3B Q4 DFlash2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 87.25 | 71.29 | +22.4% | 253.95 | 101.44 | +150.3% |
| 2 | 126.90 | 97.96 | +29.5% | 195.35 | 127.37 | +53.4% |
| 4 | 182.71 | 130.69 | +39.8% | 216.79 | 137.78 | +57.3% |
| 6 | 191.67 | 152.11 | +26.0% | 223.95 | 186.39 | +20.2% |
| 8 | 215.12 | 166.10 | +29.5% | 243.22 | 164.93 | +47.5% |
<!-- /bench -->

![Multiple users, DFlash2](artifacts/charts/multi-drafter-q4.svg)

---

<!-- bench:multi-drafter-q6 -->
| Qwen35B-A3B Q6 DFlash2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 75.95 | 67.80 | +12.0% | 210.34 | 91.12 | +130.8% |
| 2 | 115.98 | 87.30 | +32.9% | 166.35 | 114.57 | +45.2% |
| 4 | 151.78 | 123.51 | +22.9% | 180.13 | 144.76 | +24.4% |
| 6 | 160.47 | 148.31 | +8.2% | 189.36 | 148.17 | +27.8% |
| 8 | 175.20 | 158.16 | +10.8% | 205.93 | 157.41 | +30.8% |
<!-- /bench -->

![Multiple users, DFlash2](artifacts/charts/multi-drafter-q6.svg)

---

<!-- bench:multi-drafter-q8 -->
| Qwen35B-A3B Q8 DFlash2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 72.65 | 62.75 | +15.8% | 194.18 | 85.30 | +127.6% |
| 2 | 119.60 | 81.50 | +46.7% | 153.11 | 99.66 | +53.6% |
| 4 | 165.44 | 113.51 | +45.7% | 169.02 | 126.25 | +33.9% |
| 6 | 173.30 | 126.99 | +36.5% | 174.13 | 138.45 | +25.8% |
| 8 | 196.78 | 147.45 | +33.5% | 194.81 | 137.26 | +41.9% |
<!-- /bench -->

![Multiple users, DFlash2](artifacts/charts/multi-drafter-q8.svg)

---

<!-- bench:multi-drafter-q4km -->
| Qwen35B-A3B Q4_K_M DFlash2<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 83.92 | 81.52 | +2.9% | 262.55 | 106.00 | +147.7% |
| 2 | 139.65 | 100.15 | +39.4% | 212.59 | 120.97 | +75.7% |
| 4 | 181.74 | 134.69 | +34.9% | 223.31 | 159.36 | +40.1% |
| 6 | 189.38 | 165.46 | +14.5% | 227.07 | 156.75 | +44.9% |
| 8 | 212.18 | 166.60 | +27.4% | 249.23 | 202.94 | +22.8% |
<!-- /bench -->

![Multiple users, DFlash2](artifacts/charts/multi-drafter-q4km.svg)

## Multiple users, MTP

Same prompts and method as the DFlash2 table.

<!-- bench:multi-drafter-mtp-q4 -->
| Qwen35B-A3B Q4 MTP<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 83.84 | 71.01 | +18.1% | 121.84 | 104.63 | +16.4% |
| 2 | 130.60 | 96.44 | +35.4% | 131.55 | 142.79 | -7.9% |
| 4 | 164.93 | 130.00 | +26.9% | 144.22 | 126.44 | +14.1% |
| 6 | 211.11 | 151.92 | +39.0% | 176.86 | 147.51 | +19.9% |
| 8 | 247.72 | 171.86 | +44.1% | 202.18 | 153.02 | +32.1% |
<!-- /bench -->

![Multiple users, MTP](artifacts/charts/multi-drafter-mtp-q4.svg)

---

<!-- bench:multi-drafter-mtp-q6 -->
| Qwen35B-A3B Q6 MTP<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 71.46 | 59.63 | +19.8% | 109.04 | 96.69 | +12.8% |
| 2 | 111.21 | 92.55 | +20.2% | 117.77 | 106.27 | +10.8% |
| 4 | 150.16 | 110.24 | +36.2% | 128.74 | 107.34 | +19.9% |
| 6 | 183.25 | 136.14 | +34.6% | 153.55 | 129.86 | +18.2% |
| 8 | 209.65 | 143.40 | +46.2% | 172.23 | 126.85 | +35.8% |
<!-- /bench -->

![Multiple users, MTP](artifacts/charts/multi-drafter-mtp-q6.svg)

---

<!-- bench:multi-drafter-mtp-q8 -->
| Qwen35B-A3B Q8 MTP<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 65.08 | 59.64 | +9.1% | 100.02 | 89.13 | +12.2% |
| 2 | 107.51 | 81.48 | +31.9% | 106.83 | 112.75 | -5.3% |
| 4 | 149.28 | 107.25 | +39.2% | 115.42 | 119.37 | -3.3% |
| 6 | 190.63 | 129.17 | +47.6% | 140.54 | 129.97 | +8.1% |
| 8 | 222.83 | 144.96 | +53.7% | 160.62 | 150.95 | +6.4% |
<!-- /bench -->

![Multiple users, MTP](artifacts/charts/multi-drafter-mtp-q8.svg)

## Loading time

C1, context capacity 133760, DFlash2. Cold target/draft files to HTTP readiness.

<!-- bench:loading -->
| Qwen35B-A3B<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Q4 | 10.66 | 9.62 | -9.8% |
| Q6 | 14.97 | 13.23 | -11.6% |
| Q8 | 17.11 | 15.37 | -10.2% |
| Q4_K_M | 9.60 | 9.53 | -0.7% |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

C1, context capacity 133760, AR. Peak memory reported by HIP. llama-server
allocates its KV cache up front, so its peak does not grow with the prefix.

<!-- bench:memory-q4 -->
| Qwen35B-A3B Q4 AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 31.53 | 26.64 | -15.5% |
| 16K prefix, pp4096 + tg128 | 32.66 | 26.81 | -17.9% |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory-q4.svg)

---

<!-- bench:memory-q6 -->
| Qwen35B-A3B Q6 AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 40.62 | 35.50 | -12.6% |
| 16K prefix, pp4096 + tg128 | 41.75 | 35.68 | -14.5% |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory-q6.svg)

---

<!-- bench:memory-q8 -->
| Qwen35B-A3B Q8 AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 46.66 | 41.46 | -11.1% |
| 16K prefix, pp4096 + tg128 | 47.79 | 41.64 | -12.9% |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory-q8.svg)

---

<!-- bench:memory-q4km -->
| Qwen35B-A3B Q4_K_M AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 29.96 | 25.59 | -14.6% |
| 16K prefix, pp4096 + tg128 | 31.09 | 25.77 | -17.1% |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory-q4km.svg)

---

## A second machine: ASUS ProArt PX13 laptop

Contributed by [@Farenheith](https://github.com/Farenheith) on another
Strix Halo machine, a laptop: an ASUS ProArt PX13 (HN7306EAC), Ryzen AI Max+
395 with the Radeon 8060S (`gfx1151`), 121 GiB of unified memory, running the
`performance` power profile. These rows did not come from
`tools/bench/model-bench.py`, so they sit outside the rendered tables.

The target is Occamy 1.0 Q6_K, a fine-tune of this model (see
[Tested derivatives](README.md#tested-derivatives)). The build is Strycast
`03d06ea`, before the rebase onto Gufo v0.26.0, compiled against the laptop's
ROCm 7.2.4. `gufo serve` was queried directly with one request in flight,
greedy, two runs per cell; the spread is the difference between them, and the
rates are the server's own per-request counters (`prefill_tps`, `decode_tps`,
`ttft_ms`). *Requested* is the prompt size asked for, *counted* is what the
server tokenized.

Prefill, cold (a fresh prompt per probe, `cache_prompt: false`):

| Requested tokens | Counted tokens | Gufo pp (tok/s) | Spread | TTFT (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 639 | 1521.2 | 56.7 | 423 |
| 2,048 | 2,292 | 2071.2 | 5.7 | 1,109 |
| 8,192 | 8,928 | 2287.6 | 18.5 | 3,907 |
| 32,768 | 35,389 | 1982.7 | 7.6 | 17,854 |

Decode, AR, 128 tokens per probe:

| Depth (tokens) | Counted tokens | Gufo tg (tok/s) | Spread | TTFT (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 78 | 43.6 | 0.2 | 211 |
| 4,096 | 4,504 | 43.4 | 0.2 | 2,059 |
| 32,768 | 35,389 | 39.8 | 0.4 | 17,886 |

Against the desktop's UD-Q6_K_XL rows above, which have the same expert
formats, the laptop keeps 78% of plain decode with an empty context (43.6
against 55.98 tok/s), 79% at 4K (43.4 against 54.65) and 83% at 32K (39.8
against 48.17). Prefill at about 2K tokens falls to 64% (2071.2 against
3243.22). A laptop's power limit shows up in prefill first. The files, builds
and toolchains differ, so read these as what a Strix Halo laptop does, not as
an exact desktop-to-laptop ratio.

## A 64 GB machine: GMKtec EVO-X2

Contributed by [@morrisfamily](https://github.com/morrisfamily) in
[#45](https://github.com/slimsami/strycast/issues/45#issuecomment-6723481278):
a GMKtec EVO-X2 with the Ryzen AI Max+ 395 and Radeon 8060S (`gfx1151`) and
64 GB of unified memory, 61.4 GiB of it usable by the GPU. Three llama.cpp
services (an embedder, a reranker and an 8B extractor) held about 6 GiB beside
it throughout. The build is the OCI image
`ghcr.io/slimsami/strycast:0.28.1-strycast.3`, queried over HTTP with streaming;
decode is (tokens − 1) / (last token − first token). These rows did not come
from `tools/bench/model-bench.py`, so they sit outside the rendered tables.

| Setup | Weights | Speculative | KV | Sessions × context |
| --- | ---: | --- | --- | --- |
| A | UD-Q6_K_XL, 30.4 GiB | MTP, 3 draft tokens | f16 | 1 × 131K |
| B | UD-Q6_K_XL | MTP, 3 draft tokens | q8_0 | 1 × 131K |
| C | UD-Q4_K_XL, 21.3 GiB | MTP, 3 draft tokens | q8_0 | 3 × 131K |
| D | UD-Q6_K_XL | DFlash2 Q8_0 | q8_0 | 1 × 131K |
| E | Q4_K_M (lmstudio, no MTP head), 19.7 GiB | DFlash2, 7 draft tokens | q8_0 | 1 × 131K |
| F | Q4_K_M | DFlash2, 7 draft tokens | q8_0 | 4 × 131K |

Decode with one request in flight (tok/s):

| Depth | A | B | C | D | E | F |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K | 74.8 | 80.0 | 78.4 | 88.3 | 103.1 | 110.4 |
| 8K | 80.3 | 78.9 | 84.3 | 92.1 | 109.0 | 97.5 |
| 32K | 69.6 | 73.9 | 79.3 | 82.7 | 107.2 | 99.9 |
| 65K | 58.2 | 61.8 | 68.5 | 77.0 | 93.8 | 94.2 |
| 98K | 52.1 | 55.3 | 60.4 | 74.4 | 87.4 | 88.1 |
| 120K | 49.8 | 52.3 | 55.1 | 69.6 | 83.5 | 87.1 |

- **8-bit KV cache:** `q8_0` decoded 5-7% faster than `f16` at depth (A against
  B), and every setup found 4 of 4 needles in a ~115K-token prompt.
- **Prefill** was about 2,700-3,370 tok/s at 2-8K tokens and 1,610-1,650 tok/s
  at 120K, whatever the KV format or draft. Four cold prompts at once shared
  that rate, about 1,480-1,551 tok/s in total.
- **Concurrency (F):** four 116K-context requests decoding 2,048 tokens each ran
  at 21.2 tok/s per request, within 0.5 of each other. Four long code
  generations from short prompts ran at 38-40 tok/s each, and eight at
  36-38 tok/s each, with no errors.
- **Device memory after loading:** 43.8 GiB for A, about 42 GiB for B, 30.9 GiB
  for E and 42.0 GiB for F, so each extra 131K `q8_0` session cost about
  1.3 GiB. With the other services running, host memory was the tighter limit:
  3.7-4.3 GiB stayed available during four-way decode.

Their pick for this machine is F: the smallest weights that still give four
full-context sessions, with the DFlash2 draft (570 MB) more than making up for
the missing MTP head. The same post has their tool-calling (BFCL) and lm-eval
results.
