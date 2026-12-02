<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# AMD-export native OGA QSA matrix

Fresh same-build B1 controls. OLMo 3–7B is skipped because no matching AMD export is available.

| Configuration | Input | Original prefill s | QSA prefill s | Original decode TPS | QSA decode TPS |
|---|---:|---:|---:|---:|---:|
| qwen-four | 16384 | 41.715 | 44.154 | 11.862 | 11.957 |
| qwen-four | 32768 | 87.708 | 91.918 | 11.272 | 11.447 |
| qwen-four | 65408 | 205.576 | 209.777 | 9.757 | 10.266 |
| qwen-eight | 16384 | 41.715 | 46.075 | 11.862 | 12.157 |
| qwen-eight | 32768 | 87.708 | 95.091 | 11.272 | 11.834 |
| qwen-eight | 65408 | 205.576 | 212.928 | 9.757 | 10.911 |
| llama-eight | 16384 | 13.706 | 18.252 | 29.625 | 29.843 |
| llama-eight | 32768 | 31.476 | 40.532 | 21.512 | 23.274 |
| llama-eight | 65408 | 80.453 | 97.979 | 13.752 | 15.755 |

All entries aggregate all three measured requests, with one exact-shape warmup excluded. Raw rows and aggregation are in `performance.json`. The Qwen Original is shared between Four and Eight under exact build/graph/input identity. Timers are synchronized CPU wall phases; 128 emissions imply 127 logical decode forwards. Allocation memory is a scoped requested-byte counter, not physical GPU residency.

Source/main/dependencies and loaded binary hashes are retained in `build-proof.json` and per-run receipts. Earlier measurements use different runtimes and remain historical.

qwen-four: Original 20/30, QSA 12/30; losses 10, gains 2.

qwen-eight: Original 20/30, QSA 16/30; losses 6, gains 2.

llama-eight: Original 6/30, QSA 9/30; losses 2, gains 5.

Llama transfer retains the unresolved source cached-runtime logit discrepancy as a limitation. Its selector RoPE tables are a lossless FP16-to-FP32 promotion of the AMD release's native table prefix; ordinary attention tables and learned backbone constants remain unchanged.

## Qwen3.8-27B TurboQuant comparison

All four configurations use the AMD-released W4A16 model through native OGA on Radeon 8060S. TurboQuant uses the Ring prefill path and 4-bit K/V caching. Original and QSA use the previously measured controls from the same HIP-EP build. Each timing is the median of three batch-one requests after one warmup, with 128 emitted tokens and 127 decode forwards. Peak memory measures tracked allocations.

| Input tokens | Configuration | Prefill (s) | TTFT (s) | Decode (tok/s) | Peak (GiB) |
|---:|---|---:|---:|---:|---:|
| 16,384 | Original | 41.72 | 41.72 | 11.86 | 24.39 |
| 16,384 | QSA Four | 44.15 | 44.15 | 11.96 | 24.63 |
| 16,384 | QSA Eight | 46.07 | 46.08 | 12.16 | 24.67 |
| 16,384 | TurboQuant | 39.34 | 39.34 | 11.97 | 23.71 |
| 32,768 | Original | 87.71 | 87.71 | 11.27 | 33.08 |
| 32,768 | QSA Four | 91.92 | 91.92 | 11.45 | 33.52 |
| 32,768 | QSA Eight | 95.09 | 95.09 | 11.83 | 33.58 |
| 32,768 | TurboQuant | 84.09 | 84.09 | 11.60 | 31.71 |
| 65,408 | Original | 205.58 | 205.58 | 9.76 | 50.39 |
| 65,408 | QSA Four | 209.78 | 209.78 | 10.27 | 51.24 |
| 65,408 | QSA Eight | 212.93 | 212.93 | 10.91 | 51.33 |
| 65,408 | TurboQuant | 201.77 | 201.77 | 10.68 | 47.67 |

On the 30 shared LongBench v2 CoT cases, **Original scored 20/30, QSA Four 12/30, QSA Eight 16/30 and TurboQuant 17/30**. Compared with Eight, TurboQuant gained two correct answers and lost one. Compared with Original, it gained two and lost five. The six pilot cases are excluded.

[Full-precision medians, raw TurboQuant trials and per-question outcomes](qwen-turboquant-results.json)
