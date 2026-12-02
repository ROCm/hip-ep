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

New-build LongBench v2 is pending. No accuracy conclusion follows from these timings.

Llama transfer retains the unresolved source cached-runtime logit discrepancy as a limitation. Its selector RoPE tables are a lossless FP16-to-FP32 promotion of the AMD release's native table prefix; ordinary attention tables and learned backbone constants remain unchanged.
