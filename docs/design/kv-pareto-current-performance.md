<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# KV-Pareto current performance

Fresh qualification against upstream `a983306d04bd`. Measured CI merge: `276f50e4668e3de88967147c0a816c8631abe9d7`; its implementation matches PR head `6920c9f14b9f999174934c834788e21d8ae79a5a`. Linux build: [run 46987575337](https://github.com/ROCm/hip-ep/actions/runs/46987575337).

The published branch also merges upstream `9d03762f1a057156a08e3bf98e968dd458c6aed4`: a GGML view-offset fix and the Windows GenAI accuracy workflow/tests. These change neither the ONNX attention kernels nor the codec/runtime used here. Measurements remain attributed to the CI merge above; current branch checks are shown on the PR.

Ryzen AI MAX+ 395 / Radeon 8060S (`gfx1151`), 128 GB RAM. The release kernel slice is `gfx11-generic`. SDK: `therock-dist-linux-gfx1151-10.1.0.tar.gz`, HIP runtime **7.16.26385**. Compiler: current pinned LLVM, with `ENABLE_ROCMLIRTRITON=OFF`. ORT **1.31.0** and GenAI **0.19.0** are the CI-built wheels. ORT source: `402979ac1bef89dcd55add41eaa7277c407599eb`; GenAI source: `5431cbd3129c60a882a1e19c942159735f10d287`; LLVM: `f035b2b9a54225f61da18fd5abc4489df189dc57`. The workflow uses temporary ORT/GenAI forks; the GenAI fork already includes PR 2875. This campaign does not claim an unmodified official GenAI wheel.

The host runs Ubuntu 24.04. CI binaries require glibc 2.43 and a newer C++ runtime, so private Python/compiler launchers use workspace-extracted glibc 2.43 and libstdc++ 16. The EP, kernel and wheel binaries remain as downloaded. Receipt manifests record URLs, source revisions, original binary hashes and the isolated runtime. Earlier TheRock 7.13 results remain in Git history; the tables below replace those results for this upstream snapshot.

## Measurement method

All modes use the same CI-built binaries and identical weights. GPU jobs run serially, with debug and per-op performance tracing disabled and two OpenMP/OpenBLAS threads. Mode order rotates across contexts and rounds. Compilation, model loading and uploads are excluded from timing.

Attention uses one B1/H24/G4/D256 layer with FP16 Q/K/V/output. Every context/mode starts in a fresh process for each of three rounds. One untimed prefill and 16 untimed decode calls precede measurement. Each round measures three prefills through 64K or one at 128K/256K, then 128 synchronized ORT decode calls with GPU-resident I/O. Tables use medians of round medians. Decode includes KV append/encoding.

The model is `amd/Qwen3.8-27B_gpuep_1.0_gpu_128`, INT4 group-128 weights, revision `9b37cf56a001720ba7ce98ff80ea651b02e5931b`, batch 1, with synthetic prompts (seed 1234). Every context/mode has three independent fresh-process rounds. A single-turn round warms the session with one untimed same-length request and four selected tokens; append rounds warm with one complete eight-turn conversation. The measured request uses an independent generator/cache. TTFT covers prompt append through first-token selection and device synchronization. Tokenization and token delivery are excluded. The first four selected tokens per turn are excluded from decode timing; the remaining 124 timed model steps complete 128 output tokens. No accuracy, cache or logits readbacks run during model timing.

## Attention performance

Prefill is milliseconds, lower is better. Latency reduction is `100 × (1 − KV-Pareto / baseline)`. Positive percentages favor KV-Pareto; negative values show regressions. Comparisons are against No Ring / Ring, in that order.

| Context | No Ring (FP16 KV) | Ring (FP16 KV) | KV-Pareto (INT8 KV) | Latency reduction vs No Ring / Ring |
| --- | ---: | ---: | ---: | ---: |
| 128 | 0.20 | 0.09 | 0.22 | -10.1% / -131.6% |
| 256 | 0.25 | 0.14 | 0.34 | -37.3% / -137.4% |
| 512 | 0.20 | 0.27 | 0.22 | -11.1% / +20.2% |
| 1K | 0.51 | 0.78 | 0.60 | -16.8% / +23.6% |
| 2K | 1.88 | 2.94 | 2.07 | -10.2% / +29.5% |
| 4K | 6.84 | 10.79 | 7.17 | -4.7% / +33.6% |
| 8K | 26.38 | 41.36 | 27.00 | -2.4% / +34.7% |
| 16K | 104.17 | 163.55 | 105.48 | -1.3% / +35.5% |
| 32K | 417.02 | 670.18 | 420.63 | -0.9% / +37.2% |
| 64K | 1708.00 | 2827.18 | 1729.71 | -1.3% / +38.8% |
| 128K | 7081.44 | 11709.64 | 7142.23 | -0.9% / +39.0% |
| 256K | 30822.68 | 49228.73 | 31002.94 | -0.6% / +37.0% |

Decode is milliseconds per token, lower is better. Speedup is `baseline / KV-Pareto`; values above 1 favor KV-Pareto.

| Context | No Ring (FP16 KV) | Ring (FP16 KV) | KV-Pareto (INT8 KV) | Speedup vs No Ring / Ring |
| --- | ---: | ---: | ---: | ---: |
| 128 | 0.0534 | 0.0553 | 0.0466 | 1.14× / 1.19× |
| 256 | 0.0539 | 0.0603 | 0.0486 | 1.11× / 1.24× |
| 512 | 0.0579 | 0.0721 | 0.0516 | 1.12× / 1.40× |
| 1K | 0.0704 | 0.0733 | 0.0544 | 1.29× / 1.35× |
| 2K | 0.0903 | 0.0949 | 0.0680 | 1.33× / 1.40× |
| 4K | 0.1099 | 0.1160 | 0.0870 | 1.26× / 1.33× |
| 8K | 0.1482 | 0.1524 | 0.1025 | 1.44× / 1.49× |
| 16K | 0.3663 | 0.3730 | 0.1790 | 2.05× / 2.08× |
| 32K | 0.6681 | 0.6750 | 0.3768 | 1.77× / 1.79× |
| 64K | 1.4376 | 1.2634 | 0.6884 | 2.09× / 1.84× |
| 128K | 2.7866 | 2.4981 | 1.3156 | 2.12× / 1.90× |
| 256K | 5.5380 | 4.8755 | 2.5662 | 2.16× / 1.90× |

At 64K, attention decode speedup is **2.09× versus No Ring / 1.84× versus Ring**. The 128K and 256K cases cover one attention layer.

## Model performance

Each cell is median **TTFT seconds / decode tokens per second** across three rounds. Per-round TPS is `1,000 / mean decode ms/token`. Throughput changes use unrounded timings against No Ring / Ring. Positive percentages mean improvement; negative percentages mean regression.

Single-turn prompts span 128–64K. Cache capacity is prompt length + 256.

| Context | No Ring (FP16 KV) | Ring (FP16 KV) | KV-Pareto (INT8 KV) | TPS gain vs No Ring / Ring |
| --- | ---: | ---: | ---: | ---: |
| 128 | 0.30 / 15.157 | 0.29 / 15.144 | 0.30 / 15.183 | +0.2% / +0.3% |
| 256 | 0.48 / 15.144 | 0.47 / 15.120 | 0.47 / 15.178 | +0.2% / +0.4% |
| 512 | 0.90 / 15.130 | 0.91 / 15.074 | 0.90 / 15.149 | +0.1% / +0.5% |
| 1K | 2.07 / 15.078 | 2.03 / 15.055 | 2.02 / 15.133 | +0.4% / +0.5% |
| 2K | 4.20 / 15.011 | 4.27 / 14.986 | 4.24 / 15.089 | +0.5% / +0.7% |
| 4K | 8.32 / 14.875 | 8.44 / 14.849 | 8.42 / 15.011 | +0.9% / +1.1% |
| 8K | 17.63 / 14.594 | 17.84 / 14.560 | 17.63 / 14.865 | +1.9% / +2.1% |
| 16K | 37.80 / 14.097 | 39.69 / 14.074 | 38.32 / 14.595 | +3.5% / +3.7% |
| 32K | 81.43 / 13.192 | 86.74 / 13.183 | 81.68 / 14.071 | +6.7% / +6.7% |
| 64K | 182.08 / 11.312 | 213.22 / 11.707 | 180.85 / 13.143 | +16.2% / +12.3% |

Eight-turn conversations retain one generator/cache. Every turn appends 4,096 prompt tokens and generates 128 response tokens with early EOS suppressed. TTFT includes pending-token flush. Capacity is 33,920, and the final prompt ends at 33,664 context tokens.

| Turn / context | No Ring (FP16 KV) | Ring (FP16 KV) | KV-Pareto (INT8 KV) | TPS gain vs No Ring / Ring |
| --- | ---: | ---: | ---: | ---: |
| 1 / 4,096 | 8.86 / 14.868 | 8.89 / 14.841 | 8.85 / 15.005 | +0.9% / +1.1% |
| 2 / 8,320 | 9.18 / 14.598 | 9.36 / 14.552 | 9.19 / 14.852 | +1.7% / +2.1% |
| 3 / 12,544 | 9.48 / 14.333 | 9.82 / 14.295 | 9.44 / 14.711 | +2.6% / +2.9% |
| 4 / 16,768 | 9.77 / 14.072 | 10.36 / 14.047 | 9.72 / 14.572 | +3.5% / +3.7% |
| 5 / 20,992 | 9.99 / 13.828 | 10.83 / 13.804 | 9.99 / 14.432 | +4.4% / +4.6% |
| 6 / 25,216 | 10.32 / 13.608 | 11.30 / 13.569 | 10.30 / 14.302 | +5.1% / +5.4% |
| 7 / 29,440 | 10.57 / 13.367 | 11.98 / 13.346 | 10.58 / 14.163 | +6.0% / +6.1% |
| 8 / 33,664 | 10.80 / 13.148 | 12.49 / 13.128 | 10.80 / 14.038 | +6.8% / +6.9% |

At 64K, model decode throughput changes by **+16.2% versus No Ring / +12.3% versus Ring**. TTFT and short-context tradeoffs appear alongside throughput.

## Memory

At D256, each K or V vector stores 256 INT8 values, eight BF16 scales and eight INT8 zero points: 280 bytes instead of 512 bytes. KV storage is **45.3% smaller**, including metadata. Reserved KV below uses configured capacity across the model's 16 full-attention layers.

GTT is whole-device GPU-mapped system memory, including weights, workspace and other processes. Each peak is the largest across three measured rounds, sampled every 0.5 seconds after warm-up. Brief peaks may be missed. This counter measures a different scope from a requested HIP allocation counter.

| Case | Reserved KV: FP16 / KV-Pareto GiB | No Ring GTT GiB | Ring GTT GiB | KV-Pareto GTT GiB |
| --- | ---: | ---: | ---: | ---: |
| 128 | 0.023 / 0.013 | 16.019 | 16.025 | 16.009 |
| 256 | 0.031 / 0.017 | 16.036 | 16.042 | 16.025 |
| 512 | 0.047 / 0.026 | 16.197 | 16.202 | 16.177 |
| 1K | 0.078 / 0.043 | 16.560 | 16.566 | 16.480 |
| 2K | 0.141 / 0.077 | 17.136 | 17.142 | 17.074 |
| 4K | 0.266 / 0.145 | 18.202 | 18.208 | 18.078 |
| 8K | 0.516 / 0.282 | 20.326 | 20.331 | 20.076 |
| 16K | 1.016 / 0.555 | 24.757 | 24.763 | 24.320 |
| 32K | 2.016 / 1.102 | 33.286 | 33.292 | 32.474 |
| 64K | 4.016 / 2.196 | 50.347 | 50.353 | 48.785 |
| Turn 1 / 4,096 | 2.070 / 1.132 | 20.015 | 20.021 | 19.240 |
| Turn 2 / 8,320 | 2.070 / 1.132 | 20.015 | 20.021 | 19.240 |
| Turn 3 / 12,544 | 2.070 / 1.132 | 20.015 | 20.021 | 19.240 |
| Turn 4 / 16,768 | 2.070 / 1.132 | 20.015 | 20.021 | 19.240 |
| Turn 5 / 20,992 | 2.070 / 1.132 | 20.015 | 20.021 | 19.240 |
| Turn 6 / 25,216 | 2.070 / 1.132 | 20.015 | 20.021 | 19.240 |
| Turn 7 / 29,440 | 2.070 / 1.132 | 20.015 | 20.021 | 19.240 |
| Turn 8 / 33,664 | 2.070 / 1.132 | 20.015 | 20.021 | 19.240 |

## Correctness and validation

The corrected encoder includes zero in each observed range, preserving positive/negative constants and one-sided groups. Six independent CPU reconstruction cases and twelve original-FP16 GPU attention cases check these inputs. Physical width, layout and dequantizer remain unchanged; recreate inference caches because values lost by older encoders cannot be recovered.

Across 108 attention legs, worst GPU error against the FP64 **same dequantized history plus direct FP16 new K/V** oracle is **3.460e-04 decode / 8.619e-04 prefill**. The worst decode kernel/oracle case is K8V8 at 256K, round 1; the worst prefill case is Ring at 256K, round 1. For K8V8 decode, worst GPU error against **original FP16 history** is **0.0174294** at context **262144**, round **1**. Worst compression-only error between those two FP64 history oracles is **0.0174232** at context **262144**, round **1**. These measure the final decode step in one B1/H24/G4/D256 attention layer; each receipt identifies its reference.

The generated H16/H24 GenAI fixture is a one-layer decoder with seed 227, vocabulary 16 and G4/D256. FP16 embedding tables supply Q/K/V; logits are the first 16 channels of head 0's attention output. The FP64 reference uses dequantized retained history plus direct FP16 new rows (5e-3 absolute bound). Worst absolute error is **5.787e-04**; seed/table hashes and reference are recorded. This checks kernel execution and cache lifecycle.

## Bounded paired model quality

Three teacher-forced probes at 512/4K/8K score 32 tokens each (96 total). Contexts repeat authored passages; targets are their first 32 tokens. This is not a representative perplexity corpus. Twelve paired access-code retrieval cases cover 2K/8K and early/middle/late records. Six append a query after eight generated acknowledgement tokens, with the last token pending. Authored input IDs and hard-linked weights match; append acknowledgements are mode-generated and may differ. A retrieval succeeds when the first five-digit code matches the target. Quality readbacks run separately from performance.

| Diagnostic | Observed | Provisional criterion | Result |
| --- | ---: | ---: | --- |
| Stock retrieval | 12/12 | At least 10/12 | Pass |
| K8V8 retrieval | 12/12 | Lose at most one stock success | Pass |
| Mean NLL increase | -8.42767e-05 nats/token | ≤0.10 | Pass |
| Mean KL (stock to K8V8) | 3.83728e-05 nats | ≤0.02 | Pass |
| Maximum centered all-vocabulary logit relative L2 | 0.288447 | ≤0.05 | Fail |

The criteria were chosen by Codex before evaluation. Rajeev requested criteria but supplied no numerical limits; these are not requirements from hip-ep or the paper and are not automatic merge gates. The recorded diagnostic verdict is **failed**, with **4/5** criteria passing. The centered-logit criterion failed; its result is preserved. Failed diagnostics remain visible alongside task/distribution results. This bounded evaluation does not establish general model quality or a Pareto optimum.

[Quality evidence](kv-pareto-quality.json) retains individual verdicts, per-token errors, outputs, provenance and raw-logit artifact hashes. [Fixture IDs](kv-pareto-quality-fixtures.json) and [public drivers](../../tools/kv_pareto/README.md) allow reproduction.

## Validation

- CI builds and required checks passed for the measured implementation; run IDs are in the receipt manifests. Linux: **798 LIT passed, 19 unsupported**, plus all configured CTests. Windows: real/mock builds, GPU tests and kernel tests passed.
- Default operator process: **7 passed, 21 skipped in 3.29s**. KV-Pareto enabled: **27 passed, 1 skipped in 43.84s**. Both KV-Pareto and Ring enabled: **27 passed, 1 skipped in 44.11s**.
- Shared GQA and partial/full RoPE regression checks: **36 passed, 64 deselected in 66.11s (0:01:06)**, with strict GPU execution.
- Packaged kernel tier 1: **27 checks passed**, including independent reconstruction bounds and exact encoding after a deliberately seeded stale HIP error.
- GenAI H16/H24 checks passed physical cache allocation, exact bytes, repeated append, pending-token flush, old-row preservation and rejected options.
- **108 attention legs and 162 request-turn records across 99 model processes** completed. Prompt hashes match across modes. Minimum streaming health was **218.3 GB/s for attention / 222.3 GB/s for models**, above the 130 GB/s threshold.

## Enablement and limits

See [design and configuration](kv-pareto.md). Build support is on by default; inference requires `HIPDNN_EP_USE_KV_PARETO=1`, `kvCacheQuantizationBits=8` and `kv_cache_codec=k8v8_g32_planar_v1`. GenAI declares physical cache width 140 and routes codec options through the HIP-EP custom config. Direct GenAI eight-bit options produce width 130 and are rejected.

Supported: gfx1151, batch 1, H16/H24, four KV heads, D256, separate FP16 Q/K/V, causal attention and external RoPE. Unsupported: other GPUs, internal RoPE, packed QKV, attention/key bias, sinks, sliding windows, softcap, smooth softmax, QK output and beam-cache reordering. Model results cover synthetic prompts through 64K and eight turns through 33,664 tokens. One-layer attention covers 256K. INT8 cache quantization can round and clip values.

[Attention receipts](kv-pareto-kernel-performance.json) and [model receipts](kv-pareto-model-performance.json) retain raw samples, provenance, prompt hashes, qualification and memory scope. Claude Opus 5.5 assisted implementation; Codex assisted upstream synchronization, correctness fixes, validation and the performance refresh.
