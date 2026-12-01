<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Qwen Eight: AMD release through native OGA

Fresh native OGA Model/Generator and hip-ep comparison on Strix Halo. Both arms retain the AMD released INT4 group128 weights, FP16 graph activation/KV and FP32 recurrent state. Shipping default DP4A may internally pack eligible GEMV activations to INT8; this is preserved in both arms. Eight changes only attention at layers 3/7/23/27/31/35/39/63, using unchanged update-640 BF16 selectors. Full KV remains resident.

These results are separate from the [direct-ORT/custom-RTN packet](../common-longbench-hip-ep/README.md). The native released tokenizer has different whitespace segmentation; actual native counts/hashes are retained. Shipping learned constants and non-selected attention are unchanged. GenAI 0.19 needs no QSA patch.

## Performance

One exact-shape warmup per arm/shape and three balanced paired measured requests. Each phase is timed independently with synchronized CPU wall timers. Each request emits 128 tokens: first selection uses prefill logits, followed by 127 logical sequence-advancing decode forwards. Load/JIT and Generator setup are excluded; deferred inference allocations remain included. One arm is resident at a time, reloaded at each paired visit. Warmup is on the first visit only.

Performance prompts are identical synthetic token prefixes from NumPy default_rng seed 20261014, IDs in [100, 20000). Decode follows each arm's native greedy history. This differs from the historical direct-ORT teacher-forced protocol.

Both arms use identical native provider/search options. GenAI requests graph capture by default for AMDGPU; its host-length IndexerCache forces Eight's decoder request eager. HIP-EP has no graph-replay implementation for these requests. Original nevertheless executes GenAI's one-time recurrent-state save/extra decoder Run/restore fixup per fresh Generator, while Eight skips it. That work remains included in the native decode timing. Thus 127 denotes logical forwards, not identical physical decoder session call counts. This is a shipping API constraint, not a kernel-only comparison; see [graph-capture-policy.json](graph-capture-policy.json).

| Input tokens | Original prefill s | Eight prefill s | Prefill ratio | Original decode tok/s | Eight decode tok/s | Decode ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 16,384 | 41.625 | 46.115 | 0.903x | 12.759 | 13.191 | 1.034x |
| 32,768 | 87.904 | 94.951 | 0.926x | 12.044 | 12.714 | 1.056x |
| 65,408 | 205.965 | 213.065 | 0.967x | 10.285 | 11.676 | 1.135x |

All medians use all three measured requests, with warmups excluded. Independent CPU TTFT and phase values, raw measured/warmup rows and scoped allocation peaks are in [performance.json](performance.json). Three trials do not establish broad statistical significance.

Live requested HIP device plus mapped-host allocation bytes through the measured EP DLL's hipMalloc/hipHostMalloc/hipFree/hipHostFree imports, including retained EP pools. Excludes runtime/BLAS-internal allocations outside these imports, CPU interpreter, rounding and WDDM physical residency.

## Shared LongBench v2 CoT

Quality is pending; no accuracy inference from these timings.

## Verification and provenance

Immutable release revision `9b37cf56a001720ba7ce98ff80ea651b02e5931b`; every released file checked against HF LFS SHA256/Git blob identity. Eight node replacements and 32 BF16 selector tensors are verified; other learned initializers/nodes and ordinary graph IO remain unchanged. Native GenAI IndexerCache owns per-Generator BF16 selector history. Native cache reset, append, pending-token flush, EOS, interleaved Generators, full-support comparison and pruning controls are pinned in the qualification receipts.

Six additional sparse-attention numerical controls compare the measured build with an independent NumPy FP64 causal softmax reference, including the pruning boundary, 64K cache and multi-token append. They ran at an idle request boundary with the supervisor paused; measured calls were unchanged. Receipts and the exact control source are included when available.

Native AMDGPU uses GenAI's CPU greedy sampler: terminal EOS is exposed by GetNextTokens but can be absent from GetSequence. The first unscored final-stage pilot exposed an overly strict driver assertion. Its output is preserved; the corrected assertion accepts only that terminal-EOS omission. Both EOS IDs in both arms and the failed natural final stage were requalified. An AST comparison proves the entire engine is unchanged apart from this post-generation assertion, including the performance path. Performance and quality source snapshots remain separate; no scored outcomes were discarded.

The released vision graph is retained and unused; strict GPU-only offload applies to executed text embedding/decoder sessions. Source/build/binary identities, API counts, runtime options and local raw hashes are retained in the JSON receipts. See the [integration design](../../design/qwen-qsa-native-oga.md) and [driver](../../../scripts/qwen_oga_qsa/README.md).
