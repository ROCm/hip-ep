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

Original **19/30**; Eight **15/30**. Lost 4, gained 0, both correct 15, both wrong 11.

Greedy native EOS, 4096 reasoning and 128 final caps. Every final stage uses a fresh native Generator, that arm's reasoning and the upstream document-omitting prompt. Caps and unparseable outputs remain included. Software/capacity failures are not scored incorrect. This is the shared 30-case CoT subset, not a full-benchmark or general long-context acceptance claim; checkpoint 640 still misses the fixed 32K PPL gate.

[quality.json](quality.json) preserves identical question IDs, paired correctness, native prompt hashes/lengths, losses/gains and both native-stage/shared-cohort buckets. [stage-scalars.json](stage-scalars.json) retains both stages' actual input/output counts, EOS/cap state and measured pruning dispatch. Raw generations and model data stay local.

| Native reasoning input tokens | Cases | Original correct | Eight correct | Lost | Gained |
|---|---:|---:|---:|---:|---:|
| [0, 16,384) | 10 | 4 | 3 | 1 | 0 |
| [16,384, 32,768) | 9 | 5 | 4 | 1 | 0 |
| [32,768, 65,536) | 11 | 10 | 8 | 2 | 0 |

Native reasoning bins contain 10/9/11 cases; the shared source-cohort bins contain 10/10/10. They are distinct definitions. Losses occur in every native bin (1/1/2); this small subset does not establish a context-length trend.

The two long-bin losses coincide with capped, unparseable final responses at 58,385 and 60,181 native reasoning input tokens; the latter also hits the reasoning cap. The other two losses are parsed incorrect responses at 16,274 and 29,864 tokens. All four remain incorrect in the prescribed denominator; no cap was extended after seeing results.

| Arm / stage | Input tokens min / median / max | Output tokens min / median / max | EOS stops | Caps | Pruning-active stages |
|---|---|---|---:|---:|---:|
| Original / reasoning | 11,188 / 26,412.0 / 60,181 | 268 / 1,432.5 / 4,096 | 26 | 4 | 0 |
| Original / final | 443 / 1,676.0 / 4,617 | 8 / 8.0 / 128 | 26 | 4 | 0 |
| Eight / reasoning | 11,188 / 26,412.0 / 60,181 | 406 / 1,559.0 / 4,096 | 25 | 5 | 30 |
| Eight / final | 583 / 1,886.5 / 4,808 | 8 / 8.0 / 128 | 24 | 6 | 12 |

Scored client wall time, including model startup/teardown: Original 117.30 min; Eight 125.93 min; total 4.05 h. Unparseable final outputs: Original 4; Eight 6. Generation trajectories differ, so these durations are descriptive rather than a controlled speed comparison.

## Verification and provenance

Immutable release revision `9b37cf56a001720ba7ce98ff80ea651b02e5931b`; every released file checked against HF LFS SHA256/Git blob identity. Eight node replacements and 32 BF16 selector tensors are verified; other learned initializers/nodes and ordinary graph IO remain unchanged. Native GenAI IndexerCache owns per-Generator BF16 selector history. Native cache reset, append, pending-token flush, EOS, interleaved Generators, full-support comparison and pruning controls are pinned in the qualification receipts.

Six additional sparse-attention numerical controls compare the measured build with an independent NumPy FP64 causal softmax reference, including the pruning boundary, 64K cache and multi-token append. They ran at an idle request boundary with the supervisor paused; measured calls were unchanged. Receipts and the exact control source are included when available.

Native AMDGPU uses GenAI's CPU greedy sampler: terminal EOS is exposed by GetNextTokens but can be absent from GetSequence. The first unscored final-stage pilot exposed an overly strict driver assertion. Its output is preserved; the corrected assertion accepts only that terminal-EOS omission. Both EOS IDs in both arms and the failed natural final stage were requalified. An AST comparison proves the entire engine is unchanged apart from this post-generation assertion, including the performance path. Performance and quality source snapshots remain separate; no scored outcomes were discarded.

The released vision graph is retained and unused; strict GPU-only offload applies to executed text embedding/decoder sessions. Source/build/binary identities, API counts, runtime options and local raw hashes are retained in the JSON receipts. See the [integration design](../../design/qwen-qsa-native-oga.md) and [driver](../../../scripts/qwen_oga_qsa/README.md).
