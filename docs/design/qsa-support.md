<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# QSA scope for the combined HIP-EP PR

All QSA compiler, runtime, kernel, export, validation and experiment work is
consolidated on [`users/rajeevp/qsa`](https://github.com/ROCm/hip-ep/tree/users/rajeevp/qsa).
The repository requires an approved prefix, so the requested `rajeevp/qsa` name
uses the compliant `users/rajeevp/qsa` namespace. The older local branches
preserve historical work and are not separate PRs.

Existing measured QSA exports use direct ORT with custom RTN W4A16 backbones.
They do not qualify native OGA or the AMD released quantized model. The separate
[AMD-release Qwen OGA integration](qwen-qsa-native-oga.md) preserves the shipping
backbone and gives OGA ownership of generation and selector-cache lifecycle;
its current-main build and native OGA qualification passed. Fresh performance
is [complete and audited](../reproducibility/qwen-oga-eight-hip-ep/README.md);
native OGA shared CoT is **19/30 Original versus 15/30 Eight** (four losses,
no gains). This is a 30-case subset, not accepted general long-context quality.
Only Qwen Eight has this native OGA integration; OLMo and Llama retain their
historical direct-ORT/custom-RTN paths.

All selector configurations use [Hugging Face assets](qsa-selector-assets.md)
with pinned revisions and file/per-tensor verification. OLMo/Qwen assets are public;
Llama Eight requires access to its private Hub repository and the gated Instruct base.
Native exports do not require sibling-project selector checkpoint files.

| Model | Frozen selectors (zero-based) | Execution stack | Native operation | Export entry point |
|---|---|---|---|---|
| `allenai/Olmo-3-1025-7B` | Four: 7, 11, 15, 23 | Historical direct ORT / custom RTN | `com.amd::QsaGroupQueryAttention` | `scripts/qsa/export_native_gqa.py` |
| `Qwen/Qwen3.8-27B` | Four: 27, 31, 35, 39 | Historical direct ORT / custom RTN | `com.amd::QwenQsaGroupQueryAttention` | `scripts/qwen_qsa/export_native_gqa.py` |
| `Qwen/Qwen3.8-27B` | Eight: 3, 7, 23, 27, 31, 35, 39, 63 | Historical direct ORT / custom RTN | Same Qwen operation at eight nodes | `scripts/qwen_qsa/export_eight.py` |
| `meta-llama/Llama-3.1-8B-Instruct` | Eight: 12, 17, 18, 19, 23, 26, 28, 29 | Historical direct ORT / custom RTN | `com.amd::LlamaQsaGroupQueryAttention` | `scripts/llama_qsa/export_eight.py` |
| `amd/Qwen3.8-27B_gpuep_1.0_gpu_128` | Eight: 3, 7, 23, 27, 31, 35, 39, 63 | Native OGA; current-main controls/performance and 30-case CoT complete | `com.amd::QwenOgaQsaGroupQueryAttention` | `scripts/qwen_oga_qsa/prepare.py` |

OLMo eight-selector export and weights are not implemented. The Qwen Eight
export uses all eight updated checkpoint-640 weights, including the overlapping
four positions; it does not combine the two checkpoints. Selector count is a
graph-export choice, not a compiler flag or a runtime switch. In historical
direct-ORT exports, prefill/decode use QSA inside the original full-model session,
with one EP dispatch per forward. The AMD-release OGA path preserves its native
embedding/decoder sessions and Model/Generator lifecycle; it does not create
per-attention ORT sessions. There is no training or calibration.

These are pinned model specializations qualified on gfx1151/wave32, with native
W4A16 group128 backbones, FP16 activations/KV and BF16 selectors. Qwen retains
FP32 recurrent state and all 48 Gated DeltaNet blocks. OLMo's pooling, rotary,
geometry and support rules remain separate from Qwen's. Full KV storage remains
allocated; sparse attention does not imply KV-memory savings.

Llama uses ordinary RMS selector scales, full 128-dimensional native Llama3.1
RoPE, and FP32 means of four raw selector keys rounded to BF16 before key RMS/RoPE.
It selects 512 strictly historical blocks plus the causal current block; first
pruning is position2,052 (zero-based). Its independent operator preserves the
original 32-layer W4A16 backbone, Q32/KV8/head128 geometry and full native KV.
The [fresh Llama performance packet](../reproducibility/llama-eight-hip-ep/README.md)
keeps implementation validation separate from the unresolved MI355X source
cached-logit discrepancy. The subsequent [shared LongBench v2 CoT packet](../reproducibility/common-longbench-hip-ep/README.md)
records fresh Original comparisons for the final Llama Eight, OLMo Four and Qwen
Eight variants, with per-model completion and capacity status.

OLMo's native contract is batch one. Historical direct-ORT Qwen full-model performance is
batch one at 4K, 16K and 32K; primitive/batched checks do not qualify other
full-model workloads. That historical custom-RTN stack has no valid Qwen 64K
timing; the separate AMD-release/OGA packet includes 65,408 inputs plus 128
emissions. In the historical direct-ORT contract, cache history must be
contiguous, with prefill followed by single-token decode and in-place KV;
continuous batching, rollback and arbitrary model geometries are not covered.

See the [OLMo contract](olmo-qsa-native-gqa.md), [OLMo native results](../experiments/olmo-qsa-native-gqa-results.md),
[Qwen contract](qwen-qsa-native-gqa.md), [four-selector evidence](../reproducibility/qwen-hip-ep/README.md)
and [four/eight data coverage](../reproducibility/qwen-eight-hip-ep/README.md).
The Qwen Eight BFCL50 pilot is complete; its GSM8K, native PPL and application-memory
comparisons are unmeasured. The source Qwen Eight checkpoint still misses its fixed
32K PPL gate. Neither support nor the task pilot implies accepted long-context
quality. Historical measurements identify their measured binaries separately
from the final PR source.
The shared LongBench packet preserves all 30 paired outcomes only after each
model passes audit. Six excluded pilots per variant qualify the exact source
prompts, native EOS/scorer, required capacity and fresh-cache final stage before
scoring. Completed capped/unparseable answers remain in denominators; software
or capacity failures remain missing outcomes. The 30-case subset does not
establish official full-benchmark or general long-context quality. Shared cohort
buckets and actual model-native stage lengths are reported separately.
