<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Llama Eight on HIP-EP: fresh paired B1 performance

Model `meta-llama/Llama-3.1-8B-Instruct` at `0e9e39f249a16976918f6564b8830bc894c89659`; direct ORT with custom RTN W4A16 group128, FP16 activations/KV/head, unchanged BF16 selectors at zero-based `[12, 17, 18, 19, 23, 26, 28, 29]`. Selectors remain under the Llama 3.1 license. This performance snapshot at commit `953c019` preceded task accuracy; the subsequent [shared LongBench v2 CoT packet](../common-longbench-hip-ep/README.md) records the fresh paired client outcomes. No training.

| Prompt + decode reserve | Original prefill TPS | Eight prefill TPS | Prefill ratio | Original decode TPS | Eight decode TPS | Decode ratio |
|---|---:|---:|---:|---:|---:|---:|
| 4,096 +64 | 1482.90 | 1093.48 | 0.737x | 31.03 | 30.48 | 0.982x |
| 16,384 +64 | 1257.42 | 920.64 | 0.732x | 24.63 | 25.59 | 1.039x |
| 32,768 +64 | 1040.84 | 794.95 | 0.764x | 18.79 | 20.56 | 1.094x |
| 65,472 +64 | 764.03 | 625.76 | 0.819x | 12.89 | 14.79 | 1.148x |

One exact-shape warmup per variant, then three paired repetitions. Pair order alternates AB/BA/AB, with the starting variant alternating across shapes. Values use saved medians over all three requests, with 64 identical teacher-forced decode inputs and the same last-position output head. CPU-wall timers independently measure prefill and decode; runtime synchronization and dispatch overhead are included. Binding/allocation and cold load are excluded. One full-model EP dispatch per forward; no CPU fallback. Both variants retain the complete native KV cache.

Fresh controls apply to this runtime; historical OLMo/Qwen builds remain preserved. AC was connected throughout and the settled preflight had no active GPU samples/competing model, CPU 4.9%. Charger wattage was not instrumented. The 64K label means 65,472 prompt tokens plus 64 reserve, capacity 65,536.

## Validation and interpretation

All 24 selector tensors are byte-exact; unchanged backbone nodes/constants were verified. Independent feature/ranking/selected-attention controls include incremental 137-step append, stable ties and position 65,535. Full-support logits are bit-exact between variants through position 2,051. Native vs independent Torch logits relative RMS: Original 0.001871 and Eight 0.001511 at 4K; full-vs-cached maximum 0.001815. Exact request replays and persistent KV pointers passed. Invalid transitions/positions reject and fresh-prefill recovery passes. 780 compiler tests passed, 9 unsupported; all 22 OLMo/Qwen selector/export and private-download compatibility tests passed.

These destination numerical controls do not resolve the source MI355X cached HIP-versus-training discrepancy (relative RMS 0.241799548). There is no accepted long-context accuracy claim. Controlled timing does not predict task quality or natural-generation speedups.

## Historical prospective shared 30-case CoT runtime

Expected runtime: **Original 25.9 min; Eight 28.8 min; paired 54.8 min**, planning range **41–110 min**. This was the pre-campaign estimate at commit `953c019`. The later authorized campaign has its own [audited packet](../common-longbench-hip-ep/README.md).

The same 30 IDs imply 60 model-case evaluations and 120 generation stages. Native reasoning prompts span 10,693–46,642; maximum prompt +4,096 reserve is 50,738, within 65,536. Shared DIRECT-prompt cohort buckets are 10/10/10; actual native Llama DIRECT-prompt bins are 11/10/9. Preserve stage-native lengths separately.

The estimate combines per-case native reasoning prefill lengths, actual source per-bin reasoning/final generation totals and final-prompt lengths, measured client prefill/decode curves, measured argmax, cold loads and startup allowances. It does not apply a single decode-TPS multiplier. W4A16 generation trajectories can differ from source MXFP4/BF16, including EOS/cap frequency; the range is a planning allowance, not a confidence interval. All-caps runtime can exceed this range. At this performance snapshot, the quality driver had not yet integrated the pinned templates/extractor and fresh document-omitting final-answer prefill at past=0. That integration and its qualification are recorded in the subsequent quality packet. No truncation or dropped failures. Estimate excludes implementation/debugging, build and downloads.

## Inspect and reproduce

- [Phase medians and ratios](performance.json), [paper CSV](performance.csv); [CoT assumptions and stage distributions](longbench-runtime-estimate.json).
- Raw 8 request rows per shape, including 2 warmups: [4K](raw/4096/requests.jsonl), [16K](raw/16384/requests.jsonl), [32K](raw/32768/requests.jsonl), [65,472](raw/65472/requests.jsonl). Adjacent summary/runtime files bind raw rows, aggregation source, input IDs, official weights, selector export and binaries by SHA256.
- [Campaign commands](raw/campaign.json), [power/GPU preflight](raw/preflight.json), [kernel controls](raw/kernel-validation.json), [model controls](raw/model-validation.json), [invalid-transition controls](raw/guard-validation.json), dispatch audits and exact build commands are in `raw/`.
- [Artifact hash manifest](manifest.json). Complete local logs, native graph/weight exports and preserved previous binaries remain in `_local/llama-qsa/`; model weights and private selectors are not committed.

```text
python scripts/llama_qsa/prepare_base.py
python scripts/qsa/selector_assets.py --variant llama-eight
python scripts/llama_qsa/export_original.py
python scripts/llama_qsa/export_eight.py
# Build/install HIP-EP with the normal project instructions, then set LLAMA_QSA_INSTALL.
python scripts/llama_qsa/validate_kernels.py
python scripts/llama_qsa/validate_model.py
python scripts/llama_qsa/validate_guards.py
python scripts/llama_qsa/run_performance.py --label NEW_UNIQUE_LABEL
python scripts/llama_qsa/collect_results.py --campaign _local/llama-qsa/performance/NEW_UNIQUE_LABEL
python scripts/llama_qsa/audit_results.py
```

The official Instruct base is gated and the pinned selector repository is private; authenticate Hugging Face with suitable access. Public OLMo/Qwen assets and their default download-all workflow do not require this private package. Native Llama support is B1, gfx1151/wave32, full-prefill then contiguous single-token decode, capacity≤65,536. Rollback/continuous batching/arbitrary geometries are unsupported. See [combined PR coverage](../../design/qsa-support.md).
