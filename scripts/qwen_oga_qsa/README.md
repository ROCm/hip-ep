<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Qwen Eight through native OGA

The next [AMD-export matrix](MATRIX.md) is being prepared on merged main
`87b8738c7abd36a0ea297bf4a7fcb7894f6cfd63`: fresh Qwen Four/Eight and Llama
Eight performance first, then shared CoT. OLMo 3–7B is skipped without a matching
AMD export. Its new-build GPU qualification and measurements are pending.

The completed Qwen-only campaign below used HIP-EP main
`fb920e3822f7782c630ab45ebf8ff6ca53f528f5`. Its isolated build, qualification,
paired 16K/32K/65,408 performance and shared 30-case CoT are complete and audited.
CoT scored **19/30 Original versus 15/30 Eight** (four losses, no gains).
See the [current-main results](../../docs/reproducibility/qwen-oga-eight-hip-ep/README.md)
and [complete setup](SETUP.md). The older installation and controls remain in the
[revision-specific audit](../../docs/reproducibility/qwen-oga-integration-audit/README.md)
and are not current-main controls. Main's
`.github/workflows/windows-deps.yml` and `cmake/deps.txt` govern dependency versions:
ORT 1.31.0, the `pschlan-amd/onnxruntime-genai` v0.19.0 branch resolved at
`5431cbd3129c60a882a1e19c942159735f10d287` with no additional PRs,
its current LLVM pin and ROCm 7.16 Windows package. Only Qwen Eight was qualified for native OGA on that preceding build; the
new matrix has separate qualification and does not reuse historical direct-ORT
Original controls.

This path uses actual GenAI `Model` and `Generator` with the AMD released
`amd/Qwen3.8-27B_gpuep_1.0_gpu_128` model at revision
`9b37cf56a001720ba7ce98ff80ea651b02e5931b`. Only eight attention middles change;
released backbone constants, quantization and ordinary graph IO remain intact.
The 32 update-640 BF16 selector tensors come from the pinned `qwen-eight` Hub
asset in the [selector registry](../qsa/selector_assets.json).

The implementation targets text-only B1 on gfx1151/wave32, GenAI 0.19.0 and
ORT 1.31.0. GenAI's existing `IndexerCache` owns the selector history separately
for each Generator. No QSA-specific GenAI patch is required. Use the matching
core/Python GenAI fork build specified by main's CI. Preserve any existing measured installation and build into a new
directory. The [design](../../docs/design/qwen-qsa-native-oga.md) records scope
and qualification status.

## Export

Download the complete AMD snapshot at the immutable revision, then run:

```powershell
python scripts/qwen_oga_qsa/prepare.py --release <snapshot-directory> --label release-v1
```

This is CPU-only. The exporter fetches the immutable HF file manifest if needed,
checks every file's LFS SHA256 or Git blob identity, verifies every BF16 selector
payload, and asserts that non-selected nodes and learned initializers are
unchanged. Original is a byte-preserving release copy. Eight replaces eight
nodes with `com.amd::QwenOgaQsaGroupQueryAttention` and appends its native auxiliary
cache IO. It adds only the selector data file and required cache configuration.

Output is `_local/qwen-oga-current-main/models/release-v1/{Original,Eight}` plus
`export.json`. External weight files are immutable hard links, requiring the
same volume as the snapshot. Never edit linked data or the shipping snapshot.
The exporter refuses to overwrite an existing output label.

## Guarded experiment

The research campaign uses the sealed shared LongBench source packet, licensed
dataset text and upstream extractor kept outside Git. It requires the existing
verified copies under `_local/common-longbench`. No dataset text, model weights
or generated answers belong in Git. `prepare_prompts.py` verifies all 36 native
prompts, including the six excluded pilots. Native OGA tokenization is retained
even where whitespace segmentation differs from Transformers; actual prompt
counts and token hashes are stored.

Local path overrides are `QSA_OGA_HIP_EP_INSTALL`, `QSA_OGA_MODEL_ROOT`,
`QSA_OGA_GENAI_PATH`, `QSA_OGA_WORK_DIR` and `QSA_OGA_ROCM_ROOT`. The defaults select
the isolated current-main installation/model directory and active Python
environment's matching GenAI package. There is no old-reference runtime default.
The local protocol, immutable file verification, build/lit proof and sealed
input qualification must exist before launching the experiment.

```powershell
python scripts/qwen_oga_qsa/prepare_prompts.py
python scripts/qwen_oga_qsa/run.py --through qualification
python scripts/qwen_oga_qsa/run.py --through performance
python scripts/qwen_oga_qsa/run.py --through pilots
python scripts/qwen_oga_qsa/run.py --through quality
```

Stages resume only completed receipts with matching hashes. Failed attempts
remain for investigation and require an explicit fresh attempt after a fix;
software/capacity failures are never scored incorrect. The supervisor enforces
AC power, a shared GPU lock, no competing observed model job and the unchanged
4-GiB available-RAM guard. It can stop only its own children. Finish the existing
direct-ORT campaign before running this OGA campaign.

Qualification uses only fresh same-build Original versus Eight. Older binary
version diagnostics remain in the revision-specific archive and are not rerun.
The current validator uses NumPy/CPU BF16 oracles and native HIP 7.16 allocations,
with no Torch or older HIP dependency. It checks BF16 pooling against a CPU
oracle, multi-token append boundaries, independent interleaved Generators,
pending-token flush, native rewind zero/EOS, finite outputs and pruning dispatch.
Strict GPU-only offload applies to the executed text embedding/decoder sessions;
the unused released vision graph retains its original routing.

Performance uses 16,384/32,768/65,408 input tokens and 128 emitted tokens, one
initial exact-shape warmup per arm/shape and three balanced paired trials.
Native OGA's first selection uses prefill logits; decode measures the subsequent
127 logical sequence-advancing forwards independently. Original also performs
GenAI's one-time recurrent-state capture fixup with an extra decoder session Run;
Eight's native host-length IndexerCache disables that capture request. HIP-EP
has no graph-replay implementation for these requests. Identical shipping
options are preserved and all fixup overhead remains timed. Raw receipts call
logical steps `decode_model_forwards`; the packet clarifies physical calls in
`graph-capture-policy.json`. Model/JIT reload and Generator setup are
outside the timers, while deferred inference allocations remain included.
Only one arm is resident; each paired visit reloads its model and only the first
visit has a warmup. Allocation counters have an explicit import-level scope,
not total RAM or WDDM residency. Dispatch audit counters are disabled for timing.

The scored pair uses 30 shared IDs, greedy native EOS, 4096 reasoning/128 final
caps and a fresh native Generator for each document-omitting final prompt.
`report.py` audits raw local stages and exports portable scalar evidence in
`docs/reproducibility/qwen-oga-eight-hip-ep`. Keep this packet separate from
the historical custom-RTN/direct-ORT measurements.
