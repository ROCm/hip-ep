<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Compilation Options

**Date:** 2026-03-05
**Document Type:** Design
**Status:** Draft
**Related:** [constant-handling-design.md](constant-handling-design.md)

**Source:** [`schemas/compilation_options.fbs`](../../schemas/compilation_options.fbs)

---

## Overview

Compilation options are defined as a [FlatBuffers](https://flatbuffers.dev/) schema in
`schemas/compilation_options.fbs` and generated into `compilation_options_generated.h`
as the `CompilationOptionsT` native struct. They are passed directly to the compiler
via `CompilerDriver::compile()` and through the C API via `hip_compile_with_fs()`
(see `lib/CAPI/CompilerAPI.cpp`).

Callers may pass `NULL` for `options_json` to accept all defaults when using the C API.

---

## Options

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `opt_level` | `int` | `2` | LLVM optimization level (0–3) |
| `verbose` | `bool` | `false` | Enable verbose diagnostic output |
| `resolve_pool_domain_conflicts` | `bool` | `true` | Protect caller pools across outlined calls in the built-in pipelines. The EP provider option `resolve_pool_domain_conflicts=0` disables this for diagnosis only. The old plan can produce incorrect results. The EP rejects cached or exported models with a missing or mismatched setting; recompile them with the current setting. |
| `skip_called_value_propagation` | `bool` | `false` | Leave LLVM's CalledValuePropagation out of the `opt_level` pipeline. The pass only annotates indirect calls, and its solver is slow on one very large function of direct calls; ggml splits (`lib/Frontend/Ggml/SplitCompiler.cpp`) set it. |
| `constants_file` | `string` | `"constants.bin"` | Filename (relative to the `FileSystem` root) where constant weight data is written during compilation and read back at `inference_init` time. See [constant-handling-design.md](constant-handling-design.md). |
| `rocmlir` | `RocMlirSelection` table | absent | The session's resolved rocMLIR selection (`enabled`, `autotune`, `autotune_from_option`). Absent: resolved from `HIPDNN_EP_ROCMLIR` / `HIPDNN_EP_ROCMLIR_AUTOTUNE`. See [rocMLIR selection](#rocmlir-selection). |
| `qmoe_expert_offload` | `bool` | `true` | With `skip_constant_data`, the fc1 / fc2 expert tables of every eligible QMoE stay on disk and the runtime serves them through the expert cache: all resident on the GPU when they fit in free memory, otherwise from a GPU slot cache. The EP sets it from the provider option `qmoe_expert_offload` (default on; `0`, `false`, `off`, `no` turn it off, which keeps the expert tables in the GPU constants like any other weight). At run time the provider option `qmoe_expert_gpu_budget_mb` replaces the default budget, which is the free device memory minus 1 GiB and minus what the graph's memory pools can still ask for ([pool-allocs-memory-planning.md](pool-allocs-memory-planning.md#pool-bounds-declared-at-entry)); with `residency_budget_mb` set, the expert budget is also capped at that process limit's remaining bytes minus 1 GiB, or at all of the remaining bytes when the 1 GiB margin would leave no room for one pool of `num_experts` slots. When a later device allocation fails, the runtime frees a slot pool that the running QMoE does not use and rebuilds it smaller. With the slot cache, each node whose expert tables fit in the DDR budget keeps a pinned host copy of them: an expert is read from the file on its first miss and later misses are copied from that copy. The copies are pinned by a background thread, node by node, so the first calls do not wait for them (nodes not pinned yet read the file). The provider option `qmoe_expert_ddr_budget_mb` sets the DDR budget and `0` turns the copy off; by default it is the available physical memory after the slot pools are allocated, minus the larger of 4 GiB and a quarter of physical memory. On an integrated GPU under Windows, pinned host memory lives in the adapter's shared system memory segment (its size is DXGI's `SharedSystemMemory`), which also holds the device allocations past the carve-out; the DDR budget is capped at what that segment can still take minus 1 GiB and those pool bytes, and the copy of each node is pinned only while that much is still left. Neither budget limits the OS file cache. |
| `output_mode` | `OutputMode` enum | `LLVM_IR` | Per-model artifact format. `LLVM_IR` (default) emits OS-portable LLVM IR (serialized as `.bc`), JIT-loaded in-process by `LlvmIrJit`. `NATIVE` emits a per-OS native `.dll`/`.so` (runtime merged at producer time, linked via `DLLLinker`) loaded via `morphizen::Plugin` (`LoadLibrary`/`dlopen`). `NATIVE` requires the CMake option `HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS` (default `OFF`). See [native-vs-ir-comparison.md](../native-vs-ir-comparison.md). |

The QMoE slot cache uses Layer-Cycle Next-Use (LCNU). It estimates an
expert's next use from the cyclic MoE layer order and the expert's recent
and cumulative routing frequency. On a miss, it fills any vacant slots first and
then evicts the experts estimated to be needed farthest in the future. Every
expert requested by the current callback is protected before eviction. The
predictor lives in host memory and does not change slot capacity.

Each callback counts as one layer visit during prefill, ordinary decoding
or speculative verification. The predictor updates its moving averages
once per distinct expert and tracks how often each expert appears across
rows. Repeated selections in the latest visit shorten the estimated wait
until reuse. A slower moving average also contributes when the pool's
slots per layer exceed twice that layer's average distinct demand.
An expert used only by a rejected draft still contributes to the history.
The predictor needs neither phase labels nor acceptance feedback.
It reuses a layer's estimates until the next visit or a change in the
pressure threshold. Victim selection checks the live slot map and keeps
only as many candidates as there are slots to evict.
See the [MoE-Infinity LCNU
study](https://github.com/EfficientMoE/MoE-Infinity/blob/a306c25df26f0669d3d3636cf1e417e48bf057c1/benchmarks/cache_simulator/research/decode_policy_study.md#4-lcnu-layer-cycle-next-use).

For QMoE calls with up to eight token rows, the cache uses row-aware LCNU.
Larger calls use llama.cpp's ClassLRU policy. Both policies share the same
expert slots, and ClassLRU keeps its history current after the first larger
call. Recompile cached artifacts to pick up the eviction policy.

When a reclaimed pool cannot be rebuilt, the cache normally assigns its
layers to the largest remaining pool. If this would give that pool more
than its proportional share of layers rounded up, the cache can split the
discarded range between its two live neighbors. The range must be contiguous
and one neighbor must be the largest pool. The split accounts for both
neighbors' existing layers and available slots. Adjacent pools waiting to
rebuild count toward the gap between live neighbors, but only the failed
pool's layers are reassigned. Other layers keep their cached experts.
This operation allocates no additional device memory.

The default `LLVM_IR` format produces a single OS-portable `.bc` consumed by
`LlvmIrJit`. The opt-in `NATIVE` format is per-OS and is intended for
internal benchmarking/dev (the signed-DLL policy keeps it out of production).
It is compiled in only when CMake is configured with
`-DHIPDNN_EP_ENABLE_NATIVE_ARTIFACTS=ON`. Otherwise `artifact_format=NATIVE`
throws `std::runtime_error` at session setup, and loading an EPContext whose
`artifact_format` is `NATIVE` throws the same way.
The EP records the chosen format in the EPContext metadata
(`mlir_metadata::Metadata.artifact_format`) and selects the matching loader at
session creation.

The EP provider option `artifact_format` (`"LLVM_IR"` | `"NATIVE"`) maps to
this field; the `hip-compiler` CLI exposes it as `--mode {LLVM_IR,NATIVE}`.

### Vision memory for partially resident experts

On discrete AMD GPUs, a paired GenAI Qwen decoder and vision session can
share memory with the QMoE slot cache. No change to the checkpoint, Python
calls, image processor or KV precision is needed. The decoder must use
expert offload. GenAI creates the decoder first and sets matching
`hip_ep.decoder_id` and `hip_ep.vision_for` session entries for each model
instance. These identifiers are runtime-only and are scoped to the device.

HIP-EP defers vision GPU initialization when the offloaded expert tables
alone exceed the explicit expert budget, or physical VRAM under automatic
sizing. Otherwise vision starts loaded. Each decoder partition reports its
own residency. A single partial partition allows the encoder to unload.
When all eligible partitions are fully resident, vision stays loaded.
Unpaired sessions and older artifacts without the residency hook also
retain eager loading.

Set the **vision session** AMDGPU provider option `vision_idle_seconds`
to a nonnegative integer string. The default is `"60"`. The timer restarts
after each successful vision invocation. A value of `"0"` releases GPU
state after every invocation, including between differently sized images
in one prompt. The compiled artifact and host-side GEMM and MatMul
algorithm tables stay loaded, so reloading vision can reuse the same
algorithm choices. The first image and each reload pay the cost of
initializing the GPU state again. Independent sessions can still choose
different floating-point kernels during tuning.

When a required vision allocation runs out of space, HIP-EP first tries
to release a pool in the paired decoder. On the JIT path it can also
reclaim a pool from another model in the same process on the same GPU.
This can slow an active text request between expert operations. An expert
operation keeps its cache protected while it uses the weights.

After vision unloads, fails to initialize or closes, each affected decoder
can reclaim its former capacity at a safe expert operation. If a pool had
to merge, the decoder allocates its replacement before moving layers back.
Recovery respects the model cap, process budget and free VRAM. If memory
is still tight, the merged layout stays usable. A later prompt or release
can trigger another attempt. If vision cannot fit, the image request
reports an error and the text session remains usable.

### Expert pool placement on discrete GPUs

When a partially resident expert cache shrinks, some pools can end up
serving more layers per slot than others. After a multi-token step, the
first single-token step can move layers between live pools to reduce that
imbalance. This keeps the same GPU allocations and favors moving layers
with fewer cached experts. Only moved layers lose their cached entries.
The next multi-token step restores the prefill layout. Vision recovery
and pending pool rebuilds take priority over decode placement.

Set these environment variables before the expert cache is created.

| Variable | Default | Effect |
|---|---|---|
| `HIPDNN_EP_QMOE_BALANCE_DECODE` | On | Set to `0` to keep the prefill layout during decode. |
| `HIPDNN_EP_QMOE_SIZE_REBUILDS` | Off | Set to `1` to try one intermediate allocation before the standard half-size retry when a pool runs out of memory. A larger pool can leave less room for later requests and trigger another reclaim as the context grows. |

Fully resident caches and integrated GPUs skip both options. Neither
option changes the expert eviction policies or the per-pool slot limit.

### rocMLIR selection

Two EP provider options pick the rocMLIR path and its tuning mode per session.
Each overrides an env var, which keeps working for runs without the option.

| Provider option | Env var | Values | Default |
|-----------------|---------|--------|---------|
| `rocmlir` | `HIPDNN_EP_ROCMLIR` | `""`, `0`, `false`, `off`, `no` (any case) are off; any other value is on | off (hipBLASLt/hipDNN/HIP library path) |
| `rocmlir_autotune` | `HIPDNN_EP_ROCMLIR_AUTOTUNE` | `""`: consult the shipped problem-cache LUT, tune the quick space on a miss. `quick`, `full`, `exhaustive`: skip the LUT and tune that space. Anything else warns and tunes quick (still skipping the LUT). | `""` |

Precedence, the same for both keys: **provider option > env var > built-in
default**. An option that is present wins even when its value is empty, so
`rocmlir_autotune` set to `""` selects LUT + quick whatever
`HIPDNN_EP_ROCMLIR_AUTOTUNE` says. `HIP_ROCMLIR_SKIP_BENCHMARKING` still turns
tuning off under either spelling. `rocmlir_autotune` has no effect unless
rocMLIR is on.

Three env vars switch parts of the rocMLIR kernel plan, to compare a part
with the HIP kernels it replaces. They have no provider option, and each adds
a suffix to `Metadata.rocmlir_arch`, so an artifact built with another setting
is not reused.

| Env var | Effect | Suffix |
|---------|--------|--------|
| `HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE=1` | Elementwise modules that no anchor takes run as HIP ops, not as rocMLIR kernels of their own. | `+no-standalone-ew` |
| `HIPDNN_EP_ROCMLIR_NO_ATTENTION=1` | No rocMLIR attention kernel: every `hip.multi_head_attention` runs on the HIP runtime kernel, and an attention that arrives as separate ops keeps its two matmul kernels and its softmax. | `+no-attention` |
| `HIPDNN_EP_ROCMLIR_FORCE_ATTENTION=1` | A rocMLIR attention kernel for every attention in pieces a kernel can take, also where the fusion would decline it because the kernel does not pay on the device (see [rocmlir-fusion.md](rocmlir-fusion.md#when-an-attention-kernel-pays)). A `hip.multi_head_attention` that a kernel supports is taken without it. For measurements. `HIPDNN_EP_ROCMLIR_NO_ATTENTION` wins over it. | `+force-attention` |

Two more variables choose how convolutions run. Unset, each takes the default
of the arch's parameter set, so the suffix can be present with no variable
set.

| Env var | Effect | Suffix |
|---------|--------|--------|
| `HIPDNN_EP_WINOGRAD` | Eligible fp16 3x3 convolutions run as Winograd kernels ([winograd-conv.md](winograd-conv.md)). | `+winograd+lp=<key>.<fit>` (the parameter set and its fit) |
| `HIPDNN_EP_ROCMLIR_CHANNELS_LAST` | The tensors between convolution kernels are stored channels-last ([rocmlir-channels-last.md](rocmlir-channels-last.md)). | `+cl=force:<n>` |

The level-1 pass resolves both provider options once per session
(`hip::compiler::resolveRocMlirSettings`) and sends the result to the compiler
as the `rocmlir` table of `CompilationOptions` (`enabled`, `autotune`,
`autotune_from_option`). The same resolved values choose the rocMLIR pipeline,
the autotune space and the LUT decision, and key the artifact through
`Metadata.rocmlir_arch` (for example `gfx1151+autotune=quick`; see
[compiler-runtime-contract.md](compiler-runtime-contract.md)). The custom op
resolves the target again from its own session's options and refuses a cached
model or EPContext built with other settings. Nothing is process-global, so
concurrent sessions in one process can use different settings. When
`CompilationOptions.rocmlir` is absent (the `hip-compiler` CLI, the C API
without it), the compiler resolves the env vars itself.

Example with `onnxruntime_perf_test`:

```sh
onnxruntime_perf_test --plugin_ep_libs "hipgpu|<install>/lib/libhipgpu.so" \
  --plugin_eps hipgpu \
  --plugin_ep_options "config_file|<install>/bin/morphizen_config.json rocmlir|1 rocmlir_autotune|quick" \
  -I -m times -r 100 model.onnx
```

---

## Usage

### From `hip-compiler` CLI

```sh
hip-compiler --constants-file weights.bin --constants-dir ./out -O 2 model.mlir -o model.bc
```

| CLI flag | Maps to |
|----------|---------|
| `--constants-file <name>` | `constants_file` |
| `-O <level>` | `opt_level` |
| `-v / --verbose` | `verbose` |
| `--mode {LLVM_IR,NATIVE}` | `output_mode` |

`--constants-dir` is CLI-only — it sets the `DiskFileSystem` root directory and
is never embedded in compilation options or the bitcode metadata.

### From `hip-mlir-opt` pipeline

```sh
hip-mlir-opt --onnx-to-hip-pipeline --hip-to-llvm-pipeline='constants-file=weights.bin' model.mlir
```

### From C API

```c
// include/hip-c/compiler_api.h
CompilerErrorCode hip_compile_with_fs(
    const void*    input_mlir,
    size_t         input_size,
    const char*    output_path,
    const char*    options_json,  // JSON-serialized CompilationOptionsT; NULL = defaults
    CompilerError* error,
    void*          fs);           // morphizen::FileSystem*
```

### Example `options_json`

```json
{
  "opt_level": 0,
  "verbose": true,
  "constants_file": "my_model/weights.bin",
  "rocmlir": {"enabled": true, "autotune": "full", "autotune_from_option": true}
}
```

---

## Related Documents

- **[constant-handling-design.md](constant-handling-design.md)** — How `constants_file` is used during constant extraction and runtime upload
- **[compiler-runtime-contract.md](compiler-runtime-contract.md)** — How `constants_file` is embedded in `__metadata_blob` inside the bitcode
- **[morphizen-ep-integration.md](morphizen-ep-integration.md)** — End-to-end compilation and inference flow
