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
| `qmoe_expert_offload` | `bool` | `true` | With `skip_constant_data`, the fc1 / fc2 expert tables of every eligible QMoE stay on disk and the runtime serves them through the expert cache: all resident on the GPU when they fit in free memory, otherwise from a GPU slot cache. The EP sets it from the provider option `qmoe_expert_offload` (default on; `0`, `false`, `off`, `no` turn it off, which keeps the expert tables in the GPU constants like any other weight). At run time the provider option `qmoe_expert_gpu_budget_mb` replaces the free device memory budget; with `residency_budget_mb` set, the expert budget is also capped at that process limit's remaining bytes minus 1 GiB, or at all of the remaining bytes when the 1 GiB margin would leave no room for one pool of `num_experts` slots. When a later device allocation fails, the runtime frees a slot pool that the running QMoE does not use and rebuilds it smaller. With the slot cache, each node whose expert tables fit in the DDR budget keeps a pinned host copy of them: an expert is read from the file on its first miss and later misses are copied from that copy. The copies are pinned by a background thread, node by node, so the first calls do not wait for them (nodes not pinned yet read the file). The provider option `qmoe_expert_ddr_budget_mb` sets the DDR budget and `0` turns the copy off; by default it is the available physical memory after the slot pools are allocated, minus the larger of 4 GiB and a quarter of physical memory. Neither budget limits the OS file cache. |
| `input_shapes` | `[string]` | empty | Compile for these static input shapes, each `"<name>:<d0>x<d1>x..."`. See [Input-shape specialization](#input-shape-specialization). |
| `output_mode` | `OutputMode` enum | `LLVM_IR` | Per-model artifact format. `LLVM_IR` (default) emits OS-portable LLVM IR (serialized as `.bc`), JIT-loaded in-process by `LlvmIrJit`. `NATIVE` emits a per-OS native `.dll`/`.so` (runtime merged at producer time, linked via `DLLLinker`) loaded via `morphizen::Plugin` (`LoadLibrary`/`dlopen`). `NATIVE` requires the CMake option `HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS` (default `OFF`). See [native-vs-ir-comparison.md](../native-vs-ir-comparison.md). |

The QMoE slot cache uses Layer-Cycle Next-Use (LCNU). It estimates an
expert's next use from the cyclic MoE layer order and the expert's recent
and cumulative routing frequency. On a miss, it fills any vacant slots first and
then evicts the experts estimated to be needed farthest in the future. Every
expert requested by the current callback is protected before eviction. The
predictor lives in host memory and does not change slot capacity.

Each callback counts as one visit to the layer during prefill, ordinary
decoding or speculative verification. The predictor counts each routed
expert once per visit, even if several rows select it. An expert used only
by a rejected draft still contributes to the session's routing history.
See the [MoE-Infinity LCNU
study](https://github.com/EfficientMoE/MoE-Infinity/blob/a306c25df26f0669d3d3636cf1e417e48bf057c1/benchmarks/cache_simulator/research/decode_policy_study.md#4-lcnu-layer-cycle-next-use).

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

### Input-shape specialization

`input_shapes` compiles a model whose inputs have dynamic dims for one static
shape, for example a dynamic-batch model for one batch size. Each entry names a
`@main_graph` argument by its `onnx.name` (the ONNX input name) and gives every
dimension, for example `"images:4x3x640x640"`. Before any pipeline runs,
`hip-specialize-main-graph-inputs` gives the argument that static type and
feeds its readers through a `tensor.cast` back to the old type; conversion and
canonicalization then carry the sizes through the graph. A wrong rank, a size
that contradicts a static dim, or an unknown name fails the compile. The module
is named `model_<shape>` so the constant files of several specializations
compiled into one `FileSystem` stay apart.

On the rocMLIR path two more passes run after the ONNX-to-HIP head, only for a
specialized compile: after a canonicalization folds the converted shape
arithmetic, `hip-refine-static-reshapes` gives a `tensor.reshape` with
a constant shape its static result (an ONNX Reshape that keeps the batch as
`-1` is converted with the model's dynamic result type), and
`hip-report-residual-dynamic` sets the module attribute `hip.residual_dynamic`
and, with `HIPDNN_EP_TIMING=1` or `HIPDNN_EP_DEBUG=1`, prints
`[hip-specialize] residual_dynamic=<n>` to stderr: the number of convolutions
and matrix products still left with a dynamic operand, which the rocMLIR
fusion skips. A complete specialization prints 0.

The `hip-compiler` and `hip-rocmlir-compiler` CLIs take
`--input-shape <name>:<d0>x<d1>x...` (repeatable).

### Dynamic batch

A model whose batch dimension is dynamic compiles, by default, once with the
batch unknown. The rocMLIR fusion takes static shapes only, so that artifact
runs every convolution on the generic kernels. Two provider options, with the
names and meaning of the AMD GPU EP's MIGraphX backend, make the EP also
compile static copies ("specializations") for chosen batch sizes. Off by
default.

| Provider option | Env var | Meaning |
|-----------------|---------|---------|
| `max_dynamic_batch` | `HIPDNN_EP_MAX_DYNAMIC_BATCH` | `N` > 0: buckets 1, 2, 4, ... up to the first power of two at or above `N`. `0` (default): off. |
| `compile_batches` | `HIPDNN_EP_COMPILE_BATCHES` | Comma-separated buckets. With `max_dynamic_batch`, entries above it are dropped and the max is added; alone, its largest entry is the max. |

Both are read in one place, `readDynamicBatchRequest`
(`backend-mlir-compiler/common/dynamic_batch.hpp`), by the EP and by the
level-1 pass alike, with the rule provider option (even empty) > env var read
at the time of the call. Values are integers from 0 to 65536 (a bucket from 1
to 65536). A malformed or larger value (`abc`, `-4`, `4x`, `2^62`) is ignored
with a warning, exactly like `0`: it neither compiles buckets nor copies
weights.

Session creation (level-1 pass, `compile_batch_specializations` in
`pass_main.cpp`) compiles the generic artifact as before and then, if the
options are set, one artifact per bucket (`model_compiled_b<N>`) through
`input_shapes`, fixing dim 0 of every input whose dim 0 is dynamic. It keeps
the ONNX bytecode (`model_onnx.mlirbc`) in the session file system and lists
the buckets in `Metadata.specializations`, with `Metadata.source_bytecode`,
`Metadata.batch_independent` and the rocMLIR settings the buckets were built
with (`specialization_rocmlir`, `specialization_autotune`).

The options apply only to a model that qualifies
(`dynamicBatchRefusal`): rocMLIR is on and every input's only dynamic dim is
dim 0, so a model with a symbolic sequence length or image size (an LLM)
compiles exactly as without them. `GetCapability` applies the same rule before
it copies any weight: only a model that qualifies gets every initializer copied
into the serialized IR (the effect of a maximal
`XLNX_ABI_2_0_CLONE_EXTERNAL_DATA_THRESHOLD`). An initializer referenced by
address is released once the session is compiled, so bytecode that pointed at
one would compile garbage weights later. INT4/UINT4 initializers are always
referenced by address, whatever the threshold: bytecode that holds any
(`_ORT_MEM_ADDR_` location) is not kept, a log warning says so, and the model
has its buckets but no compiles at run time.

At run time `MlirCustomOp` serves batch `B` (dim 0 of the batch inputs):

1. a specialization compiled for `B` runs as is;
2. otherwise, when `Metadata.batch_independent` is set, the smallest bucket
   above `B` runs with the inputs padded by zero rows, and ORT gets the first
   `B` rows of each output;
3. otherwise (above the largest bucket, or a model whose ops mix samples) an
   exact specialization for `B` is compiled on that call, holding the
   session's compute lock, with the rocMLIR settings recorded in the metadata
   (not the loading session's), and kept for the session. At most 4 batches
   are compiled this way per session, since each keeps a copy of the weights
   and stalls the session for seconds; a compile that fails (or cannot load)
   is logged and not retried;
4. batch 0 has nothing to compute (the generic kernels reject an empty
   buffer): when `batch_independent` is set and every output's other dims are
   static, the outputs are written empty without running anything. Batch inputs
   that disagree on the batch, a batch 0 whose outputs are not known, a batch
   past the limit in 3 and a failed compile run the generic artifact, with a
   one-time warning per reason (for disagreeing inputs it lists each input's
   batch).

`batch_independent` comes from `hip::compiler::isBatchIndependent` (pass
`hip-check-batch-independence`), which follows the batch axis through an
allow-list of ONNX ops and rejects anything else that reads a batched value.
Flatten keeps the batch only for `axis=1`; Resize/Upsample only with a constant
scale of 1 on axis 0 (a constant `sizes` never matches a dynamic batch);
BatchNormalization only outside training mode. If the batch axis nevertheless
does not reach an output of a padded run, the call fails with an error rather
than aborting the process.

An EPContext model carries the buckets it was built with. A session that sets
the options for other buckets than the model holds gets a warning and uses the
model's: ORT's compiled-model compatibility check cannot report it, because
MorphiZen validates only through backend plugins and this backend has none.

Each compile logs `dynamic batch: compiled batch <N> in <s> s` and, with
`HIPDNN_EP_TIMING=1`, prints `[dynamic-batch] compiled batch <N>: <s>s`.

Concurrency: every `Run` of a session is serialized, whatever the model. The
compiled subgraph has one runtime state (output-allocator slot, memory pools,
stream) that two concurrent runs would corrupt, so `MlirCustomOp::Compute`
holds a per-session mutex for its whole duration, including a run-time
compile. This applies to all sessions of the EP, LLMs included, not only to
dynamic batch; throughput of concurrent threads on one session is therefore
that of one thread. Use one session per thread for parallel streams. The EP
does not set `OrtEp::IsConcurrentRunSupported`: the AMD GPU EP that wraps this
EP does not forward it, so the mutex is the guard that works for every host.

Differences from the MIGraphX backend: it pads every batch without an
independence check and repeats the last row; hip-ep pads only when the check
passes, with zero rows, and compiles under the session's compute lock. The
bucket compiles reuse autotune results only through the rocMLIR problem cache
(`HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW`), so each bucket tunes its own kernels.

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
| `--input-shape <name>:<dims>` | `input_shapes` (repeatable) |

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
