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
| `rocmlir` | `RocMlirSelection` table | absent | The session's resolved rocMLIR selection (`enabled`, `autotune`, `autotune_from_option`, `precision`). Absent: resolved from `HIPDNN_EP_ROCMLIR` / `HIPDNN_EP_ROCMLIR_AUTOTUNE` / `HIPDNN_EP_ROCMLIR_PRECISION`. See [rocMLIR selection](#rocmlir-selection). |
| `qmoe_expert_offload` | `bool` | `true` | With `skip_constant_data`, the fc1 / fc2 expert tables of every eligible QMoE stay on disk and the runtime serves them through the expert cache: all resident on the GPU when they fit in free memory, otherwise from a GPU slot cache. The EP sets it from the provider option `qmoe_expert_offload` (default on; `0`, `false`, `off`, `no` turn it off, which keeps the expert tables in the GPU constants like any other weight). At run time the provider option `qmoe_expert_gpu_budget_mb` replaces the free device memory budget; with `residency_budget_mb` set, the expert budget is also capped at that process limit's remaining bytes minus 1 GiB, or at all of the remaining bytes when the 1 GiB margin would leave no room for one pool of `num_experts` slots. When a later device allocation fails, the runtime frees a slot pool that the running QMoE does not use and rebuilds it smaller. With the slot cache, each node whose expert tables fit in the DDR budget keeps a pinned host copy of them: an expert is read from the file on its first miss and later misses are copied from that copy. The copies are pinned by a background thread, node by node, so the first calls do not wait for them (nodes not pinned yet read the file). The provider option `qmoe_expert_ddr_budget_mb` sets the DDR budget and `0` turns the copy off; by default it is the available physical memory after the slot pools are allocated, minus the larger of 4 GiB and a quarter of physical memory. Neither budget limits the OS file cache. |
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

Three EP provider options pick the rocMLIR path, its tuning mode and its compute precision per session.
Each overrides an env var, which keeps working for runs without the option.

| Provider option | Env var | Values | Default |
|-----------------|---------|--------|---------|
| `rocmlir` | `HIPDNN_EP_ROCMLIR` | `""`, `0`, `false`, `off`, `no` (any case) are off; any other value is on | off (hipBLASLt/hipDNN/HIP library path) |
| `rocmlir_autotune` | `HIPDNN_EP_ROCMLIR_AUTOTUNE` | `""`: consult the shipped problem-cache LUT, tune the quick space on a miss. `quick`, `full`, `exhaustive`: skip the LUT and tune that space. Anything else warns and tunes quick (still skipping the LUT). | `""` |
| `rocmlir_precision` | `HIPDNN_EP_ROCMLIR_PRECISION` | `fp32` or `""`: compute as the model says. `fp16` (any case): run an fp32 model's Conv, ConvTranspose, MatMul and Gemm, and the pointwise ops between them, in f16 with f32 accumulation (pass `onnx-fp16-compute`); graph inputs and outputs stay f32. Anything else warns and stays fp32. | `fp32` |

Precedence, the same for all keys: **provider option > env var > built-in
default**. An option that is present wins even when its value is empty, so
`rocmlir_autotune` set to `""` selects LUT + quick whatever
`HIPDNN_EP_ROCMLIR_AUTOTUNE` says. `HIP_ROCMLIR_SKIP_BENCHMARKING` still turns
tuning off under either spelling. `rocmlir_autotune` and `rocmlir_precision` have no effect unless
rocMLIR is on.

`rocmlir_precision=fp16` is opt-in and per model: it trades accuracy for speed
and the user must validate the model. Weights are folded to f16 constants at
compile time, softmax, normalization and reduction ops stay f32, a model with
f16/bf16 tensors, or with a quantization op other than QuantizeLinear /
DequantizeLinear, is left untouched, and the artifact key gains `+fp16`. A
model with QuantizeLinear / DequantizeLinear keeps its int8 path as it is: the
Q/DQ ops and every op next to them stay f32, and the fp32 anchors elsewhere
convert only in float regions (the ops between those neighbours) whose
estimated saving is at least twice the cost of their casts (and at least
50 us) and, together, at least 2% of the function's estimated time, so a small
float tail stays f32.

Three env vars switch parts of the rocMLIR kernel plan, to compare a part
with the HIP kernels it replaces. They have no provider option, and each adds
a suffix to `Metadata.rocmlir_arch`, so an artifact built with another setting
is not reused.

| Env var | Effect | Suffix |
|---------|--------|--------|
| `HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE=1` | Elementwise modules that no anchor takes run as HIP ops, not as rocMLIR kernels of their own. | `+no-standalone-ew` |
| `HIPDNN_EP_ROCMLIR_NO_ATTENTION=1` | No rocMLIR attention kernel: every `hip.multi_head_attention` runs on the HIP runtime kernel, and an attention that arrives as separate ops keeps its two matmul kernels and its softmax. | `+no-attention` |
| `HIPDNN_EP_ROCMLIR_FORCE_ATTENTION=1` | A rocMLIR attention kernel for every attention in pieces a kernel can take, also where the fusion would decline it because the kernel does not pay on the device (see [rocmlir-fusion.md](rocmlir-fusion.md#when-an-attention-kernel-pays)). A `hip.multi_head_attention` that a kernel supports is taken without it. For measurements. `HIPDNN_EP_ROCMLIR_NO_ATTENTION` wins over it. | `+force-attention` |

The level-1 pass resolves the provider options once per session
(`hip::compiler::resolveRocMlirSettings`) and sends the result to the compiler
as the `rocmlir` table of `CompilationOptions` (`enabled`, `autotune`,
`autotune_from_option`, `precision`). The same resolved values choose the rocMLIR pipeline,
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
