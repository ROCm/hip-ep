<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# MorphiZen EP Integration

**Date:** 2026-03-05
**Document Type:** Design
**Status:** Draft
**Related:** [constant-handling-design.md](constant-handling-design.md), [compiler-runtime-contract.md](compiler-runtime-contract.md), [compilation-options.md](compilation-options.md)

---

## Table of Contents

- [Overview](#overview)
- [Contract 1: morphizen-ep.dll → hip-compiler](#contract-1-morphizen-epdll--hip-compiler)
- [Contract 2: morphizen-ep.dll → model.dll](#contract-2-morphizen-epdll--modeldll)
- [FileSystem: The Common Thread](#filesystem-the-common-thread)
- [Boundary Contracts](#boundary-contracts)
- [Two-Channel Metadata Architecture](#two-channel-metadata-architecture)
- [Device Selection](#device-selection)
- [Related Documents](#related-documents)

---

## Overview

The system spans two phases:

| Phase | Path |
|-------|------|
| Compile time (session creation) | `onnxruntime.dll` → `morphizen-ep.dll` → hip-compiler |
| Runtime (inference) | `onnxruntime.dll` → `morphizen-ep.dll` → `model.dll` |

The compiler is **not invoked at inference time**. `model.dll` is **not
loaded at compile time**. The EP tar cache — accessed through the `FileSystem`
abstraction — is the only persistent link between the two phases.

**Where hip-compiler lives.** The compiler is linked statically into
`morphizen-ep.dll` and reached through MorphiZen's in-process static plugin
registry; no standalone `hip-compiler.dll` / `libhip-compiler.so` is produced.
`morphizen::Plugin::get("hip-compiler")` resolves the C API from that registry
first and only falls back to `LoadLibrary`/`dlopen` when no static registration
is present.

`morphizen-ep.dll` (shipped as `hipgpu.dll` / `libhipgpu.so`) integrates with
`onnxruntime.dll` via the standard
[ORT Plugin EP v2 API](https://onnxruntime.ai/docs/execution-providers/plugin-ep-libraries.html).
ORT loads the plugin with `GetProcAddress` / `dlsym` and requires only two
exported symbols:

- `CreateEpFactories`
- `ReleaseEpFactory`

The Windows `.def` and ELF version script export exactly those names. MorphiZen
C++ APIs, generated protobuf classes, and the statically-linked compiler stay
internal to the DSO; ORT never links `hipgpu.lib`. On ELF the DSO is also linked
with `-z nodelete`, so `dlclose` does not unmap it. ORT's plugin registration
probes `GetProvider`, closes the library when that symbol is absent, and opens
it again for `CreateEpFactories`. The version script's `local: *` removes the
`STB_GNU_UNIQUE` exports that previously kept the mapping alive across that
close. Unmapping here drops `libamd_comgr.so` while the process's `libLLVM`
stays loaded, and the second open registers `spirv-expand-step` again.
`HipGpuElfContract` (`test/runtime/test_hipgpu_elf_contract.cpp`) checks
that `libhipgpu.so` carries `DF_1_NODELETE` and that the two plugin entry
points resolve. The comgr loader marks `libamd_comgr.so` `NODELETE` itself, so
a `dlopen`/`dlclose` cycle cannot reconstruct the `spirv-expand-step` abort.

The two contracts specific to this project are described below.

**Compile time (session creation):**

```
  ╔══════════════════════╗
  ║   onnxruntime.dll    ║
  ║   GetCapability()    ║
  ║   Compile()          ║
  ╚══════════╤═══════════╝
             │ Compile callback
             ▼
  ╔═════════════════════════════════╗
  ║         morphizen-ep.dll        ║
  ║                                 ║
  ║  ┌─────────────────────────┐    ║
  ║  │ level-1 pass (HipDnnEP) │    ║
  ║  │ OrtGraph* → IRConverter │    ║
  ║  │        → input_mlir     │    ║
  ║  │ fs = get_file_system()  │    ║
  ║  └─────────────────────────┘    ║
  ╚═════════════════╤═══════════════╝
                    │ hip_compile_with_fs(input_mlir, .., fs)
                    ▼
  ╔═════════════════════════════════╗
  ║      hip-compiler (plugin)      ║
  ║  fs->create_writer(name)        ║
  ║  → FileWriter → fwrite()        ║
  ╚══════════════════╤══════════════╝
                     │
               EP tar cache
```

**Runtime (inference) — the compiler is not involved:**

```
  ╔══════════════════════╗
  ║   onnxruntime.dll    ║
  ║   CreateState()      ║
  ║   Compute()          ║
  ║   ReleaseState()     ║
  ╚══════════╤═══════════╝
             │ CreateState / Compute / ReleaseState callbacks
             ▼
  ╔═════════════════════════════════╗
  ║         morphizen-ep.dll        ║
  ║                                 ║
  ║  ┌─────────────────────────┐    ║
  ║  │   MyCustomOp (HipDnnEP) │    ║
  ║  │ fs = get_file_system()  │    ║
  ║  └─────────────────────────┘    ║
  ╚═════════════════╤═══════════════╝
                    │ inference_init(fs)
                    │ hipdnn_ep_runtime_begin_compute(state)  [optional]
                    │ inference_compute(state, inputs, outputs)
                    │ inference_cleanup(state)
                    ▼
  ╔═════════════════════════════════╗
  ║           model.dll             ║
  ║  fs->create_reader(name)        ║  ← reads from EP tar cache
  ║  → FileReader                   ║     (written at compile time)
  ║     fread() / mmap()            ║
  ╚═════════════════════════════════╝
```

---

## Contract 1: morphizen-ep.dll → hip-compiler

During `GetCapability`, the level-1 pass first converts the `OrtGraph` object
to MLIR IR bytes:

```
OrtGraph* → IRConverter::to_onnx_model()  →  MLIR bytes (input_mlir)
```

For the MLIR EP, the imported top-level return contains only outputs produced
by the fused nodes. ORT still serves graph inputs and initializers exposed
directly as outputs. Omitting these returns before compilation keeps the
artifact's output slots aligned with the fused node and lets the compiler
remove inputs that are only forwarded. Control-flow subgraph yields are
preserved.

It then calls into the compiler via a single C function:

```c
// include/hip-c/compiler_api.h
CompilerErrorCode hip_compile_with_fs(
    const void*    input_mlir,   // MLIR IR bytes (from IRConverter)
    size_t         input_size,
    const char*    output_path,  // logical name for the compiled artifact in the cache
    const char*    options_json, // JSON-serialized CompilationOptionsT; NULL = defaults
    CompilerError* error,
    void*          fs);          // morphizen::FileSystem* — storage backend
```

The symbol is resolved through `morphizen::Plugin::get("hip-compiler")`, which
searches the in-process static registry before falling back to
`LoadLibrary`/`dlopen`.

`morphizen-ep.dll` has no knowledge of how the compiler compiles the model. Any
compiler that implements this API and registers under the same plugin id can
replace it without changes to the EP.

---

## Contract 2: morphizen-ep.dll → model.dll

`model.dll` is generated by the compiler and exports the following C functions:

```c
int  inference_init(void** out_state, void* fs, const void* config);
int  inference_compute(void* state, span_t* inputs, span_t* outputs);
int  inference_cleanup(void* state);
void hipdnn_ep_runtime_begin_compute(void* state);   // optional, see below
```

`inference_init` receives the same `FileSystem*` that the level-1 pass used
during compilation, giving `model.dll` access to the EP cache.
`inference_compute` is called once per inference run. `inference_cleanup` is
called at session destruction.

`config` carries the session's provider options, so a runtime subsystem can be
configured per session rather than only through an environment variable. It is a
`hipdnn_ep_init_config*` (`include/hip/init_config_abi.h`) — pure C, because it
crosses into Clang-compiled JIT'd code — and is only borrowed for the call, so
the runtime copies **every** entry onto `RuntimeState`; later lookups therefore
do not depend on the EP table remaining live. `config` may be null, which is
how callers without an ORT session (for example the `hip-test` tool) invoke the
artifact.

Runtime-read provider options include `gqa_autotune_mode`,
`matmul_autotune_mode`, `transient_arena_mb` (session transient arena size
in MiB, `0` disables it; overrides `HIPDNN_EP_TRANSIENT_ARENA_MB`; see
[pool-allocs-memory-planning.md](pool-allocs-memory-planning.md#session-transient-arena)),
`qmoe_expert_gpu_budget_mb` / `qmoe_expert_ddr_budget_mb` (QMoE expert
offload device memory and pinned host memory budgets in MiB; see
[compilation-options.md](compilation-options.md)).
`prefill_workspace_reserve_mb` leaves device memory for later prefill while
sizing the decoder's routed-expert cache. See
[compilation options](compilation-options.md) for the expert budget options.

The optional [GenAI model memory budget](../../README.md#genai-model-memory-budget)
is owned by the decoder session and shared with the other graph sessions.
HIP charges device allocations through the EP allocator and compiled runtime.
The allocator's `Reserve` path charges initializers and GenAI-owned buffers
without drawing on the decoder's prefill workspace reservation.

`hipdnn_ep_runtime_begin_compute` is called by the EP at the top of every
`Compute()` (before input marshaling) to invalidate per-`Compute()` runtime
caches — currently only the GQA `seqlens_k` D2H cache, which amortizes one
device read across all GQA layers in a single forward pass. The export is
**optional** for backward compatibility: `InferenceState::create()` resolves
the symbol once via `get_method`, leaves the function pointer null when the
symbol is absent, and `InferenceState::begin_compute()` becomes a no-op. Old
DLLs detected at session creation emit a `LOG(WARNING)` and require
`HIPDNN_EP_GQA_CACHE_SEQLENS=0` to avoid stale-cache reads across forward
passes (see CLAUDE.md "GQA seqlens_k caching across layers in one Compute()").

`morphizen-ep.dll` has no knowledge of what `model.dll` uses internally. The
compiler has full freedom in what it generates inside `model.dll` — target
hardware, libraries, or compute strategy — without any modification to the EP.

---

## FileSystem: The Common Thread

`morphizen::FileSystem` (defined in `morphizen-foundation/file_io.hpp`) is the
only data channel that crosses both DLL boundaries:

```
PassContext::get_file_system()
        │
        │  fs passed to hip-compiler at compile time
        │  fs passed to model.dll at runtime
        ▼
  ┌─────────────────────────┐
  │      EP tar cache        │  ← storage backend, opaque to compiler and model
  │  (or DiskFileSystem for  │
  │   CLI / standalone use)  │
  └─────────────────────────┘
```

| Interface    | Key methods                   | Used by             |
|--------------|-------------------------------|---------------------|
| `FileSystem` | `create_writer(path)`         | hip-compiler        |
| `FileSystem` | `create_reader(path)`         | `model.dll`         |
| `FileWriter` | `fwrite(buf, size)`           | hip-compiler        |
| `FileReader` | `fread(buf, size)`, `mmap()`  | `model.dll`         |

`DiskFileSystem` (`include/hip/Support/DiskFileSystem.h`) is the concrete
implementation used by the CLI tools (`hip-compiler`, `hip-mlir-opt`).

---

## Boundary Contracts

The compiler and EP live in the same repository (hip-ep), and in the default
build in the same binary, but they communicate only through minimal C APIs:

- **hip-compiler** and **`morphizen-ep.dll`** are coupled only through
  `hip_compile_with_fs()`. The compiler implementation — passes, optimisations,
  code generation strategy — can change without modifying the EP interface.

- **`model.dll`** (generated at compile time) and the EP are coupled only through
  the three C function signatures and the `FileSystem*` channel. The compiler has
  full freedom in what it generates inside `model.dll` — target hardware,
  libraries, or compute strategy.

- **Storage backend** (`FileSystem`) is opaque to both the compiler and
  `model.dll`. The EP decides where artifacts live — in-memory tar cache,
  disk, or a network store — without either side needing to know.

---

## Two-Channel Metadata Architecture

The `model_metadata` that travels alongside a compiled artifact has **two
distinct representations** that look identical at the C-interface level
but differ in what they actually carry:

| Channel | Owner | Format | Visible to |
|---------|-------|--------|------------|
| **A** (in-process) | `morphizen-ep.dll` level-1 pass | ProtoBuf message in MlirCustomOp `MetaDef` | session-creation path only |
| **B** (on-disk in DLL) | hip-compiler GenerateInterface | FlatBuffer in the compiled `model.dll`'s constants blob | runtime path; `hip-inspect` |

**Channel A** is constructed at session creation as a ProtoBuf message
holding the OrtGraph→MLIR metadata (input/output names, ranks, element
types, and static shapes; dynamic dims carried as `-1`). The level-1
pass attaches Channel A to the in-process MlirCustomOp's `MetaDef`.

**Channel B** is generated by the compiler as a FlatBuffer that
survives into the compiled `model.dll`. It carries the same shape
information used at runtime by `MlirCustomOp::Compute()`.

**Dynamic output dims** are not resolved from session-creation metadata.
The DLL sizes each dynamic output **in-graph at runtime**: the EP's
`output_allocate_cb` receives the shape the DLL computed and passes it to
`GetOutput` verbatim, so no per-dim metadata is needed.

**Why two channels.** The FlatBuffer format avoids a ProtoBuf dependency
in `model.dll`, which is loaded into the inferencing process and must
stay minimal. The ProtoBuf version stays in-process where the
compile-time machinery is already loaded.

---

## Device Selection

The EP runs on one HIP device per process (`HipDevice.{h,cpp}`,
`HipDeviceSelection.{h,cpp}` in `backend-mlir-compiler/custom-op-mlir`). The
first `CreateEp` fixes it; the allocator, data transfer, kernel-library lookup
and every session use that device from then on.

**Automatic selection.** `CreateEp` receives the devices ORT selected for the
EP and matches them to HIP devices by LUID, or by `hip_device_id` for devices
ORT synthesizes without a LUID. With exactly one selected device that HIP
lists, that device is used regardless of architecture. Otherwise, among the
selected devices (or all HIP devices when none of them is listed), the EP takes
the one with a loadable `custom_kernels_<arch>` or generic kernel library and
the most total memory; ties go to the lower HIP ordinal. When no device
qualifies, the first selected device is used, else device 0.

**`device_id` provider option.** A HIP ordinal. It takes precedence over the
selected devices and is used regardless of architecture. Session creation
fails when:

- the value is not an integer or HIP has no such device;
- the process already runs on another device, either fixed by an earlier
  session or used by the allocator or data transfer before any device was
  fixed;
- the host registers no `hip_device` plugin.

The mock build does not read `device_id`.

**Choosing the GPU from OGA.** Two ways in `genai_config.json`:

- `"AMDGPU": { "profile": "hip", "device_id": "1" }`. OGA passes it as the
  session config `ep.amdgpuexecutionprovider.device_id`; the AMD GPU umbrella
  routes by this ordinal and forwards every `ep.amdgpuexecutionprovider.*` key
  except `profile` to the hip backend. With `hipgpu.dll` registered directly
  the key is `ep.hipgpu.device_id`. The ordinal follows HIP's order, which can
  differ from DXGI's. An ordinal beyond HIP's device count makes the umbrella
  route to MIGraphX before forwarding, so that error comes from the umbrella.
- `"device_filtering_options": { "hardware_device_id": <PCI device id> }` in
  `"AMDGPU"` (`hardware_vendor_id` and `hardware_device_type` also work). OGA
  hands only the matching devices to the EP. Cards of the same model share the
  PCI device id and need `device_id`.

**Why not per session.** The device is fixed at the factory before any session
exists. ORT creates the shared allocators and data transfer through the
factory's `CreateAllocator` / `CreateDataTransfer` when the EP library is
registered, and allocates every session's inputs, outputs and initializers
from them; they are keyed only by `OrtMemoryInfo`. A session's `device_id` is
first visible in `CreateEp`. `LlvmIrJit` also loads the kernel library for the
device's architecture, and the GQA / MatMulNBits autotune tables are cached per
architecture in statics. Per-session devices would need:

- one set of memory infos and allocators per HIP device in the factory (the
  umbrella numbers memory infos by DXGI adapter, so they would have to be
  mapped to HIP ordinals by LUID);
- the EP reporting its own device's memory info, so ORT allocates that
  session's tensors from the matching allocator;
- data transfer taking the device from the source and destination
  `OrtMemoryDevice` and copying GPU to GPU, since tensors handed between
  sessions would live on different cards;
- `MlirCustomOp` / `InferenceState` keeping their device and switching to it on
  each `Compute`;
- kernel libraries and autotune caches kept per device.

The MIGraphX backend of the umbrella selects its device per session and keeps
allocators per device id.

---

## Related Documents

- [constant-handling-design.md](constant-handling-design.md) — constants file format, write order, and runtime upload
- [compiler-runtime-contract.md](compiler-runtime-contract.md) — `model_metadata` schema; how metadata is embedded in `model.dll`
- [compilation-options.md](compilation-options.md) — `CompilationOptionsT` fields and CLI mapping
