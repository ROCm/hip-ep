<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->

# Source tree and ownership

Public C++ declarations live under `include/hip`; implementations live under
the matching component in `lib`. Each dialect has its own `Dialect/<Name>`
directory: GGML and HIP. Compiler C declarations use
`include/hip-c` and their implementation uses `lib/CAPI`, following MLIR and
torch-mlir.

| Component | Current owner |
|---|---|
| HIP operation definitions, interfaces and shape rules | [Public IR](../include/hip/Dialect/Hip/IR) and [implementation](../lib/Dialect/Hip/IR) |
| HIP transforms and existing pipeline builders | [Public transforms](../include/hip/Dialect/Hip/Transforms) and [implementation](../lib/Dialect/Hip/Transforms) |
| Passes and pipelines that only the rocMLIR flow creates (the kernel fusion) | [Public headers](../include/hip/RocMlir/Transforms) and [implementation](../lib/RocMlir/Transforms) |
| Source-to-destination lowering | [Conversions](../lib/Conversion) |
| Compiler orchestration and plugin registry | [Compiler](../lib/Compiler) |
| rocMLIR kernel compilation and autotuning | [Public headers](../include/hip/Compiler/RocMlir) and [implementation](../lib/Compiler/RocMlir) |
| Compiler C API | [Public headers](../include/hip-c) and [implementation](../lib/CAPI) |
| Host LLVM translation and artifact linking | [Target/LLVM](../lib/Target/LLVM) |
| Runtime wrappers and current device kernels | [Runtime](../lib/Runtime) |
| ggml split capture and emission as the ggml dialect | [Public headers](../include/hip/Frontend/Ggml) and [implementation](../lib/Frontend/Ggml) |
| llama.cpp ggml backend library (`libhipep_backend`) | [HipepBackend](../lib/HipepBackend) |
| Loom compiler backend for `hip.matmul_packed` (built with `HIP_EP_ENABLE_LOOM`): pinned toolchain, `hip-loom-prepare`, core, runtime launcher, formats, targets, and the packed-matmul operator with its schedules, table generator and tuning sweep (`Ops/MatmulPacked/Schedules`) | [Loom](../lib/Loom) |
| MorphiZen and ONNX Runtime adapter | [EP integration](../backend-mlir-compiler) |
| Loom compiler source (hrx-system), a git submodule that only `HIP_EP_ENABLE_LOOM` builds initialize; its gitlink pins the Loom toolchain | [third_party/hrx-system](../third_party/hrx-system) |

Use `hip/Dialect/Hip/{IR,Transforms}` and `hip-c/compiler_api.h` for new code.
Kernel compilers live under `Compiler/<Name>`, such as `Compiler/RocMlir`.
Compiler backends live under `lib/<Name>`, such as `lib/Loom`, and own
everything specific to them. The HIP pipeline reaches a backend only through
the compiler-backend hooks in `lib/Dialect/Hip/Transforms/Pipelines.cpp`.
The passes of the rocMLIR flow live under `lib/RocMlir` in the same way. They
may use the generic HIP transforms, never the other way round: a pass that
another flow creates belongs in `lib/Dialect/Hip/Transforms`.
The compiler C API target remains `HipCInterface`; its symbols, types and
installed library name are unchanged.

For a source build, put both `<source>/include` and `<build>/include` on the
include path. CMake provides the old `hip/Dialect/{IR,Transforms}`,
`hip/compiler_*.h` and rocMLIR compiler header paths under `<build>/include`
and installs the old header names alongside the new ones. A tool that opens an old path directly in the
source tree must use the canonical path or the configured build path.

For TableGen, the old and new interface `.td` paths produce the same
declarations and definitions, including when used as the main input to
`mlir-tblgen`. The old `.inc` paths forward to the generated fragments and
support repeated inclusion with different macros. Depend on the corresponding
TableGen targets. The `.td` files and generated fragments are for build-tree
consumers and are not installed.

Operation spellings, pass names and ordering are unchanged by these moves.
The [pipeline pass menu](pipeline_pass_menu.md) remains the ordering reference.
Build and installation commands remain in the [Linux](quick_start_linux.md)
and [Windows](quick_start.md) quick starts. Run the existing compiler suite with
`cmake --build <build> --target check-hip-mlir-lit`.
