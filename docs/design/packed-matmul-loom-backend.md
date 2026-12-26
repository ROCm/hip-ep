<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Packed matmul and Loom as a compiler backend

This note covers packed matmul, the backend's first operator. The backend's
architecture, the rules every change keeps, schedules, validation and the
plan for further operators are in [loom-backend.md](loom-backend.md).

## Motivation

GGUF models store most projection weights in one of 27 block-quantized
formats, from 8-bit (Q8_0) down to 1-bit (Q1_0, IQ1_S) and ternary (TQ1_0)
codes, and a single model often mixes several of them. A packed matmul is the
same computation for all of them; only the way a block of weights is decoded
differs.

[Loom](https://github.com/ROCm/hrx-system) compiles kernel *recipes* to AMDGPU
code objects. This note proposes compiling packed matmuls with Loom so that
one implementation serves every format, GPU target and, later, fused
operation:

- **Formats.** The matmul recipes are written once; each format contributes
  only its decoder and a few declared capabilities. The format is a
  compile-time argument, so the decoder is specialized into the kernel, and a
  new format is a decoder plus one registry row, not a new kernel.
- **Targets.** Target facts (wave size, matrix instructions, grid limits) live
  in target recipes, and per-target tuning lives in a schedule table of
  measurements. A new GPU target adds its target recipe and table; the
  kernels and decoders are unchanged.
- **Fusion.** Because kernels are compiled from recipes rather than written by
  hand, work around the matmul (an epilogue such as a residual add, an
  activation, or the next elementwise operation) can be compiled into the same
  kernel for every format and target at once. The image and launcher below are
  the boundary that later fused and other operators reuse.

Loom stays an optional, separate compiler backend: with it off, hip-ep is
unchanged. The backend builds its Loom tools from the `third_party/hrx-system`
submodule, which only Loom builds initialize, and the submodule's gitlink pins
the revision. Until ROCm/hrx-system#3770 merges, the pin is ROCm/hrx-system
main plus that PR, published as a tag of a public fork.

## Design summary

```mermaid
flowchart LR
  GGML[GGML frontend] -->|hip.matmul_packed| HIR[HIP IR pipeline]
  ONNX[ONNX frontend, later] -.->|hip.matmul_packed| HIR
  HIR -->|loom-compile pass| Loom[Loom backend<br/>lib/Loom]
  Loom -->|code-object image + grid function| HIR
  HIR -->|wrap_packed_matmul| RT[HIP runtime: load and launch code objects<br/>on the session stream]
```

1. **One operation in HIP IR:** `hip.matmul_packed` computes
   `Y[M,N] = A[M,K] · decode(B[N, row_bytes])ᵀ` for a named block encoding.
2. **A packed-matmul image and its launcher (Loom runtime):** a packed matmul
   whose kernels were compiled ahead of time is described by a small *image*
   (code objects, dispatch list, argument sources, auxiliary tables) plus a
   host function that computes, from M, which dispatch runs and its grid. The
   LLVM conversion lowers the op to a call to `wrap_packed_matmul`, which
   launches that one dispatch with `hipModuleLaunchKernel` on the session's
   stream, loading its code object with `hipModuleLoadData` the first time. The launcher consumes the image ABI; it does not run the
   Loom compiler.
3. **Loom fills in the image.** The backend's compile pass, `loom-compile`
   (earlier name: `loom-compile-packed-matmul`), hands each `hip.matmul_packed`
   to packed matmul's operator provider, which compiles it with Loom recipes
   and attaches the image and grid function. It lives entirely under
   `lib/Loom/` (packed matmul in `lib/Loom/Ops/MatmulPacked/`; the provider
   layer in [loom-backend.md](loom-backend.md#operator-providers)).
4. **A few compiler-backend hooks.** With hip-ep built with
   `HIP_EP_ENABLE_LOOM=ON` (default `OFF`), the backend fills four hooks:
   `buildHipToLLVMPipeline` (`lib/Dialect/Hip/Transforms/Pipelines.cpp`,
   used by the ONNX and GGML paths) runs the compile pass after bufferization
   and before op-state slot assignment; `convert-hip-to-llvm` takes its
   lowering; one query reports its accepted encodings and identity; and
   `lib/CMakeLists.txt` lists its runtime sources and the libraries they call.
   Loom is an in-tree backend selected at build time.

With the option off, the hooks are empty: the pass is absent, the GGML
frontend (the ggml-to-HIP conversion) never emits `hip.matmul_packed`, the
model runtime and its link line are unchanged, and every existing path is
unchanged.

## `hip.matmul_packed`

```mlir
hip.matmul_packed(%ctx) ins(%a, %b : memref<?x4096xf32>, memref<11008x2304xi8>)
  outs(%y : memref<?x11008xf32>)
  {encoding = "q4_0", encoding_version = 1, K = 4096, N = 11008, group_size = 32,
   arithmetic = #hip.arithmetic<f16_operands_f32_accumulate_reassoc>}
```

This is what the GGML frontend emits; without the `arithmetic` attribute the
op asks for exact arithmetic, which Loom does not implement.

- **Encodings** use GGUF names (`q4_0`, `q4_K`, `iq2_xxs`, …). A small table in
  the HIP dialect gives each encoding's block elements and block bytes; the
  verifier checks that K is a whole number of blocks and that the row and total
  byte counts fit in 64 bits. The HIP dialect does not depend on the GGML
  dialect.
- **Shapes:** K and N are static; M is positive and may be dynamic. The
  activation and output each have F16 or F32 storage, independently.
- **Numerics:** storage type alone does not permit narrowing operands or
  reassociating sums. The optional `arithmetic` attribute (an enum attribute,
  `#hip.arithmetic<...>`) grants it: absent or `exact` (decoded weights,
  products and sums at the wider of the two storage precisions, in order,
  rounded once to the output storage), `f16_operands_f32_accumulate`
  (operands rounded to F16, F32 accumulation, in order) or
  `f16_operands_f32_accumulate_reassoc` (the same, in any order). The parser
  rejects other values, and a backend compiles only the arithmetic it
  implements.
- **What Loom implements** is a subset of this contract:
  `f16_operands_f32_accumulate_reassoc` with matching activation and output
  storage (F16 and F16, or F32 and F32). The compile pass rejects any other
  combination with an error; the GGML frontend emits only that one. The GGML frontend grants
  `f16_operands_f32_accumulate_reassoc`: GGML's own backends already round
  operands (some of llama.cpp's GPU backends quantize activations to 8 bits
  for larger batches) and reorder sums for quantized matmuls, so a GGML model does
  not rely on exact products.
- **Bufferization:** destination-passing; the output may not alias an input.

## The compiled image and its execution

| Part | Contents |
|---|---|
| Image (flatbuffer, packaged with the model artifact) | target processor and CU count; N, K, packed bytes; auxiliary tables (for example IQ codebooks); one or more dispatches, each with a code object, entry name, workgroup size and argument list (activation, weights, output, table, or a value from the host function) |
| Grid function (host code in the model) | computes each dispatch's workgroup counts and scalar arguments from M |
| Runtime (`wrap_packed_matmul`) | per call: evaluate the grid function, which selects exactly one dispatch and its grid for M, and launch that dispatch on the session stream; M = 0 launches nothing. On the first call with rows: check the image matches the device (processor and CU count) and upload tables. A code object is loaded the first time its dispatch is selected. Completion is recorded for op-state teardown; a refusal (for example a launch over HIP's work-item limits) reports its reason once per model |

The image (`HPM1`) is specific to packed matmul: it records N, K and the
storage size, and its argument roles are activation, weights and output. It
lives with the Loom runtime (`lib/Loom/Runtime`) and builds only with
`HIP_EP_ENABLE_LOOM`. Only the code objects, the dispatch list, the grid
function and the tables are operator-neutral; a general image for other
operators would be a later, additive format.

## The Loom backend (`lib/Loom/`)

The backend is organized in layers, so that a new format, target or operator
touches only its own layer:

| Layer | Contents |
|---|---|
| `lib/Loom/Core` | device target, host-launch lowering, schedule-table lookup and forwarding |
| `lib/Loom/Runtime` | HPM1 image schema, image checks and the HIP stream launcher |
| `lib/Loom/Formats` | the format registry (`Formats.def`), decoder recipes and codebooks |
| `lib/Loom/Targets` | processor recipes: wave sizes, hardware facts, grid limits, target flags |
| `lib/Loom/Ops/MatmulPacked` | the packed-matmul compile pass, packed compiler, lowering to `wrap_packed_matmul`, its recipes, and its schedules (`Schedules/`: tables, target rules, tuning sources, table generator and sweep) |
| `lib/Loom/Toolchain`, `lib/Loom/Tools/prepare` | the pinned toolchain and the command preparation tool |

The recipes of Formats, Targets and Ops/MatmulPacked install into one package
tree. Everything here builds only with `HIP_EP_ENABLE_LOOM`, which requires
Linux or Windows and the real runtime (`BUILD_MOCK_RUNTIME=OFF`):
`Pipelines.cpp` adds the compile pass and the lowering (`convert-hip-to-llvm`
applies the lowerings of the backends a build includes), and
`lib/Loom/RuntimeComponents.cmake` adds the launcher to the model runtime
bitcode and, on Linux, ROCr to the model link. Turning Loom off removes all
of it; nothing then emits `hip.matmul_packed`.

The GGML frontend and the GGML backend (`hipep_backend`, llama.cpp's
ggml-hip) learn which encodings can be lowered from the core query (empty when
Loom is off, when the current GPU has no Loom recipes or toolchain target, or
when its compute-unit count can't be read, as with the Windows display
driver's HIP runtime), and both decide with the same admission check, so a
node the backend admits always lowers. The check takes MUL_MAT's precisions
where they allow Q8_1 activations (`MulMatProducts.h`) and zero hint only, at
most 2^22 output columns, 2^20 rows and
2^35 outputs (rows times columns), within which every Loom launch fits HIP's
grid limits, and weights of at most 2^31 − 1 bytes (launches pass the weight
size as a 32-bit argument). The backend checks each graph's actual row count,
including for the K-quants a compiler backend lowers, so code compiled for a
dynamic row count never runs outside the bounds. They contain no Loom code.

Builds without `HIP_EP_ENABLE_LOOM` register no Loom tests. CI builds a tree
with it, the pinned toolchain and the GGML frontend in its own job beside the
default build: `build-linux-loom` on Linux and `build_loom` on Windows. Those
jobs run on every push to main or a release branch, and on a pull request or
merge group that changes a Loom input listed in
`.github/workflows/build-required.yml`. Their GPU tests skip there; they run
on gfx1151 and gfx1201 machines on Linux, and on a gfx1151 on Windows.

### Decoder capabilities

- Outside the decoders (`lib/Loom/Formats`), no recipe tests or switches on
  the format or calls a function named after one, and no schedule table entry
  names a format; `Loom.FormatBlindRecipes` enforces it. Some kernel entry
  names still name a decoder family.
- A format is a decoder, a `Formats.def` row and its capability declarations.
- Every capability has a generic path that kernels take when a decoder does
  not declare it.
- The format is a compile-time argument, so capability queries fold away and
  a compiled kernel contains only the selected path.
- Decoders with the same declarations get the same launches.

Eleven capabilities are measured fast paths that specific decoders opt into;
follow-up work makes them universal or moves them into the schedule tables.
FP16 and FP32 output use separate kernel families today.

## Effect on the GGML backend

- `hipep_backend` accepts a packed-weight `MUL_MAT` only when the compiler
  reports its encoding as lowerable (an empty set with Loom off). No public C
  API changes.
- With Loom off, q4_K, q5_K and q6_K run on the native K-quant kernels as
  before, and no other block encoding is admitted. With Loom on, all 27
  formats go to Loom first, including those three; for them the native
  kernels remain the fallback wherever Loom's admission refuses a node, and
  the experts of `MUL_MAT_ID` always use them.
- With Loom, the compiled-graph cache identity also includes a hash of the
  Loom package (recipes, tables and the pinned revision), the board
  (processor and CU count) and the accepted encodings, so a change to recipes
  or tables, or another board, cannot reuse a stale graph. Each board also
  gets its own cache directory, so engines on different GPUs never share one.
- Compiling a model the first time runs the Loom tools as subprocesses, about
  1 s per distinct projection on Strix Halo (600 s limit per tool run); the
  compiled graph is then cached.

## Out of scope

- The ONNX `MatMulNBits` route. ONNX can later emit the same
  `hip.matmul_packed`; the op and the execution path are frontend-neutral.
- Fused epilogues and Loom for other operators (attention, MoE); the image
  and launcher are designed so they can follow without changing this series.
  [loom-backend.md](loom-backend.md#scaling-the-backend) describes the
  operator providers, the general image and the order of the work.
