# Experimental HIP-to-XIR conversion

This opt-in proof of concept converts extracted static tensor HIP functions
to an externally provided XIR dialect. It follows the per-operation rewrite
structure of `OnnxToHip`, not the buffer-level `HipToLLVM` lowering.

The default build and normal ONNX Runtime execution-provider pipeline are
unchanged. When built with `HIPDNN_EP_ENABLE_XIR=ON`, `hip-onnx-runner --emit-xir`
exports an ONNX model through the native importer and tensor HIP pipeline.
The separate `hip-to-xir-opt` tool remains available for existing HIP IR.
Neither entry point compiles an NPU executable or implements heterogeneous
execution. Setting `HIPDNN_EP_PIPELINE` does not select XIR export.

## Build

First prepare the normal HIP-EP build dependencies. The optional target also
requires a separately built XIR dialect; this repository does not redistribute
that dialect, its compiler, or model artifacts. Supply its source and generated
header trees and the `XIRMLIR` library:

```bash
cmake -S . -B build <normal HIP-EP configuration options> \
  -DHIPDNN_EP_ENABLE_XIR=ON \
  -DHIPDNN_EP_XIR_SOURCE_DIR=/path/to/xir-source \
  -DHIPDNN_EP_XIR_BINARY_DIR=/path/to/xir-build \
  -DBUILD_HIP_UNIT_TESTS=ON
cmake --build build
ctest --test-dir build -R '^Hip(ToXIRContract|XirExport.*)Tests$' --output-on-failure
```

The source tree must expose `src/Dialect/xir/ir/xir_ops.hpp`; the build tree
must expose the corresponding generated headers and library under that same
relative directory. `HIPDNN_EP_XIR_LIBRARY` may override the library location.
The external library and HIP-EP **must use the same LLVM/MLIR revision, C++ ABI,
and compatible RTTI/assertion settings**. CMake checks file availability, not
binary compatibility. An arbitrary existing compiler installation is not a
supported dependency. This initial build integration is Linux-only.

No compatibility rewrites of upstream HIP or LLVM sources are performed by
these targets. Align the two toolchains before enabling the option. A clean
full HIP-EP build with the aligned external dependency remains a prerequisite
for promoting this draft beyond an experimental integration.

## Input contract and ordering

Run after frontend conversion and extraction of a supported tensor subgraph,
**before bufferization, constant externalization, memory planning, and runtime
interface generation**. The caller is responsible for producing this boundary;
the tool does not import ONNX or perform frontend graph cleanup.

- The module contains only defined single-block `func.func` operations.
- Each function starts with a `!hip.context` argument. It is removed only when
  no remaining operation uses it.
- Converted operands and results are positive-size static, unencoded tensors.
- Converted HIP compute operations use the function's context and one matching
  `tensor.empty` destination, with no regions and one result.
- Converted constants are inline dense tensor attributes, not external
  buffers/pointers.
- By default, unsupported operations and unsupported variants of known
  operations remain unchanged, without conversion error diagnostics. This
  includes unsupported attributes, types, shapes, and partial insert-slice
  initialization. Supported consumers can still convert across a HIP/XIR
  boundary; an unsupported producer does not block the rest of the graph.
- `--convert-hip-to-xir=require-full-conversion=true` retains the original
  strict contract and fails if any operation cannot be converted.

The pass operates on a cloned module and verifies the converted module before
replacing the original body. Output may contain both XIR and original HIP
operations, with function return types unchanged. Parse errors, invalid IR,
rewrite-driver failures, and verification failures still fail the pass; partial
conversion does not disable verification. Keeping a HIP operation does not
assign it to a device or implement CPU/GPU execution.
Original result names are preserved where available; generated names are unique.

## Supported subset

| HIP input | XIR output / restriction |
|---|---|
| Dense `hip.constant` or tensor `arith.constant` | `xir.const` |
| `hip.conv` | Rank-4 floating group-one or multiplier-one depthwise convolution, with optional bias |
| `hip.add`, `hip.mul`, `hip.max` | Validated broadcast elementwise operations; floating scalar-zero max becomes ReLU |
| `hip.transpose` | Validated permutation |
| `hip.concat` | Validated axis and dimensions |
| Full static `tensor.insert_slice` chains | Concat only for contiguous, non-overlapping, completely initialized slices |
| `hip.quantize_linear`, `hip.dequantize_linear` | Constant positive finite scales and explicit constant zero points; scalar/per-axis parameters |

Convolution adapters explicitly convert NCHW input and OIHW weights to XIR's
NHWC and OHWI/IHWO layouts and restore NCHW output. Ordinary and depthwise
convolution use their respective XIR attribute spellings. Q/DQ rejects blocked
quantization and nondefault precision/saturation settings. Quantization accepts
8/16-bit integer storage, with 32-bit storage additionally accepted for DQ.

Dynamic shapes, memrefs, control flow, general grouped convolutions, and
operations outside this table are not implemented. This is not whole-model
operator coverage.

## Usage

### ONNX input through HIP-EP

With the XIR-enabled runner and matching EP library installed together:

```bash
hip-onnx-runner -m model.onnx --emit-xir model.xir.mlir
```

The destination must not already exist and its parent directory must exist.
No separate ORT optimization script, MLIR dump variables, intermediate HIP
file, or `--no-run` flag is needed. ORT uses the runner's normal session graph
optimization settings (`--graph-opt-level` can override them).

Export uses a dedicated init/MLIR-pass configuration, requests inline
initializers through the existing importer option, and automatically selects
the EP's CPU-device mode before loading it. No GPU device is required by this
path, but the EP shared library and its load-time dependencies must still be
available. CPU fallback is allowed only to finish creating the ORT session:
the export pass does not fuse any nodes into a GPU runtime custom op and the
runner never executes inference.

The compiler runs `buildOnnxToHipPipelineHead`, tensor shape inference, and
`createConvertHipToXIRPass`, then verifies the XIR module. It does not enter the
GPU pipeline tail, externalize constants, build hipDNN graphs, generate LLVM
artifacts, or JIT-load a model. The ONNX-to-HIP conversion rules and normal
pipeline remain unchanged. Inline export may use more host memory than the
normal zero-copy initializer path. Packed 4-bit constants remain unsupported.

Only a single whole-model export is accepted. Unsupported HIP-to-XIR operations
are retained in the exported module. Missing EP callbacks, repeated graph
compilations, and empty outputs still fail; the runner
does not silently export one partition or accept an old output file. Output is
staged beside the destination and published only after session creation and
verification succeed. `--provider-options`, `--no-ep`, and `-L` cannot be combined
with `--emit-xir`. Both runner and EP must be built with the XIR option enabled;
an OFF runner reports the required build option rather than starting a session.
The dedicated `morphizen-level1-pass-xir-export` plugin is registered only in an
ON build; an older or OFF EP cannot silently select the GPU compiler instead.

### Existing HIP IR

```bash
build/bin/hip-to-xir-opt input.hip.mlir --convert-hip-to-xir -o output.xir.mlir
```

For consumers that do not register the HIP dialect, add
`--mlir-print-op-generic` to serialize retained HIP operations in generic MLIR
form. Native `hip-onnx-runner --emit-xir` export uses generic form automatically.
The consumer must allow unregistered dialects to parse such mixed IR.

Use the actual target path emitted by your HIP-EP build if its runtime output
directory differs. Library callers can link `HipToXIR`, include
`hip/Conversion/HipToXIR/Passes.h`, and add
`mlir::hip::createConvertHipToXIRPass()` to their pass manager.

For example, a tensor-level addition:

```mlir
module {
  func.func @add(%ctx: !hip.context, %left: tensor<2x3xf32>,
                 %right: tensor<3xf32>) -> tensor<2x3xf32> {
    %init = tensor.empty() : tensor<2x3xf32>
    %result = hip.add(%ctx) ins(%left, %right : tensor<2x3xf32>, tensor<3xf32>)
      outs(%init : tensor<2x3xf32>) -> tensor<2x3xf32>
    return %result : tensor<2x3xf32>
  }
}
```

becomes a function with two tensor arguments, an `xir.add`, and the same
tensor return type; neither the HIP context nor the empty destination remains.

## Validation and remaining work

The synthetic conversion contract suite covers accepted conversions and rejection cases,
including broadcast, convolution attributes/layouts, Q/DQ parameters,
insert-slice initialization, unsupported operations, and constant storage.
It also checks mixed HIP/XIR dataflow, preservation of live HIP context and
unsupported variants without error diagnostics, and explicit strict mode.
Every successful output is parsed and verified in a fresh tool invocation.
These are structural tests, not numerical correctness or performance tests.

`HipXirExportRequestTests` covers staging, cleanup, missing/failed/repeated
callbacks, and existing destinations without ORT or a GPU.
`HipXirExportPipelineTests` runs generic ONNX MLIR through the native compiler
export entry point and independently verifies the resulting XIR. It does not
replace an ONNX-file/ORT/EP end-to-end test with matching runtime dependencies.
`HipXirExportCliTests` checks argument rejection before EP loading.
`HipXirExportOnnxTests` exercises the real runner, ORT and EP with embedded and
external initializers and checks unsupported-model failure. It requires the
Python `onnx` package and is explicitly skipped when that package is absent.

Before runtime integration: validate against an independent ONNX/CPU reference,
resolve numerical mismatches, add model-independent execution tests, and
establish an external-XIR dependency/toolchain policy. Partitioning, buffer
ownership, device synchronization, and HIP-EP runtime dispatch are separate
follow-ups. No accuracy-pass or performance-equivalence claim is made here.
