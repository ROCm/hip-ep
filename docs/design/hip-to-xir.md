# Experimental HIP-to-XIR conversion

This opt-in proof of concept converts extracted static tensor HIP functions
to an externally provided XIR dialect. It follows the per-operation rewrite
structure of `OnnxToHip`, not the buffer-level `HipToLLVM` lowering.

The default build and the production ONNX Runtime execution-provider pipeline
are unchanged. The pass is registered only in the separate `hip-to-xir-opt`
tool; setting `HIPDNN_EP_PIPELINE` does not enable it. It neither compiles an
NPU executable nor implements device partitioning or heterogeneous execution.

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
cmake --build build --target hip-to-xir-opt
ctest --test-dir build -R '^HipToXIRContractTests$' --output-on-failure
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
- Each function starts with an unused-after-conversion `!hip.context` argument.
  Other arguments and all results are positive-size static, unencoded tensors.
- HIP compute operations use the function's context and one matching
  `tensor.empty` destination, with no regions and one result.
- Constants are inline dense tensor attributes, not external buffers/pointers.
- Unsupported operations, attributes, types, shapes, or partially initialized
  tensors cause failure rather than silent fallback or approximate lowering.

The pass operates on a cloned module and verifies the converted module before
replacing the original body. On success, compute operations belong to XIR,
the HIP context argument is removed, and function returns remain unchanged.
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

```bash
build/bin/hip-to-xir-opt input.hip.mlir --convert-hip-to-xir -o output.xir.mlir
```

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

The synthetic contract suite covers accepted conversions and rejection cases,
including broadcast, convolution attributes/layouts, Q/DQ parameters,
insert-slice initialization, unsupported operations, and constant storage.
Every successful output is parsed and verified in a fresh tool invocation.
These are structural tests, not numerical correctness or performance tests.

Before runtime integration: validate against an independent ONNX/CPU reference,
resolve numerical mismatches, add model-independent execution tests, and
establish an external-XIR dependency/toolchain policy. Partitioning, buffer
ownership, device synchronization, and HIP-EP runtime dispatch are separate
follow-ups. No accuracy-pass or performance-equivalence claim is made here.
