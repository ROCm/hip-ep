<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Op report

`HIPDNN_EP_DEBUG=1` prints, for each compile, which HIP ops the ops of the
model became, and every op that has no conversion. It changes no code: the
compiled artifact is the same with and without it.

```sh
HIPDNN_EP_DEBUG=1 hip-onnx-runner -m model.onnx --no-run   # ONNX
HIPDNN_EP_DEBUG=1 hip-torch-runner -m model.pt2 --no-run   # PyTorch
```

`--no-run` compiles without running the model, which leaves out the debug lines
of the run. The report goes to stderr of the process that compiles, so any
application on hip-ep prints it.

```text
[hip-ep report] ONNX: 6 ops (4 types) -> 6 HIP ops after conversion -> 4 after optimization
  SPLIT: 1 of 6 ops became several HIP ops each
       1  Clip -> 2 HIP ops: 1 max + 1 min
  ONE HIP OP: 2 of 6 ops became one HIP op each
       2  Relu -> max
  MERGED OR REMOVED: 2 of 6 ops have no HIP op left after optimization
       2  Transpose
  NO HIP OP: 1 of 6 ops need no HIP op
       1  Reshape
```

A line reads "2 `Relu` ops of the model, each became one `max`". The number in
front counts ops; what follows the arrow is for each one of them, after
optimization. `(8 before optimization)` follows where the conversion made
another number. Ops of one type share a line unless they became different HIP
ops, so a large model prints about as many lines as a small one.

| Section | Meaning |
|---|---|
| `UNSUPPORTED` | No conversion takes these ops. The compile fails. |
| `SPLIT` | Each op is several HIP ops. |
| `ONE HIP OP` | Each op is one HIP op. |
| `SHARED` | One HIP op runs several ops of the model: `2  Conv + Relu -> rocmlir` is two such HIP ops. An op that has other HIP ops as well is also under `SPLIT`. |
| `MERGED OR REMOVED` | The conversion made HIP ops for the op, and none is left: merged into the HIP op of another op, or removed, such as two transposes that cancel. The report cannot tell which. |
| `NO HIP OP` | The op needs none, such as a view. With HIP ops under `NO SOURCE` the title says `have no known HIP op`: one of those may be theirs. |
| `NO SOURCE` | HIP ops whose op of the model is not known. |

A failed compile prints the report too, with every unsupported op. The error of
the compile itself names only the first.

## What it counts

- **Op of the model:** an op of the `onnx`, `torch` or `ggml` dialect that
  returns a tensor and is not a constant, in the graph as the compiler receives
  it. Rewrites before that point (ONNX Runtime's graph optimizations, PyTorch
  decompositions in Python) are not visible.
- **HIP op:** a `HipDpsOp`, that is an op of the `hip` dialect with an output
  buffer, except `hip.size`, which only copies a number. A rocMLIR dispatch is
  one HIP op, `rocmlir`, shared by every op it runs. A fusion that passes on the
  location of one op only gives the HIP op to that op and lists the rest under
  `MERGED OR REMOVED`.

This is the compiled graph, not what the GPU runs. A HIP op is mostly one call
of the runtime, which may launch several GPU kernels: a hipBLASLt product
chooses its own. A HIP op in a loop body counts once, or twice where the
compiler takes the first step out of the loop (`Scan`). Memory copies between
buffers are not counted. So fewer HIP ops do not prove fewer GPU kernels.

There is no report when nothing is compiled, as when the model comes from a
cache.

## Other tools

The report is the one that follows each op of the model, from any frontend, to
its HIP ops after optimization. Use another tool for another question:

| Tool | Shows |
|---|---|
| `model-compatibility` skill | ONNX only: whether each op type converts and lowers, one HIP op it became, and what work is missing |
| `HIPDNN_EP_PERF=1` | ONNX only: calls and GPU time per runtime wrapper, after a run |
| `HIPDNN_EP_ROCMLIR_FUSION_REPORT` | rocMLIR only: the HIP ops inside each fused kernel, as JSON |
| `HIPDNN_EP_IR_DUMP_PATH` | the full IR after each pass of the driver; a PyTorch graph is already converted there |

## How it works

`OpReport` (`lib/Compiler/OpReport.cpp`) attaches an MLIR `PassInstrumentation`
to each pass manager of a compile. Before the first pass it numbers the ops of
the model and wraps the number in their locations (`OpaqueLoc`), which rewrites
hand on to the ops they create. It counts the HIP ops per number after the
`convert-<frontend>-to-hip` pass, and again before `convert-hip-to-llvm` or
where the pipeline ends. `hip-mlir-opt` attaches it as well, so a partial
pipeline reports up to its last pass, and takes the numbers out again
(`OpReport::addCleanup`) before it prints the module.

A rewrite must therefore give a new op the location of the op it replaces, or
the fused location of all of them (`getFusedLoc`). A HIP op whose location was
dropped shows up under `NO SOURCE`.

A conversion that fails marks the ops it cannot convert
(`hip/Conversion/UnsupportedOps.h`). To add a frontend, name its dialect in
`OpReport.cpp`, name its conversion pass `convert-<frontend>-to-hip`, and attach
`CompilerDriver::opReport()` to any pass manager that runs before the driver.
