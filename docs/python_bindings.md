<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# `hip_mlir` Python Package

`hip_mlir` is a self-contained Python package of the MLIR Python bindings with
the HIP dialect, packaged the way IREE ships `iree.compiler`. It builds HIP IR
from Python, compiles it with the same driver as `hip-compiler`, and runs the
artifact on numpy arrays. It does not use the upstream `mlir` package and can be
imported in the same process as it.

It is separate from the `onnxruntime_ep_hip` wheel (`BUILD_PYTHON_WHEEL`) and
from MorphiZen's embedded CPython (`BUILD_PYTHON`), and nothing is linked into
the Execution Provider.

## Build and install

Install the packages from MLIR's `mlir/python/requirements.txt` first:

```bash
pip install "nanobind>=2.9,<3" PyYAML typing_extensions numpy ml_dtypes
```

nanobind, PyYAML, and typing_extensions are needed to build the bindings; numpy
and ml_dtypes are needed at run time by array-based APIs. The upstream file also
pins numpy to versions without wheels for the newest Python releases, so install
the packages directly rather than with `pip install -r`.

Build with `python build.py --enable_python_bindings`
(`-DBUILD_HIP_MLIR_PYTHON=ON`). It is off by default. The package is built into
`<build_dir>/python_packages/hip_mlir` and installed into
`<install_dir>/python_packages/hip_mlir`; put that `python_packages` directory
on `PYTHONPATH`. Building and lowering IR needs nothing else on `PATH`.

The package needs no ONNX Runtime. With `-DHIP_EP_BUILD_ORT_EP=OFF` the build
leaves out the execution provider, and MorphiZen, ONNX Runtime and protobuf are
neither fetched nor built. It builds the compiler, its tools (`hip-compiler`,
`hip-mlir-opt`, `hip-test`, `hip-inspect`) and this package.
`BUILD_PYTHON_WHEEL` packages the EP, so it needs the option on.

## Building IR

Importing `hip_mlir.ir` registers the HIP dialects and passes, so every new
`hip_mlir.ir.Context` already has HIP. `hip_mlir.dialects.hip` operation classes
are generated from `HipOps.td`, and `hip_mlir.dialects.hip.ContextType` wraps
`!hip.context`. The package also contains `hip_mlir.rewrite`,
`hip_mlir.passmanager`, `hip_mlir.extras`, and the builtin, func, arith, memref,
scf, cf, and tensor dialect modules.

`test/lit/Python` uses `hip_mlir`; those tests are skipped when the bindings are
not built. See [test/lit/README.md](../test/lit/README.md).

## Compiling and running

`hip_mlir.compiler` and `hip_mlir.runtime` compile and run a graph without
leaving Python:

```python
from hip_mlir import compiler, runtime

artifact = compiler.compile(module, "out/model.bc")  # native=True for a .dll/.so
model = runtime.Model(artifact)
(y,) = model.run(x, w)  # numpy arrays in, numpy arrays out
```

`compile` takes a module with a `@main_graph` function, holding either ONNX IR
or HIP tensor IR built with `hip_mlir.dialects.hip`, and runs the same driver as
`hip-compiler`. It works on a copy of the module. Constants go to
`<name>.constants.bin` next to the artifact, where `<name>` is the module's
`sym_name` or else the artifact's file stem.

The returned `Artifact` also carries the numpy dtypes of the graph outputs, read
from `@main_graph`'s result types, because the artifact's metadata records only
shapes and element sizes. A `Model` loaded from a path needs `output_dtypes=` to
run.

A dynamic extent in `@main_graph` (`tensor<?x3xf32>`) accepts any size at run
time: `Model.inputs` and `Model.outputs` report it as `None`, and each output
comes back with the shape the graph computed for that run.

`compiler.record_graph_io_metadata(module)` stamps the graph I/O metadata
(`hipdnn.{input,output}_{count,shapes,element_sizes}`) from `@main_graph`'s
signature, as `convert-onnx-to-hip` does for ONNX input. Call it after building
HIP tensor IR that is lowered with `hip-tensor-to-llvm-pipeline`, which has no
ONNX head to record it. `compile` does not need it, because its pipeline runs
`convert-onnx-to-hip`.

### Device arrays and caller-owned outputs

`Model.run` also takes C-contiguous arrays that already live on the GPU
(anything that implements `__dlpack__`, such as a ROCm torch tensor). They are
passed to the graph by pointer, with no host copy. The caller must keep them
alive for the call and must have synchronized the stream that produced them,
for example with `torch.cuda.synchronize()`.

By default the outputs are copied to the host as numpy arrays. Pass
`allocator=` to receive them as device arrays instead. `allocator(shape, dtype)`
is called once per output, from inside the graph, as soon as the output shape is
known (so dynamic shapes work), and must return a device array with at least that
many bytes. The graph writes into it, and `run` returns those arrays:

```python
def alloc(shape, dtype):
    return torch.empty(shape, dtype=torch.float32, device="cuda")

torch.cuda.synchronize()
(y,) = model.run(x_gpu, allocator=alloc)  # y is a torch tensor on the GPU
```

`run` returns after the graph's stream has been synchronized, so `y` can be
consumed by torch directly. The process has to use one HIP runtime: import
`torch` before `hip_mlir.runtime` so that the HIP runtime that torch loaded is
the one `hip_mlir` links against. An allocator that raises or returns a host or
too-small array aborts the process, because the generated code writes through
the returned pointer without a status check.

## Example: a torch module on the GPU

`python/examples/torch_export_to_hip.py` captures a `torch.nn.Module` with
`torch.export`, lowers its ATen nodes to HIP IR with the `hip_mlir.dialects.hip`
op classes, compiles it, runs it on the GPU, and compares the result with torch.
Each of its three models covers a different shape case:

```bash
pip install torch  # the CPU build is enough
python python/examples/torch_export_to_hip.py --print-ir                    # mlp: static shapes
python python/examples/torch_export_to_hip.py --model flatten --dynamic-dims 0,1
python python/examples/torch_export_to_hip.py --model nonzero --dynamic-dims 0 --print-torch-graph
```

- Supported nodes are float32: `aten.linear` (a `hip.matmul` plus a broadcast
  `hip.add`, with the weight stored as `(in, out)` so no transpose runs), `add`,
  `sub`, `mul`, `gelu`, `silu`, `sigmoid`, `tanh`, `reshape`/`view`, `nonzero`, and
  `sym_size` with `+ - * //` on sizes. Other nodes raise `NotImplementedError`.
- The parameters that export lifts out of the module become `hip.constant` ops.
- `silu` lowers to `hip.swish` with alpha 1, because `hip.silu` has no runtime
  kernel on the default pipeline.

### Dynamic shapes in the example

`--dynamic-dims 0,1` declares those dims of every input dynamic to
`torch.export`. The exported graph records them as symbolic sizes, for example
`x: [s77, s27, 8]`, and the converter turns a symbolic extent into `?`.
`--print-torch-graph` shows the graph and its range constraints.

The lowering gives every tensor a list of extents. An extent is a Python int when
it is known and an index SSA value when it is not, and each destination
`tensor.empty` is sized from it. After each node the lowered shape is compared
with the one torch recorded, and a disagreement raises `ValueError`. One compiled
artifact then runs at several shapes.

- **Shapes that follow from the input shapes** (`flatten`). Export records
  `x.shape[i]` and `b * s` as `aten.sym_size.int` and `operator.mul` nodes, which
  lower to `tensor.dim` and `arith` ops (folded when both sizes are static). A
  `reshape` that merges or splits the leading dims lowers to
  `tensor.collapse_shape` or `tensor.expand_shape`, with the target sizes as the
  `output_shape` operands. A `-1` size is resolved only when torch recorded a
  static extent for it, and other reshapes are not supported. The runtime asserts
  and range constraints that export adds are not emitted, so the example does not
  check that the sizes passed to `reshape` multiply to the element count.
- **Shapes that depend on values** (`nonzero`). The lowering follows the
  compiler's `onnx.NonZero` pattern. The destination is allocated for `numel(x)`,
  the kernel writes the real count to a device scalar, and `hip.readback_dim`
  synchronizes and reads it back so the result is sliced to `(N, rank)` and
  transposed, because `hip.nonzero` is `(rank, N)`. Reading the scalar with
  `tensor.extract` would race with the kernel. `N` is an unbacked symbol in the
  exported graph (`[u0, 2]`), it is dynamic even for a static input, and
  `Model.outputs` reports it as `None`. An `allocator` passed to `Model.run` is
  asked for the exact `(N, rank)` shape, which `--gpu-tensors` shows with a GPU
  build of torch.
## Runtime requirements

`runtime.Model` loads the artifact with the Execution Provider's loader, so
bitcode is JIT-compiled in the Python process. On a real-runtime build it needs
a GPU that matches `HIP_ARCHITECTURES`. On Windows, `hip_mlir.runtime` looks for
`amdhip64_*.dll` in `%THEROCK_DIST%\bin` and then on `PATH`. The build copies
`custom_kernels_<arch>.dll` into `hip_mlir/_mlir_libs`, because the JIT loads it
from its own directory.
