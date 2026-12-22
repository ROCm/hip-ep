<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# PyTorch frontend

hip-ep compiles PyTorch graphs through `torch.compile(backend="hipep")` and
compiles `torch.export` programs through `pytorch_hip.compile_exported` and
`hip-torch-runner`. Both paths export the graph, torch-mlir imports it as Torch
dialect MLIR, and the native frontend lowers it to tensor-mode HIP IR. From there it shares
the compiler pipeline, LLVM bitcode JIT and runtime with the ONNX Runtime
Execution Provider.

```text
torch.compile ─► FX graph ───────────────┐
torch.export program ─► tensor-only ─────┴─► torch.export ─► torch-mlir (Torch backend contract)
   (.pt2, hip-torch-runner) wrapper          (Python: python/pytorch_hip)  │ UTF-8 MLIR text
                                                      ▼
hipep_pytorch C ABI ─► convert-torch-to-hip ─► HIP compiler pipeline ─► bitcode
   (lib/Frontend/PyTorch)                                                 │
                                                                          ▼
caller tensors + stream ─► inference_compute ◄─ LlvmIrJit + shared runtime
```

| Layer | Location | Build option |
| --- | --- | --- |
| Torch dialect (upstream torch-mlir subset) | `lib/Frontend/PyTorch/TorchMLIR/` | `HIPDNN_EP_BUILD_PYTORCH` |
| Torch-to-HIP conversion | `lib/Frontend/PyTorch/Conversion/TorchToHip/` | `HIPDNN_EP_BUILD_PYTORCH` |
| Native library and C ABI | `lib/Frontend/PyTorch/Backend.cpp`, [`include/hip-c/pytorch_backend.h`](../../include/hip-c/pytorch_backend.h) | `HIPDNN_EP_BUILD_PYTORCH`, real runtime |
| `torch.compile` backend, `torch.export` entry point, `hip-torch-runner` and wheel | `python/pytorch_hip/`, `python/PyTorchWheel.cmake` | `HIPDNN_EP_BUILD_PYTORCH` and `BUILD_PYTHON_WHEEL`, real runtime |

## Torch dialect dependency

hip-ep does not depend on a torch-mlir installation. CMake downloads the
torch-mlir source archive pinned in [`cmake/deps.txt`](../../cmake/deps.txt),
verifies its SHA-256 and extracts only the Torch dialect `IR` and `Utils`
subtrees. They build against hip-ep's own LLVM/MLIR and TableGen. A stamp file
records the extracted subset, so changing the pattern list re-extracts the
tree. `HIPDNN_EP_TORCH_MLIR_ARCHIVE` points at a local copy of the archive for
hosts without network access.

Upstream's Torch IR sources call helpers in `TorchMLIRTorchUtils` without
declaring that link edge, and adding it would form a CMake cycle through an
OBJECT library. Consumers link the `HipTorchMLIR` interface target instead,
which links both archives in a rescan group.

A mock build (`BUILD_MOCK_RUNTIME`) builds the dialect and the conversion pass
for `hip-mlir-opt` and the lit tests, but not `hipep_pytorch`.

## Conversion: `convert-torch-to-hip`

The pass lowers a Torch backend-contract module (value tensors, known dtypes)
to tensor-mode HIP IR built from the `hip`, `arith` and `tensor` dialects. It
is a full dialect conversion. Any Torch op left over is a legalization error,
and the whole graph is refused. The frontend never emits a partially lowered
module.

- **Types.** `!torch.vtensor` becomes a builtin ranked tensor with signless
  integers. `!torch.int`, `!torch.bool` and `!torch.float` become `i64`, `i1`
  and `f64`. Lists built by `prim.ListConstruct` become 1-D tensors. `None`,
  device and string values convert to nothing.
- **Preprocessing.** Before the conversion, `refineStaticSliceShapes` and
  `foldStaticIndexCoordinates` resolve slice shapes and index coordinates that
  are compile-time constants, so the patterns see static values.
- **Patterns.** One file per operator family under `Patterns/`: activations,
  arithmetic, attention, constants, convolution, copy, creation, elementwise,
  embedding, indexing, layer norm, layout, matmul, pooling, reductions,
  resampling, sort, stable math, static scalars and tensor ops. A pattern must
  reject an unsupported case with `notifyMatchFailure` before it emits any op.
  A 1D convolution (and transposed convolution) lowers as the 2D one over a
  unit height: the input and weight gain that axis, the window attributes gain
  a neutral leading entry, and the result collapses back to NCL.
  Broadcast and reduction shapes are validated through the HIP dialect's
  `inferBroadcastShape` and `inferReductionShape` in `HipShapeUtils`; see
  [hip-shape-inference.md](hip-shape-inference.md).
- **Unregistered ATen operators.** torch-mlir imports an ATen op it has no
  registered Torch op for as `torch.operator "aten.<name>"`. The
  `OperatorDecompositions` patterns rewrite the listed ones (for example
  `aten.concat`, `aten.diff`, `aten._weight_norm`, the stable sorts and
  `upsample_linear1d`) into registered Torch ops. `isAtenOperator` refuses any
  name not on that list, so no pattern lowers an operator the capability
  document omits.
- **Dynamic shapes.** A `?` dimension stays dynamic through the conversion; see
  [Dynamic shapes](#dynamic-shapes). Static graphs take their original code
  paths and produce the same IR as before.
- **Runtime coverage.** A lowering does not duplicate runtime limits. Dtype,
  rank and size coverage that the HIP runtime or a kernel already checks is
  left to that layer.

`hip-mlir-opt --convert-torch-to-hip` runs the pass on its own; see
[pipeline_pass_menu.md](../pipeline_pass_menu.md).

### Dynamic shapes

`torch.export` names each dynamic size with a shape symbol (`torch.symbolic_int`
with its `min_val`/`max_val`) and binds every tensor's sizes to expressions of
those symbols (`torch.bind_symbolic_shape`). The conversion uses them as
follows (`Conversion/TorchToHip/TorchShape.{h,cpp}`, `Symbols.cpp`):

- **Facts.** `attachSymbolicShapes` turns the bindings of function arguments
  into an argument attribute and erases the symbol ops. A
  `torch.runtime.assert` or scalar assertion is erased only when interval
  arithmetic over the symbols' `min_val`/`max_val` shows it holds for every
  admitted size (it then restates a constraint the runtime checks before every
  run); any other assertion, such as a divisibility guard, fails the
  conversion because nothing would enforce it. A binding that cannot be
  trusted is dropped: fewer facts, never a wrong one.
- **Destinations.** Every destination comes from `createEmpty`, which emits the
  plain static `tensor.empty` for a static type and otherwise needs a size for
  each `?` dim. A pattern therefore cannot leave a dynamic dim unsized.
  Elementwise, broadcast, reduction and matmul results reuse the shared
  `createBroadcastEmptyTensor`, `createReductionEmptyTensor` and
  `createMatmulEmptyTensor` helpers.
- **Equality proofs.** Where two dynamic sizes must agree (a matmul contraction
  dim, the dims of a concatenation, attention operands), `proveEqual` traces
  each size to its origin (`tensor.dim`, reshape and slice sizes), then to the
  shape symbols, then to MLIR's `ValueBounds`. A pattern whose proof fails
  reports a match failure; nothing is assumed.
- **Scalars.** `aten.size.int` of a dynamic dim becomes an `index_cast` of
  `tensor.dim`; integer arithmetic on sizes lowers to `arith`.
- **Supported dynamic ops.** Elementwise, comparison, Boolean and activation ops,
  the `log1p`/`softplus`/`logaddexp` family, `view`/`reshape`, permute/transpose,
  (un)squeeze, broadcast, `mm`/`bmm`/`matmul`/`linear`, sum/mean/amax/amin/max,
  `max.dim`/`argmax`/`all`/L2 norm/`cumsum`/softmax, scaled dot product attention
  (static head size), slice, select, split, cat, flip, roll and constant padding
  (slice and select also along the dynamic axis, with constant bounds),
  `gather`, tensor indexing, `index_select` (static FP16, FP32 or BF16 data and
  a rank-one index of dynamic length),
  `empty`/`empty_like`/`full_like`/`fill`/`copy_` and `empty` sized by run-time dims, `arange` with a run-time end, `embedding`, a
  scalar `pow`, and convolution, average pooling and nearest/bilinear resizing
  with a dynamic batch only (window geometry and channel/spatial extents stay
  static). Everything else refuses a dynamic dim and the graph falls back
  (torch.compile) or raises (torch.export, strict). Ops with a static-only
  lowering today (for example LayerNorm through FP64 sums,
  `sort`/`topk`, variance) behave the same with and without symbols.

### Capability document

`hipep_pytorch_capabilities_json()` returns the frontend's coverage, generated
from the registered patterns, so it cannot drift from the code:

| Key | Content |
| --- | --- |
| `schema` | Document revision; equal to `HIPEP_PYTORCH_ABI_VERSION`. |
| `lowered` | Torch ops with a lowering pattern (`aten.*`, `prims.*`). |
| `operators` | `torch.operator` names the decompositions accept. |
| `structural` | Constants, lists and `vtensor.literal`. |
| `dynamic` | `true` when the shaped run calls accept symbolic sizes. Additive: `schema` is unchanged. |
| `keep_whole` | Ops the importer must not decompose: `aten.scaled_dot_product_attention`, which lowers as one HIP attention op, and `aten.native_layer_norm` and `aten.native_group_norm`, whose decompositions need FP64 sums and divisions that hip-ep has no kernel for. |

A listed op may support only a subset of its dtypes, shapes or attributes.
The Python backend reads `keep_whole` from this document and passes it to
torch-mlir as `backend_legal_ops` and to the decomposition table, so the list is
owned by the native library and not repeated in Python.
Print the document from a build with:

```sh
python -c "import ctypes, json; lib = ctypes.CDLL('<path>/hipep_pytorch.dll'); \
lib.hipep_pytorch_capabilities_json.restype = ctypes.c_char_p; \
print(json.dumps(json.loads(lib.hipep_pytorch_capabilities_json()), indent=1))"
```

## Native library and C ABI

`hipep_pytorch` is a shared library with a C ABI and no Python or LibTorch
dependency. A C client can compile and run a graph on its own (see
`test/lit/Frontend/PyTorch/test_c_abi.cpp`). The header documents each call; the contract is:

| Call | Behavior |
| --- | --- |
| `hipep_pytorch_abi_version` | Returns `HIPEP_PYTORCH_ABI_VERSION`. Clients refuse a mismatch. |
| `hipep_pytorch_compile_mlir` | Parses UTF-8 MLIR, lowers it, compiles it to bitcode and JIT-loads it for one device. Accepts a Torch module whose entry is `main` or a tensor-mode HIP module whose entry is `main_graph`, but not both. Malformed MLIR returns `INVALID_ARGUMENT`; a graph that cannot be lowered or compiled returns `UNSUPPORTED`. `options_json` may set `opt_level` and `verbose`; any other setting is refused. |
| `hipep_pytorch_input_count`, `_output_count` | The number of entry arguments and results. |
| `hipep_pytorch_get_input_desc`, `_get_output_desc` | Dtype, rank, sizes and element strides for each entry argument and result. A dynamic size is -1, and so is a stride that depends on one. The arrays live with the executable. |
| `hipep_pytorch_run_graph` | Binds caller-owned device buffers in entry order and runs on the caller's stream. Refuses an executable with dynamic sizes. |
| `hipep_pytorch_is_dynamic`, `_symbol_count`, `_get_symbol` | Whether any size is dynamic, and each shape symbol's name and inclusive range. |
| `hipep_pytorch_output_shapes` | Output sizes for concrete input sizes. Checks static sizes, repeated symbols, ranges and the exported constraints; a violation returns `INVALID_ARGUMENT`. Works for static graphs too. |
| `hipep_pytorch_run_graph_shaped` | `run_graph` for concrete input sizes, with the same checks. |
| `hipep_pytorch_paged_attention_workspace_size`, `hipep_pytorch_paged_attention` | FP16 paged causal attention that appends the new keys and values to the KV caches in place, called directly and not through a graph. See [Paged attention](#paged-attention). |
| `hipep_pytorch_release_graph` | Frees the executable after all host calls on it have returned. |
| `hipep_pytorch_last_error` | Thread-local diagnostic for the last failed call. |

### Compilation

1. Parse the module with the Torch and HIP dialects registered and collect
   diagnostics.
2. For a Torch module, insert the `!hip.context` argument, run
   `convert-torch-to-hip` and rename the entry to `main_graph`.
3. Record input and output shapes, element sizes and element types as
   `hipdnn.*` module attributes, which the generated model ABI uses. See
   [compiler-runtime-contract.md](compiler-runtime-contract.md).
4. Run the fixed HIP-input pipeline with `CompilerDriver::compileHipModuleToBitcode`.
   It runs the folds of the ONNX head and then the common tail (see
   [HIP-dialect input](../pipeline_pass_menu.md#hip-dialect-input)).
   `HIPDNN_EP_PIPELINE` and `HIPDNN_EP_ROCMLIR` do not apply to HIP input;
   setting either prints a warning.
5. JIT-load the bitcode with `LlvmIrJit::createSharingRuntime`, run
   `inference_init`, wait for initialization on the runtime's own stream, and
   then drop the host copies of the externalized constants. The constants
   travel through an in-memory `morphizen::FileSystem`, never through disk.

Graph arguments and results must be ranked tensors of `f32`, `f16`, `bf16`,
`i64`, `i32` or `i1` with nonempty static sizes or dynamic (`?`) sizes. Their
layout is contiguous and row-major.

For a dynamic graph, the symbols, ranges and per-dimension expressions are read
from the Torch module before the conversion erases them. Compilation returns
`UNSUPPORTED` if an output size is not a linear function of symbols that some
input size determines, so a compiled executable can always answer
`output_shapes`.

### Devices

The JIT compiles for the process's selected HIP device, so compilation fixes
that selection to the requested ordinal first. An ordinal that does not exist
returns `INVALID_ARGUMENT`. A request for anything other than device 0, or
for a device other than the one the process already locked, returns
`UNSUPPORTED`. Both checks happen before the process-wide selection is
committed. Every call restores the caller's current device.

### Execution

`run_graph` binds the caller's buffers directly, with no copies:

- Inputs go into the `inference_compute(state, inputs)` span. Outputs are
  returned through the output-allocation callback, which checks each request
  against the compiled descriptor. See
  [output-allocator-design.md](output-allocator-design.md).
- Output buffers must not overlap each other. An output that overlaps an input
  is computed into a reusable staging buffer and copied back, because the graph
  may still read the input while it writes the result.
- The runtime state's stream is swapped for the caller's stream for the
  duration of the call (`hipStreamLegacy` for a null stream). The thread's
  current stream is restored afterwards.
- The call synchronizes the caller's stream before it returns, also when the run
  fails. The runtime may enqueue work after its last synchronization, and an
  error path may skip it.
- One executable serializes concurrent `run_graph` calls with a mutex.
- `run_graph_shaped` first resolves the shape symbols from the input sizes,
  checks them, computes every output size and then runs as above on buffers of
  those sizes. If the graph still asks for an output of a different shape, the
  request gets a scratch buffer, never NULL, and the run fails with `ERROR`
  after the graph returns. If even that scratch buffer cannot be allocated,
  the process aborts with a message, as the ONNX Runtime allocator callback
  does: the callback has no way to report failure to the generated code.

### Paged attention

`hipep_pytorch_paged_attention` exposes the existing FP16 paged-attention
kernel (`hip_paged_attention_f16_runtime`, the one behind the `PagedAttention`
operator) so a serving engine can call it outside a compiled graph. The call is
additive within ABI 3: it takes a `hipep_pytorch_paged_attention_desc` whose
first field is `struct_size` (a larger structure from a newer caller is
accepted, a smaller one than the first version is `INVALID_ARGUMENT`), a
workspace of `hipep_pytorch_paged_attention_workspace_size` bytes, a device
status word and a stream.

- The kernel is not linked into `hipep_pytorch`. The per-arch
  `custom_kernels_<arch>` library beside it is loaded by path for the current
  HIP device's architecture, through the same candidate list the JIT uses
  (`customKernelLibraryCandidates`), once per architecture. The wheel already
  ships that library in `pytorch_hip/_libs/`. A missing library returns
  `UNSUPPORTED`.
- The caches are updated in place: each cache is passed as both the pool and its
  own copy source, so the kernel copies nothing. Caches, output and workspace
  must not overlap each other or the inputs.
- Everything the descriptor states is checked on the host and reported through
  the status enum and `hipep_pytorch_last_error` before any work is queued:
  dtype (FP16 only, else `UNSUPPORTED`), positive int32 dimensions, a
  head count that is a multiple of the KV head count, a finite non-negative scale
  (0 selects `1/sqrt(head_size)`), null or misaligned pointers, and a workspace
  or status word that is missing, misaligned or too small. A geometry the kernel
  has no tile for returns `UNSUPPORTED`. `num_tokens == 0` is a successful
  no-op that needs no storage.
- Values in device memory (`query_start`, `past_lengths`, the block table) are
  validated by the kernel on the device before it appends. An error latches a
  code into the caller's int32 status word and suppresses every write to the
  caches and output. The word is sticky, so it must start at zero and be read
  after the stream completes. The first call of a geometry may synchronize the
  stream once to read the launch summary, and a metadata error found then is also
  returned as `ERROR`. `pytorch_hip._attention.paged_attention` does not raise for
  an `ERROR` whose code is in the status word: `check_status` reports it, as for
  later calls.
- The call only submits work. It uses the caller's stream (null selects the
  default stream) and the current HIP device, and it does not synchronize
  otherwise. The workspace must stay untouched until the stream has finished.

## Python package

`python/pytorch_hip` holds both Python entry points. They share the import
(`import_mlir`) and execution (`run_executable`) helpers:

- **Import.** `torch.export` at concrete inputs fixes the calling convention.
  The program is decomposed with torch-mlir's decomposition table before
  torch-mlir imports it with `output_type="torch"`. Decomposing first exposes
  an in-place state update as a mutation output, which is refused. Outputs
  that alias an input or one another (a returned view, a repeated value) are
  refused too, because every native output is fresh storage and would stop
  sharing memory with its source. `as_strided` over an input is refused too:
  it addresses the input's storage, but the graph runs on a contiguous copy of
  its inputs, and the decompositions would turn it into a gather that hides
  the difference, so the check runs before them. The `keep_whole` ops are passed as
  `backend_legal_ops`.
- **Execution.** Outputs are allocated on the device from the compiled
  descriptors (for a dynamic graph, from `output_shapes`), inputs are made
  contiguous, and `run_graph` or `run_graph_shaped` runs on the device's
  current stream. Stream capture is refused.
- **Symbolic sizes.** `import_mlir` takes `dynamic_shapes`. It then imports
  with `import_symbolic_shape_expressions=True`, so the module carries the
  symbols and their ranges. `symbolic_dimensions` builds the `torch.export.Dim`
  objects, one per shape symbol, with its range.

### torch.compile backend

`compile_region` compiles each captured region once for its device, dtypes,
static shapes and autocast state. With `dynamic=True` (or after Dynamo marks a
dimension dynamic), the graph's symbolic dimensions do not count as part of the
shape: one compile serves every size within Dynamo's range. Dynamo passes each
shape symbol as an extra integer input, which the C ABI cannot bind, so the
region is wrapped in a module that reads each such size off the tensor
dimension carrying the symbol. The export runs outside Dynamo's tracing
context. A region the backend cannot take (CPU
tensors, grad mode, a size that is not one plain symbol, an import failure, an
`UNSUPPORTED` compile) runs in PyTorch, unless `require_full_compilation` turns the
fallback into an error. A failure after native execution starts is never
replayed in PyTorch.

### torch.export entry point

`compile_exported(program)` returns a callable with the program's own
calling convention. The C ABI binds only tensors, but an exported program can
take Python scalars, which torch-mlir keeps as `!torch.int` or `!torch.float`
arguments, and can have dynamic dimensions. On the first call for an input
signature, a wrapper module closes over the non-tensor arguments and calls
`program.module()`. The wrapper is re-exported with the program's own dynamic dimensions
(each shape symbol with its range from `program.range_constraints`), so one
compile serves every size in the exported range. The signature (argument tree,
non-tensor values, tensor devices, dtypes and static shapes) keys a cache of
executables. A non-tensor value is keyed by its type and exact value, because
`1`, `1.0` and `True` (and `0.0` and `-0.0`) compare equal but trace to
different graphs; a float is keyed by its hex form so that a NaN matches
itself. A call outside the exported range, or a graph that does not compile
with symbolic sizes, falls back to a compile at the concrete shapes. Tracing
runs on the device that holds the program's state:
torch-mlir imports the weights as constants, and hip-ep uploads them when it
loads the graph. There is no PyTorch fallback. A call under autocast is
refused: the exported graph fixes its dtypes, and retracing it under autocast
would change them with state the cache key does not hold.
Every compilation freezes the weights, so a call checks the version counters
of the program's state against those taken at construction and refuses an
in-place update, rather than let signatures compiled before and after it
differ in their weights. Writes through `.data` bypass the counter.
A compilation runs under a lock of its own signature, so threads that call with
the same new signature share one compilation instead of each building an
executable.
The cache is unbounded by default; `max_cache_size` makes it a least-recently-used
cache. An evicted executable is released by its finalizer when the last call
that holds it returns.

`hip-torch-runner` (`pytorch_hip.runner`) loads a `.pt2` program or exports
a Python model file and compiles it with `compile_exported`. It runs the model
on its example inputs and can time it and verify it against the exported
program in eager mode. For the features both runners have, its options and
exit codes follow the torch-hip-plugin runner of the same name.

[pytorch_compile_backend.md](../pytorch_compile_backend.md) covers usage,
installation, the wheel's packaging contract and the Python tests.
[pytorch_vllm.md](../pytorch_vllm.md) covers the vLLM plugin, which compiles
vLLM's piecewise subgraphs through the `torch.compile` backend's
`compile_region`.

## Testing

| Suite | Location | Requirements | Proves |
| --- | --- | --- | --- |
| Conversion lit tests | `test/lit/Frontend/PyTorch/` | `HIPDNN_EP_BUILD_PYTORCH` (the `hip_pytorch` lit feature); no GPU, so they also run in mock builds | Each lowering's HIP IR with FileCheck, and the diagnostics for refused cases. |
| Paged attention C ABI test (`PyTorchPagedAttentionAbiTest`) | `test/lit/Frontend/PyTorch/test_paged_attention_abi.cpp` | None beyond building `hipep_pytorch` | Host-side argument validation: structure size, dtype, dimensions, scale, null and misaligned pointers, and the zero-token no-op. Every case is decided before a HIP device or the kernel library is used. |
| C ABI test (`PyTorchCAbiTest`, `PyTorchCAbiDynamicStrict`) | `test/lit/Frontend/PyTorch/test_c_abi.cpp` | GPU | Descriptors, results against references, ordering on a caller stream and the default stream, a kernel launch on the default stream, aliased and multiple outputs, invalid arguments, that a rejected device does not lock the process, and one dynamic executable run at several sizes with its symbol ranges, output shapes and constraint violations. |
| Python unit tests (`PyTorchPythonUnit`) | `test/pytorch/python/` | PyTorch and pytest in the build's Python | Backend options and fallback, the ctypes binding, library lookup and the HIP-version check. |
| torch.export tests (part of `PyTorchPythonUnit`) | `test/pytorch/python/test_export.py` | As above. GPU cases also need ROCm PyTorch, torch-mlir and the native library, and skip otherwise | Signature caching (scalar keys, autocast and state-update refusal, concurrent compiles, the bounded cache) and argument handling with a fake native layer, plus runner loading and comparison. On a GPU: `compile_exported` at two batch sizes of a dynamic program, and `hip-torch-runner --verify` on a `.pt2`. |
| Paged attention tests (part of `PyTorchPythonUnit`) | `test/pytorch/python/test_attention.py` | Validation cases need only PyTorch; the numeric cases need ROCm PyTorch, a GPU and the native library, and skip otherwise | `pytorch_hip._attention.paged_attention` on a batch of requests with scattered blocks, prefill then single-token decodes, GQA and MHA, against an eager float32 attention. The caches must change in exactly the new tokens' slots, and a bad block id must make `check_status` raise. |
| Dynamic shape tests | `test/pytorch/python/test_dynamic.py` | ROCm PyTorch, torch-mlir, GPU and the native library | `compile_exported` and `torch.compile(dynamic=True)` compile once and match PyTorch at several batch sizes under strict mode. |
| GPU dispatch test | `test/pytorch/python/test_conv2d.py` | Installed wheel, ROCm PyTorch, torch-mlir, GPU | `torch.compile(backend="hipep")` runs in hip-ep under strict mode. |

A test that claims GPU execution must prove native dispatch. Strict mode
turns a silent PyTorch fallback into an error, and the conv2d test checks the
native `wrap_conv` diagnostic.

### CI

Linux CI builds the frontend in its own job, `build-linux-pytorch`, beside the
default build. The job runs on every push to main or a release branch, and on a
pull request or merge group that changes a PyTorch input listed in
`.github/workflows/build-required.yml` (the frontend, its tests and wheel, the
shared HIP lowering and runtime, or a build file). It runs
`build.py` with CPU PyTorch and pytest installed, which covers the
lit suite including the `hip_pytorch` tests, `hipep_pytorch`, the
`pytorch-hip` wheel (uploaded as an artifact) and `PyTorchPythonUnit`. That
last test runs again in its own step with `--no-tests=error`, so a Python
without torch and pytest fails the job instead of skipping the tests. The
runner has no GPU, so the C ABI test and the GPU Python tests do not run in
CI; run them on a GPU host.

Windows has the same job, `build_pytorch` in `windows-build.yml`
(`windows-pytorch.yml`), on a hosted MSVC runner behind the same gate. It also
runs `build.py` with CPU PyTorch, for one generic GPU architecture,
and uploads the wheel. It does not feed the GPU test package, so no GPU
suite covers the frontend yet.

## Limitations

- **Whole graphs only.** A captured region compiles completely or runs in
  PyTorch. There is no partitioning of a region into native and PyTorch parts.
- **Dynamic shapes.** Sizes must be plain shape symbols on the inputs, and
  every output size must be a linear function of them. Ops outside the list in
  [Dynamic shapes](#dynamic-shapes) accept only static dims. A graph the
  frontend cannot compile with symbols compiles per concrete shape
  (torch.export) or falls back (torch.compile). Data-dependent output shapes
  are not supported.
- **One device.** Only HIP device 0 is supported, and the process locks its
  device selection on first use.
- **Synchronous runs.** `run_graph` waits for the caller's stream. Stream
  capture (CUDA graphs) is refused.
- **Inference only.** Graphs run with grad disabled; there is no autograd or
  in-place mutation of graph inputs or module state.
- **Version coupling.** The torch-mlir Python package must emit IR that the
  pinned torch-mlir revision parses, and the wheel must match the HIP release
  of the ROCm PyTorch it runs under.
