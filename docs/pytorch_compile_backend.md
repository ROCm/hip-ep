<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# torch.compile and torch.export in hip-ep (`pytorch-hip`)

The `pytorch-hip` wheel registers `backend="hipep"` with `torch.compile`.
TorchDynamo captures an FX graph, torch-mlir imports it as Torch MLIR, and the
native `hipep_pytorch` library ([C ABI](../include/hip-c/pytorch_backend.h))
compiles and runs it on the tensors' ROCm device. The
[PyTorch frontend design](design/pytorch-frontend.md) covers the conversion,
the C ABI and their limits.

```python
import torch

compiled = torch.compile(model.eval().to("cuda"), backend="hipep")
with torch.inference_mode():
    result = compiled(example_input.to("cuda"))
```

It also compiles a `torch.export` program, in Python with `compile_exported` or
from the command line with `hip-torch-runner` (see [torch.export](#torchexport)),
and serves LLMs through vLLM (see [pytorch_vllm.md](pytorch_vllm.md)).

## Behavior

- Each captured region compiles once for its device, dtypes, static shapes and
  autocast state; a new signature goes through a new Dynamo compile. A call
  that bypasses those guards with a different signature raises
  `HipepUnsupportedError` instead of running native code.
- Dynamic shapes: with `torch.compile(..., dynamic=True)`, or once Dynamo has
  marked a dimension dynamic, one compilation serves every size in Dynamo's
  range for that dimension. The exported symbols and their ranges are checked
  before each run. Sizes must be plain symbols; see
  [Dynamic shapes](design/pytorch-frontend.md#dynamic-shapes) for the ops that
  accept them.
- The backend runs only inference graphs on one ROCm device: grad mode must be
  disabled and every input must be a dense tensor.
- A graph the backend cannot take (CPU tensors, grad mode, a torch-mlir import
  failure, an operation hip-ep does not lower) runs through PyTorch.
  `options={"require_full_compilation": True}` turns that fallback into
  `HipepUnsupportedError`; PyTorch may wrap it in `BackendCompilerFailed`.
- `HipepError` reports installation, compilation and execution faults, a
  missing native library included. A native failure is never replayed in
  PyTorch.
- Outputs are allocated by PyTorch on the current stream. The native run uses
  that stream and synchronizes it before returning.

## torch.export

`pytorch_hip.compile_exported` compiles an `ExportedProgram` from
`torch.export.export` or `torch.export.load`:

```python
import torch
import pytorch_hip
from torch.utils._pytree import tree_map

program = torch.export.load("model.pt2")
compiled = pytorch_hip.compile_exported(program)  # device="cuda" by default
args, kwargs = tree_map(
    lambda v: v.to("cuda") if isinstance(v, torch.Tensor) else v,
    program.example_inputs,
)
outputs = compiled(*args, **kwargs)
```

- Calls take the program's own arguments and return its output structure.
  Every tensor argument must be on the compiled device; non-tensor arguments
  are fixed into the graph.
- Each input signature (static shapes, dtypes, argument structure and
  non-tensor values, each keyed by its type and exact value) compiles once, on
  first use or through `compiled.prepare(...)`. A dimension the program exported as dynamic is not
  part of the signature: one compile serves every size in its exported range.
  A call outside the range, or a graph that cannot compile with symbolic sizes,
  compiles at its concrete shapes.
- The program may live on any device. Tracing runs on the device that holds
  its weights, and hip-ep uploads the weights when it loads the graph.
- There is no PyTorch fallback: a graph hip-ep cannot lower raises
  `HipepUnsupportedError`. Programs that update their buffers in place are
  refused. Outputs do not record autograd history.
- Each compilation freezes the program's weights into its graph, so treat the
  program's state as immutable. An in-place update of a weight after
  `compile_exported` (detected through its version counter) makes later calls
  raise `HipepUnsupportedError`; compile the program again.
- Compilations are kept for the life of the compiled program. A program called
  with many distinct shapes (variable-length sequences) should pass
  `compile_exported(program, max_cache_size=N)`: the least recently used
  signature is then dropped and its native executable released once no call is
  still running it.
- A compiled program may be called from several threads. Calls with a
  signature that is not compiled yet wait for one shared compilation, while
  other signatures stay usable.
- Calls under autocast are refused: the program's dtypes are fixed when it is
  exported, so export it with the dtypes it should run in.

### hip-torch-runner

The wheel installs `hip-torch-runner` (also `python -m pytorch_hip.runner`).
It follows the command line of the torch-hip-plugin runner of the same name
for the options both share:

```sh
hip-torch-runner -m model.pt2 --verify                     # GPU vs PyTorch eager: PASS / VERIFY FAIL
hip-torch-runner -m model.pt2 --warmup 10 --iterations 100 # timing
hip-torch-runner -m my_model.py --verify                   # defines model, example_inputs
```

| `-m` | Model and inputs |
| --- | --- |
| `model.pt2` | A `torch.export.save()` program, run on its saved example inputs. |
| `my_model.py` | A file defining `model` (`nn.Module`) and `example_inputs` (tuple), optionally `example_kwargs` and `dynamic_shapes`; exported in inference mode. |

`--verify` runs the exported program in PyTorch eager on the device it was
exported on. A float output passes when its cosine similarity is at least
`--cosine` (0.999) and its relative L2 error at most `--rel-l2` (0.1), with
NaN and Inf at the same positions; an integer or Boolean output must match
exactly. Timings are wall-clock milliseconds per call and include output
allocation and the final stream synchronization.

| Exit code | Meaning |
| --- | --- |
| 0 | Success. |
| 1 | The model could not be loaded, exported or compiled. |
| 2 | `--verify` failed, or the command line is invalid. |
| 4 | Native execution failed. |

The plugin runner's other sources (Hugging Face models, checkpoints, `.mlir`),
input files, random inputs, dumps, reports and its compiled-model cache are
not part of this runner.

## Paged attention

`pytorch_hip._attention.paged_attention` calls hip-ep's FP16 paged-attention kernel
directly, outside any compiled graph, for example from an inference engine's
attention backend. It appends the new keys and values to the paged KV caches in
place and computes causal attention for the new query tokens.

```python
from pytorch_hip._attention import check_status, paged_attention

status = torch.zeros(1, dtype=torch.int32, device="cuda")
paged_attention(
    query, key, value,           # [T, heads, head_size], [T, kv_heads, head_size]
    key_cache, value_cache,      # [num_blocks, block_size, kv_heads, head_size]
    query_start,                 # int32 [B + 1], cumulative, query_start[B] == T
    past_lengths,                # int32 [B], cached length before this call
    block_table,                 # int32 [B, max_blocks]
    output,                      # [T, heads * head_size] or [T, heads, head_size]
    scale=None,                  # default 1 / sqrt(head_size)
    status=status,
)
check_status(status)             # after the stream has finished
```

- Every tensor is contiguous and on the same ROCm device. Float tensors are
  FP16; the metadata and `status` are int32. A dtype or a
  geometry the kernel does not support raises
  `HipepUnsupportedError`; a wrong shape, layout, device or scale raises
  `ValueError`.
- The call runs on `torch.cuda.current_stream()` and returns without waiting.
  Its workspace comes from `torch.empty` on that stream.
- The device validates `query_start`, `past_lengths` and the block table before
  it writes. On an error it writes nothing to the caches or output and latches a
  nonzero code into `status`. The word is sticky: use a fresh zeroed tensor to
  start over. `check_status` reads it back (which waits for the stream) and
  raises `HipepError` naming the code. The first call of a geometry may also
  raise `HipepError` itself for such an error.
- The caller owns page allocation: a block that receives new tokens has one
  writer and is not read by another request's history.
- The kernel comes from the `custom_kernels_<arch>` library beside
  `hipep_pytorch`; the wheel bundles it, and `PYTORCH_HIP_LIBRARY` selects the
  one in a build tree.

## Build and install

`build.py` builds the PyTorch frontend by default; configure with
`HIPDNN_EP_BUILD_PYTORCH=OFF` (for `build.py`,
`--cmake_extra_defines HIPDNN_EP_BUILD_PYTORCH=OFF`) to skip it. On real
(non-mock) builds `build.py` also builds the wheel, on
Windows and Linux, at
`../build/hip-ep/python/pytorch_dist/pytorch_hip-*.whl`. Build only the
wheel with `cmake --build <build> --target pytorch_wheel`.

Install it into an environment that already has ROCm PyTorch, keeping that
PyTorch, then install the torch-mlir version the wheel pins:

```sh
python -m pip install --no-deps <build>/python/pytorch_dist/pytorch_hip-*.whl
python -m pip install "torch-mlir==20261101"
```

PyTorch discovers the backend through the wheel's `torch_dynamo_backends` entry
point; no import is needed. The wheel also installs the `hip-torch-runner`
console script.

## Packaging contract

- `pytorch_hip/_libs/` holds `hipep_pytorch` and its per-arch
  `custom_kernels_<arch>` libraries. The JIT loads the kernels from
  `hipep_pytorch`'s own directory.
- The HIP runtime and hipBLASLt are not bundled. `import torch` loads ROCm
  PyTorch's copies before the backend loads `hipep_pytorch`, which then binds to
  them, so the process has one HIP runtime. The backend raises `HipepError`
  when `torch.version.hip` differs in major or minor version from the HIP
  release hip-ep was built with (`pytorch_hip/_build_info.py`).
- torch-mlir emits the Torch MLIR that hip-ep parses with the torch-mlir
  revision pinned in [`cmake/deps.txt`](../cmake/deps.txt). Update the wheel's
  torch-mlir pin in `python/pytorch_hip.pyproject.toml.in` with it.
- `PYTORCH_HIP_LIBRARY` overrides the bundled library with a build-tree
  `hipep_pytorch`, for development without reinstalling the wheel.

## Tests

| Test | Requirements | Coverage |
| --- | --- | --- |
| `PyTorchCAbiTest` (CTest) | GPU | The C ABI without Python. |
| `PyTorchPagedAttentionAbiTest` (CTest) | None | Host-side argument validation of the paged attention C calls. |
| `PyTorchPythonUnit` (CTest, run by `build.py`) | PyTorch and pytest in the build's Python; registered only when importable | Option validation, fallback, the ctypes binding against a fake library, library lookup and the HIP-version guard. |
| `PyTorchPythonUnit`: `test_export.py` | As above; its GPU cases also need ROCm PyTorch, torch-mlir and the native library (installed wheel or `PYTORCH_HIP_LIBRARY`) and skip otherwise | `compile_exported` argument handling and per-signature compilation, `hip-torch-runner` model loading and comparison; on a GPU, a dynamic `.pt2` verified through the runner and run at two batch sizes. |
| `PyTorchPythonUnit`: `test_attention.py` | As `test_export.py` for the GPU cases | `paged_attention` against an eager float32 reference over prefill and decode, GQA and MHA, with the caches checked slot by slot, and the device status for a bad block id. |
| `PyTorchPythonUnit`: `test_vllm.py` | As above; the vLLM bindings need an importable vLLM and skip without it | The vLLM plugin; see [pytorch_vllm.md](pytorch_vllm.md#tests). |
| `test/pytorch/python/test_conv2d.py` | Installed wheel, ROCm PyTorch, torch-mlir, GPU | `torch.compile(backend="hipep")` runs a convolution in hip-ep under strict mode, proven by the native `wrap_conv` diagnostic. |

Run the GPU test from the environment where the wheel is installed:

```sh
python -m pytest test/pytorch/python
```
