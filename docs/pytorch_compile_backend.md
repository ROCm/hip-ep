<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# torch.compile backend (`pytorch-ep-hip`)

The `pytorch-ep-hip` wheel registers `backend="hipep"` with `torch.compile`.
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

## Behavior

- Each captured region compiles once for its device, dtypes, static shapes and
  autocast state; a new signature goes through a new Dynamo compile. A call
  that bypasses those guards with a different signature raises
  `HipepUnsupportedError` instead of running native code.
- The backend runs only inference graphs on one ROCm device: grad mode must be
  disabled and every input must be a dense, statically shaped tensor.
- A graph the backend cannot take (CPU tensors, grad mode, a torch-mlir import
  failure, an operation hip-ep does not lower) runs through PyTorch.
  `options={"require_full_compilation": True}` turns that fallback into
  `HipepUnsupportedError`; PyTorch may wrap it in `BackendCompilerFailed`.
- `HipepError` reports installation, compilation and execution faults. A
  native failure is never replayed in PyTorch.
- Outputs are allocated by PyTorch on the current stream. The native run uses
  that stream and synchronizes it before returning.

## Build and install

`build.py --pytorch` builds the PyTorch frontend. On real (non-mock) builds it
also builds the wheel, on Windows and Linux, at
`../build/hip-ep/python/pytorch_dist/pytorch_ep_hip-*.whl`. Build only the
wheel with `cmake --build <build> --target pytorch_wheel`.

Install it into an environment that already has ROCm PyTorch, keeping that
PyTorch, then install the torch-mlir version the wheel pins:

```sh
python -m pip install --no-deps <build>/python/pytorch_dist/pytorch_ep_hip-*.whl
python -m pip install "torch-mlir==20261101"
```

PyTorch discovers the backend through the wheel's `torch_dynamo_backends` entry
point; no import is needed.

## Packaging contract

- `pytorch_ep_hip/_libs/` holds `hipep_pytorch` and its per-arch
  `custom_kernels_<arch>` libraries. The JIT loads the kernels from
  `hipep_pytorch`'s own directory.
- The HIP runtime and hipBLASLt are not bundled. `import torch` loads ROCm
  PyTorch's copies before the backend loads `hipep_pytorch`, which then binds to
  them, so the process has one HIP runtime. The backend raises `HipepError`
  when `torch.version.hip` differs in major or minor version from the HIP
  release hip-ep was built with (`pytorch_ep_hip/_build_info.py`).
- torch-mlir emits the Torch MLIR that hip-ep parses with the torch-mlir
  revision pinned in [`cmake/deps.txt`](../cmake/deps.txt). Update the wheel's
  torch-mlir pin in `python/pytorch_ep_hip.pyproject.toml.in` with it.
- `PYTORCH_EP_HIP_LIBRARY` overrides the bundled library with a build-tree
  `hipep_pytorch`, for development without reinstalling the wheel.

## Tests

| Test | Requirements | Coverage |
| --- | --- | --- |
| `PyTorchCAbiTest` (CTest) | GPU | The C ABI without Python. |
| `PyTorchPythonUnit` (CTest, run by `build.py`) | PyTorch and pytest in the build's Python; registered only when importable | Option validation, fallback, the ctypes binding against a fake library, library lookup and the HIP-version guard. |
| `test/pytorch/python/test_conv2d.py` | Installed wheel, ROCm PyTorch, torch-mlir, GPU | `torch.compile(backend="hipep")` runs a convolution in hip-ep under strict mode, proven by the native `wrap_conv` diagnostic. |

Run the GPU test from the environment where the wheel is installed:

```sh
python -m pytest test/pytorch/python
```
