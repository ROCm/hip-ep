<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Isolated current-main Windows setup

The current baseline is HIP-EP main `fb920e3822f7782c630ab45ebf8ff6ca53f528f5`,
merged into this branch. Read its [dependency manifest](../../cmake/deps.txt) and
[Windows dependency workflow](../../.github/workflows/windows-deps.yml), which
govern versions. The older TurboQuant build is only a methodology reference.
No old generic kernels or measured Original rows are installed as controls.

Use an x64 Visual Studio developer shell and a fresh build/install directory.
The measured runtime uses Python 3.14 with matching CI core/Python wheels:

| Component | Required baseline |
|---|---|
| LLVM/MLIR/LLD | `ROCm/llvm-project` commit `f035b2b9a54225f61da18fd5abc4489df189dc57`, LLVM 24 |
| ORT | 1.31.0, no additional main CI patches |
| GenAI | `pschlan-amd/onnxruntime-genai`, branch `v0.19.0`, resolved `5431cbd3129c60a882a1e19c942159735f10d287`; no extra PR or QSA patch |
| Windows ROCm SDK | Main's `rocm-dist-windows-gfx115x-gfx117x-7.16.0-hipblaslt-gfx117x-trimmed` package; HIP 7.16.26375 |
| GPU | gfx1151/wave32; text-only batch one |

The branch's CI dependency artifacts provide these LLVM, ORT and GenAI packages.
Record artifact IDs, workflow source heads and SHA256 digests before extracting;
CI artifact links expire. To rebuild them, follow the workflow at the pinned
main revision using its exact source commits and flags. Its OGA core and Python
wheel must come from the same build. Do not pair an older wheel with a new DLL.
The SDK is the immutable asset under HIP-EP release `v0.5.2`; its archive SHA256
is `fddaf053c523a057f6aa193114002f78618f2f639afed321b9a07b3546a8bc11`.

The following paths match the driver defaults. Place the extracted LLVM and ORT
CI prefixes under `deps/llvm` and `deps/ort`, and the extracted SDK's `rocm`
directory under `deps/therock`. All paths below are rooted at this repository.
Alternatively pass equivalent paths to the ordinary project build script.
The normal dependency fallbacks fetch the remaining pinned source dependencies.

```powershell
$Work = Join-Path $PWD '_local/qwen-oga-current-main'
$LLVM = Join-Path $Work 'deps/llvm'
$ORT = Join-Path $Work 'deps/ort'
$ROCm = Join-Path $Work 'deps/therock/rocm'
python build.py --config Release --hip_arch gfx1151 --parallel 2 `
  --skip_wheel --skip_submodule_sync --cmake_generator Ninja `
  --build_dir "$Work/build" --install_dir "$Work/install" `
  --therock_dist "$ROCm" --skip_build --skip_tests `
  --cmake_extra_defines CMAKE_C_COMPILER=cl `
  --cmake_extra_defines CMAKE_CXX_COMPILER=cl `
  --cmake_extra_defines BUILD_PYTHON_WHEEL=OFF `
  --cmake_extra_defines ENABLE_ROCMLIRTRITON=OFF `
  --cmake_extra_defines BUILD_HIP_KERNEL_UNIT_TESTS=OFF `
  --cmake_extra_defines "LLVM_DIR=$LLVM/lib/cmake/llvm" `
  --cmake_extra_defines "MLIR_DIR=$LLVM/lib/cmake/mlir" `
  --cmake_extra_defines "CMAKE_PREFIX_PATH=$ORT;$LLVM" `
  --cmake_extra_defines morphizen_CORE_DYNAMIC_UNIQUE_ID=hipgpu-oga-qsa-main `
  --cmake_extra_defines morphizen_ONNXRUNTIME_MORPHIZEN_EP_TARGET=hipgpu-oga-qsa-main
cmake --build "$Work/build" --parallel 2 --target hipgpu-oga-qsa-main `
  hip-mlir-opt hip-compiler hip-onnx-runner hip-inspect hip-test custom_kernels_gfx1151
cmake --install "$Work/build" --prefix "$Work/install"
lit -sv "$Work/build/test/lit" -j 1
```

Build the allocation counter from the current repository. This instrumentation
is shared with the older TurboQuant harness but contains no codec experiment:

```powershell
cl /nologo /LD /EHsc /std:c++17 tools/turboquant/benchmark/windows_memory_counter.cpp `
  "/Fo:$Work/build/windows_memory_counter.obj" `
  "/Fe:$Work/build/windows_memory_counter.dll" /link `
  "/IMPLIB:$Work/build/windows_memory_counter.lib" "/PDB:$Work/build/windows_memory_counter.pdb"
```

Create an isolated Python 3.14 environment, then install its matching ORT 1.31.0
and GenAI 0.19.0 CI wheels together. These exact versions may be absent from the
public package index. The driver also needs NumPy, psutil, ONNX, ml_dtypes,
Transformers and Jinja2; pytest runs its CPU tests. This runtime/NumPy HIP oracle
does not import Torch or an older HIP SDK. CPU export may use a separate
CPU-PyTorch environment and must leave CUDA uninitialized.

Download the complete AMD model snapshot at revision
`9b37cf56a001720ba7ce98ff80ea651b02e5931b`, keep it immutable, and run
`prepare.py --release <snapshot> --label release-v1`. It downloads only the
pinned public selector asset and verifies every file/tensor and unchanged
backbone nodes/constants. Existing byte-verified exports may instead be reused
unchanged; do not recreate quantized weights. Both variants retain full KV.

The driver uses actual native OGA Model/Generator, with AMDGPU HIP provider
options and native IndexerCache IO in the derivative config. Overrides are
`QSA_OGA_WORK_DIR`, `QSA_OGA_HIP_EP_INSTALL`, `QSA_OGA_MODEL_ROOT`,
`QSA_OGA_GENAI_PATH`, `QSA_OGA_ROCM_ROOT` and `QSA_OGA_RELEASE_ROOT`.
The GenAI path is the Python environment's site-packages directory, not an old
standalone reference install. All allocations and timings have explicit scopes.

For the guarded research campaign, stage the authorized sealed data/protocol
outside Git as described in the [driver README](README.md). Its alignment,
build/lit, release, prompt and runtime receipts must exist and pass before GPU
work. `prepare_prompts.py` checks native template/token identities without a
Model. `run.py --through qualification` checks fresh same-build full support,
native cache/EOS/append/reset and the native HIP 7.16 NumPy oracle. Performance
and the two-stage CoT run follow only after qualification. No old-build timing
is reused as the current-main Original, and no TurboQuant GPU run is included.
