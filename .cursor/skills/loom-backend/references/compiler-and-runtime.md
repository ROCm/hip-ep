<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Compiler, runtime and integration

## Path of a packed matmul

1. The GGML frontend emits `hip.matmul_packed` for a `MUL_MAT` whose weight
   encoding the backend reports as lowerable and whose node passes the shared
   admission check (`include/hip/Conversion/GgmlToHip/PackedMatmulAdmission.h`,
   used by `lib/Conversion/GgmlToHip/MatmulConversion.cpp` and
   `lib/HipepBackend/Ops.cpp`). The op computes
   `Y[M,N] = A[M,K] · decode(B)ᵀ`; K and N are static, M may be dynamic.
2. `buildHipToLLVMPipeline` (`lib/Dialect/Hip/Transforms/Pipelines.cpp`) runs
   `loom-compile` (earlier name: `loom-compile-packed-matmul`) after
   bufferization and before op-state slot assignment. The pass
   (`Core/CompilePass.cpp`) hands each op to the operator provider that owns
   it (`Core/OperatorProvider.h`, registered in `Ops/Registry.cpp`); packed
   matmul's provider (`Ops/MatmulPacked/Compiler/PackedMatmulProvider.cpp`)
   uses the packed compiler (`PackedCompiler.cpp`, `PreparedProjection.cpp`,
   `PackedSchedules.cpp`), which runs the pinned Loom tools and
   `hip-loom-prepare` as subprocesses (about 1 s per distinct projection on
   Strix Halo, 600 s limit per run) and attaches the image and grid function.
3. `convert-hip-to-llvm` lowers the op to a `wrap_packed_matmul` call
   (`Ops/MatmulPacked/Conversion/PackedMatmulLowering.cpp`).
4. At run time `wrap_packed_matmul` (`lib/Loom/Runtime/packed_matmul.cpp`)
   evaluates the grid function for M, which selects exactly one dispatch and
   its grid, and launches it on the session stream. M = 0 launches nothing.
   On the first call with rows it checks the image against the device
   (processor and CU count) and uploads tables; each code object loads the
   first time its dispatch is selected. A refusal is reported once per model.

## Pieces you may change

- **Host-launch lowering** (`Core/HostLaunchLowering.cpp`, `Tools/prepare/`).
  The grid function must select one dispatch from M at issue time.
  `hip-loom-prepare` rejects a launch whose count folds to a constant (for
  example zero once format and K are fixed) with "expected a host-selected
  dispatch"; guard optional launches with `scf.if` instead of a zero count.
  Scalar kernel arguments travel in 32-bit slots, so values that grow with M
  or with weight size must fit; admission bounds the weight size at
  2^31 − 1 bytes for that reason.
- **Image** (`Runtime/packed_matmul_image.fbs`, HPM1). Its argument roles are
  specific to packed matmul. An image for other operators would be a new,
  additive format.
- **Device target** (`Core/DeviceTarget.cpp`, `Runtime/PackedDeviceProfile.h`).
  The compiler, cache identity and launcher must use the same processor and
  physical CU count: ROCr's on Linux, and on Windows the SM count of HIP's
  `hipDeviceGetDevResource` (`Runtime/PackedComputeUnits.h`). HIP's
  `multiProcessorCount` can differ, for example under WSL, or on Windows,
  where it counts WGPs by default.
- **Admission** bounds: default `MUL_MAT` precision with zero hint, at most
  2^22 output columns, 2^20 rows and 2^35 outputs, weights up to 2^31 − 1
  bytes. `Loom.LaunchGridLimits` checks launches against HIP's work-item
  limits (`Targets/Recipes/targets/amdgpu_grid_limits.loom`). The backend also
  checks each graph's actual row count, so code compiled for a dynamic row
  count never runs outside the bounds.
- **Cache identity.** The compiled-graph cache key includes a hash of the Loom
  package (recipes, tables, pinned revision), the board (processor and CU
  count) and the accepted encodings, and each board gets its own cache
  directory. A recipe or table change must invalidate cached graphs through
  that hash.

## Fallbacks

With Loom off, q4_K, q5_K and q6_K run on the native K-quant kernels and no
other block encoding is admitted. With Loom on, all 27 formats go to Loom
first; the native kernels remain the fallback for those three wherever
admission refuses a node, and `MUL_MAT_ID` experts always use them.

## Toolchain

The tools come from the `third_party/hrx-system` submodule; its gitlink is the
pin. `lib/Loom/Toolchain/build_toolchain.py` builds them (default targets
`gfx1151;gfx1201`, the boards the recipes are qualified on) and writes
`toolchain.json` with the revision, tree, targets, tool hashes and a hash of
the `hip-loom-prepare` sources. Configure with
`-DHIP_EP_ENABLE_LOOM=ON -DHIP_EP_LOOM_TOOLCHAIN=<prefix>`; configuration fails
on a wrong submodule commit, a mismatched manifest or an edited prepare tool,
so rebuild the toolchain after touching `lib/Loom/Tools/prepare`. To move the
pin, follow the README; a pin move can require changes to `hip-loom-prepare`,
which uses Loom internals.

## Tests

CPU: `Loom.CompilerPackage`, `Loom.PrepareTool`, `Loom.HostLaunchLowering`,
`Loom.LaunchGridLimits`, `PackedMatmulImage`, `HipepBackendUnitTest`, and the
lit tests in `test/lit/Loom`. GPU (skip with status 77 when no supported GPU
is present): `PackedMatmulLaunch`, `HipepBackend.PackedMatmulRouting`,
`HipepBackend.GpuGraph` and the `Loom.DeviceNumerics*` tests. GPU tests run
only on gfx1151 and gfx1201 machines; CI's `build-linux-loom` job runs the CPU
tests.
