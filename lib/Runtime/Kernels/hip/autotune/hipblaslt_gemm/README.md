<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# wrap_gemm offline hipBLASLt LUT

`wrap_gemm` (`lib/Runtime/real/gemm.cpp`) picks a hipBLASLt algorithm the first
time it sees a problem. Without a table it times wrap_gemm's own candidates,
the first 16 supported algorithms of `getAllAlgos`, once each: one warm-up and
three runs. That costs time on the first inference, and the pick varies between
processes: the timing is noisy, and `getAllAlgos` does not return its solutions
in a fixed order, so the 16 candidates themselves change from one process to
the next. The LUT ships the algorithm measured offline for known problems on a
given GPU and hipBLASLt build.

## Where it sits

```
algo cache hit                   -> use it
cache miss, LUT row              -> use it, and cache it
cache miss, family reuse         -> the algo of the nearest M of the family, as before
cache miss                       -> enumerate + benchmark, as before
```

A LUT hit records `tuned_M = M`, so it serves family reuse like a benchmarked
entry: a model at another resolution reuses the nearest measured M within
`HIPDNN_EP_GEMM_FAMILY_REUSE_MAX_RATIO`.

The tables and their resolver live in `custom_kernels_<arch>`, like the GQA
tables (`../gqa`): `lib/Runtime/Kernels/CMakeLists.txt` embeds every
`lut/<arch>.fb` of the DLL's family with `_emit_lut_registry`, and
`real/gemm.cpp`, compiled to bitcode, reaches them through the `extern "C"`
functions of `lib/Runtime/Kernels/include/hipblaslt_gemm_lut.h`. Only functions
cross the JIT boundary; a table embedded in `runtime.bc` would be a data
symbol, which does not cross it safely on Windows.

## When a row is used

A row is keyed like wrap_gemm's algo cache: `M, N, K, transA, transB`, the
type, and whether the fused bias epilogue is used. It stores a hipBLASLt
solution index and a hash of that solution's kernel name. There is no
nearest-neighbour answer.

A solution index names a kernel only within the hipBLASLt build and kernel
library it was read from. So each table is stamped with `gpu_arch`,
`hipblaslt_version` (`hipblasLtGetVersion`) and `hipblaslt_revision`
(`hipblasLtGetGitRevision`), and is used only when all three match the device
and the loaded hipBLASLt. Another build gets no table, not other kernels. The
fastest tile also depends on how many workgroups fill the GPU, so a table
records the `cu_count` (`hipDeviceProp_t::multiProcessorCount`) of the GPU it
was measured on, and another SKU of the same arch gets no table either; a
table with `cu_count` 0 applies to any. A row is then used only when
`getAlgosFromIndex` resolves the index, the kernel name hash (64-bit FNV-1a of
`getKernelNameFromAlgo`) matches, and `matmulIsAlgoSupported` accepts the
algorithm for the problem. Any other outcome falls through to the selection
above. A miss is never an error.

A table for this GPU measured with another hipBLASLt means the SDK or the
package does not match the tables. The runtime then logs it once per process,
without `HIPDNN_EP_GEMM_LUT_LOG`.

## Files

| | |
|---|---|
| `hipblaslt_gemm_lut.fbs` | the schema (`schemas/CMakeLists.txt` generates its header) |
| `lut/<arch>.json` | the reviewable source of a table, one row per line |
| `lut/<arch>.fb` | the table the DLL embeds, compiled from the JSON |
| `hipblaslt_gemm_lut.cpp` | the resolver in `custom_kernels_<arch>` |
| `../../../include/hipblaslt_gemm_lut.h` | its `extern "C"` interface |

A row's `models`, `us` and `main_us` are for review; the runtime reads the
stamp, `cu_count` and, per row, the key, `solution` and `kernel_hash`. After
editing a JSON, compile it with the flatc of `cmake/deps.txt` and commit both:

```
flatc --binary --strict-json -o lut hipblaslt_gemm_lut.fbs lut/<arch>.json
```

`GemmLutUnitTest` (`test/runtime/test_gemm_lut.cpp`, in `build.py`'s GPU-free
set) links the resolver with every `lut/*.fb` and checks that each loads, that
each row is found by its own key, and that a table is selected only for its
GPU and hipBLASLt build.

## Coverage

The tables hold the 32 problems that `HIPDNN_EP_GEMM_LUT_LOG=1` runs of the CI
models SD 1.5 at 512 x 512 with batch 2, SDXL at 1024 x 1024 with batch 2 and
FLUX.2-klein at 1024 x 1024 look up. FLUX.2's transformer has one biased Linear
layer; its other MatMuls go to `wrap_hipblasLtMatmul`, not here. Other models,
resolutions and batches miss the exact key and fall back to family reuse or the
benchmark.

They are stamped for the hipBLASLt of the 7.18 SDK (1.5.0, `4ecc89381`), the
`therock_windows` SDK of `cmake/deps.txt`. `lut/gfx1150.json` was measured on a
Strix Point iGPU (Radeon 880M, 12 CUs; `cu_count` 6, as HIP counts RDNA
work-group processors) and `lut/gfx1151.json` on a Strix Halo CI runner (Radeon
8060S, 40 CUs; `cu_count` 20). Other SKUs of these arches, such as the 890M or
the 8050S, get no table and keep the selection above.

## Runtime controls

- `HIPDNN_EP_GEMM_LUT=0` skips the LUT. wrap_gemm then selects as before, which
  is the A/B control.
- `HIPDNN_EP_GEMM_LUT_LOG=1` (or `HIPDNN_EP_DEBUG=1`) logs the table each
  device uses (with its arch and CU count), and the hit, miss or rejection of
  each problem's lookup.
