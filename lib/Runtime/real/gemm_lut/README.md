<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# wrap_gemm offline hipBLASLt LUT

`wrap_gemm` (`../gemm.cpp`) picks a hipBLASLt algorithm the first time it sees
a problem. Without a table it times wrap_gemm's own candidates, the first 16
supported algorithms of `getAllAlgos`, once each: one warm-up and three runs.
That costs time on the first inference, and the pick varies between processes:
the timing is noisy, and `getAllAlgos` does not return its solutions in a fixed
order, so the 16 candidates themselves change from one process to the next. The
LUT ships the algorithm measured offline for known problems on a given GPU and
hipBLASLt build.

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

## When a row is used

A row is keyed like wrap_gemm's algo cache: `M, N, K, transA, transB`, the
type, and whether the fused bias epilogue is used. It stores a hipBLASLt
solution index and a hash of that solution's kernel name.

A solution index names a kernel only within the hipBLASLt build and kernel
library it was read from. So each table is stamped with `gpu_arch`,
`hipblaslt_version` (`hipblasLtGetVersion`) and `hipblaslt_revision`
(`hipblasLtGetGitRevision`), and the runtime uses it only when all three match
the device and the loaded hipBLASLt. Another build gets no table, not other
kernels. A row is then used only when `getAlgosFromIndex` resolves the index,
the kernel name hash (64-bit FNV-1a of `getKernelNameFromAlgo`) matches, and
`matmulIsAlgoSupported` accepts the algorithm for the problem. Any other
outcome falls through to the selection above. A miss is never an error.

### Against the SDK of the build

A new hipBLASLt build often ships the same kernels for an arch. A table also
records `tensile_library_sha256`, the hash of its arch's Tensile library in the
SDK it was measured with: the `TensileLibrary*` and `TensileLiteLibrary*` files
of `hipblaslt/library/<arch>/`, the GEMM kernels and the library logic that
numbers the solutions. The helper kernels of `Kernels.so-*` (GSU reduction),
the extension ops and the transform kernels are left out; they differ between
builds whose solutions are the same.

When the real runtime is configured with `THEROCK_DIST`,
`lib/Runtime/CMakeLists.txt` reads the SDK's hipBLASLt stamp from
`include/hipblaslt-version.h` (as `hipblasLtGetVersion` and
`hipblasLtGetGitRevision` compute it) and, for each table with another stamp:

- if the SDK's Tensile library for the arch has the recorded hash, emits the
  table with the SDK's stamp and says so in a status line;
- otherwise warns (a status line off Windows, whose SDK has no table to keep)
  that the table is stale and will not apply, with the stamps and the reason.

`cmake/GemmLut.cmake` holds the stamp and the hash. The runtime checks above
still guard every row.

## Table format

`lut/<arch>.json`, one file per arch, is the source of truth:

```json
{
  "schema_version": 1,
  "gpu_arch": "gfx1150",
  "hipblaslt_version": 100500,
  "hipblaslt_revision": "d0b176ed2",
  "tensile_library_sha256": "<hash of the arch's Tensile library>",
  "sdk": "<SDK package the table was measured with>",
  "entries": [
    {"m": 8192, "n": 320, "k": 320, "trans_a": 0, "trans_b": 0, "type": "f16", "bias": true,
     "solution": 4430, "kernel_hash": "0xcd3664754c58bc92", ...}
  ]
}
```

`type` is one of `f16`, `f32`, `f64` and `bf16`; `bias` is whether the fused
bias epilogue is used. The build reads only the key, `solution` and
`kernel_hash`; any other entry field (timings, the model, the kernel name) is
for review. A table with no entries is skipped. Without any table, wrap_gemm
selects as before.

## Files

| | |
|---|---|
| `lut/<arch>.json` | the tables, one entry per line |
| `../gemm_lut.h` | row and table types, the lookups and the kernel name hash |
| `../../../../cmake/GemmLut.cmake` | the SDK stamp and Tensile library hash the configure checks the tables against |

`lib/Runtime/CMakeLists.txt` turns `lut/*.json` into `gemm_lut_tables.inc` at
configure time, with pure CMake (`string(JSON)`), so the build needs no Python
and nothing generated is committed. Only `runtime_gemm.bc` depends on it.
`test/runtime/test_gemm_lut.cpp` (`GemmLutUnitTest`, part of `build.py`'s
default GPU-free run) checks the committed tables through the same lookups.

## Coverage

The tables hold the 34 problems of the CI models SD 1.5 at 512 x 512 with
batch 2 and SDXL at 1024 x 1024 with batch 2 (UNet and second text encoder).
Other models, resolutions and batches miss the exact key and fall back to
family reuse or the benchmark.

Both tables apply to the hipBLASLt of the v0.5.4 SDK (1.5.0, `d0b176ed2`).
`lut/gfx1151.json` was measured on a Strix Halo CI runner. `lut/gfx1150.json`
was measured on a Strix Point iGPU with the v0.5.2 SDK (`d0b176ed`), whose
gfx1150 Tensile library is byte for byte the one v0.5.4 ships, and restamped
after every row was checked to hit on v0.5.4. Between the two SDKs only
`Kernels.so-000-<arch>.hsaco` differs in `hipblaslt/library/gfx1150` and
`gfx1151`, so both tables also apply to a v0.5.2 build through
`tensile_library_sha256`.

## Runtime controls

- `HIPDNN_EP_GEMM_LUT=0` skips the LUT. wrap_gemm then selects as before, which
  is the A/B control.
- `HIPDNN_EP_GEMM_LUT_LOG=1` (or `HIPDNN_EP_DEBUG=1`) logs the table each
  device uses, and the hit, miss or rejection of each problem's lookup.
