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

`cmake/GemmLut.cmake` holds the stamp and the hash; `gemm_lut.py` computes the
same. The runtime checks above still guard every row.

## Files

| | |
|---|---|
| `lut/<arch>.json` | the tables, one entry per line, the source of truth |
| `shapes/sd_family.csv` | the problem inventory the tables are measured from |
| `scripts/gemm_lut.py` | `collect` / `extract` the inventory, `measure`, `build`, `check` and `libhash` the tables |
| `../../../../cmake/GemmLut.cmake` | the SDK stamp and Tensile library hash the configure checks the tables against |
| `tools/gemm_lut_sweep.cpp` | the GPU sweep (hipBLASLt only), built as `gemm-lut-sweep` and installed to `bin/` |
| `../gemm_lut.h` | row and table types, the lookups and the kernel name hash |

`lib/Runtime/CMakeLists.txt` turns `lut/*.json` into `gemm_lut_tables.inc` at
configure time, with pure CMake (`string(JSON)`), so the build needs no Python
and nothing generated is committed. Only `runtime_gemm.bc` depends on it.
`test/runtime/test_gemm_lut.cpp` (`GemmLutUnitTest`, part of `build.py`'s
default GPU-free run) checks the committed tables through the same lookups.

An entry's `us`, `main_us`, `agree`, `models` and `kernel` fields are for
review; the build reads only the key, `solution` and `kernel_hash`.

## How a table is measured

`gemm-lut-sweep` builds each problem the way wrap_gemm does: the same layouts,
transposes, compute type and bias epilogue. It times these candidates:

- wrap_gemm's own candidates (its `enumerateGemmAlgos`, including the
  heuristic fallback),
- hipBLASLt's 32 heuristic picks at 256 MB of workspace,
- every other supported algorithm of `getAllAlgos` needing at most 1 GB of
  workspace.

Each candidate is first screened (one warm-up, then about 10 ms of runs). The
8 fastest, wrap_gemm's own 3 fastest and the heuristic's first pick are then
timed again in 7 interleaved rounds of about 25 ms. They are ranked by the
median round. The winner is the fastest of them whose output matches the
output of wrap_gemm's best candidate (within 1e-2 of the largest output for
f16).

wrap_gemm's 16 candidates are a different window of the supported algorithms
in every process, and a lucky window can hold the fastest one. So the target is
the fastest of all supported algorithms, found in two stages:

1. Three sweeps over the inventory, each screening every candidate.
2. `picks` runs every problem once in three hip-ep sessions with
   `HIPDNN_EP_GEMM_LUT=0`, so each draws its own window, and logs the solution
   wrap_gemm picked. `finalists` collects each sweep's 4 fastest, its wrap_gemm
   best and the heuristic pick, plus those picks. Two final runs time just
   those head to head, in 15 rounds of about 40 ms, together with the final
   process's own wrap_gemm leaders.

For single-row problems (M of 1 or 2, a few tens of microseconds) the
candidates are within run-to-run noise of each other. Their rows mostly save
the cold-path benchmark.

`build` reads the final runs. Of the solutions some run picked, it keeps the
one that stays closest to each run's fastest; `agree` says how many runs picked
it. `main_us` is the best of the final process's own wrap_gemm candidates,
timed in the same rounds. That window is only a sample, because wrap_gemm in a
hip-ep session draws its own; the picks are what such sessions actually chose.

Measure the SDK that ships, `therock_windows` in `cmake/deps.txt`, on an idle
machine. The table only applies to the hipBLASLt build it was measured with.

## Regenerating

```powershell
# 1. Inventory, when the model set changes. collect reads the [REAL] wrap_gemm
#    lines of a HIPDNN_EP_DEBUG=1 run; extract reads graphs that cannot be run.
python scripts/gemm_lut.py collect --log <debug log> --model sd15 --shapes shapes/sd_family.csv
python scripts/gemm_lut.py extract --onnx <model.onnx ...> --model sdxl --shapes shapes/sd_family.csv

# 2. Measure on the target GPU with the build's gemm-lut-sweep (installed to
#    bin/, built against THEROCK_DIST), with <rocm>/bin on PATH. Three sweeps
#    (r1..r3, --seed 1..3), the picks of three hip-ep sessions, the finalists,
#    two final runs (f1, f2, --seed 1..2), then build. picks needs onnx and the
#    onnxruntime hip-ep is built against.
$sweep = "<install>/bin/gemm-lut-sweep.exe"
python scripts/gemm_lut.py measure --sweep $sweep --shapes shapes/sd_family.csv --out r1.csv --sweep-args --seed 1
python scripts/gemm_lut.py picks --ep-dir <install>/bin --rocm-bin <rocm>/bin --shapes shapes/sd_family.csv --out picks
python scripts/gemm_lut.py finalists --results r1.csv r2.csv r3.csv --picks "picks*.log" --shapes shapes/sd_family.csv --out finalists.csv
python scripts/gemm_lut.py measure --sweep $sweep --shapes finalists.csv --out f1.csv --sweep-args --rounds 15 --round-ms 40 --seed 1
python scripts/gemm_lut.py build --results f1.csv f2.csv --sdk <SDK package name> --library-dir <rocm>
```

`--library-dir` (the measured SDK, or its `hipblaslt/library`) records
`tensile_library_sha256`; without it the table does not carry over to another
SDK.

### On the CI runners

The `gemm_lut_sweep` job of `.github/workflows/windows-gpu-test.yml` runs
step 2 on a StrixHalo runner, with the gpu-test-package of the same CI run,
for a pull request labelled `gemm-lut-sweep`. Adding the label does not start
a run; the next push does. Its `gemm-lut-strixhalo` artifact holds the runs,
the picks logs and `lut.json`. Check `lut.json`, commit it as `lut/<arch>.json`
and remove the label.

`lut/gfx1151.json` is also kept up to date without the label. In every run,
`gemm_lut_stale` checks it against the gpu-test-package's
`hipblaslt/library/gfx1151` (`check --sdk`) and warns when it is stale. On a
push to main a stale table starts `gemm_lut_sweep`, and `gemm_lut_pr` commits
the new table on `gemm-lut/gfx1151-<first 12 hex digits of the Tensile library
hash>` and opens a pull request to main for review. While that pull request is
open, later pushes do not measure again. A pull request opened with
`GITHUB_TOKEN` starts no CI; the `GEMM_LUT_BOT_TOKEN` secret (contents and pull
requests write) makes it start. The repository must allow GitHub Actions to
create pull requests. gfx1150 has no CI runner and is measured by hand.

`build` writes `lut/<gpu_arch>.json` and checks it; `check` validates every
committed table. When `cmake/deps.txt` moves to another TheRock, run
`check --sdk <new THEROCK_DIST>`: it reports, as the configure does, which
tables still apply (same stamp or same Tensile library) and exits 3 when one is
stale (1 when a table is invalid). Given a package without headers, such as the
CI's gpu-test-package, it decides by the Tensile library alone. A stale table stops applying until it is measured again with the new
SDK. `libhash --sdk <rocm> --write` records the hash in a table measured
before the field existed; use only the SDK the table was measured with.

`extract` follows ONNX Runtime 1.31's level-1 `MatMulAddFusion`, which turns a
MatMul with a 2-D B and an `[N]` bias Add into a Gemm before the graph reaches
the execution provider. It fuses an N-D MatMul only when its input shape is
fully static. `extract` also reads the model's own Gemm nodes. On every model
that could be run here, its problems are the same set the runtime logs: SD
1.5, SDXL's first text encoder and VAE, FLUX.1's text encoder, VAE and the four
parts of its transformer, and FLUX.2's text encoder, VAEs and transformer.

## Coverage

`shapes/sd_family.csv` holds the 57 problems of the CI models: SD 1.5 at 512 x
512 with batch 2 (collected), SDXL at 1024 x 1024 with batch 2 (UNet and
second text encoder extracted), FLUX.1-schnell at 1024 x 1024 (the whole
transformer extracted), and FLUX.2-klein at 1024 x 1024. FLUX.2's transformer
has one biased Linear layer; its other MatMuls go to `wrap_hipblasLtMatmul`,
not here.

Other resolutions and batches miss the exact key and fall back to family reuse
or the benchmark.

Both tables apply to the hipBLASLt of the v0.5.4 SDK (1.5.0, `d0b176ed2`).
`lut/gfx1151.json` was measured by the `gemm_lut_sweep` CI job on a Strix Halo
runner. `lut/gfx1150.json` was measured locally on a Strix Point iGPU with the
v0.5.2 SDK (`d0b176ed`), whose gfx1150 Tensile library is byte for byte the
one v0.5.4 ships, and restamped after every row was checked to hit on v0.5.4.
Between the two SDKs only `Kernels.so-000-<arch>.hsaco` differs in
`hipblaslt/library/gfx1150` and `gfx1151`, so both tables also apply to a
v0.5.2 build through `tensile_library_sha256`.

## Runtime controls

- `HIPDNN_EP_GEMM_LUT=0` skips the LUT. wrap_gemm then selects as before, which
  is the A/B control.
- `HIPDNN_EP_GEMM_LUT_LOG=1` (or `HIPDNN_EP_DEBUG=1`) logs the table each
  device uses, and the hit, miss or rejection of each problem's lookup.
