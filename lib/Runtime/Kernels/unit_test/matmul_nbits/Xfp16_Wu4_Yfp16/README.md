# MatMulNBits bits=4 (uint4) test

Standalone `hipcc`-only test for `hip_matmul_nbits()` (bits=4, nibble-packed).
No CMake, no EP build. Entirely self-contained: inputs (uint4 packing,
scales, zero-points) and the CPU fp32 dequant+matmul reference are all
generated in-process. Timing uses the owning shared
[`unit_test/common`](../../common/README.md) adaptive timer; inputs and the
CPU reference remain in this leaf.

Activations (`A`) and the output (`C`) are fp16; `matmul_nbits/Xfp32_Wu4_Yfp32` is
the same test with fp32 activations.

```
make test        OFFLOAD=--offload-arch=%GFX% HIP_SDK=%HIP_SDK% [COVERAGE=1|2|3]
make test_custom OFFLOAD=... HIP_SDK=... SIZE=128x2880x5120 GS=128 [NO_ZEROS=1]
make clean
```

Use `TIMING=screen` for config ranking and `TIMING=confirm` for selected
performance confirmations. The default is `standard`. These named presets
change sampling; they keep the selected production entry and CPU check.
The result is the median of five group means, each valid GPU total divided by
complete calls. `UT_TIMING` and `UT_TIMING_BINDING` record the actual preset,
shape, config, source, CPU verdict and returned time. See the shared timer
README for accumulation requirements and invalid-event handling.

| Target | Meaning |
|---|---|
| `test` | Coverage-tiered sweep -- see "Shape coverage" below. |
| `test_custom` | One shape from `SIZE=MxKxN`, `GS=`, `NO_ZEROS=1` (in-process rng). |
| `clean` | Removes `out/`. |

## Shape coverage (3 tiers)

`test_matmul_nbits.cpp`'s `sweep` namespace crosses two axis groups:

- **Categorical, always full**: `group_size` in `{32,64,128}` x zero-points
  `{on,off}` -- 6 combos, every tier.
- **Typical shapes, thinned by tier**: tier3 (default, 12 shapes) = M in
  `{1,16,64,128,512}` (decode/GEMV through several prefill points)
  round-robined -- not a full M x KN cross -- across 4 representative real
  layer `(K,N)` families: FFN gate/up-proj (`K=4096,N=11008`), attn-proj
  (`K=2880,N=5120`, which also exercises the group_size zero-padding path
  since 2880 isn't a multiple of 64/128), FFN down-proj (`K=11008,N=4096`),
  and a square o-proj/attn-combine shape (`K=4096,N=4096`). `M=1` (decode,
  cheap) touches all 4 families; `M=16/128` touch gate/up-proj + attn-proj;
  `M=64/512` touch down-proj + o-proj -- every `M` and every `(K,N)` family
  appears at least once without paying for the full `5x4=20`-shape cross
  (which would multiply the already-6-way categorical cross to 120
  cases/leaf). tier2 (8 shapes) keeps all 4 `M=1` families plus one mid-`M`
  point per remaining `M`; tier1 (2 shapes) keeps just the smallest `M=1`
  family and one `M>1` point ("1 decode + 1 prefill"). Every shape is ALSO
  crossed with the full 6-way categorical set in `buildCases()`, so the
  shape-list size directly multiplies total CPU-reference cost by 6 -- the
  reference (`genCase()`'s `O(M*K*N)` triple loop, no BLAS) is now
  multithreaded over `N` so this wider set stays affordable; see the comment
  above `genCase()` in the cpp.

`COVERAGE=1|2|3` (`make test COVERAGE=N` or env `HIPDNN_UT_COVERAGE`) only
picks how many typical shapes run (2/8/12); it never drops a group_size/
zero-points combo. At startup the exe prints `coverage=N -> running
<n> matmul_nbits cases`. No human edits a shape list -- there is no
`shapes.csv` or `gen_data.py` in this leaf.

Every tier also runs the W4A8 dp4a entry, `hip_matmul_nbits_dp4a`, at 2..9
rows (`dp4a_rows` in the cpp), which the sweep never takes. The 17 shapes sit
on both sides of each rule in that entry, crossed with every group size that
divides `K` and with and without zero points (98 cases):

| Shapes (`MxKxN`) | What they run |
| --- | --- |
| `{2,4,5,7}x2560x1` | K-parallel kernel, `N=1`: the narrowest tile of 2, 4 and 8 rows |
| `{2,4,7}x2560x2560` | K-parallel kernel, one tile of 2, 4 and 8 rows |
| `9x2560x2560` | K-parallel kernel, two row tiles of 8 |
| `{2,8}x320x10240`, `3x512x1000` | column-per-thread kernel: fewest and most rows, the largest `K` below 5 rows, and an `N` that ends inside a block |
| `4x640x2560`, `5x640x2560` | `K=640`: K-parallel below 5 rows, column-per-thread from 5 |
| `7x768x15360` | K-parallel kernel, the 4-column tile of 8 rows (`N >= 15360`) |
| `{2,5}x4096x2048`, `4x8192x326` | K-parallel kernel, block size: at 2..4 rows one K chunk per thread (128 threads at `K=4096`, 256 at `K=8192`), 64 from 5 rows |

These cases are compared with the CPU reference only: they are not timed and
write no `out/results.csv` row.

After the sweep, every tier also runs the `group` namespace (untimed, no
`results.csv` rows): the grouped dp4a GEMV `hip_matmul_nbits_dp4a_group` and
the kernels that hand it an int8 copy of its activation row.

- `hip_skip_rms_norm_quant`, `hip_hyper_connection_pre_mix_quant` and
  `hip_hyper_connection_post_mix_norm_quant`: the copy must equal
  `hip_matmul_nbits_quant_act_i8` on the producer's fp16 output byte for
  byte, and the fp16 outputs must equal the plain entry point's. The cases
  reach every body: the norm's row, packed two-pass and unaligned fallback;
  post-mix hidden sizes off a 32-group boundary, on the 1024-thread kernel,
  and on the 256-thread kernel.
- `hip_matmul_nbits_dp4a_group`: concat groups of 1 to 4 segments, including
  widths that end mid-tile, and SiLU gate/up pairs, at group sizes 32 and 128
  with and without zero points, against the CPU reference. A run from a
  prefilled copy (`quantize_a = 0`), including the norm's copy, must give the
  same bytes as the group's own quantization. Unsupported groups must be
  refused.
- `hip_matmul_nbits_dp4a_group_rows` (the same concat groups at 2..8 rows):
  five groups that cover every row tile (2, 4, 8) filled and partly filled,
  every block size (`K` 1024 / 2048, 4096, 8192), widths that end mid-tile and
  a single column, at group sizes 32 and 128 with and without zero points (80
  cases), against the CPU reference. In lookup mode each segment must also
  equal `hip_matmul_nbits_dp4a` on that segment alone, byte for byte. Row
  counts and shapes it leaves to the other paths must be refused.
- `hip_hyper_connection_post_mix_norm` at 1, 7 and 16 rows (1024-thread
  kernel) against 17 rows (256-thread kernel, 68 pairs): residual identical,
  normed within 1 fp16 ulp or 8 fp32 ulps.
- `hip_matmul_nbits_silu_mul`, in place and not, against the CPU.

With `HIPDNN_UT_SCRATCH_OOM=1`, the run ends with the `scratch_oom` namespace:
a `K=4304` call (not a multiple of 32, so it needs the zero-padded copy of
`A`) must return `hipErrorOutOfMemory` with no pending HIP error when the
device is full and that scratch has to grow, and must match the CPU reference
once memory is back. It fills device memory for a moment, which on an APU is
system memory, so it is off by default and in CI; it is skipped on wave64
devices, which do not take this path. Run it alone on an otherwise idle GPU.

`MODE=lookup` (default) -- resolves from `hip/autotune/matmul_nbits/lut/<arch>.fb`
if it exists for the arch in `OFFLOAD`, else falls back to `autotune` with a
warning. `MODE=autotune` always sweeps, ignoring any `.fb`. `MODE=lookup`
needs `flatc` + its `include/` (a build tool, not part of this repo --
see `unit_test/README.md`): `FLATC=<path to flatc(.exe)> FLATBUFFERS_INC=<its
include dir>`. The LUT bytes are embedded directly into `test_matmul_nbits.cpp`
via a one-line C23 `#embed` (see `unit_test/README.md` "`MODE=lookup`") -- no
`embed_lut.py`, no generated `.cpp`. Both modes append to `out/results.csv`.

CI passes `OFFLOAD`/`HIP_SDK` explicitly; there is no personal default.

## Explicit production entries and a supplied table

The direct executable accepts `MxKxN`, `--group-size`, and `--no-zeros`.
Additional entry flags distinguish the production layouts:

| Entry | Direct flags and supported scope |
|---|---|
| Arrival FP16/W4 | No additional entry flag; ordinary `hip_matmul_nbits`. |
| Padded FP16/W4 | `--b-row-bytes <pitch>`; `M >= 2`, `K % group_size == 0`, pitch `K/2 + 128`. The measured entry is `hip_matmul_nbits_u4_wmma_padrow`. |
| Decode DP4A | `--dp4a --no-zeros`; `M == 1`, `K % 32 == 0`, no padded stride. The complete `hip_matmul_nbits_dp4a` entry includes activation quantization and the integer GEMV. |

`make test_custom` exposes the ordinary entry. Run the built executable
directly for the two additional entry flags. For example, in Windows `cmd`:

```bat
set "HIPDNN_UT_TIMING=screen"
set "HIPDNN_MATMUL_AUTOTUNE_MODE=lookup"
<build-dir>\test_direct.exe 68x320x10240 --group-size 32 --no-zeros
<build-dir>\test_direct.exe 68x6144x2560 --group-size 32 --no-zeros --b-row-bytes 3200
<build-dir>\test_direct.exe 1x640x2560 --group-size 32 --no-zeros --dp4a
```

`--list-configs` prints the actual WMMA and GEMV geometry inventory.
For a legal explicit pin, set `HIPDNN_MATMUL_NBITS_WMMA_CFG` for WMMA or
`HIPDNN_EP_MATMUL_DP4A_CFG` for DP4A in that child process. Remove both pins
when qualifying the actual LUT lookup. Runtime config IDs come from this
inventory; they are independent of the table's config-pool indices.

Build the same owning leaf with an explicit final FB using the existing
Makefile override:

```bat
make build HIP_SDK=<sdk> OFFLOAD=--offload-arch=gfx11-generic MODE=lookup LUT_ARCH=gfx1151 BUILD_DIR=<private-build-dir> LUT_FB=<final-gfx1151.fb> FLATC=<flatc.exe> FLATBUFFERS_INC=<flatbuffers-include>
```

The kernel compiles at `-O2`; test and reader host code use the Makefile's
`-O3` settings. `LUT_FB` selects the bytes embedded by the existing `#embed`
path. A v5 table containing M intervals requires the matching interval-aware
reader/schema from the source patch; the reader also accepts the old v4 table.
Check the `[MODE=... -> lookup]` build output and the actual lookup source
(`exact`, `nearest`, `interval`, or `fallback`) in each CPU binding.
An unexpected fallback or online tune is an unresolved LUT selection.

Retain the source/build/FB hashes, logs and exact executable with the runtime
DLLs used for qualification. Put both qualified DLLs beside a copied executable
so its runtime selection is reproduced. A rebuilt executable needs complete
code/input/entry retention evidence or fresh ranking; an unchanged kernel ISA
alone does not qualify old measurements for a new table build.

The model-shape CLI also accepts `--route nbits|dp4a|padrow` and
`--zp-type fp16|u8`. The main-branch `--dp4a` and `--b-row-bytes K/2+128`
spellings remain available; conflicting route selections are rejected.
`--list-configs` and pinned WMMA/DP4A configuration environment variables
remain supported. Environment pinning cannot be combined with LUT ranking.

Native ranking also accepts `M_N_K_gs` shapes with `_padrow_p<K/2+128>`
after the optional `_noz` suffix. Candidates update the padded cache key and
execute `hip_matmul_nbits_u4_wmma_padrow`, including its per-call repack.
Only full quantization groups and legal fused WMMA configurations qualify;
the importer keeps `row_stride=Padded` separate from arrival points.

## Full runtime and Q4_0 entries

Build with `RUNTIME=1`, `FLATC` and `FLATBUFFERS_INC` to compile the selected
production runtime/state/cache TUs alongside the unchanged compute kernel.
`--route runtime` calls `wrap_matmul_nbits`; `--route q40-reuse` and
`--route q40-first` call `wrap_ggml_q40_matmul_nbits` with a real
MatmulNbitsState slot. Q4_0 uses FP16 A/Y, GS32, K divisible by32 and no
zero-points. Every Q4_0 source is derived from this leaf's exact B/scales.
The source bytes must remain unchanged. Reuse checks one preparation per
rotating source; first-use checks one preparation and zero reuses per call.

All three entries use the existing shared timer, named presets and coherent
stream gate. First-use allocates independent cache storage before each native
batch, with that wall cost recorded as timer preparation. Conversion and the
complete runtime compute stay inside the GPU events. This isolates recurring
GPU preparation from host allocation; report allocation/preparation wall time
separately. The runtime's shape/config warmup and scratch growth remain outside
timing, as in the ordinary UT. A new entry/device uses the normal timer profile.

For server-side CPU reference preparation, run this SAME executable with one
shape and `--prepare-reference /absolute/case.ref`. It runs the original
`genCase` oracle and exits before device enumeration. On the board pass
`--reference C:/absolute/case.ref` and `HIPDNN_UT_REQUIRE_REFERENCE=1`; a missing
packet then fails without board-local reference generation. Both processes
require the same `HIPDNN_UT_REFERENCE_SPEC` SHA256 of the selected source/spec
manifest. The native packet binds all geometry, precision, zero-point semantics,
seed and exact represented input/golden vectors; it validates lengths, checksum,
source/spec and trailing bytes. Transport additionally verifies whole-file
SHA256. This optional path does not change the oracle or acceptance thresholds.
`--validate-reference /absolute/case.ref` checks the native packet and exits
before device enumeration. Version2 also contains the exact represented Q4_0
source for eligible GS32 symmetric cases, prepared on the CPU server. The board
loads it without rebuilding the source block layout.

The reuse route additionally checks the production preparation API with both
source and scale alignments (0/2 modulo4), byte-exact B/scales, unchanged source
and output guards. For M>1 it reuses the same cache through a separate runtime
state and stream at M=1, checking the original oracle's first output row and
proving that the shared weight is not converted again. These correctness calls
are outside the reported timed entry.

Object targets reuse unchanged source/header dependencies within one bound
`BUILD_DIR`; select a fresh directory when the compiler or flags change.
The existing group checks link the production skip-RMSNorm, Swish and
hyper-connection TUs, without replacing them with host stubs.
The full-runtime build also links the production norm, memory and activation
wrappers with their kernel dependencies, including references retained by the
Windows linker.
