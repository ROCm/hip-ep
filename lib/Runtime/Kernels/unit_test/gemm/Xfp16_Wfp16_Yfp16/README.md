# hip_gemm Xfp16_Wfp16_Yfp16

This leaf compiles and runs only `Xfp16_Wfp16_Yfp16` (fp16 inputs, fp16 output). Its self-contained
`test_gemm.cpp` uses a leaf-local fixed `hip_gemm` dtype code and host/device
storage: fp16=0, bf16=3, fp32=1. It has no runtime dtype selector. Every case
is checked against an FP32 CPU reference over the exact represented inputs
(relative tolerance 6e-2), plus output and workspace guards, before and
after timing.

## Targets

```
make test        HIP_SDK=<HIP SDK root> [OFFLOAD=...] [LUT_ARCH=...] [MODE=lookup|autotune] [COVERAGE=1|2|3] [TIMING=screen|standard|confirm]
make test_custom HIP_SDK=<HIP SDK root> M=1 N=288 K=4096 TA=0 TB=0 [BATCH=...] [BETA=1 CROWS=1] ...
make build       HIP_SDK=<HIP SDK root> [RANK=1] [PKG_DIR=<dir> PKG_NAME=<exe>]
make clean
```

## Make variables

| Variable | Default | Meaning |
|---|---|---|
| `HIP_SDK` | `$(HIP_PATH)` | HIP SDK root containing `bin/hipcc.exe`. |
| `OFFLOAD` | `--offload-arch=gfx11-generic` | Build target: gfx11-generic covers gfx115x (gfx1151 is the validation chip); `--offload-arch=gfx1170` or `--offload-arch=gfx1171` for those chips. |
| `LUT_ARCH` | `amdgpu-arch` of the build machine for a generic target, else the `OFFLOAD` chip | Chip whose `hip/autotune/gemm/lut/<LUT_ARCH>.fb` a `MODE=lookup` build embeds. Only `gfx1151.fb` exists; another chip falls back to `MODE=autotune`. |
| `MODE` | `lookup` | `lookup` links the real resolver and table and runs with `HIPDNN_GEMM_AUTOTUNE_MODE=lookup` (a miss falls through to autotune); `autotune` runs with `online` and never reads a table. |
| `COVERAGE` | `3` | Shape tier for `make test` (`--coverage`, `HIPDNN_UT_COVERAGE`). |
| `TIMING` | `standard` | Shared timer preset (`HIPDNN_UT_TIMING`); `confirm` for formal numbers, `screen` for short ranking. |
| `RANK` | `0` | `RANK=1` builds the native ranking variant through `common/gemm_rank_adapter.hip`; it forces `MODE=autotune`. |
| `BUILD_DIR` | `out` | Build and `results.csv` directory. |
| `FLATC`, `FLATBUFFERS_INC` | `flatc`, empty | flatc and its include directory, required when `MODE` resolves to `lookup`. |
| `ADLX_INCLUDE`, `GPU_PHASE_HEADER` | empty | Optional ADLX telemetry and launcher phase header; the run also accepts the `HIPDNN_UT_GPU_ADMISSION` per-case launcher handshake ([common contract](../../common/README.md)). |
| `RANK_KERNEL_OBJ` | empty | `RANK=1` only: reuse a matching adapter object. |

## `test_custom` parameters

Any of these flags selects one custom case through the same correctness check
and timer as the suite; `make test_custom` passes every one of them. The legacy
positional `M N K TA TB` form remains supported.

| Make | Flag | Default | Meaning |
|---|---|---|---|
| `M` | `--m` | 128 | Output rows; positive. |
| `N` | `--n` | 512 | Output columns; positive. |
| `K` | `--k` | 256 | Reduction extent; 0 computes `beta*C` only. |
| `TA` | `--ta` | 0 | 1 reads A as `[K][M]` (transposed A). |
| `TB` | `--tb` | 1 | 0 is NN (B `[K][N]`), 1 is NT (B `[N][K]`). |
| `BATCH` | `--batch` | 1 | Logical batch count, 1..65535. |
| `A_GROUP` | `--a-group` | 1 | Consecutive logical batches sharing one physical A; divides BATCH. |
| `B_GROUP` | `--b-group` | 1 | Consecutive logical batches sharing one physical B; divides BATCH. |
| `STRIDE_A` | `--stride-a` | -1 | A batch stride in elements; -1 tight, 0 broadcast. |
| `STRIDE_B` | `--stride-b` | -1 | B batch stride in elements; -1 tight, 0 broadcast. |
| `STRIDE_C` | `--stride-c` | -1 | C batch stride in output elements; -1 tight, 0 broadcast. |
| `STRIDE_Y` | `--stride-y` | -1 | Output batch stride; -1 tight; output batches must not overlap. |
| `ALPHA` | `--alpha` | 1 | Finite product scale. |
| `BETA` | `--beta` | 0 | Finite C scale; 0 omits C. |
| `CROWS` | `--crows` | 1 | C rows: 1 (row-broadcast bias) or M. |
| `CCOLS` | `--ccols` | -1 | C columns: 1 or N; -1 selects N. |

The measured entry is `hip_gemm_strided_batched`, including split reduction;
caller-owned workspace is allocated before correctness and timing.
[`ut_interface.json`](../../ut_interface.json) records the same parameters,
their checks and runnable real-model examples.

## Coverage

`--coverage 1|2|3` (`COVERAGE`, `HIPDNN_UT_COVERAGE`, default 3) thins only
the shape lists:

| Tier | Comprehensive | Categorical | Route | TA small M | Total |
|---|---|---|---|---|---|
| 1 | 6 | 18 | 10 | 3 | 37 |
| 2 | 20 | 18 | 25 | 6 | 69 |
| 3 | 30 | 18 | 32 | 9 | 89 |

- Comprehensive: real-model `(M,N,K)` points (M 1..1024; TA/TB, scales and
  C broadcast round-robined).
- Categorical, every tier: TA x TB x C broadcast `{1,M} x {1,N}` batched tails
  with shared B, padded and zero strides, K=0, and parallel NN with shared B.
- TA small M (`kTransASmallM[]`, tiered 3/6/9): transposed A (TA=1) with
  M in {1, 2, 3, 5, 7, 9, 12, 15, 16} and more than one batch, TB 0/1,
  bias/beta/alpha and shared-operand variants. These calls used to return -1
  (the batched route's M <= 16 default has no transposed-A instance); each must
  run (a -1 prints `GEMM request rejected`) and match the CPU reference.
- Route (`kRoutes[]`): Route cases are exact gfx1151 LUT keys of general families 1, 2, 7, 8, 9 and 11 (the F16 families), the Gemma-4 transposed-A list (252x768x2268, 252x1152x2268, TA=1 TB=0), the fused bias signature (BETA=1, C `[1,N]`) and the gates that must keep the existing route (for example BETA=0.5, a full C `[M,N]`, NT, shared inputs). The process checks the config it captured
  (`HIPDNN_EP_DEBUG` logs `[gemm] general final ... family=<f>`): under
  `lookup` on gfx1151 the expected family must serve the call, under
  `HIPDNN_GEMM_AUTOTUNE_MODE=online` no call may take the general family. A
  wrong route prints `route=expected_..._got_...`, writes a `FAIL` row and
  fails the leaf. Other chips and any `HIPDNN_EP_GEMM_*` override print
  `route=skip(<reason>)` and still check correctness.

Each case prints `config=<source:geometry> route=<familyN|existing|-|skip(...)>`.
Results go to `<BUILD_DIR>/results.csv`, with `UT_TIMING` JSON evidence on stdout.

## Reference packets

The inputs, the FP32 CPU reference and the case description live in
`gemm_reference.h`, shared by `test_gemm.cpp` and the host-only
`reference_producer.cpp`, so the reference can be computed on another
machine (for example a Linux build server) while the GPU machine only
generates the inputs it uploads and compares the result.

```
c++ -O3 -std=c++17 -pthread reference_producer.cpp -o reference_producer
reference_producer <dir> --m 1 --n 512 --k 2048 --ta 0 --tb 0
reference_producer <dir> --cases <file>      # one set of test_custom flags per line
```

`HIPDNN_UT_GEMM_REFERENCE` selects the reference source of every case:

| Value | Behaviour |
|---|---|
| unset | The leaf computes the reference itself (default). |
| `read:<dir>` | The leaf loads `<dir>/Xfp16_Wfp16_Yfp16__<shape>.ref`. The packet header must match every case field, the seed, the operand extents and a digest of the exact input bit patterns the leaf generated, and the payload must match its digest; otherwise the case fails. There is no fallback to a local reference. |
| `write:<dir>` | The leaf computes the reference and also writes the packet. With `HIPDNN_UT_GEMM_REFERENCE_ONLY=1` it stops after writing (no GPU work), which checks a producer build against the leaf byte for byte. |

The tolerance, guards and timing are the same in every mode. Inputs come
from `std::mt19937` with the case seed and an explicit uniform conversion
(`utUniform`) that equals the MSVC `std::uniform_real_distribution<float>`
the leaf used before, so existing inputs are unchanged on Windows and a
Linux producer makes the same bits.

## Native ranking (`RANK=1`)

Build with `make build RANK=1 BUILD_DIR=out_rank HIP_SDK=<sdk>`.
`HIPDNN_UT_RANK=<csv>` enables default + supplied configs;
`HIPDNN_UT_RANK_CATALOG=1` enumerates production descriptors, and
`HIPDNN_UT_RANK_REFERENCE=1` runs independent sequential confirmation.
The CSV header is `leaf,shape,priority,config`; shapes use
`M16_N512_K256_ta0_tb1`, with optional `_bias` or
`_bias_crows16_ccols1`, `_B<batch>_ag<ag>_bg<bg>` and optional
`_sa..._sb..._sc..._sy...` fields. `default` is required; catalog IDs or exact
table geometry strings select candidates. Shared timing checks every
deduplicated candidate against the CPU reference before screen/standard/confirm
ranking. Explicit-stride diagnostics do not add tight-layout LUT points. Use the
GEMM owning [JSON table refresh commands](../../../hip/autotune/gemm/README.md#refresh-through-native-ut-ranking)
for `rank-seed --from-lut` through `rank-build` and private FB compilation.
Production DLL builds expose no ranking controls.
