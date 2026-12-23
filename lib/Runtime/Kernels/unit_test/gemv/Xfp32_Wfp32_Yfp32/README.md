# gemv / Xfp32_Wfp32_Yfp32

Unit test for `hip_gemv_f32_kn` (`hip/gemv_kn_kernel.hip`): `out[N] = a[K] . B[K, N]`
with fp32 operands, `B` row-major (N contiguous) and fp32 accumulation. MatMul runs
a one-row product with a narrow constant weight (an MoE router) on it. The
same kernel serves `hip_gemv_f16_kn` (the other gemv leaf); `hip_gemv_f32_nk` in
`hip/gemv_f32_kernel.hip` serves a transposed `B`.

## What it checks

- Every output is compared with a double CPU reference computed from the
  same fp32 inputs (`a` uniform in [-1, 1), `B` uniform in [-1, 1) / sqrt(K)):
  the relative L2 error must stay within 1e-5 and no output may be NaN or inf.
- Every element is written and nothing outside the output: each case runs
  twice with two different fill bytes and 64 guard elements on each side.
- The launcher rejects N not a multiple of 4, `B` not 16-byte aligned and
  K = 0 with -1 and leaves the output untouched. The kernel prints an
  "unsupported" line for each; that is expected.

## Coverage

The kernel gives each workgroup one 16-byte vector of columns (4 elements),
or two when N / 4 >= 64, and walks K in steps of 2048 rows (one vector)
or 1024 rows (two). The shapes cover both layouts, a K that ends in a partial
step for each, an odd vector count with two vectors, a K below one step's row
groups, the largest K and N the MatMul dispatch sends here, and the router
shapes it serves. `--coverage N` (or `HIPDNN_UT_COVERAGE`, default 3) picks
the shapes; the rejected-argument cases run at every tier.

| K | N | Tier | What it covers |
|---|---|---|---|
| 4096 | 128 | 1 | Mistral-Small-4 router, one vector per workgroup |
| 2048 | 256 | 1 | Laguna-XS router, two vectors per workgroup |
| 1000 | 256 | 1 | two vectors, K ends in a partial step |
| 2880 | 128 | 2 | one vector, K ends in a partial step |
| 3072 | 256 | 2 | Laguna-S router |
| 4096 | 288 | 2 | Step-3.5-Flash router |
| 2048 | 64 | 2 | GLM-4.7-Flash router, 16 workgroups |
| 2048 | 260 | 2 | two vectors, odd vector count: the last workgroup has one |
| 520 | 4 | 3 | one workgroup, K below one step |
| 16 | 8 | 3 | K below the row groups of one step |
| 8192 | 512 | 3 | the MatMul dispatch's largest K and N |

Tier 1 runs 3 shapes, tier 2 8, tier 3 11.

## Targets

```
make test        HIP_SDK=<sdk> [OFFLOAD=--offload-arch=<gfx>] [COVERAGE=1|2|3]
make test_custom HIP_SDK=<sdk> K=<rows> N=<columns> [SEED=<seed>]
make build ...
make clean
```

`test_custom` runs one case through the same check and timer as the suite:

| Make | Exe flag | Default | Meaning |
|---|---|---|---|
| `K` | `--k` | 2048 | Rows of `B` and elements of `a`, 1..65536. |
| `N` | `--n` | 256 | Columns of `B` and elements of `out`, 1..65536, a multiple of 4. |
| `SEED` | `--seed` | `K * 65536 + N` | Seed of the random inputs, >= 0. |

Unknown or out-of-range arguments exit 2.

## Timing

Every passing case is timed with the shared UT timer
(`common/hip_adaptive_timing.h`) and writes `UT_TIMING` /
`UT_TIMING_BINDING` records; `time_ms` in `out/results.csv` is its mean. The
timed launches rotate over copies of `a` and `B`, so the weights come from
DRAM as in a model (`HIPDNN_KERNEL_UT_WARM=1` times one copy).
`TIMING=screen|standard|confirm` (default `standard`) selects the preset and
`ADLX_INCLUDE=<dir>` optionally adds GPU clock sampling. The rejected-argument
cases are not timed.

## Architectures and MODE

`OFFLOAD` defaults to `--offload-arch=gfx11-generic` (gfx115x); pass
`--offload-arch=gfx1151`, `gfx1170` or `gfx1171` for a chip build.

The op has no autotune table and no tuner; `MODE` only labels
`out/results.csv`, and every row's `config` is `fixed:gemv_kn`.
