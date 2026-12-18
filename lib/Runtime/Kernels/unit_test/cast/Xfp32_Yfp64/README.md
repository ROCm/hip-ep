# cast / Xfp32_Yfp64

Unit test for `hip_cast` (`hip/cast_kernel.hip`) between f32 and f64, in both
directions. One leaf holds both directions, as `cast/Xany_Yany_bf16` holds
every pair with bf16 on one side: they are the two branches of one dispatch
and share inputs and checks.

## What it checks

Every output is compared **bit-exactly** with a CPU reference written in the
test. A NaN result matches any NaN.

- f32 -> f64 is exact. Inputs: +-0, +-inf, NaN, +-1, 1 + 2^-23, +-the largest
  finite f32, +-the smallest normal f32, 0.1 and 1/3, then random normal f32
  values with any exponent.
- f64 -> f32 rounds once to nearest even (the host's `static_cast<float>`).
  Inputs: +-0, +-inf, NaN, +-1, values exactly halfway between two f32 values
  (`1 + 2^-24` -> 1, `1 + 3 * 2^-24` -> `1 + 2^-22`), values just above a
  halfway point (a truncation fails them), 0.1 and 1/3, `FLT_MAX`, a value
  above `FLT_MAX` that still rounds to it, values that overflow to inf
  (`3.5e38`, +-`DBL_MAX`), `FLT_MIN`, and +-`1e-50`, which become a zero of
  the same sign. Then random f64 values with all 52 mantissa bits random, so
  a double rounding or a float intermediate fails.
- f32 subnormal inputs and outputs are left out: whether the GPU keeps or
  flushes them depends on the device's denormal mode, not on this kernel.
  Random f64 inputs use exponents in [-125, 127].
- Every element is written and nothing outside the output: each case runs
  twice with two different fill bytes and 64 guard elements on each side.
- A pair with no conversion (f16 -> f64) returns -1 and leaves the output
  untouched. The kernel prints an "unsupported conversion" line for it; that
  is expected.

## Coverage

257 ends in a partial 256-thread block and holds every special value, 256 is
exactly one block. Both directions run at every size. `--coverage N` (or
`HIPDNN_UT_COVERAGE`, default 3) picks the sizes; the unsupported case runs at
every tier.

| Tier | Sizes |
|---|---|
| 1 | 257, 70001 |
| 2 | + 256 |
| 3 | + 1048579 |

## Targets

```
make test        HIP_SDK=<sdk> [OFFLOAD=--offload-arch=<gfx>] [COVERAGE=1|2|3]
make test_custom HIP_SDK=<sdk> N=<elements> [SEED=<seed>]
make build ...
make clean
```

`test_custom` runs one case in each direction through the same bit-exact
check and timer as the suite:

| Make | Exe flag | Default | Meaning |
|---|---|---|---|
| `N` | `--n` | 257 | Elements, >= 1. The first ones are the special values. |
| `SEED` | `--seed` | `N` | Seed of the random values, >= 0. |

Unknown or out-of-range arguments exit 2.

## Timing

Every passing case is timed with the shared UT timer
(`common/hip_adaptive_timing.h`) and writes `UT_TIMING` /
`UT_TIMING_BINDING` records; `time_ms` in `out/results.csv` is its mean.
`TIMING=screen|standard|confirm` (default `standard`) selects the preset and
`ADLX_INCLUDE=<dir>` optionally adds GPU clock sampling. The unsupported case
is not timed.

## Architectures and MODE

`OFFLOAD` defaults to `--offload-arch=gfx11-generic` (gfx115x); pass
`--offload-arch=gfx1151`, `gfx1170` or `gfx1171` for a chip build.

The op has no autotune table and no tuner; `MODE` only labels
`out/results.csv`, and every row's `config` is `fixed:cast`.
