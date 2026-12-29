# elementwise_binary / Xfp64_Wfp64_Yfp64

Unit test for `hip_elementwise_binary_bcast` (`hip/elementwise_binary_kernel.hip`)
with f64 lhs (`X`), rhs (`W`) and output (`Y`), for all five of its ops: Add,
Mul, Min, Max and Div.

It also checks `hip_expand` (`hip/expand_kernel.hip`) with f64 elements. For a
broadcast output beyond the native kernel's 32-bit index range, `wrap_div`
expands the f64 operand with `hip_expand`; that size cannot be allocated in a
unit test, so the same call runs here on small shapes.

## What it checks

Every output is compared **bit-exactly** with a CPU reference written in the
test and computed in double. A NaN result matches any NaN.

- Add, Mul and Div are single IEEE operations, so the GPU must match to the
  last bit. An f32 intermediate anywhere in the f64 path fails: the special values
  include 1 + 2^-40, 1 + 2^-52 and 1 - 2^-30, which round to 1 in f32, and
  random operands have full 52-bit mantissas.
- Min and Max follow the ORT CPU EP, checked against onnxruntime 1.23: a NaN
  in either operand gives NaN, and when the operands compare equal the result
  is rhs, so `Min(+0, -0) = -0` and `Min(-0, +0) = +0`. Signed zeros are
  compared bit for bit.
- Special values: +-0, +-inf, NaN, +-1, 2, 3, 0.1, 1/3, the values above,
  +-the largest finite f64, 1e300 and 1e-100, so overflow to inf, inf - inf,
  0 * inf, 0 / 0, x / 0 and NaN in either operand are all covered. Equal-shape
  cases hold every special pair. The rest of each tensor is seeded random
  values.
- Every operand is normal, zero, inf or NaN (random operands use exponents in
  [-200, 200]), and so is every sum, product, min and max. A quotient can be
  subnormal (x / DBL_MAX); it also passes as a zero of the same sign, because
  whether the GPU keeps f64 subnormals is a device denormal-mode property, not
  a property of this kernel.
- Every element is written and nothing outside the output: each case runs
  twice with two different fill bytes and 64 guard elements on each side.
- An unsupported dtype (i8) returns -1 and leaves the output untouched. The
  kernel prints an "unsupported dtype" line for it; that is expected.

## Coverage

Every shape runs all five ops. Equal shapes take the flat kernel; the others
take the 4-D broadcast kernel. `--coverage N` (or `HIPDNN_UT_COVERAGE`,
default 3) picks the shapes; the unsupported case runs at every tier.

The three `hip_expand` cases run at every tier: `1x1x1x1` to `1x1x1x257`,
`1x3x1x1` to `2x3x11x13` and `2x1x6x1` to `2x5x6x7`. Each output has more than
256 elements and is not a multiple of 256, so the launch spans several blocks
with a partial last one. The input holds the special values (NaN, infinities,
signed zeros) and seeded random values, and every output element must be
bit-identical to the broadcast input. The output has guard elements and runs
with two fill bytes, like the other cases. These cases are not timed.

| Tier | lhs op rhs |
|---|---|
| 1 | `1x1x1x257` and `1x1x1x70001` (equal, flat), `2x3x4x5` (equal 4-D), scalar rhs `2x3x4x5` by `1x1x1x1`, scalar lhs `1x1x1x1` by `2x3x4x5`, one axis `2x64x7x9` by `1x64x1x1`, last axis `1x4x33x65` by `1x1x1x65`, both sides `2x1x6x1` by `1x5x1x7` |
| 2 | + `1x1x1x256` (exactly one 256-thread block) |
| 3 | + `1x1x1x1048579` (equal, large), `4x64x64x64` by `1x64x1x64` (broadcast, large) |

## Targets

```
make test        HIP_SDK=<sdk> [OFFLOAD=--offload-arch=<gfx>] [COVERAGE=1|2|3]
make test_custom HIP_SDK=<sdk> LHS=<NxCxHxW> RHS=<NxCxHxW> [OP=add|mul|min|max|div] [SEED=<seed>]
make build ...
make clean
```

`test_custom` runs one case through the same bit-exact check and timer as
the suite:

| Make | Exe flag | Default | Meaning |
|---|---|---|---|
| `LHS` | `--lhs` | `2x3x4x5` | lhs shape, 4-D; each extent in [1, 2^20]. |
| `RHS` | `--rhs` | `1x3x1x1` | rhs shape, 4-D; each axis equal to lhs or 1 on one side. |
| `OP` | `--op` | `add` | `add`, `mul`, `min`, `max` or `div`. |
| `SEED` | `--seed` | output volume | Seed of the random values, >= 0. |

The output volume is at most 2^28. Unknown or out-of-range arguments, and
shapes that do not broadcast, exit 2.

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
`out/results.csv`, and every row's `config` is `fixed:elementwise`.
