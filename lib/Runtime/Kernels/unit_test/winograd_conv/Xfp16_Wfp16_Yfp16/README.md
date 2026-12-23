# winograd_conv Xfp16/Wfp16/Yfp16 standalone test

Standalone `hipcc`-only test for the Winograd F(2x2, 3x3) conv
(`hip_winograd_f23_weight_transform_f16` and `hip_winograd_f23_conv_f16`):
3x3, stride 1, pad 1, NCHW, with fp16 input, filter and output. It does not
configure or build hip-ep, ONNX Runtime, LLVM, or MLIR. `make` compiles
`winograd_weight_kernel.hip`, `winograd/winograd_conv_kernel.hip` and the
instance units `winograd/winograd_conv_nw{4,8}.hip` into the leaf; the CMake
package build links `custom_kernels_<arch>.dll` instead. Inputs and the CPU
reference are generated in-process -- no python, no data files.

```
make test        HIP_SDK=%HIP_SDK% [OFFLOAD=--offload-arch=gfx11-generic] [COVERAGE=1|2|3] [TIMING=standard]
make test_custom HIP_SDK=%HIP_SDK% ARGS="--n 1 --c 64 --h 64 --w 64 --k 64 [--bias 0|1] [--act none|relu|leaky] [--alpha A] [--residual 0|1] [--scale S] [--post-act none|relu|leaky] [--post-alpha A] [--waves 0|4|8] [--shape-class 0|1]"
make clean
```

| Target | Meaning |
|---|---|
| `test` | Coverage-tiered sweep -- see "Shape coverage" below. |
| `test_custom` | Runs one given case through the same check and timer: `--n --c --h --w --k` are required. `--bias` (default 1), `--act` (default `none`) and `--alpha` (LeakyRelu slope, default 0.1) set the fused epilogue; `--residual 1` adds the residual tail with `--scale` (default 1), `--post-act` (default `none`) and `--post-alpha` (default 0.1), and needs the shape class (a bias, even H and W, K a multiple of 8). `--waves` picks the 4- or 8-wave configuration (default 0: the compiler's rule, 8 when N * C * K >= 1.5M over at least 128 output tiles of 2x2); `--shape-class 0` forces the general instance. Unknown, repeated, incomplete or unsupported arguments exit 2. |
| `clean` | Removes `out/`. |

## What it checks

The filter store is built with the production weight transform and the conv
runs through the production launcher, as `real/winograd_conv.cpp` calls them.
The reference is the direct conv of the rounded fp16 inputs in fp64, then the
epilogue as ONNX computes the fused graph: bias, Relu or LeakyRelu, and for a
residual tail `* scale`, `+ residual` and the second activation. Each output
must be within 2 fp16 ulps of the reference plus `2e-3` times the conv's
conditioning sum `|w| * |x|`, taken as the largest one of the outputs up to
two rows and columns away (both Winograd transforms round to fp16, and they
mix the 4x4 input tile), and
the relative L2 error of a case below `1e-2`. An output is never Inf or NaN
where the reference is finite.

- every compiled instance: general, shape class, shape class with
  C % 16 == 0, residual and residual with C % 16 == 0 at 4 waves; general,
  shape class with C % 16 == 0 and residual with C % 16 == 0 at 8 waves,
  including the launcher's fallbacks (8 waves, class shape, C % 16 != 0 runs
  the general instance; a residual with C % 16 != 0 runs the 4-wave one);
- channel tails (odd C, C % 16 != 0, K % 8 != 0, K % 16 == 8) and spatial
  tails (odd H and W, H = W = 1, a single tile row);
- the input guard: the kernel may read `HIP_WINOGRAD_INPUT_GUARD_BYTES` on
  both sides of the input. Each case launches twice, with NaN and then with
  the largest finite fp16 in the guard, and the two outputs must be bitwise
  identical;
- the filter store: it starts as NaN, so the transform must write every half,
  must write +0 to the padding to 16 K and 16 C, and must not write past it;
- NaN after the bias and after the residual, guard regions around the output
  and a fill pattern that fails any output left unwritten.

Further cases, at every tier:

- value range: `16000 * outer([1, 0, -1, 0], [1, 0, -1, 0])` at offset (1, 1)
  of every input channel with a filter of `1e-4` at `g[0][0]` (the transformed
  input is 64000; the conv is 25.6 at `y[2][2]`), and random inputs up to
  16000 with a filter of `1e-3`: large inputs for which the range-safe
  transforms must stay finite (`docs/design/winograd-conv.md`, "Value range");
- Relu with a -inf bias on zero input and filter is 0, in the general, the
  shape-class and the residual epilogues (the residual output is then the
  residual);
- the launcher's argument contract: -1 for a null tensor, a residual outside
  the shape class or off 4-byte alignment, -2 for a configuration that is not
  compiled, -3 for an input, output or filter store past the 32-bit ranges;
- instance coverage: every compiled instance (5 at 4 waves, 3 at 8 waves)
  ran at least once, as the launcher reports.

## Shape coverage (3 tiers)

Every tier runs all 9 epilogues x 2 wave configurations on each selected shape
(the three residual epilogues only on a shape of the class). `COVERAGE` only
thins the shape list (N x C x H x W -> K): tier1 covers whole blocks, a first
conv with C = 3, odd C above 16 with K % 16 == 8, odd H and W with
C % 16 != 0 and K % 8 != 0 at N = 2, and 2 C blocks with 3 K blocks (the
filter store's block order); tier2 adds an odd K, N = 3, H = W = 1, a
single tile row and a 64-channel 64x64 trunk; tier3 (default) adds the ResNet
128 x 56x56 and 256 x 28x28 stages, the 1280-channel 8x8 shape (large
C * K over few tiles, 4 waves by the rule), and a 64-channel 180x320 frame. A successful run prints one
`PASS relL2=...` line per case and ends with `ALL PASS`.

## Devices

The Winograd instances exist for gfx1151 (and, opt-in, gfx1170-gfx1172 and
gfx12). A gfx1151 or gfx11-generic `OFFLOAD` (the default) compiles the
instance units for gfx1151 alone, as the production build does; a
gfx1170-gfx1172, gfx11-7-generic or gfx12 `OFFLOAD` compiles them for its own
arch, and any other (e.g. `--offload-arch=gfx1150`) builds the entry point
without instances. On a GPU without instances, or with kernels built without
them (`hip_winograd_f23_conv_f16_last_config` returns -2), every case prints
`SKIP` and the run passes. With instances on a supported GPU a -2 from the
launcher is a failure.

## `MODE` and `out/results.csv`

This kernel has no autotune table and no tuner: `MODE` is accepted for
consistency with other leaves and only fills the `mode` column.

Each case appends one row to `out/results.csv` (see `unit_test/README.md`),
`shape` like `N1_C64_H64_W64_K64` and `config` like
`fixed:nw4:fe1:ft0:class_c16:random:bias1:relu`: the wave count, fold-at-end
and full-transform flags and the instance (`general`, `class`, `class_c16`,
`res`, `res_c16`) that ran, then the inputs and the epilogue. The instance is
read back from the launcher after the case's launch
(`hip_winograd_f23_conv_f16_last_config`), so the row shows the launcher's
fallbacks (8 waves on a class shape with C % 16 != 0 runs `nw8:...:general`;
a residual with C % 16 != 0 runs `nw4:...:res`). The case fails if it is not
the instance the documented rule gives. A case that passes is timed after its check with the shared timer
(`common/hip_adaptive_timing.h`) on rotated copies of its inputs, and its row
carries that `time_ms`; `TIMING` selects the timer preset. A case below 2^26
multiply-adds is checked but not timed (`time_ms` 0): a call takes only a few
microseconds, too short for the event timer on some HIP runtimes.
