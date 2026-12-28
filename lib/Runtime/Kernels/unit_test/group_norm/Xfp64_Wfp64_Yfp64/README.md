# group_norm Xfp64/Wfp64/Yfp64 standalone test

Standalone `hipcc`-only test for `hip_group_norm` (com.microsoft GroupNorm)
and `hip_group_norm_ex` (the same op with a fused residual and activation)
with fp64 input, scale (gamma), bias (beta) and output. It does not configure
or build hip-ep, ONNX Runtime, LLVM, or MLIR. `make` compiles
`group_norm_kernel.hip` into the leaf; the CMake package build links
`custom_kernels_<arch>.dll` instead. Inputs and the CPU reference are
generated in-process -- no python, no data files.

```
make test        HIP_SDK=%HIP_SDK% [OFFLOAD=--offload-arch=gfx11-generic] [COVERAGE=1|2|3] [TIMING=standard]
make test_custom HIP_SDK=%HIP_SDK% ARGS="--n 1 --c 512 --spatial 9216 --groups 32 [--layout nchw|nhwc] [--silu 0|1] [--activation none|silu|relu|leaky_relu] [--residual 0|1] [--alpha SLOPE] [--workspace split|none|small|misaligned]"
make clean
```

| Target | Meaning |
|---|---|
| `test` | Coverage-tiered sweep -- see "Shape coverage" below. |
| `test_custom` | Runs one given case through the same check and timer: `--n --c --spatial --groups` are required; `--layout` (default `nchw`), `--silu` (default 0), `--activation` (default `none`), `--residual` (default 0), `--alpha` (the LeakyReLU slope, default 0.01) and `--workspace` (default `split`) are optional. `--silu 1` is `--activation silu` and combines with no other activation; `relu`, `leaky_relu` and a residual run through `hip_group_norm_ex`. Unknown, repeated, incomplete or unsupported arguments exit 2. |
| `clean` | Removes `out/`. |

## What it checks

Against an fp64 CPU reference computed from the rounded fp64 inputs (two-pass
mean and variance, then the affine and the optional SiLU), within a per-dtype
absolute plus relative tolerance:

- channels_last 1 (NHWC) and 0 (NCHW);
- SiLU on or off (alternating by shape);
- the workspace the size query asks for (the split reduction), no workspace
  (the fused one-block-per-group kernel), a workspace 7x too small (a shrunk
  split or the fused kernel), and tensors one element off their allocation's
  alignment (scalar access);
- bitwise-identical output over two launches with the full workspace;
- output guard regions and a fill pattern that fails any element left
  unwritten.

Every shape also runs with inputs near a dtype-scaled offset (|mean| / stddev
up to about 1e4 for fp32 and 1e8 for fp64) and with sparse +-32 outliers on
top, so a variance computed from raw sums of squares fails on cancellation.
The reference sums in long double relative to each group's first value, and
the tolerance adds 16 compute-type ulps of `|mean| * |gamma| / stddev`: an
exact algorithm still rounds the mean to the compute type.

Further inputs cover values across most of the dtype's range (overflow of
intermediate sums), a group of one repeated large value (the output must be
exactly beta, so the kernels subtract the mean before the affine instead of
folding it into the bias), and a NaN in group 0 with +Inf as group 1's first
value (both groups must be NaN and the others unaffected). A group of one
repeated value with a negative scale and a -0 bias has the norm -0, and the op
must store -0 with every workspace: a zero of the output has the reference's
sign. Zero N, C and spatial extents must return success without touching
memory.

## Epilogue (`hip_group_norm_ex`)

`hip_group_norm_ex` adds a residual tensor to the norm and applies ReLU or
LeakyReLU (slope 0.2 here; an fp32 for every dtype). Each shape and layout
runs these 21 cases; the largest tier3 shapes run only the three marked `*`:

| Workspace | Inputs | Epilogue |
|---|---|---|
| split | offset | ReLU + residual `*`; LeakyReLU + residual; cancelling residual; LeakyReLU + cancelling residual `*`; SiLU + residual; LeakyReLU alone |
| split | NaN and Inf groups | ReLU alone `*`; ReLU + residual |
| split | a group whose norm is -0 | ReLU + cancelling residual; LeakyReLU alone; cancelling residual |
| none | offset | ReLU + residual; LeakyReLU + cancelling residual |
| none | NaN and Inf groups | ReLU + residual |
| none | a group whose norm is -0 | ReLU + cancelling residual; LeakyReLU alone |
| too small, misaligned | offset | ReLU + residual; LeakyReLU + cancelling residual |
| misaligned | a group whose norm is -0 | LeakyReLU alone |

Besides the fp64 reference, the output must equal, bit for bit (so the sign
of a zero counts; any NaN equals any NaN), a
separate Add and Relu / LeakyRelu applied on the host to the tensor the op
stores without the epilogue. That is what the epilogue stands for: for fp16
and bf16 the norm is rounded to the element type before the residual is added,
and the sum before the LeakyReLU slope. A cancelling residual is that stored
tensor negated, so the output must be zero; an op that adds the residual to
the unrounded norm leaves the bits the element type cannot hold. ReLU is the
maximum against +0 and must give +0 for a NaN or -0 sum; every other epilogue
keeps a -0 norm or sum as -0. SiLU after a residual
is compared with the reference only (the device's exp is not the host's).

For fp16 the device can round the norm of such an epilogue once (its fp32 fma
that writes an fp16 result), where the op without the epilogue stores the
fp32 result rounded again. The two differ by one fp16 step in about 6 of
100000 elements, so the comparison also accepts the separate ops applied to a
neighbour of the stored norm, for at most `4 + elements / 2048` elements of a
case (`one-step=` in the case's line).

With a residual the tolerance is relative to `|norm| + |residual|` instead of
the output, which the sum can cancel.

`ARGS="--large"` adds a 2^31 + 96-element tensor in both layouts, so 32-bit
offset arithmetic would wrap. It needs about 9 GB of device memory for fp16
and bf16, twice that for fp32, and is not part of `make test`.

The suite also caps the channels-first apply grid through
`HIPDNN_EP_GROUPNORM_APPLY_MAX_BLOCKS` and adds one 2^25 + 96-element NCHW
case that needs one block more than the cap, so the grid-stride apply used
past HIP's 32-bit launch limit is checked without a multi-gigabyte tensor. The
cap is above every shape in the sweep; `--large` and `test_custom` keep the
default.

## Shape coverage (3 tiers)

Every tier runs all 8 layout x workspace combinations (each also on the
-0 group) and the epilogue cases
on each selected shape (the largest tier3 shapes run only with the full
workspace). `COVERAGE` only
thins the shape list (N x C x spatial, groups): tier1 covers the small fused
shapes, odd channels per group (C 40, G 8), G = 1 with prime spatial, G = C and
spatial 1; tier2 adds N = 3, groups wider than one block (C 4096 and 3000,
G 1) and the 512 x 96x96 VAE shape; tier3 (default) adds the 512 x 192x192 and
256 x 384x384 VAE shapes. A successful run prints one `PASS relL2=...` line per
case and ends with `ALL PASS`.

## `MODE` and `out/results.csv`

This kernel has no autotune table and no tuner: `MODE` is accepted for
consistency with other leaves and only fills the `mode` column.

Each case appends one row to `out/results.csv` (see `unit_test/README.md`),
`shape` like `N2_C40_HW1000_G8` and `config` like
`fixed:fp64:nhwc:split:offset:silu1` (the op has one fixed path), or
`fixed:fp64:nhwc:split:offset:ex:relu:residual` for a `hip_group_norm_ex`
case: its activation (`none`, `silu`, `relu`, `leaky`) and residual
(`no-residual`, `residual`, `cancel`). A case that
passes is timed after its check with the shared timer
(`common/hip_adaptive_timing.h`) on rotated copies of its inputs, and its row
carries that `time_ms`; `TIMING` selects the timer preset. A shape below 2^20
elements is checked but not timed (`time_ms` 0): a call takes only a few
microseconds, too short for the event timer on some HIP runtimes.

`OFFLOAD` defaults to `--offload-arch=gfx11-generic` (gfx115x); pass
`--offload-arch=gfx1170` or `gfx1171` for those chips.
