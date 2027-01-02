# winograd_conv Xfp32/Wfp32/Yfp32 standalone test

Standalone `hipcc`-only test for the Winograd F(2x2, 3x3) conv
(`hip_winograd_f23_weight_transform_f32` and `hip_winograd_f23_conv_f32`):
3x3, stride 1, pad 1, NCHW, with fp32 input, filter and output. It does not
configure or build hip-ep, ONNX Runtime, LLVM, or MLIR. `make` compiles
`winograd/winograd_conv_f32_kernel.hip` and the instance unit
`winograd/winograd_conv_f32.hip` into the leaf; the CMake package build links
`custom_kernels_<arch>.dll` instead. Inputs and the CPU reference are generated
in-process -- no python, no data files.

```
make test        HIP_SDK=%HIP_SDK% [OFFLOAD=--offload-arch=gfx11-generic] [COVERAGE=1|2|3] [TIMING=standard]
make test_custom HIP_SDK=%HIP_SDK% ARGS="--c 64 --h 64 --w 64 --k 64 [--bias 0|1] [--act none|relu|leaky] [--alpha A] [--residual 0|1] [--scale S] [--post-act none|relu|leaky] [--post-alpha A] [--k-rows 0|32|64|80]"
make clean
```

| Target | Meaning |
|---|---|
| `test` | Coverage-tiered sweep -- see "Shape coverage" below. |
| `test_custom` | Runs one given case through the same check and timer: `--c --h --w --k` are required (C a multiple of 8, H and W even, W >= 4). `--bias` (default 1), `--act` (default `none`) and `--alpha` (LeakyRelu slope, default 0.1) set the fused epilogue; `--residual 1` adds the residual tail with `--scale` (default 1), `--post-act` (default `none`) and `--post-alpha` (default 0.1). `--k-rows` picks the K rows of a work group (default 0: the launcher's rule). Unknown, repeated, incomplete or unsupported arguments exit 2. |
| `clean` | Removes `out/`. |

## What it checks

The filter store is built with the production weight transform and the conv runs
through the production launcher. The reference is the direct conv of the fp32
inputs in fp64, then the epilogue as ONNX computes the fused graph: bias, Relu
or LeakyRelu, and for a residual tail `* scale`, `+ residual` and the second
activation. Each output must be within 2 fp32 ulps of the reference plus
`8 * 2^-24` times the conv's conditioning sum `|w| * |x|`, taken as the largest
one of the outputs up to two rows and columns away (they share an input tile),
and the relative L2 error of a case at most `1e-5`.

- every block shape (64, 32 and 80 K rows), with and without the residual: all six
  compiled instances;
- NaN on both sides of the input, the filter, the store, the bias, the residual
  and the output: a read outside a tensor makes the result NaN, and a write
  outside the store or the output is found;
- the store starts as NaN, so the transform must write every value, and the
  output starts with a fill value that fails any output left unwritten.

Further cases, at every tier:

- the output bits are the same for every block shape;
- Relu and LeakyRelu of -inf, inf and NaN, and one infinite input value, which
  must not reach an output whose tile does not read it;
- the launcher's argument contract: -1 for a bad argument, -3 for a shape it
  does not take, and the size of the filter store.

## Shape coverage (3 tiers)

Every tier runs all 8 epilogues x 3 block shapes on each selected shape.
`COVERAGE` only thins the shape list: tier1 has the smallest shape (two tiles),
one full tile block, a K one past a block and partial K and tile blocks; tier2
adds C % 16 == 8, a 64-channel 64x64 trunk and power-of-two rows; tier3
(default) adds the ResNet 128 x 56x56, 256 x 28x28 and 512 x 14x14 stages, a
64-channel 256x512 image and a 180x320 frame, and one launch of more than 65535
work groups. A successful run prints one `PASS` line per case and ends with
`ALL PASS`.

## Devices

The instances exist for gfx1150-gfx1153, gfx1170-gfx1172, gfx1200 and gfx1201.
An `OFFLOAD` of one of these, or of their generic target (gfx11-generic, the
default), compiles them for itself, as the production build does; any other
builds the entry point without instances. On another GPU every case prints
`SKIP` and the run passes. On these GPUs a -2 from the launcher is a failure.

## `MODE` and `out/results.csv`

This kernel has no autotune table and no tuner: `MODE` is accepted for
consistency with other leaves and only fills the `mode` column.

Each shape and epilogue case appends one row to `out/results.csv` (see
`unit_test/README.md`), `shape` like `N1_C64_H64_W64_K64` and `config` like
`fixed:rows64:random:bias1:relu`: the K rows of a work group, then the inputs
and the epilogue. A case that passes is timed after its check with the shared
timer (`common/hip_adaptive_timing.h`) on rotated copies of its inputs, and its
row carries that `time_ms`; `TIMING` selects the timer preset. A case below 2^26
multiply-adds is checked but not timed (`time_ms` 0).
