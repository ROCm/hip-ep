# conv Xfp16/Wfp16/Yfp16 standalone test

Standalone `hipcc`-only test for `hip_conv` (ONNX Conv) with fp16 input,
weights, bias and output, 2-D. It does not configure or build hip-ep, ONNX
Runtime, LLVM, or MLIR. `make` compiles `conv_kernel.hip` into the leaf; the
CMake package build links `custom_kernels_<arch>.dll` instead. Inputs and the
CPU reference are generated in-process -- no python, no data files.

```
make test        HIP_SDK=%HIP_SDK% [OFFLOAD=--offload-arch=gfx11-generic] [COVERAGE=1|2|3] [TIMING=standard]
make test_custom HIP_SDK=%HIP_SDK% ARGS="--n 2 --cin 1280 --cout 1280 --h 8 --w 8 [--k 3] [--stride 1] [--pad 1] [--group 1] [--bias 0|1] [--align aligned|misaligned]"
make clean
```

| Target | Meaning |
|---|---|
| `test` | Coverage-tiered sweep -- see "Shape coverage" below. |
| `test_custom` | Runs one given case through the same check and timer, with a split-K workspace as the EP passes one: `--n --cin --cout --h --w` are required; `--k` (default 3), `--stride` (1), `--pad` (1, both sides of both axes), `--group` (1), `--bias` (1) and `--align` (`aligned`) are optional. Unknown, repeated, incomplete or unsupported arguments exit 2. |
| `clean` | Removes `out/`. |

## What it checks

Against a CPU reference accumulated in double from the rounded fp16 inputs,
within an absolute plus relative tolerance of 2e-3 each:

- every tile of the 3x3 window kernel (`conv_window3x3_kernel`): two images
  per 8x8 tile, one image per 8x8 tile, 8x8 tiles stacked down a taller map,
  a map shorter than it, and the 8x24, 8x40, 16x8, 16x16 and 8x32 tiles with
  ragged rows, columns and output-channel blocks, each with and without
  prefetch where the dispatch uses both, and the 128-row blocks;
- its stride-2 instance (pick `window3x3s2`), which the 3x3, pad-1, stride-2
  downsampling convolutions of an even map take: one and two images per 8x8
  output tile, with and without prefetch, ragged rows, columns and
  output-channel blocks, and SD1.5's three UNet downsampling layers;
- that kernel's split-K. The leaf passes `hip_conv` a workspace for every 3x3
  window shape, as the EP does, and the kernel decides whether to split, so
  model layers take the path they take in a model. A case passes on either
  `window3x3` or `window3x3+splitk` (`window3x3s2` or `window3x3s2+splitk`
  at stride 2); which one ran is in its pick and its `config`. The grids of
  one or two blocks split on any device, and the run fails unless all four
  paths ran at least once. Each 3x3 window shape also runs
  once without a workspace (`_nows`) and must then not split, which keeps
  every tile's unsplit kernel tested whatever the device. Every other
  shape gets no workspace, so it keeps its pick whatever the device;
- the shapes that kernel's gate turns away -- fewer than 128 input channels,
  input channels not a multiple of 16, fewer than 64 output channels (among
  them SD's 320 -> 4 UNet output conv), a width that is not a multiple of 8
  and group 2, each at stride 1 and 2, and at stride 2 an odd map height and
  no padding -- on the kernels they fall to (`conv_window_kernel` at stride 1,
  `wmma` at stride 2);
- bias on and off;
- input and weights one element off a 16-byte boundary for every 3x3 window
  shape: the kernel's vector loads cannot take them, so the case must run on
  `conv_window_kernel` (on the im2col WMMA tile, `wmma`, at stride 2);
- bitwise-identical output over two launches;
- output guard regions and a fill pattern (an fp16 NaN) that fails any element
  left unwritten.

Each case also checks which kernel ran. The leaf sets `HIPDNN_EP_DEBUG=1`
before its first call, reads `hip_conv`'s `pick=` diagnostic back (see
`unit_test/README.md` "Run") and fails a case whose shape names a kernel
(`window3x3`, or the kernel a gate reject falls to) that did not run; a 3x3
window shape may also log `+splitk` (see above). The 3x3 window kernel names
its instance after the pick (`tile=64x8x8 imgs=2 wm=2 pf=1`); the leaf
checks only the pick, so a threshold change that moves a shape to another
instance of the same kernel still passes. Under
`hipdnn-kernel-ut.exe` the diagnostic always reaches the leaf, so a case that
names a kernel and logs no pick fails. Run on its own against the DLL, the
leaf cannot see the diagnostic; the pick is then not checked and the row's
`config` reads `unlogged`.

## Shape coverage (3 tiers)

Every tier runs all categorical cases of each selected shape: bias on and off,
plus misaligned tensors and a run without a workspace for the 3x3 window
shapes. `COVERAGE` only thins the
shape list: tier1 covers one shape per launch configuration of the 3x3 window
kernel on a 40-CU gfx1151 (the 8x8 tile with two images, with one image, and
stacked down a 20-row map, and the 8x24, 16x8, 16x16, 8x32 and 8x40 tiles; with
prefetch, the 8x8 tile with two images and a short last split-K slice and with
one image, the 8x24 and 16x8 tiles, the 16x16 tile with two fragment rows per
wave, split, and 128-row 8x24, 8x32 and 16x16 blocks), the stride-2 8x8 tile
with one and two images, each with and without prefetch, a ragged and an
odd-batch stride-2 map, one split-K grid of a single block at each stride and
one gate reject; tier2 adds a
single image down a 24-row map, a short map, an odd batch with a ragged
output-channel block, one whole 16x16 tile, a 16x16 tile with a ragged channel
block, the width, input-channel, output-channel and group rejects at each
stride, and the stride-2 odd-height and no-padding rejects; tier3 (default) adds model layers (SD1.5 UNet 8x8,
sd-turbo 8x8 and 32x32, SD at 768 48x48, yolov5lu 40x40 and 80x80, SD1.5's three
stride-2 downsampling layers). A successful run prints one `PASS relL2=...` line
per case, a `PASS path ... ran` line for each of `window3x3`,
`window3x3+splitk`, `window3x3s2` and `window3x3s2+splitk`, and ends with
`ALL PASS`.

## `MODE` and `out/results.csv`

This kernel has no autotune table and no tuner: `MODE` is accepted for
consistency with other leaves and only fills the `mode` column.

Each case appends one row to `out/results.csv` (see `unit_test/README.md`),
`shape` like `N2_Ci128_Co128_H8_W8_k3_s1_p1_g1` with `_nobias`,
`_misaligned` and `_nows` when set, and `config` like `fixed:window3x3` (the kernel the
fixed dispatch picked, read back from its diagnostic). A case that passes is
timed after its check with the shared timer (`common/hip_adaptive_timing.h`)
on rotated copies of its inputs, and its row carries that `time_ms`; `TIMING`
selects the timer preset. A case below 2^26 multiply-adds is checked but not
timed (`time_ms` 0): a call takes only a few microseconds, too short for the
event timer on some HIP runtimes. The timed launches log their picks too;
under `hipdnn-kernel-ut.exe` that lands in the leaf's stderr log, which the
controller deletes when the leaf passes.

`OFFLOAD` defaults to `--offload-arch=gfx11-generic` (gfx115x); pass
`--offload-arch=gfx1170` or `gfx1171` for those chips.
