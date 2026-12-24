<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Winograd F(2x2, 3x3) fp16 convolution

With `HIPDNN_EP_ROCMLIR=1`, eligible fp16 3x3 convolutions can run as one fused
Winograd F(2x2, 3x3) kernel instead of a rocMLIR conv kernel. The kernel,
`winograd_conv_f23_wmma` in `lib/Runtime/Kernels/hip/winograd/winograd_f23_wmma.h`
(derived from AMD MIGraphX's Winograd kernel, MIT), is compiled ahead of time.
It needs WMMA, so it exists for gfx1151, gfx117x (gfx1170-gfx1172) and the
gfx12 family only. gfx1151 runs Winograd by default; gfx117x, which has the
gfx12 WMMA format, and the gfx12 family only with `HIPDNN_EP_WINOGRAD=1`. CI
runs the kernel unit test on gfx1151 only; on gfx1170, gfx1200 and gfx1201 it
is run by hand. `HIPDNN_EP_WINOGRAD=0` turns it off.

The default (non-rocMLIR) flow runs the same kernel when `HIPDNN_EP_WINOGRAD=1`
is set; there it is opt-in (see "Default flow").

## Pipeline

1. `hip-winograd-conv` (first in the rocMLIR fusion passes) rewrites an
   eligible `hip.conv`, with the activation and residual tail that alone
   consume it, into `hip.winograd_conv`.
2. After the fusion passes, `assignWinogradConfigs`
   (`lib/Dialect/Hip/Transforms/WinogradKernel.cpp`) records each op's configuration
   (`waves`, `fold_at_end`, `full_transform`), `shape_class` and
   `input_guard_bytes` (16).
3. After bufferization, `hip-winograd-guard-inputs` makes sure each conv's
   input lives in a runtime memory pool (see "Guard bytes").
4. `hip.winograd_conv` lowers to one call, `wrap_winograd_conv`, with the
   shape, the configuration, the epilogue and a nullable residual. On its
   first call the runtime rewrites the constant filter into the kernel's store
   (`T = G g`, 4 x 3 per (k, c), or the raw `g`, 3 x 3; scaled, see "Value
   range"), blocked by 16 K x 16 C as `[Kp/16, Cp/16, rows * 3, 16 k, 16 c]`
   with K and C rounded up to 16 and the padding zero, so that a work group's
   step over one channel block reads one contiguous run,
   kept in the op state. Each call then launches the instance through
   `hip_winograd_f23_conv_f16`. Nothing is built or timed at compile time.

## Default flow

Steps 3 and 4 (the input guard, the lowering, the runtime call and the
kernels) are shared by both flows; only the rewrite differs. With
`HIPDNN_EP_WINOGRAD=1`, the default flow adds `hip-winograd-conv` to the
ONNX-to-HIP tail, after `hip-fold-batchnorm` (which rewrites conv filters) and
before `hip-externalize-constants` (the pass takes only a `hip.constant`
filter), with two options the rocMLIR flow leaves off:

- `resize-input`: a conv that reads a `hip.resize` is rewritten too. The
  default flow runs the resize as its own kernel either way, so the reason to
  keep such a conv on rocMLIR (which reads the upsample as a view) does not
  apply. A transpose, reshape or slice input still keeps the conv.
- `assign-configs`: the pass assigns each new op's configuration
  (`assignWinogradConfigs`) itself, since no later step of this flow does.

The default flow has no compile-time device query, so Winograd is opt-in
there: `HIPDNN_EP_WINOGRAD` unset or off leaves every conv on the default
conv kernels. Set it only on gfx1151; on a GPU without the instances the
first Winograd launch fails. The flag and the gate are recorded in the
artifact target (`hip+winograd=<gate>`), so a cached artifact built with
another setting is refused rather than reused.

`HIPDNN_EP_WINOGRAD_GATE` picks the gate:

- `default` (the default): `isProfitableDefaultFlow` keeps a convolution on
  `hip.conv` when both channel counts are at least 1024 and it has fewer than
  128 output tiles (N x ceil(H/2) x ceil(W/2)). It admits the other eligible
  convolutions.
- `rocmlir`: `isProfitable`, measured against the tuned rocMLIR conv. On the
  default flow it keeps most of the convs where Winograd would win.
- `none`: every eligible conv, to time the kernel against the default
  kernels.

## Ahead-of-time instances

The instances are compiled into `custom_kernels_<arch>` with N, C, H, W and K
as kernel arguments; the packed NCHW strides are rebuilt from them in the
kernel, so the innermost stride stays the constant 1. The bias, the activation
and its slope are arguments too. Each instance has a fixed work-group size
(which the register allocation depends on). The instances are grouped by waves
per group into `winograd_conv_nw<waves>.hip`, each with one table of
(fold_at_end, full_transform, kind, launch) entries; the entry point looks the
configuration up in those tables.

The kernels have one output block and no channel split. The compiled
configurations (waves, fold_at_end, full_transform) are `4,1,0` and `8,1,0`,
each in three kinds:

- general: any shape, any bias and activation;
- shape class: a bias, an even H and W and K a multiple of 8 (the last K block
  may be half). The kernel's `FULL_TILES` parameter drops the output bounds
  tests and the epilogue is branch-free, `max(s + b, (s + b) * alpha)` with
  alpha 1 without an activation (exact: `max(s, s)` is `s`) and 0 for ReLU. A
  conv without a bias keeps the general instance, since a zero bias would turn
  -0 into +0. The output is bit-identical to the general instance. With the
  `C16` parameter (C a multiple of 16) the channel test of the input load is
  dropped too; `4,1,0` also has a variant for any other C, `8,1,0` only the
  `C16` one (another C runs its general instance);
- residual: the shape-class kernel with the residual epilogue (below), `C16`
  for both configurations and any C for `4,1,0`.

That is 8 kernels. The template also supports the raw filter store
(`full_transform`, `G g` applied while loading); it is not instantiated
because it lost on every timed gfx1151 shape, and can be instantiated again if
gfx12 measurements show it winning.

The grid is (K blocks, tile groups); tile groups past 65535 continue in z
(`t_block = y + grid_y * z`), and the work groups the z rounding adds return.

The kernel has two WMMA operand formats, selected by the WMMA generation of
the device target and not by its gfx11/gfx12 name: the gfx11 format (vec16
fragments, `v_permlanex16_b32`) on gfx1151, the gfx12 one on gfx1170-gfx1172
(gfx11 parts with gfx12 WMMA) and gfx12. The build passes
`HIP_WINOGRAD_DEVICE_GFX11` for the same choice, and the kernel header fails
the build if the two disagree. The gfx1151 and gfx11-generic slices link the
instances compiled for gfx1151 alone (a gfx11-generic compile spills; the
other gfx115x parts have no instances). The gfx117x and gfx12 slices
(including gfx11-7-generic and gfx12-generic) build the instances for their
own arch. Slices without Winograd code (`HIP_WINOGRAD_NO_INSTANCES`) do not compile the instances; the
entry point returns -2 there.

The epilogue gets the fp32 accumulator: it adds the bias converted to fp32,
applies ReLU or LeakyRelu with the fp32 alpha (`max(s, s * alpha)`) and rounds
to half once, as ONNX and the CPU EP do. `max(s, s * alpha)` is LeakyRelu only
for alpha <= 1, so the pass leaves a steeper LeakyRelu as its own op and the
op verifier rejects it.

## Residual epilogue

`hip-winograd-conv` also takes the residual tail of a conv into the op:

```
conv -> [LeakyRelu | ReLU] -> [Mul(x, splat constant)] -> Add(x, r) -> [LeakyRelu | ReLU]
```

when the conv is in the residual class (`WinogradConvOp::isResidualClass`: a
bias, an even H and W, K a multiple of 8, any C), `r` has the result's type
(no broadcast) and is not a view the rocMLIR kernel would read in place, and
every value in the chain has one reader. `r` becomes the op's `residual`, the
constant its `post_scale` and the last activation its `post_activation` /
`post_alpha`. The epilogue is branch-free:

```
t = s + b;  t = max(t, t * alpha1);  t = t * scale + r;  t = max(t, t * alpha2);  y = half(t)
```

in fp32 on the accumulator and rounded once, so the fused result differs from
the unfused ops by at most the rounding of the conv output. Even W and a
4-byte aligned residual (checked by the runtime) let each output pair's
residual load as one 32-bit word.

A fused op never runs an instance without the residual: a configuration
without a residual instance for its C is replaced by `4,1,0` (by the compiler,
and again by the runtime). The residual needs no guard bytes; a contiguous view
of it (a packed concat slot) is passed as pointer + offset without a copy. The
output never shares the residual's buffer.

## Guard bytes

The kernel loads each input row of a 2x2 output tile with one 4-wide vector
load that starts at column -1, and relies on the buffer range check to read
zeros for the padding. Two of those loads cross an end of the input tensor:
row 0 of image 0, channel 0, starts 2 bytes before it, and the last row of the
last image and channel ends up to 4 bytes after it. The range check applies to
a whole load, so without a guard those tiles would lose their in-range columns.

`HIP_WINOGRAD_INPUT_GUARD_BYTES` = 16 (`hip_custom_kernels.h`) widens the input
buffer descriptor by that much on each side and shifts every input offset by
the same amount, so those loads stay in range and the kernel's column masks
zero the padding. Load addresses, and so their alignment, do not depend on it;
it must be at least 4. The compiler and the pool slack use
`hipdnn::abi::kWinogradInputGuardBytes` (`include/hip/artifact_abi.h`), which
the runtime static_asserts equal to it. That memory must be mapped:

- The runtime allocates every memory pool with 256 bytes of slack before and
  after it (`kPoolGuard` in `lib/Runtime/hipdnn_ep_runtime_state.cpp`). A read
  that lands in a neighbouring pooled buffer is harmless: the kernel masks
  those columns.
- `hip-winograd-guard-inputs` (after `hip-promote-strided-operands`, before
  `hip-pool-allocs`) copies an input that is not backed by an entry-block
  `memref.alloc` (graph inputs and outputs, loop-body arguments, globals, host
  scratch) into a fresh alloc, which pooling turns into a pool view. Convs
  that read the same input share one copy unless an op between them may write
  that buffer.
- `hip-winograd-conv` only rewrites convs in the function's entry block,
  since pooling only covers that block.
- The HIP-to-LLVM lowering fails the compile when a conv with
  `input_guard_bytes > 0` has an input that is not a view of `hip.get_pool`.

The filter store needs no guard: it is read 8 channels per b128 load, and its
channel padding to a multiple of 16 (zero, which the filter transform writes)
keeps every load inside it.

## Eligibility, gate and rule

A conv qualifies when it is fp16, NCHW, rank 4 with static shapes, a 3x3 filter
that is a model constant, stride 1, dilation 1, padding 1 on every side and
group 1, in the function's entry block, with 32-bit addressable input, output
and filter store. It stays on rocMLIR when its input is an upsample,
transpose, reshape or slice (which the rocMLIR conv reads as a view), or when
every reader of its result is a `tensor.extract_slice` (a sibling group merged
by `hip-merge-sibling-matmuls`, whose slices rocMLIR reads in place).

The gate (`isProfitable` in `lib/Dialect/Hip/Transforms/WinogradConv.cpp`)
decides whether Winograd beats the tuned rocMLIR conv: a channel/spatial-size
heuristic for NCHW fp16, minus the band of both channel counts at least 511
with a spatial side of at most 32. There is no accuracy gate: on real inputs
Winograd moves model outputs by about as much as any other exact fp16 conv
path.

The rule (`pickWinogradInstance` in
`lib/Dialect/Hip/Transforms/WinogradKernel.cpp`) then
picks the instance of each admitted conv by shape alone: `4,1,0` by default,
`8,1,0` when N * C * K is 1.5M or more and the conv has at least 128 output
tiles (N * ceil(H / 2) * ceil(W / 2)), enough for every wave of an eight-wave
work group. With fewer tiles, as for a large C and K at 8x8, half or more of
the eight waves would only help stage the filter, and `4,1,0` runs up to
twice as fast. `WinogradRuleUnit`
(`test/unit/test_winograd_rule.cpp`) pins its picks.

## Value range

The products run on fp16 WMMA operands, so both transforms are computed in
fp16; only the accumulation and the epilogue are fp32. A transformed input
value is a sum or difference of up to four inputs, and a transformed filter
value is up to 2.25 times a weight (with partial sums up to 4.5 times), so
the plain transforms would round to infinity for large finite inputs
(`|x| > 16376`) or weights (`|w| > 14556`) whose direct conv is finite.

The kernel therefore works on scaled operands:

- Input: each loaded value is multiplied by 1/4 before the transform, so a
  transformed value is at most the largest input in magnitude.
- Filter: the store holds the row-transformed filter times 1/4
  (`HIP_WINOGRAD_FILTER_SCALE`), computed in fp32 and rounded once, with its
  middle column halved again; the kernel's column transform adds that column
  to `0.5 * (T0 + T2)`. No stored value and no partial sum exceeds the largest
  weight in magnitude.
- Output: the output transform multiplies the fp32 accumulators by 16.

The scalings are by powers of two, so they are exact: the result is the one
of the unscaled transforms, and it is finite wherever the fp32 sum of the
fp16 products is. The exception is a scaled value below the smallest normal
fp16 number (an input or a weight below `2^-12`, about `2.4e-4`): it is held
as a subnormal, with an absolute error of at most `2^-25` (`3e-8`), which is
below the rounding error of every fp16 value of `2^-13` or more.

A non-finite input or weight gives non-finite results as in any conv, but not
at the same positions as the direct conv: the transforms mix the 4x4 input
tile, so all four outputs of the tile can be NaN where the direct conv gives
an infinity or, for an output whose 3x3 window does not contain the value, a
finite number.

The epilogue follows ONNX on non-finite accumulators: a NaN stays NaN, ReLU
of `+inf` is `+inf` and ReLU of `-inf` is 0.

## Environment

| Variable | Effect |
|---|---|
| `HIPDNN_EP_WINOGRAD` | rocMLIR flow: unset: on for gfx1151; `0`: off; otherwise on wherever the kernels exist (gfx117x and gfx12: opt-in). Default flow: on only when set and on (measured on gfx1151; gfx117x and gfx12 untested) |
| `HIPDNN_EP_WINOGRAD_GATE` | Default flow: the gate, `default` (default), `rocmlir` or `none` |
| `HIPDNN_EP_WINOGRAD_VERBOSE` | Default flow: print one `[winograd] config` line per distinct conv to stderr |

Winograd changes which convolutions run as rocMLIR kernels, so the artifact
target gets a `+winograd` suffix.

## Tests

No switch forces an instance; the tests reach each one through the shape.

- Numeric (`test/numeric/tests/test_conv_winograd.py`): N * C * K below 1.5M
  runs `4,1,0`, at or above it (with at least 128 tiles) `8,1,0`. A shape in the class (bias, even H and
  W, K a multiple of 8) runs the shape-class instance, with the C16 flag when
  C is a multiple of 16; any other shape runs the general one. A residual tail
  runs the residual instance. One shape with more than 65535 tile groups
  continues the launch grid in z. Each case asserts the configuration in the
  compiled IR.
  The module runs with `HIPDNN_EP_ROCMLIR=1` unless `HIPDNN_EP_WINOGRAD` is
  off, and on the default flow with `HIPDNN_EP_WINOGRAD=1`; a case that needs a
  Winograd conv skips when the compiled IR has none (a GPU without the
  kernels), and fails instead when the variable is set on or `ROCK_ARCH`
  names gfx1151.
- LIT: `test/lit/Transforms/test_winograd_default_flow.mlir` checks the
  default flow's options and gates, the large-map exclusion and the four-wave
  pick for a large C and K over few tiles.
  `--hip-winograd-conv=fuse-residual=false` leaves the residual tail as
  separate ops (`test/lit/Transforms/test_winograd_residual.mlir`); the
  lowering test writes the configuration and `shape_class` on the op
  (`test/lit/Conversion/hip-to-llvm/test_winograd_conv.mlir`).

## Not covered

- fp32 Winograd.
- Pointwise tails other than the residual form above (a broadcast add, a
  second residual level, a tail of a conv outside the class): they stay
  separate ops after the `hip.winograd_conv`.
- An activation on the conv input (prologue).
- Default flow: a device query that would let it turn Winograd on for gfx1151
  by default. Its gate is fitted to SD-family shapes only.
