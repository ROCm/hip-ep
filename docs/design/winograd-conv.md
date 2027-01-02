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
gfx12 family only. gfx1151 and the gfx120x family (gfx1200 and gfx1201) run
Winograd by default, each with its own parameter set. gfx117x, which has the
gfx12 WMMA format, takes the `layout-only` set: the gfx120x rules measured
slower there than the channels-last layout alone, so Winograd is opt-in
(`HIPDNN_EP_WINOGRAD=1`, with the values of the set `none`) until a gfx117x
fit exists. The other gfx12 parts (gfx125x) run it only with
`HIPDNN_EP_WINOGRAD=1`, and that path is untested. The gfx120x set was fitted
on gfx1201 and validated by hand on gfx1200 and gfx1201. CI runs the kernel
unit test on gfx1151 only; on gfx1170, gfx1200 and gfx1201 it is run by hand.
`HIPDNN_EP_WINOGRAD=0` turns it off.

Both passes use `WinogradRewrite` to check kernel and buffer requirements
and match activation and residual tails. Each pass decides which inputs and
layouts to accept, applies its own profitability gate and rewrites the graph.

## Default flow

Without rocMLIR, only an explicit `HIPDNN_EP_WINOGRAD=1` enables
`hip-default-winograd-conv`. The default flow has no device query: only
enable it on a GPU with compiled Winograd kernels, or the first Winograd
launch fails. The pass runs after batch-norm folding and before
constant externalization, configures each new op and its input guard there,
and shares the guard pass, lowering and kernels below. Resize is a separate
producer. This path uses NCHW, not layout promotion, view reads or odd-class.
The default gate does not model the cost of materializing a packed, guarded
input from a transpose, reshape or slice, so it leaves these inputs alone.
Slice-only consumers do not disqualify a conv: this flow does not merge
sibling convolutions.

`HIPDNN_EP_WINOGRAD_GATE=default` (also when unset) keeps direct convolution
when `min(C, K) >= 1024 && BatchTiles < 128`, where
`BatchTiles = N * ceil(H / 2) * ceil(W / 2)`. Only this base rule was
[fitted on gfx1151](https://github.com/ROCm/hip-ep/commit/59fa45ac4911a99ce7c6d0bf4ac753d725811e38)
with the transformed filter stored in blocks of 16 K by 16 C.

The current kernel uses a linear store. Separate measurements with this
kernel favored direct convolution for `N = 2`, `C = 2560`, `K = 1280` at
`16x16` and `32x32`. The gate excludes exactly those two additional shapes;
the same sizes with `C = 1920` still use Winograd. The measurements do not
isolate the effect of the filter layout.

The gate still admits VAE convolutions with `N = 1`, `C = K = 512` at
`256x256` and `512x512`, where Winograd with the linear store ran slower
than direct convolution. When refitting the gate with the blocked store,
retest both shapes and use direct convolution where Winograd remains slower.

`none` skips profitability only.
Other values, including `rocmlir`, fail compilation before the default
pipeline is built. The standalone pass also rejects invalid gates.
The fit requests eight waves at `N * C * K >= 1500000`, four otherwise,
subject to residual instance availability. `HIPDNN_EP_WINOGRAD_VERBOSE=1`
logs distinct configurations per function. The target includes the gate
and fit even with `none`, since the instance choice still depends on the fit.

The original fp16 3x3 filter stays in memory. On each Winograd op's first
execution, the runtime allocates an additional linear `[4, 3, K, C]` fp16
buffer for the partial filter transform: `24 * K * C + 16` bytes including
the trailing guard (see [Guard bytes](#guard-bytes)). It reuses the buffer
across steps and inferences to avoid recomputing the transform and frees it
when the runtime state is destroyed. The measured increase in dedicated GPU
memory depends on the shapes, which ops run Winograd and allocator reuse,
so it need not match the sum of the buffer sizes.

### Plan for enabling Winograd by default

Winograd is still opt-in in the default flow.
[Issue #2585](https://github.com/ROCm/hip-ep/issues/2585) tracks the
proposed steps to enable it by default:

1. Check GPU support at compile time. Keep regular convolution if the GPU
   is unknown or lacks compiled Winograd kernels.
2. After the blocked filter store lands, refit the gate. Tabulate latency
   and GPU memory per shape against regular convolution. Exclude shapes
   where Winograd is slower and drop each 2560-to-1280 exception that no
   longer shows a regression.
3. Keep only one copy of each filter in GPU memory unless another op needs
   the original.
4. On the final configuration, compare SD1.5 and SDXL latency, GPU memory,
   PSNR and CLIP across multiple seeds. Check other fp16 3x3 workloads,
   including FLUX.2 and vision models, for latency, memory or accuracy
   regressions.
5. Enable Winograd by default only on GPUs that pass the numeric suite and
   performance checks, starting with gfx1151. Other GPUs with compiled
   kernels stay opt-in until validated.

## rocMLIR pipeline

1. `hip-winograd-conv` (first in the rocMLIR fusion passes) rewrites an
   eligible `hip.conv`, with the activation and residual tail that alone
   consume it, into `hip.winograd_conv`.
2. After the fusion passes, `assignWinogradConfigs`
   (`lib/Compiler/WinogradKernel.cpp`) walks the `hip.winograd_conv` ops
   and calls `configureWinogradOp` to set each op's configuration
   (`waves`, `fold_at_end`, `full_transform`), `shape_class` and
   `input_guard_bytes` (16).
3. After bufferization, `hip-winograd-guard-inputs` makes sure each conv's
   input lives in a runtime memory pool (see "Guard bytes").
4. `hip.winograd_conv` lowers to one call, `wrap_winograd_conv`, with the
   shape, the configuration, the epilogue and a nullable residual. On its
   first call the runtime rewrites the constant filter into the kernel's store
   (C innermost: `T = G g` as `[4, 3, K, C]`, or the raw `g` as `[3, 3, K, C]`;
   scaled, see "Value range"),
   kept in the op state. Each call then launches the instance through
   `hip_winograd_f23_conv_f16`. Nothing is built or timed at compile time.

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
  for both configurations and any C for `4,1,0`;
- odd class: the shape class without the even H and W (a bias, K a multiple
  of 8, an odd H or W; the kernel's `ODD` parameter), in the same C variants.
  The tiles of the last row or column are partial: their loads outside the
  input return 0 as in the general kernel, and their stores outside the output
  go to the buffer descriptor's out-of-range offset, which drops them, so the
  writeback has no branch per lane. It exists for the channels-last layout
  (below); with that layout on, a conv with a channels-first input and output
  runs it too (`odd_class` on the op) when the arch's parameter set lists the
  form, else the general instance.

The shape-class, residual and odd-class kinds each have four layouts: the
input channels-first or channels-last (`input_nhwc`, C a multiple of 8, one
128-bit load per tile position and 8 channels) and the output channels-first
or channels-last (`output_nhwc`, one 128-bit store per pixel and 8 K rows).
A residual is always stored like the output: with `output_nhwc` the kernel
regroups the fp32 accumulator to contiguous K rows first and reads the
residual's 8 values of the pixel with one load at the store's offset. Every
layout computes each output value from the operands of the channels-first
instance (bit-identical). The odd-class instances form the scaled input
transform as the general kernel does (the inputs scaled first), in every
layout, so each is bit-identical to the general instance it replaces also
where a scaled input is subnormal; the shape-class and residual instances keep
the form of the shape class.

That is 47 instances (`winograd_conv_nw4.hip`, `winograd_conv_nw8.hip`). The template also supports the raw filter store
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

The filter store has the same kind of overrun: it is read 8 channels per b128
load, so when C is not a multiple of 8 the last loads run past its end. The
kernel widens the filter descriptor by `HIP_WINOGRAD_FILTER_SLACK_BYTES` (16),
and the store ends with that many bytes, which the filter transform zeroes.
Both passes check that the linear T store, including the slack, fits in
the signed 32-bit byte range (`24 * K * C + 16` bytes).

## Eligibility, gate and rule

A conv qualifies when it is fp16, NCHW, rank 4 with static, nonempty shapes, a 3x3 filter
that is a model constant, stride 1, dilation 1, padding 1 on every side and
group 1, in the function's entry block, with 32-bit addressable input, output
and filter store. It stays on rocMLIR when its input is an upsample,
transpose, reshape or slice (which the rocMLIR conv reads as a view), or when
every reader of its result is a `tensor.extract_slice` (a sibling group merged
by `hip-rocmlir-merge-sibling-anchors`, whose slices rocMLIR reads in place).

### Reading a view in place

With `view-read` (the kinds `d2s` and `up2` are on with the channels-last
layout on an arch whose parameter set lists them,
[rocmlir-channels-last.md](rocmlir-channels-last.md); `linear` is a pass
option only), a conv in the shape class whose input is a 2x view
of a tensor S does not stay on rocMLIR: it becomes a `hip.winograd_conv` with
`input_view` whose `input` is S, and the kernel reads S at the positions the
view names. The view is never stored. Two views are taken, directly in front
of the conv or behind one LeakyRelu (which then runs on S, since it commutes
with a view that only moves elements; the view reads are rewritten first, so
that LeakyRelu becomes the activation of the conv that produces S):

- `up2`: the nearest 2x upsample that reads `S[y / 2, x / 2]`. A tile covers 3
  rows and 3 columns of S: three 64-bit row loads per channel instead of four.
- `d2s`: the DepthToSpace with blocksize 2 in DCR mode, as the importer writes
  it (`expand_shape`, `hip.transpose` `[0, 3, 4, 1, 5, 2]`, `collapse_shape`),
  `X[c, y, x] = S[((y & 1) * 2 + (x & 1)) * C + c, y / 2, x / 2]`. It is taken
  only when S will be stored channels-last, `[N, H / 2, W / 2, 4 C]`
  (`sourceStoresChannelsLast`: S is the single-reader result of a conv, C a
  multiple of 8; `hip-rocmlir-channels-last` then sets `input_nhwc`,
  winograd-view-load). In that order the C channels of one position of the
  conv input are contiguous in S, so the 8 channels of a tile position are
  one 128-bit load: 16 loads per 8-channel chunk, against 32 on a stored
  input. From a packed S the same read needs 64 loads per chunk (two planes
  per row and channel) and is slower than a conv on the stored view; that
  instance exists only as the fallback for a source the layout pass did not
  take channels-last after all.

The input transform sees the operands of the stored view, so the result is
bit-identical to the conv on the stored view. The view instances are
shape-class kernels with a channels-first output and no residual
(`hip_winograd_f23_conv_view_kernel`; flag bits 3 and 4 of `shape_class` in
the runtime call, with bit 2 for the channels-last DepthToSpace source).
`linear` makes a resize that is not a repeat view (a linear one) count as a
producer instead of a view, since it stores its result anyway; it is not part
of the layout switch. The gate below still decides on the conv's own shape.

The gate (`isProfitable` in `lib/RocMlir/Transforms/WinogradConv.cpp`)
decides whether Winograd beats the tuned rocMLIR conv. It evaluates the
clause lists of the arch's parameter set (`ConvLayoutParams.cpp`, named by
the pass option `layout-params`): without the channels-last layout a
channel/spatial-size heuristic for NCHW fp16, minus the band of both channel
counts at least 511 with a spatial side of at most 32; with the layout on
(pass option `channels-last-gate`) the set's lists for that layout
([rocmlir-channels-last.md](rocmlir-channels-last.md)).
`WinogradGateUnit` checks the lists. There is no accuracy gate: on real inputs
Winograd moves model outputs by about as much as any other exact fp16 conv
path.

The rule (`selectWinogradConfig` in
`include/hip/Dialect/Hip/Transforms/WinogradConfig.h`) then
picks the instance of each admitted conv by shape alone: `4,1,0` by default,
`8,1,0` when N * C * K reaches the parameter set's `eightWaveWork` (1.5M).
`WinogradRuleUnit`
(`test/unit/test_winograd_rule.cpp`) pins its picks.

A layout or view form never changes that pick. The channels-last store and
load and the view reads exist only as shape-class instances (`4,1,0` for any
C, `8,1,0` for C a multiple of 16), and the general `8,1,0` instance scales
the inputs first while the shape class fuses the scale, so the two round
differently where a scaled input is subnormal. A conv therefore takes
`output_nhwc`, `input_nhwc` or `input_view` only when a shape-class instance
exists for its own configuration (`winogradFormKeepsInstance` in
`ConvLayoutParams.h`, asked where the form is decided: `hip-winograd-conv` for
a view read, `hip-rocmlir-channels-last` for the store and the load). Today
the one conv it refuses has 8-wave work and C not a multiple of 16: it stays
channels-first on the general instance, and so do the tensors it reads and
writes. So the two layouts of a model run every conv on the same instance and
give the same bits. A residual conv runs a residual instance in either layout
(the `4,1,0` fallback above), so it is not refused.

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

## rocMLIR environment

| Variable | Effect |
|---|---|
| `HIPDNN_EP_WINOGRAD` | unset: on where the arch's parameter set says so (gfx1151, gfx1200, gfx1201); empty or `0`: off; otherwise on wherever the kernels exist (gfx1170-gfx1172 and the other gfx12 parts: opt-in) |
| `HIPDNN_EP_ROCMLIR_CHANNELS_LAST` | the channels-last layout, which adds the channels-last forms, the view reads and the odd class of the Winograd kernel and its gate lists ([rocmlir-channels-last.md](rocmlir-channels-last.md)); `0` keeps the channels-first gate and the general instances |

On an arch without a fitted parameter set (gfx117x and gfx125x today) Winograd is
opt-in and runs the general channels-first instances with the channels-first
gate, also when the layout is turned on by hand: no other form is used on an
arch before its numeric suites passed there. No variable overrides the gate
for a shape; the pass options (`layout-params`, `channels-last-gate`,
`view-read`) do that in LIT.

Winograd changes which convolutions run as rocMLIR kernels, so the artifact
target gets a `+winograd` suffix.

## Tests

No switch forces an instance; the tests reach each one through the shape.

- Numeric (`test/numeric/tests/test_conv_winograd.py`): N * C * K below 1.5M
  runs `4,1,0`, at or above it `8,1,0`. A shape in the class (bias, even H and
  W, K a multiple of 8) runs the shape-class instance, with the C16 flag when
  C is a multiple of 16; any other shape runs the general one. A residual tail
  runs the residual instance. One shape with more than 65535 tile groups
  continues the launch grid in z. Each case asserts the configuration in the
  compiled IR.
  On the rocMLIR path, the module runs unless `HIPDNN_EP_WINOGRAD` is
  explicitly off. On the default path, it requires Winograd to be explicitly
  enabled (e.g. `HIPDNN_EP_WINOGRAD=1`) and also tests a materialized Resize
  input and convolutions feeding Split or Slice. A case that needs a Winograd
  conv skips when the compiled IR has
  none (a GPU without the kernels), and fails instead when the variable is
  set on or `ROCK_ARCH` names gfx1151.
- LIT: `--hip-winograd-conv=fuse-residual=false` leaves the residual tail as
  separate ops (`test/lit/Transforms/test_winograd_residual.mlir`); the
  lowering test writes the configuration and `shape_class` on the op
  (`test/lit/Conversion/hip-to-llvm/test_winograd_conv.mlir`).

## Not covered

- fp32 Winograd.
- Pointwise tails other than the residual form above (a broadcast add, a
  second residual level, a tail of a conv outside the class): they stay
  separate ops after the `hip.winograd_conv`.
- An activation on the conv input (prologue).
