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

## Pipeline

1. `hip-winograd-conv` (first in the rocMLIR fusion passes) rewrites an
   eligible `hip.conv`, with the activation and residual tail that alone
   consume it, into `hip.winograd_conv`.
2. After the fusion passes, `assignWinogradConfigs`
   (`lib/Compiler/WinogradKernel.cpp`) records each op's configuration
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

## Eligibility, gate and rule

A conv qualifies when it is fp16, NCHW, rank 4 with static shapes, a 3x3 filter
that is a model constant, stride 1, dilation 1, padding 1 on every side and
group 1, in the function's entry block, with 32-bit addressable input, output
and filter store. It stays on rocMLIR when its input is an upsample,
transpose, reshape or slice (which the rocMLIR conv reads as a view), or when
every reader of its result is a `tensor.extract_slice` (a sibling group merged
by `hip-rocmlir-merge-sibling-anchors`, whose slices rocMLIR reads in place).

One form of slice is the exception for fp16: a channel slice of a batch-1
tensor. Stored channels-first it is one contiguous run, which
`hip-promote-strided-operands` lets the kernel read in place, so nothing is
copied. A conv that reads such a slice goes to the gate like any other conv. So
does a merged conv when all its slices have this form, one of them feeds a
Winograd conv, and the kernel takes every pointwise op in front of them. Without
a Winograd reader all readers slice the merged tensor inside their kernels, and
the group stays in that (channels-last) chain. fp32 convs keep the rule without
the exception: it was not measured for them.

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

The rule (`pickWinogradInstance` in `lib/Compiler/WinogradKernel.cpp`) then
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

## Environment

| Variable | Effect |
|---|---|
| `HIPDNN_EP_WINOGRAD` | one switch for fp16 and fp32 convs. Unset: on where the arch's parameter set says so (gfx1151, gfx1200 and gfx1201, for fp16 and fp32); empty or `0`: off; otherwise on wherever the kernels exist (fp16 also on gfx1170-gfx1172 and the other gfx12 parts, fp32 on gfx1150-gfx1153, gfx1170-gfx1172, gfx1200 and gfx1201) |
| `HIPDNN_EP_ROCMLIR_CHANNELS_LAST` | the channels-last layout, which adds the channels-last forms, the view reads and the odd class of the Winograd kernel and its gate lists ([rocmlir-channels-last.md](rocmlir-channels-last.md)); `0` keeps the channels-first gate and the general instances |

On an arch without a fitted parameter set (gfx117x and gfx125x today) Winograd is
opt-in and runs the general channels-first instances with the channels-first
gate, also when the layout is turned on by hand: no other form is used on an
arch before its numeric suites passed there. No variable overrides the gate
for a shape; the pass options (`layout-params`, `channels-last-gate`,
`view-read`) do that in LIT.

There is no switch for one type alone: `HIPDNN_EP_WINOGRAD=0` turns off fp16 and
fp32 together. The offline compiler (`hip-rocmlir-compiler`) selects no Winograd
kernel of either type.

Winograd changes which convolutions run as rocMLIR kernels, so the artifact
target gets a `+winograd` suffix, and `+wf32=<fit>` after it when fp32 is on.
So an artifact from an EP version with fp32 off by default is refused and has to
be compiled again.

## fp32 kernel

`hip_winograd_f23_weight_transform_f32` and `hip_winograd_f23_conv_f32`
(`hip/winograd/winograd_conv_f32*.hip`) are the same F(2x2, 3x3) for fp32
input, filter and output. They have no WMMA: the products are fp32
multiply-adds. So the kernel exists for gfx1150-gfx1153, gfx1170-gfx1172, gfx1200
and gfx1201, also where the fp16 kernels do not (gfx1150, gfx1152, gfx1153: there
`HIPDNN_EP_WINOGRAD=1` turns on fp32 alone, and the artifact target gets
`+wf32=<fit>` without `+winograd`). It is on by default on gfx1151, gfx1200 and
gfx1201, where whole models were measured, and opt-in on the others. gfx1152 and
gfx1170 have gates of their own. On gfx1150, gfx1153, gfx1171 and gfx1172 the
gate is provisional, the list of gfx1151; nothing was measured there, and the
list admits four shapes that lose on gfx1152 (1.05 to 1.30, large images with
many channels). All gfx115x but gfx1151 and all gfx117x have 1024 VGPRs per
SIMD, so a WGP runs two groups of the kernel at a time, not three. Each slice has
the kernel once, compiled for the target of the slice: with the release slices a gfx1151 runs the
gfx11-generic code, which is not slower there than code compiled for gfx1151 (a
build with a gfx1151 slice has the latter).
Eight waves share one block of K rows and output tiles, and each
wave owns two of the 16 transformed positions. The transformed filter and input
are staged in LDS. The kernel has the same bias, activation and residual tail,
and reads nothing outside the input, so it needs no guard bytes.

- It takes N = 1, C a multiple of 8, and even H and W with W >= 4; the launcher
  returns -3 for other shapes. H * W is below `2^27`, because the kernel
  addresses 8 planes of the input with 32-bit byte offsets, C and K are at most
  `2^20`, and one launch has fewer than `2^32` work items; beyond that the
  launcher returns -3 too.
- The transforms are not scaled, unlike the fp16 ones (see "Value range"): a
  transformed input is up to 4 times the largest input and a transformed weight
  up to 2.25 times the largest weight. So inputs must be below `2^126` (8.5e37)
  and weights at most 1.51e38 in magnitude. Beyond that a transformed value can
  be infinite, and the output infinite or NaN where the direct conv is finite,
  also where the result is 0. Within both limits the sum of the conv is finite
  while `64 * C * max|w| * max|x|` stays below the fp32 maximum (3.4e38); the
  same worst case of the direct conv has 9 in place of 64.
- A tile mixes the 4x4 input values it reads. So one infinity or NaN in the input
  can make all four outputs of such a tile NaN or infinite, where the direct conv
  gives an infinity or, for an output whose window does not contain the value, a
  finite number. A tile that does not read the value stays finite. The epilogue
  is the fp16 one: a NaN stays NaN, ReLU of `-inf` is 0.
- The filter transform runs in fp64 and rounds once. The unit test allows an
  error of 2 ulp of the result plus `8 * 2^-24` times the sum of `|w| * |x|` of
  the conv (the largest sum of the outputs that share the input tile); the
  largest error seen is about 3 in place of the 8. The relative L2 error of a
  case is at most 1e-5.
- A block is 64 K rows x 32 tiles, 80 x 24 or 32 x 64: the one with the least
  time for the padded K rows (80 rows for 65 to 80 and 129 to 160 filters, 32
  for up to 32 and 81 to 96, else 64). The choice does not change an output bit,
  only the speed. The filter store depends on it, so both calls must use the
  same value.
- The tiles of the image are one list along the rows, and a block takes the next
  ones of it, so only the last block pads tiles. The other order is several
  times slower on power-of-two row lengths.
- The store takes 16 fp32 values per filter of 9, on the padded K.

`hip.winograd_conv` with f32 operands runs this kernel. The op then has only the
epilogue attributes: no configuration, guard bytes, layout or view, and its
verifier takes the shapes listed above. A residual needs no bias. It lowers to
`wrap_winograd_conv_f32`, which builds the store on the first call and leaves
the choice of the block to the kernel library. `hip-rocmlir-channels-last` keeps its
input and output channels-first.

`hip-winograd-conv` creates the op for fp32 convs with its option `f32`, which
follows `HIPDNN_EP_WINOGRAD`. An fp32 conv must meet the conditions of
"Eligibility, gate and rule" and these:

- The shape is one the kernel takes, and the fp32 list of the parameter set
  (`gateF32`) admits it. The lists are fitted against the tuned
  direct conv on single convs whose shapes do not come from models (132 on
  gfx1201 and gfx1151, 70 on gfx1200), and checked on 34 held-out shapes, on
  gfx1151 also on 43 shapes of models. The direct conv keeps small images with
  few channels, which give only a few WGPs a work group; this part is the same
  for the three GPUs. It also keeps the largest filters where the filter store no
  longer fits the last cache: above 768x768 on images above 48x48 on gfx1151 (above
  1024x1024 already on smaller ones) and above 34x34 on gfx1200. gfx1200 is a
  set of its own for this list alone, and its artifacts keep the family's key
  (`+lp=gfx120x.<fit>`). gfx1152 and gfx1170 are such sets too, next to
  `layout-only` (71 and 62 shapes, by session time). Winograd wins on smaller
  images there, and the direct conv keeps images above 6000 tiles with more than
  96 channels. A clause can
  bound the tile padding (`F32TilePercent`: the tiles the kernel computes, in
  percent of the tiles of the image; 119 at 18x18 with 64 filters), which follows
  from the block. No set has such a clause yet.
- The kernel pads K by at most a third (`f32MaxRowPadding` of the set).
- No fusion of the direct conv is lost. A pointwise op that rocMLIR takes into
  the conv kernel would be a kernel of its own next to the Winograd kernel, and
  one more pass over a tensor can cost more than Winograd saves. Two rules
  (structure only, no shape):
  - Tail (`leavesFusableTail`): the one op that reads the result is not a
    pointwise op or a quantize that the conv kernel takes and the epilogue does
    not. It also counts behind single-reader ops that only move elements:
    reshapes and transposes (a LeakyRelu behind a DepthToSpace), and a crop or
    an upsample when `hip-hoist-pointwise-over-views` would move the op onto the
    conv. A transpose on the way (a DepthToSpace, or NCHW to NHWC) counts too,
    because the conv kernel stores its result through it, unless an anchor reads
    the result: that anchor then loads through the transpose, and the conv stores
    as usual. An op that no rocMLIR kernel holds (a float Mod) or that this conv
    leaves outside (a PRelu) does not count. Nor does a result with more
    readers: the direct conv could take one of them too, but models with such
    activations (a Mish or a SiLU written out) gain from Winograd with the extra
    kernel included. In a chain of such convs the next conv then computes the
    activation while it loads its input and stays direct (the producer rule), with
    a tuning key of its own. With `HIPDNN_EP_ROCMLIR_VERBOSE=1` the autotuner prints
    for how many kernels it found no row and has to search.
  - Producer (`losesFusedProducer`): the input is not made by a pointwise op
    or a dequantize that the conv alone reads and that rocMLIR would compute
    while it loads the input. A pointwise op that the kernel in front takes does
    not count (the epilogue of a Winograd conv, or an anchor that takes the whole
    module, also behind the reshapes, transposes and crop of a decomposed
    ConvTranspose), nor does one that is stored anyway because its module has
    another reader or loads too much.

The transformed filter takes 64 bytes per 3x3 filter on the padded K, on top of
the weights.

These values and rules are part of the artifact, which `fitF32` names in the
target (`+wf32=<fit>`). `WinogradGateUnit` pins the values to the fit, so a
change of one needs a new fit; a change of a rule needs one too, by hand. The fp16 values have their own fit (`+lp=`).

With `HIPDNN_EP_ROCMLIR_VERBOSE=1` the pass prints one line per function: how
many fp32 3x3 convs it saw, how many it takes, and how many each check keeps on
rocMLIR (the first one that refuses, in this order: shape, view input, sliced
group, gate, K padding, tail, producer).

## Tests

No switch forces an instance; the tests reach each one through the shape.

- Numeric (`test/numeric/tests/test_conv_winograd.py`): N * C * K below 1.5M
  runs `4,1,0`, at or above it `8,1,0`. A shape in the class (bias, even H and
  W, K a multiple of 8) runs the shape-class instance, with the C16 flag when
  C is a multiple of 16; any other shape runs the general one. A residual tail
  runs the residual instance. One shape with more than 65535 tile groups
  continues the launch grid in z. Each case asserts the configuration in the
  compiled IR.
  The module runs unless `HIPDNN_EP_WINOGRAD` is off; a case that needs a
  Winograd conv skips when the compiled IR has none (a GPU without the
  kernels), and fails instead when the variable is set on or `ROCK_ARCH`
  names gfx1151.
- LIT: `--hip-winograd-conv=fuse-residual=false` leaves the residual tail as
  separate ops (`test/lit/Transforms/test_winograd_residual.mlir`); the
  lowering test writes the configuration and `shape_class` on the op
  (`test/lit/Conversion/hip-to-llvm/test_winograd_conv.mlir`).

## Not covered

- fp32 Winograd on another GPU than gfx115x, gfx117x and gfx120x.
- Pointwise tails other than the residual form above (a broadcast add, a
  second residual level, a tail of a conv outside the class): they stay
  separate ops after the `hip.winograd_conv`.
- An activation on the conv input (prologue).
- The default (non-rocMLIR) pipeline.
