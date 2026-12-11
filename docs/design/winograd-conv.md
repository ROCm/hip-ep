<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Winograd F(2x2, 3x3) fp16 convolution

With `HIPDNN_EP_ROCMLIR=1`, eligible fp16 3x3 convolutions can run as one fused
Winograd F(2x2, 3x3) kernel instead of a rocMLIR conv kernel. The kernel is
MIGraphX's `winograd_conv_f23_wmma` (`third_party/migraphx`, MIT), compiled
ahead of time. It needs WMMA, so it exists for gfx1151 and the gfx12 family
only. Which convs use it, and with which kernel, comes from a per-arch table
(see "Eligibility and gate"): an arch with a table runs Winograd by default,
others only with `HIPDNN_EP_WINOGRAD=1`. `HIPDNN_EP_WINOGRAD=0` turns it off.

## Ahead-of-time kernels

The kernels are compiled with the rest of the custom kernels into
`custom_kernels_<arch>` (`lib/Runtime/Kernels/hip/winograd`), one instance per
configuration, with N, C, H, W and K as kernel arguments; the packed NCHW
strides are rebuilt from them in the kernel, so the innermost stride is still
the constant 1. The bias, the activation and its slope are arguments too. No
kernel is built or timed while a model compiles, and no runtime compiler is
used:

1. `hip-winograd-conv` (first in the rocMLIR fusion passes) rewrites an eligible
   `hip.conv`, with the LeakyRelu or ReLU that alone consumes it, into
   `hip.winograd_conv`.
2. After the fusion passes, `assignWinogradConfigs`
   (`lib/Compiler/WinogradKernel.cpp`) records each op's configuration
   (`waves`, `out_blocks`, `channel_split`, `fold_at_end`, `full_transform`)
   and `input_guard_bytes` (16).
3. After bufferization, `hip-winograd-guard-inputs` makes sure each conv's
   input lives in a runtime memory pool (see "Guard bytes").
4. `hip.winograd_conv` lowers to `wrap_winograd_conv_aot` with the shape, the
   configuration and the epilogue. On its first call the runtime rewrites the
   constant filter into the kernel's store (C innermost: `T = G g` as
   `[4, 3, K, C]`, or the raw `g` as `[3, 3, K, C]`), kept in the op state.
   Each call then launches the instance through `hip_winograd_f23_conv_f16`.

Each instance has its own work-group size (MIGraphX's flat work-group size
attribute, which the register allocation depends on), so the instances are
grouped by waves per group into `winograd_conv_nw<waves>.hip`. Compared with a
per-shape build of the same template (every extent a compile-time constant),
a general runtime-shape instance loses little in the channel loop but a lot in
the output writeback and epilogue: each of the 16 outputs per lane tests its
K, H and W bounds and the epilogue tests for a bias and an activation, about
125 divergent branches per lane where the per-shape build has one
straight-line block. Its output is bit-identical for the same configuration
and epilogue (110 conv shapes, gfx1151 and gfx1150).

So each configuration that wins somewhere (`4,1,1,1,0`, `8,1,1,0,1`,
`8,1,1,1,0`) also has a shape-class instance, taken when the conv has a bias,
an even H and W and K a multiple of 16 * `out_blocks` (93% of the eligible
conv work of a set of fp16 image models): the vendored template's
`FULL_TILES` parameter (patch 0003) drops the output bounds tests, and the
epilogue is branch-free, `max(s + b, (s + b) * alpha)` with
alpha 1 without an activation (exact: `max(s, s)` is `s`) and 0 for ReLU. A
conv without a bias keeps the general instance, since a zero bias would turn
-0 into +0. The output is bit-identical to the general instance. The op's
`shape_class` attribute allows it; `hip_winograd_f23_conv_f16` checks the
shape. Each shape-class instance comes in two variants: with the template's
`C16` parameter for C a multiple of 16 (87% of the work), which also drops
the channel test of the input load, and without it for any other C (such as
216 or 24); `8,1,1,1,0` has only the `C16` variant, other C runs its general
instance.

Patch 0004 removes two costs of runtime shapes that the per-shape build does
not have: the kernel library launches a 2-D grid (K blocks, tile groups), so
the work-group ids replace a division by the K block count
(`MIGRAPHX_WINOGRAD_GRID_2D`), and the W bounds of the input rows are applied
as two AND masks over each 4-half row load instead of a select per half. The
loaded values are the same (+0 for a column outside W). This removes about
150 of the 830 instructions of the channel loop of `4,1,1,1,0` and every
register spill of `4,1,1,1,0` and `8,1,1,1,0` (gfx1151). Tile groups past
65535 continue in z (`t_block = y + grid_y * z`); the work groups the z
rounding adds return at once. `HIPDNN_EP_WINOGRAD_GRID_MAX_Y` (tests only)
lowers the y limit so that a small shape exercises the z continuation.

The hot shapes of an arch's table can also get instances compiled for exactly
that shape (see "Shape-specialized instances"). The template's gfx11 WMMA path was keyed on
`__gfx1151__`; the vendored header now keys it on `MIGRAPHX_WINOGRAD_GFX11`,
which the gfx11 slices (including gfx11-generic) define, so one gfx11 build
serves every gfx11 GPU. Slices without WMMA code build the entry without
instances; it returns -2.

The fused epilogue gets the fp32 accumulator (the template's `PostInput` =
float): it adds the bias converted to fp32, applies ReLU or LeakyRelu with the
fp32 alpha (`max(s, s * alpha)`) and rounds to half once, as ONNX and the CPU
EP do. A conv without bias or activation stores the rounded accumulator.
`max(s, s * alpha)` is LeakyRelu only for alpha <= 1, so the pass leaves a
steeper LeakyRelu (before or after a residual add) as its own op and the op
verifier rejects it. With integer data every Winograd step is exact, so a test
checks the output bit for bit against the exact result rounded once.

## Residual epilogue

`hip-winograd-conv` also takes the residual tail of a conv into the op:

```
conv -> [LeakyRelu | ReLU] -> [Mul(x, splat constant)] -> Add(x, r) -> [LeakyRelu | ReLU]
```

when the conv has a bias, an even H and W and K a multiple of 16 (the shape
class with one output block, with any even C), `r` has the result's type (no
broadcast) and is not a view the rocMLIR kernel would read in place, and
every value in the chain has one reader. This covers the plain residual add,
an activation before or after it, and the scaled residual of RRDB blocks
(`0.2 * f + x`). `r` becomes the op's `residual` operand, the constant its
`post_scale` (the fp16 constant's value) and the last activation its
`post_activation` / `post_alpha`. Of `Add(conv_a, conv_b)`, the first conv in
program order takes the add with the other's result as its residual.
`HIPDNN_EP_WINOGRAD_FUSE=0` turns this off (artifact suffix `:nores`, else
`:res`).

The residual instances (`hip_winograd_f23_conv_res_kernel`, configurations
`4,1,1,1,0`, `8,1,1,0,1` and `8,1,1,1,0` for C a multiple of 16, and
`4,1,1,1,0` without the C16 flag for any even C, such as 216) are the
shape-class kernels with a second epilogue input; the vendored template already passes extra inputs,
indexed like the output, to the epilogue. The epilogue is branch-free with
runtime constants:

```
t = s + b;  t = max(t, t * alpha1);  t = t * scale + r;  t = max(t, t * alpha2);  y = half(t)
```

with the identities alpha 1 and scale 1 exact, in fp32 on the accumulator
and rounded once: the unfused ops round each intermediate to half, so the
fused result differs from them by at most the rounding of the conv output
(times the scale and the post-activation slope), and is closer to fp32. Even
W and a 4-byte aligned residual (checked by the runtime) let each output
pair's residual load as one 32-bit word. Register use equals that of the
instances without the residual, with no spill (gfx1151: 4,1,1,1,0 256 VGPRs
with and without C16; 8,1,1,0,1 215; 8,1,1,1,0 250). The residual instances
take the same 2-D grid and z continuation.

The op lowers to `wrap_winograd_conv_fused` and
`hip_winograd_f23_conv_f16_fused` (variants bit 2). A fused op never runs an
instance without the residual: a configuration without a residual instance
(a table row's `4,3,1,0,1`, a specialized kernel, a forced configuration) is
replaced by the residual instance with the same filter store, and the
compile-time tuner times the residual instances with a residual buffer. The
residual needs no guard bytes, and a contiguous view of it (a packed concat
slot) is passed as pointer + offset without a copy. The output never shares
the residual's buffer.

A conv whose every reader is a `tensor.extract_slice` (a sibling group merged
by `hip-merge-sibling-matmuls`) stays on rocMLIR, which reads the slices in
place.

## Guard bytes

The kernel loads each input row of a 2x2 output tile with one 4-wide vector
load that starts at column -1, and relies on the buffer range check to read
zeros for the padding. Two of those loads cross an end of the input tensor:
row 0 of image 0, channel 0, starts 2 bytes before it, and the last row of the
last image and channel ends up to 4 bytes after it. The range check applies
to a whole load, so such a load returns 0 in every lane and the in-range
columns are lost too: unpatched, the top-left 2x2 tile of image 0 and the
bottom-right tiles of the last image come out wrong. Loading those rows per
element inside the kernel spills registers (the kernel already uses 256
VGPRs) and halves its speed.

Instead the vendored header has one local patch
(`third_party/migraphx/patches/`): `MIGRAPHX_WINOGRAD_X_GUARD_BYTES` = G
widens the input buffer descriptor by G bytes on each side and shifts every
input offset by G, so those loads stay in range and the kernel's existing
column masks zero the padding. The default 0 is the upstream behaviour; the
kernel library defines G = 16 (`kWinogradInputGuardBytes`, in
`include/hip/artifact_abi.h` so the runtime can check its pool slack against
it). Because the base moves back by G and every offset forward by G, load
addresses, and so their alignment, do not depend on G; it only has to cover
the 2 and 4 byte overruns and be whole halves, so G >= 4 suffices and 16 is a
round margin. Out-of-bounds sentinel offsets still equal the end of the widened
range and read 0.

The kernel may therefore read up to 16 bytes before and after its input, so
that memory must be mapped:

- The runtime allocates every memory pool (`hipdnn_ep_pool_init`,
  `hipdnn_ep_get_pool_base`, and the Scan-body pools) with 256 bytes of slack
  before and after it (`kPoolGuard` in
  `lib/Runtime/hipdnn_ep_runtime_state.cpp`). A read that lands in a
  neighbouring pooled buffer is harmless: the kernel masks those columns.
- `assignWinogradConfigs` sets `input_guard_bytes = 16` on each op.
  `hip-winograd-guard-inputs` (after `hip-promote-strided-operands`, before
  `hip-pool-allocs`) follows the input through views to the buffer that owns
  it; unless that is a `memref.alloc` in the function's entry block, it copies
  the input into a fresh alloc, which pooling turns into a pool view. That
  covers graph inputs and loop-body arguments (func arguments), graph outputs
  (`hip.alloc_output`), globals and host scratch. Convs that read the same
  input value share one device copy, unless an op between them may write
  that buffer.
- `hip-winograd-conv` only rewrites convs in the function's entry block,
  since pooling only covers that block.
- The HIP-to-LLVM lowering fails the compile when a conv with
  `input_guard_bytes > 0` has an input that is not a view of `hip.get_pool`.

## Eligibility and gate

A conv qualifies when it is fp16, NCHW, rank 4 with static shapes, a 3x3 filter
that is a model constant, stride 1, dilation 1, padding 1 on every side and
group 1, in the function's entry block. It is left to rocMLIR when its input
is an upsample, transpose, reshape or slice, which the rocMLIR conv reads as a
view.

Two accuracy gates keep convs on rocMLIR whatever their shape:

- An odd input channel count. Per-conv rel_l2 against an fp32 direct-conv
  reference reads 3-15x the fp16 rounding floor for C = 49, 51, 403, 635, 659,
  727 and 1091, against 2.6-2.8x for every even C measured (50 and 52
  included), on gfx1150 and gfx1151. The epilogue precision does not change
  this; it is the template's fp16 transforms.
- A conv whose result reaches the sampling coordinates of a warp: the grid of
  a `hip.grid_sample`, or the indices of a `hip.gather`,
  `hip.gather_elements` or `hip.gather_nd` (a bilinear warp written with
  Floor and Gather), and every conv upstream of those. A warp turns a small
  flow error into a large image error: on dtd-v4-fgnet 4x, Winograd on the
  flow network alone took the model's rel_l2 against the CPU EP from 6.8e-3 to
  1.74e-2.

The performance gate (`admitsShape` in `WinogradConv.cpp`, after the
accuracy gates, which it cannot reopen) is a per-arch table
(`lib/Dialect/Hip/Transforms/WinogradTables/<arch>.inc`, `WinogradTable.h`).
Each row is one conv shape, `WINOGRAD_ROW(N, C, K, H, W, USE, CFG, SPEC)`:

- `USE`: Winograd wins for this shape in-model: per-kernel traces of models
  with Winograd off and on, charging it the copies and unfused ops it causes
  (a guarded input copy, an activation or residual add the direct conv would
  have fused). A shape with only a per-shape microbench needs a margin of
  more than 8%, since a microbench overstates the in-model gain;
- `CFG`: that instance, as the digits `nw kw sk fe ft` (41110 = 4 waves, 1
  output block, no channel split, fold at end, `T` store); 0 = the rule's
  choice;
- `SPEC`: the configuration of a shape-specialized instance compiled for
  exactly this shape (0 = none), set only where that kernel beats the direct
  conv by more than 3%.

A conv takes, in order: its exact row's specialized instance; its exact row
(`USE`, `CFG`); the rows whose distance, the sum of the |log2| ratios of N,
C, K, H and W, is at most 1, when their `USE` all agree (with the nearest
row's `CFG`); with no row in range, or rows in range that disagree, the shape
rule. The pass records a row's
configuration on the op; the compiler chooses it for a rule decision.

The shape rule (`isProfitable`; also the gate of an arch without a table, and
with `HIPDNN_EP_WINOGRAD_TABLE=none`) is MIGraphX's NCHW fp16 heuristic
(`winograd_f23_profitable`), minus the band where hip-ep's tuned rocMLIR conv
is faster: both channel counts at least 511 with a spatial side of at most 32.
That band came from timing the Winograd kernel against hip-ep's tuned rocMLIR
convs on the conv shapes of a set of fp16 image models.

`HIPDNN_EP_WINOGRAD_TABLE=<arch>` gates with another arch's built-in table
(`test` is a fixed table for the LIT tests). Per-shape verdicts can differ
in a model from what Winograd displaces there (fusions, channels-last chains
of the surrounding rocMLIR kernels), so a table is confirmed in-model on the
build that ships it; a shape that loses there is set to no.

## Shape-specialized instances

`lib/Runtime/Kernels/cmake/winograd_spec.cmake` reads the tables at configure
time and generates one TU per `SPEC` row
(`winograd_spec/<slice>/hip_winograd_spec_<shape>_<config>.hip`) plus the list
of them (`winograd_spec_table.hip`). The instance is the same template as the
runtime-shape ones, but N, C, H, W and K are template parameters and the
input, filter store and output are MIGraphX compile-time tensor views, as in
MIGraphX's own per-shape build, with the branch-free shape-class epilogue, so
it serves only convs with a bias (others take a runtime-shape instance). Any
template configuration can be specialized,
including the channel-split ones that have no runtime-shape instance. A
table's instances go into every kernel slice its arch may load (gfx1151:
`gfx1151` and `gfx11-generic`); at most 64 per slice (each about 15 KB of
compressed code and one -O3 compile). With the shape-class instances, a shape
gets one only where it still trails a per-shape kernel measurably.

The op's `specialized` attribute reaches `hip_winograd_f23_conv_f16`, which
launches the instance with that exact shape and configuration. A library
without one (another slice, another build) runs the runtime-shape instance of
the configuration, or the default instance that reads the same filter store
(4,1,1,1,0 for `T`, 8,1,1,0,1 for the raw filter). `HIPDNN_EP_WINOGRAD_SPEC=0`
ignores `SPEC` (exact rows then use `USE` and `CFG`), to measure the
specialized instances against the runtime-shape ones.

## Configuration

The compiled runtime-shape configurations (waves, out_blocks, channel_split,
fold_at_end, full_transform) are `4,1,1,1,0`, `8,1,1,0,1` and `8,1,1,1,0`:
the template's fp16 configurations that win when timed per shape, without
the two that split the channel sum across waves (1.3-2.2x slower than the
best configuration on every shape timed), `2,1,1,1,0` (never the best) and
`4,3,1,0,1` (never the fastest where timed, and it spills). `chooseWinogradConfig`
picks by shape: four waves with fold-at-end and the `T` store by default,
and `8,1,1,1,0` when N * C * K is 1.5M or more (at 1.64M it is 3.6% faster
in a model). The rule never picks the raw filter store `8,1,1,0,1`: it lost
to `8,1,1,1,0` by 9-10% on every timed shape of that range; the tuner still
times it. `WinogradRuleUnit` (test/unit/test_winograd_rule.cpp) pins the
rule's picks. A table row's `CFG` (or `SPEC`) overrides the rule's choice.

When rocMLIR autotuning is on (the default; `HIP_ROCMLIR_SKIP_BENCHMARKING`
turns it off) the convs that no table row covers are timed at compile time:
for each distinct shape and bias, `assignWinogradConfigs` loads the arch's
kernel library (`custom_kernels_<arch>.dll` or `libcustom_kernels_<arch>.so`
next to the EP, as the runtime finds it), builds both filter stores from a
constant filter, and times the rule's pick, `4,1,1,1,0`, `8,1,1,0,1` and
`8,1,1,1,0` (shape-class instances where the shape allows) with HIP events:
three warm-up launches each, then seven interleaved rounds of three launches
per candidate, so other work on a shared GPU slows every candidate alike, and
the median per candidate. The fastest replaces the rule's pick only when it is
more than 3% faster. The pick is part of the compiled artifact, so a reload does
not time again. `HIPDNN_EP_WINOGRAD_TUNE=0` keeps the rule's pick.
`HIPDNN_EP_WINOGRAD_CONFIG="waves,out_blocks,channel_split,
fold_at_end,full_transform"` forces one runtime-shape instance for every
Winograd conv (tests, offline sweeps; the gate is unchanged); a configuration
that was not compiled fails at run time with -2.

## Cache identity

Winograd changes which convolutions run as rocMLIR kernels, so the artifact
target gets a `+winograd:<table version>` suffix (`+winograd:rule` for the
shape rule; `:nospec` appended with `HIPDNN_EP_WINOGRAD_SPEC=0`, `:nocls` with
`HIPDNN_EP_WINOGRAD_CLASS=0` (general instances only), `:notune` with
`HIPDNN_EP_WINOGRAD_TUNE=0`, `=<config>` with `HIPDNN_EP_WINOGRAD_CONFIG`). Every table carries a
`WINOGRAD_TABLE_VERSION`, bumped with any row change.

## Not covered

- fp32 Winograd (`winograd_conv_fp32.hpp`).
- Pointwise tails other than the residual form above (a broadcast add, a
  second residual level, a tail of a conv outside the class or without a
  bias): they stay separate ops after the `hip.winograd_conv`.
- An activation on the conv input (prologue).
- The default (non-rocMLIR) pipeline.
