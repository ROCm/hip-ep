<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# rocMLIR kernel fusion

The rocMLIR path outlines each convolution, matmul and gemm of `main_graph`,
together with the pointwise ops and views around it, into one `rock.kernel`
function. A `hip.multi_head_attention` is an anchor of the same kind.
`main_graph` calls the kernel through `hip.rocmlir`, and `convert-hip-to-tosa`
lowers the kernel body to TOSA for the rocMLIR compiler (an attention becomes
one `tosa.custom` op, see [Kernel lowering and fallback](#kernel-lowering-and-fallback)).
This document describes how the fusion chooses the ops of each kernel.

## Pipeline

`addRocMlirFusionPasses` (`lib/Dialect/Hip/Transforms/Pipelines.cpp`) builds the
fusion for the EP, `hip-rocmlir-compiler`, `rocmlir-pipeline` and the
`hip-rocmlir-fusion` pipeline of `hip-mlir-opt`:

```
func.func(hip-merge-sibling-matmuls)
func.func(hip-hoist-pointwise-over-views)
func.func(hip-rocmlir-prepare-quant)
func.func(hip-fuse-rocmlir-elementwise)
func.func(hip-rocmlir-pre-fusion)
func.func(hip-fuse-rocmlir-anchor)
duplicate-function-elimination
hip-rocmlir-fusion-report        (only with a report file)
```

The passes change only `main_graph`. `hip-decompose-conv-transpose` runs
before the fusion, because rocMLIR has no transposed-convolution anchor.
Cast-to-bool (`to = 9`) is not fusable: the TOSA cast converts by value rather
than computing `x != 0`, so the runtime cast kernel lowers it.

## hip-merge-sibling-matmuls

Matmuls, gemms (with or without `transB`), 4-bit matmul_nbits ops and ungrouped
convolutions that apply constant weights to one activation become one op over
the weights concatenated along N (a convolution's output channels), and each
result becomes a `tensor.extract_slice` of the merged result (a channel slice
for a convolution). Convolutions must have equal kernel shape, strides, pads and
dilations. The slices are strided views, so the merge pays only when the
readers take them in place. A sibling therefore joins only in the entry block of
`main_graph`, and only when its one reader is an anchor, through fusable views
and pointwise ops that each have one reader. Each pointwise op lowers inside a
kernel (a floating-point mod does not) and takes the slice as an input; its other
tensor inputs (a bias, say) must be static, since the prologue module takes them
as kernel inputs. Their full-size loads, repeated on each reload of the anchor
operand, must fit the same budget the anchor planner applies to a prologue
((its prologue load budget), applied per prologue module: a broadcast or a slice
ends one module and starts the next, and an expand to a run-time shape stays
outside. A pointwise op with a second tensor input must start from a
`tensor.empty`, and every tensor on the path must be a kernel I/O type (not
f64). Otherwise the planner leaves the op outside the kernel and the slice is
copied. The anchor reads the slice as data
(a filter, bias or gemm C does not count) and has only static operands. The anchor pass then
takes the slice as a view of the anchor operand or inside a prologue module. A
graph output, a reader in a nested region, or a HIP-op reader would copy it.

The pointwise ops that follow every member of a group in the same way, such as
a Relu after each convolution, run once on the merged result, before the slices.
The kernel of the wide op then takes them as its epilogue, and the readers take
plain slices that carry no pointwise work of their own. Only the leading ops
that all members share move, and each member's remaining ops stay on its slice.
An epilogue op must map one tensor operand element by element, take only inline
scalar constants besides it, keep the type, lower inside a kernel, and be the
only reader of the op before it. An op is cloned before the first member, so any
other operand it keeps (a context, say) must be defined before that member;
otherwise the op and the ops after it stay on the slices. A float matmul or
gemm that the merge widens to at most 64 columns over a reduction at least 16
times as deep relies on split-K (see the anchor planning below), so only the
leading ops it keeps under split-K move.

The pass runs first so that `hip-rocmlir-prepare-quant` splits a merged
matmul_nbits like any other.

A `hip.max` inside a kernel lowers to a maximum that returns a NaN operand,
where the HIP elementwise kernel of `hip.max(x, +0)` gives +0 for a NaN `x`.
A rewrite that stands for the HIP kernel's result must therefore run after
the fusion, on the ops that are still HIP ops. `hip-fold-norm-epilogue` folds
a Relu into `hip.group_norm` that way: it runs with `relu=false` before the
fusion and with `relu` first in the tail.

A `hip.leaky_relu` inside a kernel multiplies by the slope rounded to the
element type, where its HIP kernel multiplies by the f32 slope and rounds the
product once. In fp16 and bf16 the two can differ in the last place, and a
slope below the type's range is 0 inside a kernel. `hip-fold-norm-epilogue`
folds a LeakyRelu over a norm before the fusion, so that LeakyRelu has the
HIP kernel's result on both paths.

The fusion has two steps. The first step groups the pointwise ops into
`hip.rocmlir_elementwise` modules without any anchor. The second step plans
the kernel of every anchor on these modules, and then outlines the kernels.
A module is one unit: an anchor takes a whole module or none of it.

## hip-rocmlir-prepare-quant

The pass first splits each static 4-bit `hip.matmul_nbits` (f16 or f32, no
`g_idx`, no packed zero points, `row_offset = 0`) into `hip.unpack_int4`, a blocked
`hip.dequantize_linear` and `hip.matmul {transB = 1}`, plus a `hip.add` for
the bias. The grouping then puts the bias add and the ops after it in a
module, and the matmul becomes an anchor that can take that module as its
epilogue. Any other `hip.matmul_nbits` keeps the custom kernel.

The pass then prepares the quantize trees for integer kernels. It runs four
rewrites in this order, because the first fixes the final shape of each tree
and the last plans the integer anchors on that shape.

1. Each per-tensor `hip.quantize_linear` with inline scalar parameters moves
   back through the single-use ops that only move elements
   (`ElementMoveOpInterface`: `tensor.insert_slice`, `tensor.extract_slice`,
   static reshapes, `hip.transpose` and nearest `hip.resize`), down to
   per-tensor dequantizes and empty tensors. Thus a decomposed Concat, a
   transpose or an upsample runs on the integer type. A dequantize with the
   same scale bits, zero point and integer type folds to its input. Any other
   dequantize keeps a requantize of its own, which the producing integer
   kernel then takes into its epilogue. Any other leaf leaves the tree
   unchanged, and no quantize-dequantize pair is removed (see
   [element-move-interface.md](element-move-interface.md)).
2. Each `hip.qlinear_conv` and `hip.qlinear_matmul` with a static result and
   inline scalar scales whose requantize multiplier is below 2^-33 on every
   channel or column becomes a constant of the output zero point. Every i32
   accumulator then scales to at most 0.25 and rounds to 0, so the
   rewrite is exact for any input and bias. No integer plan takes such an op:
   its integer op, scaled by 0, would fold away and leave a rocMLIR kernel
   with no conv or matmul, which rocMLIR rejects. The producers that only
   the op read are erased as well, because the anchor fusion would outline a
   dead conv into a kernel with no result.
3. Each `hip.qlinear_conv` and `hip.qlinear_matmul` with ui8 weights or a
   non-zero weight zero point, static shapes and inline constant parameters,
   weights and bias becomes integer ops. rocMLIR takes only i8 weights and has
   no zero-point operand, so the weights become `w' = w - offset` and the
   zero point `zw' = zw - offset` (offset 128 for ui8, 0 for i8); both fit
   i8, and `w' - zw' = w - zw`. The sum is then

   ```text
   sum (x' - z')(w' - zw') = quant(x, w') - quant(x, zw') - z' * sum(w')
                             + z' * zw' * taps
   ```

   over the taps that read the input. `quant(x, zw')` is a second
   `hip.quant_conv` (or `hip.quant_matmul`) over a filter of `zw'` in the
   weights' shape; it is left out when every `zw'` is 0. A `hip.sub` takes the difference, and the constant terms
   join the i32 bias of the requantize epilogue. The rewrite is exact and
   is declined when an i32 sum could overflow. Each integer op becomes a
   rocMLIR kernel, and the subtraction and the requantize join the epilogue
   of one of them.
4. Each connected ui8 tree that reaches an integer anchor becomes i8, and
   every zero point in it drops by 128. The producers of the tree are
   per-tensor quantizes with an inline scalar zero point and the results of
   the QLinear convs and matmuls that become integer anchors. Its interior is
   the same element-move ops. Its readers are per-tensor dequantizes, the
   data operands of those QLinear ops, and the data operands of
   `hip.quant_conv` and `hip.quant_matmul`, which read a ui8 value as
   `value - 128`. A tree with a function argument, a
   return or another reader keeps ui8, and so does a tree with no integer
   anchor among its readers. The rewrite is exact, and the anchor reads
   signed bytes with no shift.

A second run of the pass changes nothing.

## hip-fuse-rocmlir-elementwise

The pass walks `main_graph` in block order. From each op with a role that is
in no module yet, it grows a module through the readers of the module ops and
wraps the module in one `hip.rocmlir_elementwise` op. The module op has no
anchor semantics. `hip-inline-rocmlir-elementwise` puts its body back, and a
round trip computes the same values.

An op gets a role when it has one ranked result of rank 1 or more, and when
every init is a `tensor.empty`:

- A compute op is a pointwise op that `convert-hip-to-tosa` lowers
  (`isTosaExpressiblePointwiseOp`), or an op that it lowers only inside an
  anchor kernel (`isFusablePointwise`, for example a `hip.where` on a ui8
  mask).
- A transpose or a static reshape is a view, and a TOSA-lowerable
  per-tensor dequantize or quantize is a dequantize or a quantize. A
  dequantize that feeds a convolution of dequantizes that
  becomes an integer anchor gets no role, because the anchor pass reads its
  integer operand directly.

`hip.prelu` is such a compute op: its slope, one value per channel
(`1xCx1x1` or `Cx1x1`) or one value in all, broadcasts onto its input and
becomes a kernel argument, so a convolution takes a per-channel PRelu into
its epilogue like a LeakyRelu, unless it keeps the PRelu outside for split-K
(see the epilogue rules below).

A broadcast, a slice, a dynamic reshape and a rank-0 value get no role and
stay outside as module inputs. A rank-0 value, such as the dequantize of a
scalar constant, is recomputed in each kernel that reads it. Inline scalar
constants also stay outside as inputs.

The growth follows the rules of an anchor epilogue, so that an anchor can
take a module whole:

- An op that broadcasts a module value starts a new module, because rocMLIR
  cannot invert a broadcast of an epilogue value.
- A quantize ends a module, and a dequantize only starts one. A dequantize
  that only the module reads joins it from above, also when it comes after
  the first module op, so that the kernel loads the 8-bit input (the other
  side of a residual add).
- An op whose other input depends on the module through an outside op starts
  a new module, so that no module reads its own result.
- A value with a reader outside the module is a module result. It needs a
  DPS init and a type that the kernel stores, so the pass drops each op that
  breaks this, with its readers in the module. A view read outside has no
  init and stays outside. Every input and result has a static shape, and no
  input or result is an integer wider than 32 bits, because the rocMLIR
  loads and stores take at most 32 bits.
- A module of views alone is not made.

## hip-rocmlir-pre-fusion

The pass holds rewrites that put `main_graph` into a form the anchor fusion
can take. It runs after the grouping, so a pattern can tell a pointwise reader
inside a module from one that stays a HIP op, and it applies its patterns to
the top-level block only, without folding.

A `hip.gather` of one constant in-range index on static floating-point data
reads a size-1 slice of the gathered axis, and one of a 1-D constant of N
consecutive in-range indices reads a slice of N positions. The pattern
replaces it with a `tensor.extract_slice`, plus a `tensor.collapse_shape` that
drops the axis for a scalar index, which a kernel absorbs as a view. A slice that stays in the
graph becomes a copy for each HIP reader instead, which costs more than the
gather once there are two, so the pattern rewrites a gather only when its one
reader will likely run in a rocMLIR kernel:

- an anchor;
- a module whose input comes from an anchor or whose result an anchor reads,
  so that it is likely its prologue or epilogue;
- a module that the anchor pass makes into a kernel of its own when no plan
  takes it. The pass applies the anchor pass's `outlinesAlone` test, with
  `standalone-elementwise` on: two or more ops besides inits, reshapes and
  slices, each lowering inside a rocMLIR kernel and safe under unsigned types,
  and no result of several that only transposes a kernel argument;
- a fusable view whose result in turn has such a reader.

A module takes each input once, however many of its ops read it, so for a
module reader one op inside the module must read the gather, through views.
Two readers inside a module that the anchor pass then inlines would each copy
the slice. A gather with an identical sibling is skipped, because a later CSE would merge
the two slices into one value with two readers. When the anchor pass still
declines the reader, the slice costs one copy for its one reader, about what
the gather cost. Integer data, a runtime index, an out-of-range index and
indices that are not consecutive keep the gather: a kernel takes unstrided
slices only.

## hip-fuse-rocmlir-anchor

The anchors are `hip.conv`, `hip.matmul`, `hip.gemm`, a `hip.qlinear_conv`
and a `hip.qlinear_matmul` that can become integer anchors, and a `hip.conv`
of dequantizes. Such an anchor has static shapes and no i32 input. A
`hip.multi_head_attention` that `convert-hip-to-tosa` converts is an anchor too
(see [Attention in a kernel](#attention-in-a-kernel)); its i32
`key_padding_mask` is a kernel input. The pass makes a plan for every anchor
first, and then outlines the plans. Every anchor goes through the same
planning steps below.

### Input views

Before any epilogue, each anchor claims the views that only it reads, back from
each of its operands: transposes, static reshapes, slices and expands, through
the same chain that the outline later absorbs. The anchor reads such a view
through its input transform maps at no cost, so the anchor that produces the
value keeps its natural layout. No epilogue takes a claimed view. Without the
claim, the epilogue of the producer would take a transpose that feeds another
anchor and store through the inverted view, a strided write, for a read that
the consumer does at no cost. A K projection that feeds an attention matmul
through a reshape and a transpose is the typical case.

Only views are claimed this early. A pointwise module between two anchors still
goes to the epilogue of the first one, which computes it once, and not to the
prologue of the second, which recomputes it on every reload.

### Epilogue

The pass plans the epilogues of all anchors in block order. Thus a module
that one anchor takes is not available to a later anchor, and an epilogue
takes precedence over a prologue. An anchor takes a module that reads its
kernel when these conditions are true:

- Every value that the module computes from a kernel value keeps the shape of
  that value. A transpose and a static reshape are allowed, because rocMLIR
  inverts them to map each output element back to its tile.
- No other module input depends on the kernel.
- A dequantize of a kernel value occurs only after a quantized anchor, because
  after a float anchor it would widen the kernel output again.
- After a quantized anchor, no kernel result is a float value that a
  dequantize widened. Every result is an integer value or a value from before
  the first dequantize.
- A float `hip.matmul` or `hip.gemm` with at most 64 output columns and a
  reduction at least 16 times as deep has too few output tiles to fill the
  GPU without split-K. rocMLIR offers split-K only for a linear epilogue with
  an f32 or f16 result, so such an anchor takes only adds, subtracts,
  negates, float-to-float casts, and multiplies or divides that read the
  kernel value once. A quantize after a low-rank projection (N = 32,
  K = 2048) thus stays outside, and the matmul keeps its split-K
  configurations.
- A float `hip.conv` whose reduction (input channels of a group times the
  kernel window) has at least 256 products, and whose output has at most 256
  elements per group for each of them, keeps a `hip.prelu` out of its
  epilogue for the same reason: its bare kernel usually wins with split-K.
  The PRelu stays a HIP op, or goes in front of the convolution that reads
  it. Other nonlinear epilogue ops of a convolution are taken as before.

A transpose or a static reshape outside any module that reads the kernel is
also an epilogue op, unless another anchor claimed it as an input view. So is a
chain of single-use reshapes without an init that leads from a kernel value to
such a view or to a module. The kernel
cannot store such a reshape, so it goes in only with the op at the end of the
chain.

A kernel value with a reader outside the kernel is an
extra `hip.rocmlir` result, and the outside readers above the kernel move
below the dispatch. A quantized anchor continues through the modules that
read the modules it took, past each quantize and dequantize, so it takes the
graph of readers and not only a chain.

### Prologue

Then each anchor takes, as the prologue of an activation operand, a module
that only the anchor reads. The module can have several inputs, such as the
two sides of a residual add; the kernel loads each input and recomputes the
module on every load. The anchor loads each activation element about once for
each filter tap that covers it (the filter size divided by the stride) and
once for each tile of 128 output columns. A module with more than one
non-scalar input joins only while this reload count, times the number of
full-size inputs that the prologue loads, is 9 or less. Thus a 1x1 conv or a
narrow matmul takes a residual add, but a 5x5 conv or a wide gemm leaves the
module as its own kernel, which computes it once. A module with one input
joins, except that a dequantize or a quantize, in a one-input module or alone
on the input, joins only while the reload count is 9 or less: past that, the
kernel redoes the conversion on every reload, which costs more than one
separate pass. The outline step applies the same limit when it absorbs single
input ops. A wide 1x1 conv of a dequantized uint16 activation (8192 output
columns, about 64 reloads) thus keeps the dequantize outside. The activation
operands are the conv input, the matmul and gemm A and B operands, and the
query, key and value of an attention, not the conv filter or the gemm C
operand. An attention kernel runs one workgroup for each tile of queries, and
each workgroup reads every key and value, so its reload count is the number of
query tiles of 128 (1 for up to 128 queries). For a conv of dequantizes they
are the integer input and weights. The search continues through the input views and
the producer modules of each module input.

A module that no plan takes and that is a valid elementwise kernel (see
[Elementwise kernels](#elementwise-kernels)) stays whole. Every other module
that no plan takes is inlined back before the outline. A kernel can then still
absorb the views and the unary pointwise ops of such a module one by one. This
matters for a module with several readers, such as the views and the scale of a
shared attention operand.

### Outline

The plans outline in reverse block order, so the kernel names and their order
stay the same as in the earlier greedy fusion. Before each outline, a
read-only trial checks the plan on the current IR. If the trial fails, the
pass retries without the prologue, then without the epilogue, and then keeps
the anchor as a HIP op. A QLinear op or a conv of dequantizes is decomposed
only after its trial passes, so a declined op keeps its HIP kernel.

The outline also absorbs the producers of the kernel inputs, when the kernel
is their only reader: the views that the policy allows (`hip.transpose`,
static reshapes, unit-stride `tensor.extract_slice` and `hip.expand` with a
constant target shape), which rocMLIR reads through its input transform maps,
and a unary pointwise op on an activation operand. A producer with another
reader would keep running, so it saves nothing. An absorbed producer's inputs
take its argument slot, so the kernel signature keeps the operand order of the
anchor. View absorption uses the legality of HIP-to-TOSA
(`HipToTosaLegality.h`), so an absorbed view always lowers.

A static integer nearest upsample whose only user is a `hip.conv` input, or
an op of the kernel's epilogue (the upsampled operand of the Add that joins a
lateral convolution and the coarser level in a feature pyramid, say), is
absorbed the same way when it is a repeated read: nearest mode, asymmetric
coordinates, floor rounding (or `round_prefer_floor` with every ratio at most
2), static rank 4 or 5, growth only on spatial axes, and an exact integer
`scales` attribute when one is present. The kernel argument becomes the
smaller input, and the outline rebuilds `tensor.expand_shape`, `hip.expand`,
and `tensor.collapse_shape` so rocMLIR folds the repeat into the convolution's
input or epilogue read.
The `hip.resize` and a `tensor.empty` destination are then erased. Any other
resize stays a HIP kernel.

The weight of a split `hip.matmul_nbits` goes in too: a single-use blocked
dequantize of a single-use `hip.unpack_int4`. The packed bytes, the scales
and a file- or memory-backed zero point are kernel arguments; an inline zero
point, such as the default 8, is cloned. HIP-to-TOSA then types the packed
argument as `i4` at the unpacked shape, with the same bytes, and rocMLIR
extracts the nibbles. A `hip.dequant_bnb4` stays outside, because its
codebook lookup lowers to a `tosa.gather` that rocMLIR rejects.

With the `int4-weights` option, an anchor also takes the packed-int4
dequantize of its weights when they come from a constant or an argument:

- the filter of a 1x1 convolution (stride 1, no padding, one group), with a
  scale and zero point per tensor or per output channel (axis 0) and an even
  input-channel count;
- the B operand `[K, N]` of a `hip.matmul` or `hip.gemm` that does not
  transpose it, with a scale and zero point per tensor, per column (axis 1,
  `[N]`), or per block of K (axis 0, `block_size`, `[K / bs, N]`, with K a
  multiple of the block), and an even N.

The weights are signed int4 (signless `i8` storage) or unsigned int4 (`ui8`
storage); two nibbles share a byte along the innermost dimension. After the
trial passes, the pass splits the dequantize into
`(dequantize(w, 1) - dequantize(zp, 1)) * scale`. The kernel takes the
dequantize of the weights, the subtract and the multiply; the zero-point
dequantize runs once outside, because rocMLIR cannot pack an i4 value that a
broadcast reads. For blocked weights the kernel views the dequantized `[K, N]`
as `[K / bs, bs, N]`, broadcasts the `[K / bs, 1, N]` scale and zero point,
and views the result back; the dequantize itself stays per element, so no i4
value meets a broadcast. Both differences are of small integers, so the
weights equal those of the original dequantize exactly. HIP-to-TOSA then types
the packed argument as `i4` (from `i8`) or `ui4` (from `ui8`) with the same
bytes, and the dequantize casts it with `sitofp` or with rocMLIR's
zero-extending `unsigned_cast`; the signless rewrite later keeps the `ui4`
argument as `i4`. rocMLIR packs an i4 operand under only some perfConfigs, and
the default one is not among them for f32, so `CompilerDriver` and
`hip-rocmlir-compiler` set the option only when they autotune, which skips the
configurations that fail.

A rank-0 kernel operand is reshaped to rank 1 at the dispatch, and all such
reshapes in `main_graph` share one shape constant.

### Elementwise kernels

After the plans outline, each module that is still in `main_graph` becomes a
`rock.kernel` function with the `rock.nongemm` attribute, behind
`hip.rocmlir`, when `standalone-elementwise` is on and these conditions are
true:

- Every module op, other than a `tensor.empty` and a static reshape, is a
  pointwise op that `convert-hip-to-tosa` lowers, a TOSA-lowerable per-tensor
  dequantize or quantize, or a `hip.transpose`.
- The module has at least two ops that launch, so the kernel saves a launch.
  A static reshape does not launch.
- A module with more than one result has no result that is a transpose of a
  module input, through static reshapes only. rocMLIR cannot store such a
  result next to the other results of the kernel.

rocMLIR tiles an elementwise kernel over its flattened output, so a transpose
that moves the innermost dimension makes one side of the kernel access memory
with a stride. When the innermost dimension of the transpose input or output is
small, the tile still reads or writes a few contiguous streams. So before such
a module outlines, its boundary transposes of this kind leave the kernel and run
as HIP transposes when the input innermost dimension has at least 8 elements
(`peel-min-input-elements`) and the output innermost dimension at least 32
(`peel-min-output-elements`). These limits are where peeling starts to win in a
sweep of 2 to 256 elements on gfx1151; the crossover was the same for f16, f32
and i8.
The peeled transposes are:

- a result transpose, with the static reshapes around it, that only module
  results read; the kernel stores the value that the transpose read;
- an input transpose, with the static reshapes before it, of a module input;
  the kernel reads the transposed tensor.

The HIP transpose copies whole bytes and handles at most eight dimensions, so a
transpose of a sub-byte element (an `i1` mask) or of rank above eight stays in
the kernel. The remaining ops form the module again, and the conditions above
apply once more. The remainder can end up as HIP ops: when it saves no launch,
or when a peeled transpose leaves a result that only moves an argument. The
HIP elementwise kernels cover f16 and f32 up to rank four, and `hip.silu` has
no HIP runtime entry. A module therefore keeps its transposes when no compute
op is left, or when any remaining compute op has an operand or result outside
f16 and f32 up to rank four, or is a `hip.silu`.

A module input that comes from a chain of static, unit-stride slices and static
reshapes, with at least one slice, would otherwise run as a strided copy before
the kernel; a crop of a pixel-shuffle output is the common case. The module gets
its own copy of that chain and reads the chain's source, and rocMLIR folds the
slice into the kernel's loads. Another reader of the slice keeps the original.
A slice counts as a view, not a launch, when the module is checked again.
A slice with SSA offsets, sizes or strides stays outside, since in the module
those operands are kernel arguments, not constants. A chain that ends in a `ui8`
Where condition also stays outside: the kernel views that argument as `i8` only
when it reads the condition directly.

The inline scalar constants that the module reads are cloned into the kernel.
Any other module is inlined back. The rocMLIR compile does not autotune an
elementwise kernel, and outside strict mode (`HIPDNN_EP_STRICT`) a kernel that
fails to compile falls back to its HIP ops.

### Integer anchors

These ops become integer anchors:

- A `hip.qlinear_conv` with static shapes, inline constant parameters,
  weights and bias, a zero weight zero point and per-tensor activation
  parameters becomes `hip.quant_conv` (i8 x i8 to i32 on `x - 128` for a u8
  input, `x` for i8). It is followed by an i32 bias that folds in the
  zero-point correction `-(x_zp - offset) * sum(w)` over the taps that each
  output reads (`[1,K,1,1]` when every output reads the same taps,
  `[1,K,OH,OW]` at a padded border), an f32 multiply by
  `x_scale * w_scale / y_scale`, and a unit-scale `hip.quantize_linear` with
  the output zero point. A channel whose multiplier is below 2^-33 writes the
  output zero point for any i32 accumulator, so it gets multiplier 0 and bias
  0; its correction then cannot overflow (a quantizer can saturate the bias of
  a dead channel to INT32_MIN).
- A `hip.qlinear_matmul` with inline constant parameters and a zero B zero
  point takes the same form around `hip.quant_matmul`, with a `[1,N]`
  correction `-(a_zp - offset) * sum_k(b[k,n])`. B must be an inline constant
  only when that correction is not 0.
- A `hip.conv` of a per-tensor dequantized 8-bit input and dequantized i8
  weights (per tensor or per output channel, with a zero weight zero point),
  with no bias or a constant one, becomes `hip.quant_conv` on the integer
  operands, the same correction, an f32 multiply by `x_scale * w_scale`, and
  an f32 add of the dequantized bias. Its activation and quantize then become
  the epilogue. The weights must be inline only when the correction is not 0.

In the outlined kernel, a per-tensor quantize of an add or a mul of two
dequantizes becomes the QLinearAdd or QLinearMul formula of ONNX Runtime CPU,
with a unit-scale quantize: `a * rA + (b * rB + fixed)` with
`fixed = zC - fma(rA, zA, rB * zB)` (a constant `fixed + b * rB` for a
one-element constant B), and `(a - zA) * (b - zB) * (sA * sB / sC) + zC`. The
result is at most one unit from ONNX Runtime CPU for each quantize: a sum that
rounds at a half can differ by one unit where the compiler does not fuse a
multiply-add.

The QLinear ops with ui8 weights or a non-zero weight zero point are already
integer ops at this point (see `hip-rocmlir-prepare-quant` above). Any other
`hip.qlinear_conv` or `hip.qlinear_matmul` keeps its HIP kernel. A
`hip.quant_conv`, `hip.quant_matmul` or `hip.rocmlir_elementwise` that is
left after the outline fails the pass. `convert-hip-to-tosa` then makes the
unsigned integers in the kernel signless, because rocMLIR takes only signless
types, and its `unsigned_cast` custom op keeps the unsigned meaning.

That relabel is valid only when each op of the kernel keeps an unsigned
value's meaning (`isSignlessSafeUnderUnsigned`): views, casts, quantizes,
dequantizes, the quantized anchors, a ui8 Where condition, and a u8 or u16
Max, Min, Equal or Less, which `convert-hip-to-tosa` computes in i32. The
relabel itself treats a `tosa.equal` of two values of the same element type as
signedness-neutral, because equal bit patterns are equal either way. That is
the zero compare the Where converter emits for a ui8 condition, so a condition
computed inside the kernel (for example a float mask cast to BOOL) is relabeled
too instead of reaching rocMLIR as a ui8 `unsigned_cast` result, which
`arith.fptoui` rejects. A conv or gemm
kernel that rocMLIR rejects fails the compile, so the anchor fusion takes no
other op that reads or writes an unsigned value; such an op stays a HIP op
after the kernel.

### Gemm-elementwise-gemm

After the outline, two matmul or gemm kernels merge into one
gemm-elementwise-gemm kernel when the only result of the first kernel feeds
the A operand of the second gemm through pointwise ops and row-only reshapes
(no transpose), and the gates pass:

- Both gemms read an element type in `gemm-gemm-accel-types`. The EP fills
  the list with the types that rocMLIR accelerates on the detected
  architecture, and an empty list merges no pair.
- The shapes are a column-vector intermediate (n = 1, k <= 128, m <= 1024,
  g <= 64) or a skinny-k MLP bottom (m >= 98304, n >= 512, k <= 13,
  g <= 256).

## Attention in a kernel

A `hip.multi_head_attention` is read into one record, `AttentionDesc`
(`include/hip/Dialect/Hip/IR/AttentionDesc.h`), and everything after that
reads the record only: the support rule, the anchor planning, and the
conversion to TOSA.

A `hip.multi_head_attention` has two outcomes on the rocMLIR path. Either it
becomes one rocMLIR kernel that holds one `rock.attention`, or it
stays in `main_graph` and the HIP runtime kernel runs it, as without rocMLIR.
The support rule alone decides which. The fusion never splits the operation into matmuls and a softmax.

`describeRockAttention`
(`include/hip/Conversion/HipToTosa/HipToTosaLegality.h`, beside the other
rules of what `convert-hip-to-tosa` converts) is the one statement of the
supported set. It reads the operation through
`describeAttention` and then applies `rockAttentionUnsupportedReason`: all
shapes static; one result (no `present_key`, `present_value` or `qk`); no past,
`cache_indirection` or id mask; a rank-1 `key_padding_mask` of lengths only
(not lengths and offsets); `unidirectional` only with as many queries as keys.
The rule reads nothing of rocMLIR, so the fusion and `convert-hip-to-tosa`
both call it.

Not every ONNX `MultiHeadAttention` reaches the fusion as a
`hip.multi_head_attention`. The import turns the decoder forms of
`lib/Conversion/OnnxToHip/MultiHeadAttentionConversion.cpp` into `hip.gqa`:
the forms with a past, and the full-history form (a rank-4 `attention_bias`
of the element type of the query, rank-3 key and value of one type, no
projection bias, `key_padding_mask` or past, one result, not
`unidirectional`). `hip.gqa` is not an anchor, so these run on its runtime
kernel on the rocMLIR path as well, also where the shapes are static and a
`rock.attention` could compute them. `GQA_FORMS` in
`test/numeric/tests/test_mha_rocmlir.py` pins that route.

`hip-fuse-rocmlir-anchor` makes an operation an attention anchor when
`describeRockAttention` accepts it, its result buffer is a `tensor.empty`, and
the `attention` option is on. Every such operation is taken. The kernel
arguments keep the operand order,
each value once (one value read as query, key and value is one argument), and
the i32 `key_padding_mask` is a kernel argument. The kernel is named after
its ops, for example `mlir_transpose_multi_head_attention_add_<n>`.

### Around the operation

An attention anchor is planned by the same steps as a convolution or a matmul
anchor ([Input views](#input-views), [Epilogue](#epilogue),
[Prologue](#prologue), [Outline](#outline)), with these operand roles:

- The query, key and value are activation operands, also when one operand
  packs two or three of them. Each takes input views (transposes, static
  reshapes, unit-stride slices, constant expands) and a pointwise prologue: a
  module that only the anchor reads, or a single unary op, a cast or a
  dequantize included. rocMLIR computes it as an input fusion of
  `rock.attention`.
- The projection bias, the key padding mask and the attention bias take input
  views only. A pointwise op on one of them stays outside the kernel.
- The result takes the epilogue of any float anchor: transposes and static
  reshapes, and the modules that keep its shape, such as a residual add with
  another tensor, a bias add, an activation, a cast or a quantize. rocMLIR
  computes them as output fusions; they are legal because the kernel never
  splits the keys (`splitKV = 1`). A result with a reader outside the kernel
  next to its epilogue is one more kernel result. A slice or a broadcast of
  the result stays outside, as after any anchor.

A projection matmul or gemm next to the operation is an anchor of its own:
rocMLIR has no kernel of a gemm and an attention, and no kernel holds two
anchors. The two plans share the ops between them by the rules above, which
hold for any two anchors:

- A view outside a module goes to the anchor that reads it, which reads it
  through its transform maps at no cost. The attention kernel thus reads the
  reshape and the transpose after a Q, K or V projection, and an output
  projection reads the transpose of the attention result.
- A pointwise module goes to the epilogue of the anchor that produces its
  input, which computes it once, and not to the prologue of the anchor that
  reads it. A bias add after a projection is in the projection kernel, and a
  residual add after an output projection is in that kernel. A view inside
  such a module goes with it.
- The attention kernel takes a pointwise prologue only when no anchor
  produces its input, or when that anchor declined it (a matmul that relies
  on split-K takes only linear ops).

The prologue load budget is the one of every anchor, with the reload count of
an attention: one for each tile of 128 queries. An add of two full-size
tensors on the key thus joins up to 512 queries (two loads on each of four
reloads), and a dequantize or a quantize joins up to 1152 queries. A module
with one input always joins.

A view costs the kernel nothing in tuning. A pointwise prologue makes rocMLIR
record `rock.input_fusions`, which excludes the kernel from rocMLIR's
per-problem tuning table (`classifyQuickTuningFunction`). The operation alone
is already outside that table when it has a projection bias (an add on each
of Q, K and V, so an input fusion) or key lengths (`lastValidKVIndex`), as
the attention of an encoder block has. The benchmark of the autotuner fills
the kernel argument behind `lastValidKVIndex` with the number of keys
(`autotuneKeyCountArguments`), so that every key tile runs; the small random
integers of the other integer arguments would run no tile or only the first. The autotuner of the compile still
searches the perfConfigs of the kernel by benchmark. A pointwise prologue is
therefore taken under the load budget alone.

The passes before the anchor fusion (`hip-merge-sibling-matmuls`,
`hip-hoist-pointwise-over-views`, `hip-rocmlir-pre-fusion`) do not count an
attention as an anchor: they do not read the `attention` option. Q, K and V
projections of one activation therefore stay three matmul kernels in front of
an attention.

### Kernel lowering and fallback

An attention kernel goes down the same ladder as every kernel, hip to TOSA to
rock, in two steps:

```text
hip.multi_head_attention                              (kernel from the fusion)
  -> convert-hip-to-tosa      lib/Conversion/HipToTosa/AttentionToTosa.cpp
tosa.custom "attention" + TOSA views and pointwise ops    (pure TOSA)
  -> tosa-attention-to-rock   lib/Compiler/RocMlir/TosaAttentionToRock.cpp
rock.attention + TOSA views
  -> rocMLIR high-level pipeline
```

TOSA has no attention operator, and rocMLIR's own conversion finds an
attention by matching the pattern of two matmuls around a softmax. A kernel of
this fusion does not rely on that match: `convert-hip-to-tosa` states the
attention in one `tosa.custom` op, and `tosa-attention-to-rock` turns that op
into the `rock.attention` it describes. After `convert-hip-to-tosa` a kernel
holds no hip op and no rock op. `tosa-attention-to-rock` runs in
`runRocMlirHighLevelPipeline` (`RocMlirKernelCompiler.cpp`), directly in front
of rocMLIR's high-level pipeline, and is built only with rocMLIR.

`convert-hip-to-tosa` converts exactly the operations `describeRockAttention`
accepts. Any other attention in a kernel fails the conversion; the fusion
outlines no such operation. It is the one converter of
`hip.multi_head_attention`, in every flow that runs `convert-hip-to-tosa`
(the kernel compile, `rocmlir-pipeline`, `hip-mlir-opt --convert-hip-to-tosa`).

#### The attention op

The op and its attributes are the whole contract between the two steps
(`include/hip/Conversion/HipToTosa/TosaAttention.h`). The second step reads
nothing else: no hip op and no `AttentionDesc`. It can therefore move into
rocMLIR as it is, if rocMLIR takes the op as an entry of its own.

The op holds what one attention kernel computes, on groups `G` = batch times
heads: the product of Q and K, the arithmetic on the scores, the softmax and
the product with V. Everything that prepares an input or shapes the result is
ordinary TOSA around the op.

| | |
|---|---|
| `operator_name` | `attention` |
| `domain_name` | `hip` |
| `implementation_attrs` | `v1;scale=<number>;keys=rows\|columns;causal=0\|1;factor=none\|<shape>;terms=none\|<shape>,...;last_valid_key=0\|1` |
| Result | `[G, S, Hv]`, the element type of the queries |

| Input | Shape | Meaning |
|---|---|---|
| 1 | `[G, S, H]` | The queries. |
| 2 | `[G, T, H]` with `keys=rows`, `[G, H, T]` with `keys=columns` | The keys. |
| 3 | `[G, T, Hv]` | The values. |
| next, when `factor` is a shape | broadcasts to that shape | A tensor the scores are multiplied by. |
| next, one for each shape of `terms` | broadcasts to that shape | The tensors added to the scores, in order. |
| last, when `last_valid_key=1` | `[G]`, i32 | The inclusive index of the last valid key of each group. |

```text
score  = f32(Q . K) * scale * factor + term_1 + term_2 + ...
causal:          a key behind the query (t > s) is masked
last valid key:  a key behind the index is masked
result = softmax over the unmasked keys(score) . V
```

Q, K, V and the result have one float type (f16, bf16 or f32). The scores,
the factor, the terms and the softmax are f32 for every one of them; this is
part of version 1 and has no field. A factor or a term has any of these
float types and is widened; the second step refuses a wider type (f64), which
it would have to narrow.

A `<shape>` is the extents joined by `x` (`2x4x8x6`). It is the view of the
scores that the factor or term broadcasts to: the scores themselves
`[G, S, T]`, the scores per batch entry and head `[B, N, S, T]`, or a window
view such as `[B/W, W, N, S, T]`. The input has the rank of the shape, and
each of its dimensions equals that of the shape or is 1. The shape is in the
attributes because TOSA has no broadcast that is a view: the second step
broadcasts with a `rock.transform`. A term that needs no broadcast is given as
`[G, S, T]`.

The text has exactly seven fields in this order, separated by `;`, without
spaces, and each value has one spelling (`scale` is the shortest decimal
number that reads back as the same f32). `TosaAttentionAttrs` in that header
is the only encoder and decoder. The decoder refuses any other text: another
version, a missing, repeated, reordered or unknown field, a second spelling of
a value. `tosa-attention-to-rock` also checks the op against its attributes
(the number of inputs, the shapes and element types) and fails with a
diagnostic on the op, with the kernel unchanged, when they do not fit.

#### What is in the op and what is around it

| Feature of the description | In TOSA (`convert-hip-to-tosa`) | In rock (`tosa-attention-to-rock`) |
|---|---|---|
| Q, K, V (separate, packed QKV, packed KV, K/V split into heads) | Views to `[B*N, S, H]`, `[B*N, T, H]`, `[B*N, T, Hv]` in front of the op; a packed operand is sliced. | `keys=rows` sets `kTransposed`. |
| Projection bias | `tosa.add` of the bias slice on Q, K and V before the views to groups (Q only when K and V arrive split into heads). | |
| Scale | `scale`. | Multiplication of the scores by a constant in the pre-softmax body. |
| f16 / bf16 | | The body widens the scores to f32 before the scale; `softmaxType = f32`. |
| Score terms (`attention_bias` `[B\|1, N\|1, S, T]`) | One term input each, reshaped to the rank of its view of the scores. | A broadcast view to that shape and on to `[G, S, T]`; one body input each, added after the scale in order. |
| `key_padding_mask` lengths `[B]` with a `mask_filter_value` that masks: at most -10000, which includes the default, the lowest float and -inf | `max(length, 1) - 1`, once per head: the last input. | `lastValidKVIndex`. |
| Other `key_padding_mask` (`[B, T]`, `[B, S, T]`, lengths with a filter value above -10000) | `tosa.select(keep, 0, mask_filter_value)` in f32, the last term. A finite filter value beyond 2^127 in magnitude is given as 2^127 with its sign. | As any term. |
| `unidirectional` with more than one query | `causal=1`. | The `causal` attribute. |

A flag mask is thus no feature of the op: it is a term that TOSA computes.
The views to the groups are outside the op so that the anchor planning and
rocMLIR treat them as the views of any kernel input.

**Native masks.** The causal mask and the key lengths are the features of
`rock.attention` that save work: the kernel skips the key tiles behind the
last query of a block, and it ends its loop over the keys at the last valid
one. Every `unidirectional` operation and every operation with key lengths
and a masking filter value uses them, next to any other mask or score term.

The kernel masks by dropping a key. The operation masks by arithmetic: it
writes the lowest float in place of the mask value of a key behind the query,
and it adds `mask_filter_value` to the score of a padded key. The two are the
same attention in every row that keeps a key, that is, a key the query sees
whose score stays above the masked ones:

- A key behind the query holds the lowest float, and exp(lowest - s) is 0 for
  every score s of a kept key.
- A key behind the length holds its score plus the filter value. With a
  filter value of at most -10000 its weight is 0 in f32 unless its score is
  about 10000 above the best valid key, which no model that masks with such
  a value produces. A filter value above -10000 is arithmetic on the scores
  and stays a term.

**Rows without a visible key.** The two differ only in a row whose every
visible key is masked. The arithmetic of the operation then gives the weight
of the row to keys that the masks exclude; the kernel does not. Such a row
has no meaning in either result: it is the row of a padded position, or of a
batch entry without a key. These are the known differences from ONNX
Runtime, and `TestRowsWithoutAVisibleKey` in
`test/numeric/tests/test_mha_rocmlir.py` holds one input for each:

| Row | ONNX Runtime | Kernel |
|---|---|---|
| `unidirectional`; every key up to the query holds -inf, from an `attention_bias` or from flags with a -inf filter value | The keys behind the query take the weight: their lowest float is the highest score of the row. For S = T = 2, Q = K = 0, V = [1, 3] and a bias of [-inf, 0] in the first row, the first result is 3. | Zeros (the first result is 0). The kernel guards a fully masked row when it has a term. |
| `unidirectional`; every key up to the query holds the lowest float, from an `attention_bias` or from flags with the lowest float as the filter value | Those keys and the keys behind the query share the weight. | The softmax of the keys up to the query. With an `attention_bias` at the lowest float: zeros, see the next paragraph. |
| Key lengths; a batch entry of length 0 or below | The softmax of the unmasked scores over all keys, NaN with a -inf filter value. | The entry attends to key 0: the index is `max(length, 1) - 1`, because the kernel reads it as an unsigned number. |
| Flags with a -inf filter value, not `unidirectional`; every key padded | NaN. | Zeros. |

Matching the first two rows needs the causal mask as a term of the scores
(-2^127 for a key behind the query) in place of the `causal` attribute. An
`attention_bias` is a run-time tensor, so that would take the causal mask of
the kernel from every `unidirectional` operation with an `attention_bias` or
a key padding mask, and from the key lengths their index, to change rows
that carry no information. The kernel's masks are kept, and every row with a
visible key is exact.

**Mask values at the top of the float range.** The kernel multiplies every
score by log2(e) before it subtracts the row maximum, so a score beyond
`FLT_MAX / log2(e)` is infinite there, and a row that holds only such scores
is a fully masked row (zeros) and not a softmax of equal scores. The lowest
float is a usual filter value. A finite mask value beyond 2^127 in magnitude
is therefore given to the kernel as 2^127 with its sign (`kMaskLimit`). The
result is the one of the operation for every row whose scores without the
mask are below 2^102 in magnitude: f32 absorbs such a score in the mask value
and in 2^127 alike, so the masked scores of a row are equal with both values,
and they are more than 2^126 away from every unmasked score, which is a
weight of zero with both. A row whose keys are all padded by flags is thus
the uniform softmax that the operation gives. A score term from the model
(`attention_bias`) is a run-time tensor and is not limited: a value of it
beyond `FLT_MAX / log2(e)` masks its key as -inf does, which differs from
the operation only in a row where every key holds such a value.

**Features of `rock.attention` that are not used yet.**

| Feature | What it would carry |
|---|---|
| `prefixOffset` with `causal` | `unidirectional` with `past_key` / `past_value`: the offset is the past length. The operation is refused today (a key/value cache). |
| `lastValidKVIndex` on a cache buffer | A shared key/value buffer with `past_sequence_length`. |
| `numHeadsQ` / `numHeadsKV` | Grouped-query attention. `hip.multi_head_attention` has one head count; `hip.gqa` is not an anchor. A `hip.gqa` anchor would also take the `MultiHeadAttention` forms that the import turns into `hip.gqa`. |
| `slidingWindowLookBack`, `causalLookBack` | A window on the keys. The operation has no such attribute; a window arrives as a mask. |
| `splitKV` and the `lse` result | Flash decoding of one query over a long cache. |
| `qTransposed`, `vTransposed`, `oTransposed` | Only `kTransposed` is set; the other layouts are views around the op. |

#### Fallback

When rocMLIR rejects an attention kernel, every op of the kernel goes back to
`main_graph` as the fusion found it: the operation, which the HIP runtime
kernel then runs, and the views and pointwise ops the kernel took, which run
as HIP ops. This
covers a failure of `tosa-attention-to-rock` or of the rocMLIR high-level
pipeline, of the compile, and of a deferred compile of the autotuner (no
candidate compiles or runs). The other kernels of the module keep their
binaries. The fusion report gets a `{"kind":"fallback"}` record with the
kernel name and the failed stage. In strict mode (`HIPDNN_EP_STRICT`) the
failure fails the module instead.

## Options

`arch` and `gemm-gemm-accel-types` describe the target.
`standalone-elementwise`, `int4-weights` and `attention` are the fusion
switches.

| Option | EP value | Effect |
|---|---|---|
| `arch=<gfx>` | detected | Stamps `rock.arch` on each kernel. |
| `gemm-gemm-accel-types=<types>` | detected | The element types for the gemm-gemm gate. |
| `standalone-elementwise=<bool>` | `true`; `false` with `HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE=1` | Outlines a module that no anchor takes as an elementwise kernel. |
| `int4-weights=<bool>` | on when rocMLIR autotuning is on | Takes packed-int4 weight dequantizes into the kernel. |
| `attention=<bool>` | `true`; `false` with `HIPDNN_EP_ROCMLIR_NO_ATTENTION=1` | Outlines every supported `hip.multi_head_attention` into a rocMLIR kernel. `false` keeps every such operation on the HIP runtime kernel, to compare the two paths. |

## Tests and tools

- `test/lit/Dialect/hip-fuse-rocmlir*.mlir` check the kernels of the whole
  fusion. `hip-fuse-rocmlir-elementwise.mlir` checks one grouping rule in each
  test, and `hip-fuse-rocmlir-anchor.mlir` checks the planning rules.
  `hip-rocmlir-pre-fusion.mlir` checks each pre-fusion rule, and that
  the fusion absorbs the slices it makes.
- `test/lit/Dialect/hip-fuse-rocmlir-attention.mlir` checks which attention
  forms the fusion outlines, the kernel it makes, and the `attention` option.
  `hip-fuse-rocmlir-attention-neighbours.mlir` checks each view, prologue and
  epilogue the attention kernel takes or leaves, and how it shares the ops
  with a projection matmul on each side.
- `test/lit/Conversion/hip-to-tosa/test_mha.mlir` checks the TOSA that
  `convert-hip-to-tosa` writes for each form of the operation: the inputs of
  the attention op in their order, its `implementation_attrs`, and the ops
  around it. `test/lit/Conversion/tosa-to-rock/test_attention.mlir`
  checks the `rock.attention` that `tosa-attention-to-rock` makes of the op
  for each setting, and the diagnostic for each kind of op that breaks the
  contract (it needs a build with rocMLIR: lit feature `hip_rocmlir`).
- `test/unit/test_tosa_attention_attrs.cpp` (`TosaAttentionAttrsUnit`) checks
  that the attributes of the attention op survive encode and decode, and that
  the decoder refuses every other text.
- `test/unit/test_rocmlir_attention_lowering.cpp` (`RocMlirAttentionLoweringUnit`)
  takes each supported attention form to one TOSA attention op, one
  `rock.attention` and a kernel binary without a GPU, and checks that each
  unsupported form is refused.
- `test/unit/test_rocmlir_attention_kernel.cpp` (`RocMlirAttentionKernelUnit`)
  takes an attention, alone and with views, a prologue and an epilogue, from
  the fusion to its embedded binary. It checks that the kernel reaches rocMLIR
  as one `rock.attention` with the expected input and output fusions, and that
  a rejected kernel puts every one of its ops back, or fails the module in
  strict mode.
- `test/numeric/tests/test_mha_rocmlir.py` runs each supported form on the GPU
  against ONNX Runtime CPU and asserts from the fusion report that it ran as
  one attention kernel. `test_mha_rocmlir_neighbours.py` does the same for
  graphs with views and pointwise ops around the operation and with projection
  MatMuls on each side, and asserts which ops the attention kernel holds.
- `HIPDNN_EP_ROCMLIR_PRE_FUSION_DUMP=<dir>` writes the IR that the fusion
  reads, with the fusion options on its first line, so that
  `hip-mlir-opt --hip-rocmlir-fusion` replays the fusion without a GPU.
- `HIPDNN_EP_ROCMLIR_DUMP_IR=hip|tosa` (case-insensitive) is the provider's
  counterpart of `hip-rocmlir-compiler --dump-hip` and `--dump-tosa`. `hip`
  writes the hip MLIR after the ONNX->HIP head and this fusion. `tosa` writes
  the hip->tosa conversion of the whole module, a clone that only this dump
  pays for. The file goes to the current working directory as `hip.<N>.mlir` or
  `tosa.<N>.mlir`. `HIPDNN_EP_IR_DUMP_PATH` does not show these stages: it is
  attached to the tail pass manager only. ORT can compile more than once per
  session, so each compile that dumps takes the next sequence number `<N>`,
  counted across both kinds. Any other value is reported and ignored. A dump
  that cannot be written is reported and the compile goes on.
- `HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW=<file.json>` is the provider's
  counterpart of `hip-rocmlir-compiler --enable-problem-cache-rw`. The file is
  the external problem cache for the compile's autotune, and once the kernels
  are embedded the winners the search benchmarked are merged into it (tiles
  borrowed from the file are not written back). It is one table across
  compiles, so unlike the dumps its path is not numbered. It needs autotune on;
  with `HIP_ROCMLIR_SKIP_BENCHMARKING` it is ignored and says so. The file is
  checked before the compile: one the rewrite would refuse (not a LUT, another
  `gpu_arch`, malformed, read-only, not a regular file, in a directory it
  cannot write to, or a `.fb`) is reported, then neither read nor updated, and
  the compile goes on. A failed write is reported the same way.
- `HIPDNN_EP_ROCMLIR_NEAREST_CONFIG=1` lets a problem-cache miss borrow the
  tile of the nearest measured problem of the same kernel kind, instead of
  searching. It is off by default, so the shipped LUT and an external problem
  cache answer only for identical problem strings. `hip-rocmlir-compiler` reads
  the same variable and also takes `--enable-nearest-config` for one run.
- `HIPDNN_EP_ROCMLIR_FUSION_REPORT=<file>` (pipeline option `report`)
  appends one JSON line for each kernel and each host function. Two runs make
  the same kernels when their records are equal as multisets.
- `HIPDNN_EP_ROCMLIR_VERBOSE=1` prints the autotune progress to stderr: one line
  per candidate and kernel, the nearest-tune and compile summaries, and at the
  end the perfConfig compile and benchmark wall times, as
  `hip-rocmlir-compiler --verbose` does. The HIP-to-LLVM time is not printed,
  since the provider lowers the module later in the tail.
