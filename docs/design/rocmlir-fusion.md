<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# rocMLIR kernel fusion

The rocMLIR path outlines each convolution, matmul and gemm of `main_graph`,
together with the pointwise ops and views around it, into one `rock.kernel`
function. A `hip.multi_head_attention` is an anchor of the same kind, and so
is an attention that reaches the compiler as separate ops.
`main_graph` calls the kernel through `hip.rocmlir`, and `convert-hip-to-tosa`
lowers the kernel body to TOSA for the rocMLIR compiler (an attention becomes
one `tosa.custom` op, see [Kernel lowering and fallback](#kernel-lowering-and-fallback)).
This document describes how the fusion chooses the ops of each kernel.

## Pipeline

`addRocMlirFusionPasses` (`lib/RocMlir/Transforms/Pipelines.cpp`) builds the
fusion for the EP, `hip-rocmlir-compiler`, `rocmlir-pipeline` and the
`hip-rocmlir-fusion` pipeline of `hip-mlir-opt`:

```
func.func(hip-fuse-rocmlir-attention)   (only with attention=true; chooses the attention anchors)
func.func(hip-rocmlir-merge-sibling-anchors)
func.func(hip-rocmlir-max-pool-as-views)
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

## hip-rocmlir-merge-sibling-anchors

This pass is a copy of the generic `hip-merge-sibling-matmuls`, so that the
rules on which ops join can differ per flow.

Matmuls, gemms (with or without `transB`), 4-bit matmul_nbits ops and ungrouped
convolutions that apply constant weights to one activation become one op over
the weights concatenated along N (a convolution's output channels), and each
result becomes a `tensor.extract_slice` of the merged result (a channel slice
for a convolution). Convolutions must have equal kernel shape, strides, pads and
dilations. The slices are strided views, so the merge pays only when the
readers take them in place. A sibling therefore joins only in the entry block of
`main_graph`, and only when its one reader is an anchor (an attention anchor
included, see [Around the operation](#around-the-operation)), through fusable views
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

The merge leaves no pointwise work on a slice that the member's own kernel
would have computed once. An op that only one member applies cannot be the
epilogue of the wide op (an epilogue keeps the result's shape), so on the slice
it becomes a prologue of the reader, which recomputes it on every reload of
that operand. A member's own multiply, divide or negate by a scalar constant,
such as the scale on the Q projection in front of an attention, is therefore
folded into that member's rows of the merged weights (its output channels for
a convolution) and into its part of the merged bias. The exact condition:

- A scale op is a `hip.neg`, a `hip.mul` of the data by a scalar factor on
  either side, or a `hip.div` of the data by a scalar factor, in the member's
  element type. A scalar factor (`getScalarFactor`, shared with the attention
  region reader) is a rank-0 constant, or the `hip.reciprocal` of one, which
  is how an imported division by a constant arrives: a multiply by the
  reciprocal of c folds as a division of the weights by c. A reciprocal left
  with no reader is removed.
- Position: a scalar scale commutes with every op that only moves elements.
  From the member's result, the pass walks the chain of single-reader ops:
  `tensor.expand_shape`, `tensor.collapse_shape` and `hip.transpose` are
  passed over and stay where they are, scale ops are folded, and the first
  other op, or a value with a second reader, ends the walk. A 3-D projection
  that the import gives as a 2-D gemm and a reshape thus folds the scale
  behind the reshape.
- The ops shared by all members still run on the merged result. The walk
  starts after them, and only when every shared op is a scale op too. Scalar
  scales commute, so scaling the member's rows is then the same as scaling
  after the shared ops. After a shared op that is not a scale (an add, a
  Relu), nothing folds: the member's ops stay on its slice as before.
- The ops that end the walk stay on the slice, unless, with the scales gone,
  every member now applies them the same way (a member's scale before a Relu
  that all members apply): then they run on the merged result.
- Members of `hip.matmul_nbits` (packed integer weights) never fold, and
  f64 members do not either: the scaled weights are computed in double,
  which cannot show the underflow of an f64 product, and no kernel takes an
  f64 member.

**Folding a member's scale: the guard.** The graph computes the product,
then each scale step, and rounds to the element type after each one. The
fold scales the weights once. The two agree to the last bit of a rounding
(see below) as long as neither overflows or underflows where the other does
not. A member's scale therefore folds only when all three hold, and
otherwise the member keeps its ops:

1. Factors. Every factor is finite and non-zero as the graph computes it.
   The graph rounds a `hip.reciprocal` to the element type, and that
   rounding must neither overflow nor underflow. In f16 the reciprocal of
   2^-16 is an infinity, so the graph gives an infinity where a weight of
   2^-5 divided by 2^-16 would give 2048; the reciprocal of 40000 is a
   subnormal number that is off by 0.1 percent.
2. Steps. Take the product of the factors up to each step, in the order of
   the graph (the shared scales, then the member's own) and in the order of
   the fold (the member's own as one factor of the weights, then the shared
   scales). Each such product lies, in magnitude, between 1 and the product
   of all factors. A value that is in range before the scales and after them
   is then in range at every step, with and without the fold. "Times 4,
   times 1/8" does not fold: in f16 a result of 40000 overflows in the
   middle, where weights scaled by 1/2 give 20000. The member's own factor,
   which goes into the weights in front of the sum, has a magnitude of at
   most 1: with activations [2^64, 2^64, 1], f32 weights [1, -1, 1] and a
   scale of 2^64 the graph sums to 1 and scales to 2^64, and weights of
   2^64 would sum two infinities of opposite sign. The scales of an
   attention shrink (1/sqrt(d), d^-1/4, 0.35, a division by 3); one above 1
   stays on its slice. One shrinking step, and a negation next to it, always
   pass.
3. Weights and bias. No finite element becomes infinite. An element may
   underflow (it is rounded in the subnormal range, where it loses bits, or
   it becomes zero) only when its output column holds a scaled weight that
   is a normal number. The element is then off by at most half the smallest
   subnormal number, which is no more than the rounding of that normal
   weight, so the column keeps the precision the fold has everywhere. Real
   f16 weights hold a few elements near zero, and they fold. A column whose
   weights are all below the normal range does not: with 16 f16 activations
   of 32768 and weights of 2^-14, a scale of 2^-11 gives 0.015625 in the
   graph, and weights of 2^-25 would round to zero.

The guard compares constants; the pass does not know the range of the
activations. A scale below 1 can therefore give a finite result where the
unscaled product of the graph overflows the element type: with an f16
activation of 40000, a weight of 2 and a scale of 0.5 the graph gives an
infinity (the product 80000 is rounded to f16 before the scale), and the
folded weight of 1 gives 40000, which is the value of the model in exact
arithmetic. The fold keeps that case: a guard would have to refuse every
scale below 1, which is every scale the fold exists for (1/sqrt(d), d^-1/4),
and the infinity is an artefact of where the graph rounds, not data. This is
the same contract as the f32 scores of an attention kernel, which stay
finite where an f16 MatMul of the graph overflows. In the other direction
the fold changes nothing: where the graph gives a finite, non-zero result,
the fold gives it to the last bit of a rounding. A factor of at most 1
cannot enlarge a product or a partial sum, so the sum of the scaled weights
is finite wherever the sum of the graph is.

The new weights are computed in double and rounded once to the element type;
a divide divides each weight rather than multiplying it by a rounded
reciprocal. When the scale is a power of two the result is exact; otherwise
the merged product can differ from the unmerged one in the last bit, because
the rounding happens on the weights and not on the product.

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

- an anchor (an attention anchor included);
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
`hip.multi_head_attention` that `convert-hip-to-tosa` converts and that
`hip-fuse-rocmlir-attention` chose is an anchor too
(see [Attention in a kernel](#attention-in-a-kernel)); its i32
`key_padding_mask` is a kernel input. A `hip.rocmlir_attention` (see
[Attention in pieces](#attention-in-pieces)) is an attention anchor of the same
kind. The pass makes a plan for every anchor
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
each workgroup reads every key and value, so K and V are reloaded once for
each query tile. The planner counts this as the number of query tiles of 128
(1 for up to 128 queries). Q is a different case: a workgroup loads its
query tile again for each tile of keys, unless rocMLIR holds the tile in
registers, which it does only when the head dim equals the tuned `kPerBlock`
(`prefetchQTile` in rocMLIR's `GridwiseAttnToBlockwise.cpp`). A prologue on Q
is thus free when the tile is held and repeated once per key tile when it is
not. For a conv of dequantizes they are the
integer input and weights. The search continues through the input views and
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

A static integer nearest upsample whose only user is a convolution input
(`hip.conv`, `hip.quant_conv`, or `hip.qlinear_conv`, or a view the kernel
absorbed in front of it, such as a crop of the upsampled rows; only absorbed
views are walked, so an upsample behind a pointwise op keeps its `hip.resize`),
or an op of the kernel's epilogue (the upsampled operand of the Add that joins a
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

An attention reaches the fusion in one of two forms: as a
`hip.multi_head_attention`, or as the separate ops an exporter emitted, which
`hip-fuse-rocmlir-attention` wraps in one `hip.rocmlir_attention` (see
[Attention in pieces](#attention-in-pieces)). Both are read into one record,
`AttentionDesc` (`include/hip/Dialect/Hip/IR/AttentionDesc.h`), and everything
after that reads the record only: the support rule, the anchor planning, and
the conversion to TOSA.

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

`hip-fuse-rocmlir-attention` chooses the attention anchors, once, before any
other pass of the fusion, and states the choice in the IR: an attention in
pieces becomes a `hip.rocmlir_attention`, and a `hip.multi_head_attention`
gets the unit attribute `hip.rocmlir_anchor` when `describeRockAttention`
accepts it and its result buffer is a `tensor.empty`. Every such operation
is taken. Of the attentions in pieces it chooses the ones for which a kernel
pays (see [When an attention kernel pays](#when-an-attention-kernel-pays)); a
declined attention in pieces keeps its ops.
`isAnchorOp`
(`include/hip/Dialect/Hip/Transforms/FusionAnchor.h`) is the one notion of an anchor
for every pass after it, and it counts these two. `hip-fuse-rocmlir-anchor`
outlines them with the `attention` option on, and removes the attribute: it is
on no operation after the fusion. The kernel arguments keep the operand order,
each value once (one value read as query, key and value is one argument), and
the i32 `key_padding_mask` is a kernel argument. The kernel is named after
its ops, for example `mlir_transpose_multi_head_attention_add_<n>`; a
`hip.rocmlir_attention` contributes the one name `attention`.

### When an attention kernel pays

The support rule says which attentions a kernel can compute. For a
`hip.multi_head_attention` it is the whole choice: every operation the
support rule accepts becomes a kernel, and every other one stays a HIP op for
the HIP runtime kernel, as without rocMLIR. Which forms the runtime kernel
runs plays no part in the choice.

For an attention in pieces, whether the kernel is the faster way is a second,
separate rule: `chooseAttentionKernel`
(`include/hip/RocMlir/Transforms/RocMlirAttentionProfit.h`), a function of
the `AttentionDesc` and of three facts of the target. `hip-fuse-rocmlir-attention`
asks it once for each attention a kernel can take; for a
`hip.multi_head_attention` it answers "taken" with the reason `supported`,
and for an attention in pieces it applies the rule below.

A kernel pays when all three conditions hold (`attentionKernelProfit`):

1. **Its workgroups fill the device.** An attention kernel runs one workgroup
   for each tile of 32 queries of each group (`G` = batch entries times
   heads), and each workgroup walks every key:
   `workgroups = G * ceil(S / 32)`. The kernel pays when
   `workgroups >= compute units`: one workgroup for each compute unit at
   least. With fewer, part of the device is idle
   while each workgroup walks all `T` keys, and the alternative (two products
   that tile over `S` and `T`, and a softmax) uses the whole device.
2. **Its scores are half precision, or do not fit the cache.** What the
   kernel saves is the memory traffic of the scores `[G, S, T]`, which it
   never stores and the alternative writes once and reads twice. For f32 the
   kernel pays when `G * S * T * 4 bytes > last-level cache`; f32 scores that
   stay in the cache cost the alternative little, and its f32 products are
   the faster ones. f16 and bf16 always pass this condition.
3. **Its elements are half precision, or its heads are narrow.** Both ways
   multiply `G * S * T * d` elements twice (`d` is the head dimension). The
   kernel does it with a small tile, 32 or 64 queries and 32 keys, because
   one workgroup holds the scores of its tile, the running softmax and a part
   of the output row in registers. The two products use tiles of 64 to 256,
   which load each element fewer times. This loss is per product, so it grows
   with `d`. The scores the kernel saves do not grow with `d`. On an arch
   without matrix instructions for f32, an f32 kernel pays up to a limit of
   `d` that is measured per chip: 128 on gfx1151, 64 on gfx1200 and gfx1201,
   48 on gfx1152 and gfx1170. Every other chip takes 64.
   A wider head still gets the kernel when its scores are larger than 1 GiB
   (`kMaxStoredScoreBytes`): the alternative holds the scores twice, before
   and after the softmax, and a device with little memory must not fail for
   speed.

The target facts are the compute units of the device (the count stamped as
`rock.num_cu`), the last-level cache of the arch (rocMLIR's chip table,
`getRocMlirLastLevelCacheBytes`) and the widest f32 head of the arch
(`getRocMlirMaxF32HeadDim`). A fact that is not known is 0, and its
condition then declines nothing: with no device, or a compile for another
chip than the device, the compute units are unknown and only the two
conditions on f32 apply. The rule declines a kernel only on evidence that the
alternative is faster on this target.

**Profitability only chooses between two alternatives that both work.**
The ops of an attention in pieces always run without the kernel (two matmul
kernels and a softmax), so a kernel that does not pay is declined, and the
graph is planned exactly as with `attention=false` for that attention.

- `force-attention` (`HIPDNN_EP_ROCMLIR_FORCE_ATTENTION=1`) takes every
  attention in pieces a kernel can take. It changes nothing for a
  `hip.multi_head_attention`, which is taken without it.
- `attention=false` (`HIPDNN_EP_ROCMLIR_NO_ATTENTION=1`) stays the master
  switch: no attention kernel at all, every `hip.multi_head_attention` on the
  HIP runtime kernel and every attention in pieces as its ops.

The fusion report holds one record for each attention a kernel can take,
before the `main_graph` record of the compile:

```json
{"kind":"attention","op":"hip.rocmlir_attention","decision":"declined",
 "reason":"its 8 workgroups do not fill 20 compute units",
 "groups":8,"queries":1,"keys":1500,"head":64,"type":"f32",
 "workgroups":8,"score_bytes":48000,"compute_units":20,"cache_bytes":33554432,
 "max_f32_head":128}
```

#### Measurements behind the rule

The rule was measured on both anchors; it now applies to the attentions in
pieces only, and every supported `hip.multi_head_attention` is taken whatever
its row says. All on one device: gfx1151, 20 compute units (`rock.num_cu`),
32 MiB last-level cache. Each row is one model, timed with every attention
forced into a kernel and with `attention=false` (quick tuning in both, two repeats
in both orders, spread at most 1.4%). The ratio is the latency without
attention kernels over the latency with them, so above 1 the kernels win.

| Attentions of the model (G, S, T, type) | Workgroups | f32 scores | Ratio, all forced | Rule |
|---|---|---|---|---|
| 12, 128, 128, f16 (text encoder) | 48 | | 1.07 | pays |
| 12, 77, 77, f16 (text encoder) | 36 | | 1.07 | pays |
| 12, 197, 197, f16 (image encoder) | 84 | | 1.11 | pays |
| 12, 50, 50 and 80, 77, 77, f16 (image and text encoder) | 24, 240 | | 1.09 | pays |
| 12, 4096, 4096 and 300, 196, 196, f16 (image encoder) | 1536, 2100 | | 1.66 | pays |
| 20, 1500, 1500, f16 (speech encoder) | 940 | | 1.45 | pays |
| 20, 1500, 1500, f32 (speech encoder) | 940 | 180 MB | 1.12 | pays |
| 12, 1, 1 and 12, 1, 1500, f16 (decoder) | 12 | | 0.98 | condition 1 |
| 8, 1, 1 and 8, 1, 1500, f32 (decoder) | 8 | | 0.90 | condition 1 |
| 8, 12, 12 and 8, 12, 4096, f32 (mask decoder) | 8 | | 0.89 | condition 1 |
| 12, 30, 30 and 12, 30, 577, f32 (text decoder) | 12 | | 0.98 | condition 1 |
| 16, 384, 384, f32 (text encoder) | 192 | 9 MB | 0.97 | condition 2 |
| 12, 577, 577, f32 (image encoder) | 228 | 16 MB | 0.97 | condition 2 |
| 8, 625, 625 and 8, 100, 625, f32 (detection) | 160, 32 | 12 MB | 1.02 | condition 2 |
| 1, 9216, 9216, f16 (one attention in a decoder of convolutions) | 288 | | 0.99 | pays |

In kernel traces of single attentions the kernel took 5.2 us against 11.1 us
for 12, 128, 128 in f16, 90 us against 22 us for 8, 1, 1500 in f32, and 164.7
us against 122.7 us for 12, 384, 384 in f32.

With the rule, no model of this set is more than 2% slower than without
attention kernels (the slowest are 0.987, 0.993 and 0.996), and the geometric
mean of the ratio over 19 models is 1.093, against 1.070 with every attention
forced.

The limit on the f32 head comes from models of one attention, whose inputs are
the model inputs. Each value is the latency as two products and a softmax over
the latency with the kernel, so above 1 the kernel wins, as above. The fastest
configuration found for each form counts. Without a mark, both forms were tuned
in the large spaces (the kernel exhaustive, the products full). `*` marks a
value where at least one form has quick tuning only. That matters near the
limit: full tuning made the products up to 35% faster, and the kernel up to
30% on gfx1200 and gfx1201, where a tile of 64 queries wins.

| G, S, T, d | gfx1151 | gfx1152 | gfx1170 | gfx1200 | gfx1201 |
|---|---|---|---|---|---|
| 6144, 64, 64, 30 | - | - | - | - | 2.35* |
| 1, 4096, 4096, 32 | - | 1.35* | 1.61* | - | - |
| 16, 1024, 1024, 32 | 3.94* | - | - | - | - |
| 8, 2048, 2048, 32 | - | 1.26* | 1.47* | - | - |
| 20, 1500, 1500, 32 | - | 1.20* | 1.62* | - | - |
| 8, 4096, 4096, 32 | 3.02* | - | - | - | 1.92* |
| 8, 4096, 4096, 40 | 1.95* | - | - | - | 1.32* |
| 1, 4096, 4096, 48 | - | 1.14* | 1.23* | - | - |
| 8, 2048, 2048, 48 | - | 0.99 | 1.28* | - | - |
| 4, 1024, 1024, 64 | 1.05* | - | - | - | - |
| 300, 196, 196, 64 | - | - | - | - | 1.07* |
| 1, 4096, 4096, 64 | 2.53 | 1.01 | 0.98 | 1.64* | 1.10* |
| 16, 1024, 1024, 64 | 3.02* | - | - | - | 1.25* |
| 8, 1024, 4096, 64 | 2.41* | - | - | - | - |
| 8, 4096, 1024, 64 | 2.36* | - | - | - | - |
| 8, 2048, 2048, 64 | 2.19* | 0.88 | 0.95 | 1.33* | - |
| 20, 1500, 1500, 64 | 1.40* | 0.77 | 1.10* | 1.33* | 1.11* |
| 2, 8192, 8192, 64 | 1.85* | - | - | - | - |
| 8, 4096, 4096, 64 | 1.80* | 0.97 | 0.94* | 1.38* | 1.18* |
| 12, 4096, 4096, 64 | 1.77* | - | - | - | 1.13* |
| 1, 16384, 16384, 64 | 1.97* | - | - | - | 1.32* |
| 2, 4096, 4096, 96 | - | 0.58 | 0.73* | 1.08 | - |
| 8, 2048, 2048, 96 | - | 0.58 | 0.62* | 0.94 | 0.86 |
| 4, 4096, 4096, 96 | 1.19 | 0.56 | 0.68* | 1.02 | 0.92 |
| 2, 2048, 2048, 128 | 2.38* | - | - | - | - |
| 1, 4096, 4096, 128 | 1.29 | 0.73* | 0.72* | 1.10 | 0.72 |
| 4, 2048, 4096, 128 | - | 0.64* | 0.70* | 0.99 | - |
| 8, 2048, 2048, 128 | 1.18 | 0.63* | 0.60* | 0.89 | 0.73 |
| 4, 4096, 4096, 128 | 1.29 | - | - | - | - |
| 16, 2048, 2048, 128 | 1.18* | - | - | - | 0.68 |
| 1, 16384, 16384, 128 | 1.10 | - | - | - | 0.87 |
| 8, 256, 256, 160 | - | 0.63* | 0.71* | - | - |
| 1, 4096, 4096, 160 | - | 0.50* | 0.23* | 0.67* | - |
| 8, 2048, 2048, 160 | - | 0.45* | 0.21* | 0.68* | - |
| 8, 4096, 4096, 160 | 0.66 | - | - | - | - |
| 1, 4096, 4096, 192 | 0.77 | - | - | - | 0.52* |
| 8, 2048, 2048, 192 | 0.78 | - | - | - | 0.49* |
| 1, 4096, 4096, 256 | 0.81 | 0.49* | 0.20* | 0.70* | 0.51* |
| 16, 1024, 1024, 256 | 0.95* | - | - | - | - |
| 8, 2048, 2048, 256 | 0.78 | 0.40* | 0.22* | 0.67* | - |
| 1, 8192, 8192, 256 | 0.71 | - | - | - | 0.46* |
| 1, 4096, 16384, 256 | 0.91* | - | - | - | - |
| 2, 8192, 8192, 256 | 0.80* | - | - | - | 0.47* |
| 8, 4096, 4096, 256 | 0.76* | - | - | - | 0.46* |
| 1, 4096, 4096, 512 | 0.53* | 0.42* | 0.31* | 0.69* | 0.33* |
| 8, 2048, 2048, 512 | 0.55* | - | - | - | 0.34* |
| 1, 8192, 8192, 512 | 0.52* | - | - | - | - |
| 4, 2048, 8192, 512 | 0.55* | - | - | - | - |
| 1, 16384, 16384, 512 | 0.53* | - | - | - | 0.40* |

The limit is the largest `d` for which the kernel is not slower on average, for
this `d` and every smaller one:

- gfx1151: 128. With full tuning the kernel wins by 10 to 29% at 128 and loses
  by 19 to 34% from 160 to 256.
- gfx1200: 64. At 96 and 128 the two forms are within 11% of each other, so
  this limit has no sharp answer. An image encoder with three attentions of
  `4, 4096, 4096, 96` is 4% faster without the kernels.
- gfx1201: 64. All six shapes with `d` 96 and 128 lose with full tuning.
- gfx1152 and gfx1170: 48. At 64 the kernel loses 5% on average, and up to 23%
  on gfx1152 (`20, 1500, 1500`). The wins at 32 and 48 rest on quick tuning.

The limit falls as the memory bandwidth for each compute unit rises: storing
the scores then costs less. All other chips take 64. That is a guess by the
smallest worst case, not a measurement. The table holds the largest loss, in
the shapes above, if a chip had the limit of the column: the slower form over
the faster one, for the shapes on the wrong side.

| Chip | Limit 48 | Limit 64 | Limit 128 |
|---|---|---|---|
| gfx1151 | 202% | 29% | 0% |
| gfx1152 | 1% | 30% | 80% |
| gfx1170 | 10% | 7% | 66% |
| gfx1200 | 64% | 10% | 12% |
| gfx1201 | 32% | 0% | 47% |
| Worst | 202% | 30% | 80% |

With scores of 1 GiB the separate form had 2 GiB more memory in use. So had an
image encoder with such an attention; in the matching decoder the peak did not
grow, because its convolutions need as much.

What is measured and what is not:

- Measured: every model whose kernels have 12 workgroups or fewer lost and
  every half-precision model with 24 or more won, on 20 compute units; f32
  kernels lost with scores of 9 MB and 16 MB and won with 180 MB, on a 32 MiB
  cache. Wider tuning of both arms did not move either boundary.
- Against the rule in this set: the detection model, which condition 2
  declines although forced kernels gain 2%, and the single f16 attention over
  9216 tokens, which the rule takes at a loss of 1%.
- Extrapolated: the position of each boundary inside its unmeasured gap (one
  workgroup for each compute unit lies between 12 and 24 on 20; the cache
  size lies between 16 MB and 180 MB); that the workgroup boundary scales
  with the compute units and the score boundary with the cache of another
  device; that bf16 behaves as f16; the query tile of 32, which tuning can
  change. These two boundaries were measured on no other device.
- The f32 head limit was measured on the five chips of the table, with score
  sizes that do not fit the cache of gfx1151 in most rows. On gfx1152 and
  gfx1170, whose cache is 1 MiB, the rule also decides about much smaller
  scores; only `8, 256, 256, 160` was measured there. An arch with matrix
  instructions for f32 has no limit, because nothing was measured there.
- The key count `T` is not in condition 1. The measured losers hold an
  attention over 577 keys or more; a kernel with few workgroups over few keys
  alone was not measured.
- Condition 2 for f32 and both misclassifications are bound to how rocMLIR
  tunes the kernel, not to the cache alone. The kernel holds the Q tile in
  registers only when the head dim equals the tuned `kPerBlock` (see
  [Prologue](#prologue)); the f32 configurations of the measured kernels use
  a smaller `kPerBlock` than the head dim and reload Q for each key tile,
  where the f16 ones hold it. The f32 detection model with a small head is
  declined although its kernels win, and the f16 attention with a very wide
  head is taken although it loses. A change of that tuning moves both.
- With f32 the kernel holds the Q tile in registers only when the head
  dimension equals the tuned `kPerBlock`. A rocMLIR that lifts this limit, or
  that tiles the queries wider, moves the limit on the head.

### Attention in pieces

Many exporters emit no attention operator. The graph then holds

```text
MatMul(Q, K) -> scale, biases, masks -> Softmax(last axis) -> MatMul(., V)
```

`hip-fuse-rocmlir-attention` runs first in the fusion, with `attention` on.
From each `hip.miopen.softmax` of `main_graph` it collects the ops that can
form one attention: up through the ops on the scores to a `hip.matmul`, and
down through reshapes and a cast to the `hip.matmul` that reads the
probabilities, where each value has one reader. It moves these ops, unchanged
and in their order, into the body of one `hip.rocmlir_attention`. The inputs
of the op are Q, K, the tensors the scores read, and V. The scalar constants
(a scale, also as the `hip.reciprocal` of a constant, which is how a division
by a constant arrives; a fill value) and a causal mask constant are in the
body. Any other constant, a position-bias table say, stays outside and is an
input.

The pass does not decide what an attention is. It asks
`describeRockAttention` on the wrapped op, and when the answer is no it puts
the body back, so `main_graph` is as it was. `describeAttention` for
`hip.rocmlir_attention` (`lib/Dialect/Hip/IR/AttentionRegionDesc.cpp`) is the
one statement of the rule, and `convert-hip-to-tosa` asks it again on the
same op. The rule:

| Part | Accepted | Becomes |
|---|---|---|
| Q, K, V | Rank 3 `[G, S, H]` or rank 4 `[B, N, S, H]`; f16, bf16 or f32, one type; static. Q and K of the first product, and the probabilities and V of the second, have equal batch dimensions. K is `[.., H, T]`, or `[.., T, H]` with `transB`. | Heads-major layout (`queryLayout`, `keyColumns`). |
| Scale | A multiplication or division of the scores by a scalar constant, before any other op on them; the same on Q or on K, directly in front of the product. Not 0, finite. | `scale`, the product of the constants. |
| Tensor scale | A multiplication of the scores by a tensor (a logit scale for each head), before any addition. Scalar constants may follow it. | `scoreScale`, an input of the pre-softmax body, multiplied in after `scale`; the scalars behind it are `scoreScaleAfter`, multiplied in after the tensor. |
| Added tensors | An addition of a tensor that broadcasts to the scores, also to a reshape of them (a window mask on `[B/W, W, N, S, T]`, a decomposed position bias on `[G, h, w, h, w]`). The addition must not broadcast the scores. | `scoreTerms`, in order; each is its own input of the body, also when two terms read one tensor. |
| Mask by selection | A `hip.where` between the scores and a scalar constant that is finite or -inf, with a byte condition that is an input and broadcasts to the scores (`[B\|1, N\|1, S\|1, T]`). | A term of `scoreTerms` with a fill value (`fill`, `fillWhereSet`), at its place among the added tensors: a selection in the pre-softmax body. |
| Causal mask | A constant `[1.., S, S]`, S = T: added to the scores (0 on and below the diagonal, a masking fill above), or the condition of a `hip.where` with a masking fill. A masking fill (`isMaskingFill`) is -inf, the lowest value of the type, or at most -10000. | `causal`, the native attribute; the constant is not a kernel input. |
| f32 softmax | In a half-precision graph, one cast of the scores to f32 and the cast of the probabilities back. | Nothing: the scores are f32 in the kernel for every type. |
| Softmax | Over a last dimension of T elements; reshapes of the scores and of the probabilities are allowed while the second product reads `[.., S, T]`. | |

Everything else stays as the ops it is: a scale after an added tensor or a
tensor multiplied in after one (a multiplicative mask), a `hip.where` that
fills with +inf or NaN, a
transposed first operand, a
transposed or second-operand use of the probabilities, any other op on the
probabilities, a second reader of the scores or the probabilities, a softmax
over another axis (it reaches HIP between two transposes), a K or a V shared
by the batch entries, a reshape that regroups the rows between the products,
operands of rank 2 or above 4, and a dynamic shape.

Three choices follow from keeping the original ops:

- A mask that a `hip.where` computes outside the scores and that is then
  added to them is a score term; the `hip.where` runs outside the kernel.
- A scalar scale on Q in front of the views that split the heads is not next
  to the product. It stays where it is and runs in the epilogue of the Q
  projection, as in front of a matmul anchor.
- A triangle constant that is not a causal mask by the rule above (a fill of
  -100, or more queries than keys) is a score term, and a triangle of flags
  that a `hip.where` reads with such a fill value is the flags of a
  selection. The constant is then an input of the region.
- The kernel applies its causal mask after the pre-softmax body, so a causal
  mask of the graph is the causal mask of the kernel only when no later op
  gives a key behind the query a score again. An added tensor does not
  (-inf stays -inf), and a `hip.where` on run-time flags does not when its
  fill value masks, which is what an exporter writes for key padding behind
  a causal mask (-inf, the lowest value, -10000). With a fill value that
  does not mask (a flagged key behind the query gets the fill value 0, say)
  the pass wraps the ops again with the triangle as an input: the region
  reads it as a term or as flags in its place, in front of the selection,
  and `causal` stays off. A selection in front of the causal mask keeps the
  causal mask of the kernel with any fill value.

A `hip.where` on run-time flags stays a selection in the kernel. The
pre-softmax body compares the byte flags with 0 and selects between the
score and the fill value, at the place the `hip.where` has among the added
tensors. The score of a replaced key is thus the fill value whatever the
product gave, as in the graph. An addition of the fill value, which is how
the key padding mask of `hip.multi_head_attention` is defined, is not the
same value: +inf or NaN under the mask plus -inf is NaN, where the
`hip.where` gives -inf (an f32 product overflows above 3.4e38), and a finite
fill value would add to the score. Any fill value that a softmax reads is
therefore taken, finite or -inf, with flags of any shape that broadcasts to
the scores. A finite fill value beyond 2^127 in magnitude, such as the
lowest f32, is given to the kernel as 2^127 with its sign, as a mask filter
value is (see "Mask values at the top of the float range"). A row whose
every key is replaced by -inf is zeros in the kernel and NaN in the graph.

A constant causal mask takes any
masking fill (`isMaskingFill`, the rule of rocMLIR for its own masks) as
`causal`, also next to run-time flags or added tensors: the kernel drops the
keys behind the query and skips their tiles. A finite fill differs from a
dropped key only where a score behind the query is above the visible ones by
about the size of the fill, or in a row whose every visible key is masked by
the flags or by an added tensor; that row is a known difference, the same as
for the operation (see "Rows without a visible key" in
[What is in the op and what is around it](#what-is-in-the-op-and-what-is-around-it)).
**Where the scale is applied.** The graph can scale Q, K and the scores in
several places; the kernel applies one scale, the product of the scalar
constants in front of the tensor scale, to the unscaled product of Q and K,
then the tensor scale, then the scalars behind it. A scale that the kernel applies earlier or later than the graph is
exact when it cannot overflow where the graph does not, and the rule
follows the direction it moves in:

- Several scalar constants become one factor, where the graph rounds after
  each. They are taken only when the product of the factors up to each step
  (on Q, on K, then on the scores) lies, in magnitude, between 1 and the
  product of all of them, which is the rule of a folded scale too
  (`scaleChainStaysInRange`). Scores of 1 times 2^-100, 2^-100, 2^100 and
  2^100 are 0 in an f32 graph and 1 with the one factor; such a chain stays
  as its ops. Factors that all shrink, or all enlarge, pass.
- A scalar behind the tensor scale stays behind it: the body multiplies by
  the scale, the tensor scale and then that scalar, in the order of the
  graph, so neither direction needs a rule. `(scores * 2^-100) * 2^100` is
  finite for scores of 2^100 where `(scores * 2^100) * 2^-100` is not, and
  `(scores * 2^127) * 2^-50` is above zero for scores of 2^-100 where
  `(scores * 2^-50) * 2^127` is not.
- A scalar on Q or on K that enlarges it (a magnitude above 1) stays in
  front of the product: the region does not take it, and the kernel computes
  it as a pointwise prologue of that operand. Behind the product it would
  scale a product that has already underflowed: with f32 Q = 2^-75, keys
  [2^-75, 0], a Q scale of 2^75 and a tensor scale of 2^75 the graph has the
  scores [1, 0], and the unscaled product is 0, which no later factor
  restores. That is zero where the graph has a score, so such a scale is
  never moved; the guard costs nothing, because the scale is a constant.
- A scalar on Q or on K that does not enlarge it moves behind the product
  and joins the scale. The scales that exporters write there shrink (the
  square root of 1/sqrt(d) on each of Q and K, which is how a scaled dot
  product attention is exported). They move with a limit: in an f32 or
  bf16 model the unscaled product must be below the largest f32, which is a score
  of the graph below `|scale| * FLT_MAX` (4e37 for a scale of 1/8). With f32
  Q = 2^64, keys [2^64, 0] and a Q scale of 0.5 the graph has the scores
  [2^127, 0] and the kernel has an infinity. Keeping the scale in front of
  the product would make it a pointwise prologue of the attention kernel,
  which the kernel computes again on every load of Q or K, for every f32 or
  bf16 attention with this export, to cover scores above 1e37 that no softmax
  tells apart from an infinity (its exponent is 2^127 at the top of the
  range; see also "Mask values at the top of the float range"). bf16 has
  the exponent range of f32, so Q and K values this large are representable
  in it and the same limit holds. f16 models have no such limit: no f16
  product reaches the f32 range, and the kernel sums them in f32.
  The other direction is a relaxation: where the scaled Q or K of the graph
  underflows to zero at the subnormal edge (f32 Q = 2^-126 with a scale of
  2^-24), the graph loses the score and the kernel, which scales the product,
  keeps the value of exact arithmetic; it never gives zero where the graph has
  a non-zero score.

The kernel computes scale, tensor scale,
terms and masks in f32, where a half-precision graph computes them in its own
type. The first product itself has the element type of Q in `rock.attention`.

The anchor planning treats the op like a `hip.multi_head_attention`: Q, K and
V are activation operands (views and a pointwise prologue), the score tensors
and the flags are side inputs (views only), and the result takes an epilogue.
The views that split the heads in front of Q, K and V and join them after the
result are therefore part of the attention kernel by the planning of every
anchor; the region itself holds none of them.

Outside a kernel a `hip.rocmlir_attention` has no lowering. The anchor
pass replaces every one that it does not outline by the ops of its body:
before the planning when the op is no anchor (`attention=false`), so that its
products are planned as matmul anchors, and after the outline when the plan
could not be outlined.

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
an attention: one for each tile of 128 queries. That count is the reloads of
K and V. Q is reloaded once for each key tile unless rocMLIR holds the Q tile
in registers (head dim equal to the tuned `kPerBlock`; see
[Prologue](#prologue)), which the count does not model. A pointwise op that
only the Q projection applies therefore goes to the projection, not to the
attention: into its epilogue when the projection stands alone, and, for a
scalar scale, into its columns of the merged weights when
`hip-rocmlir-merge-sibling-anchors` merges it with K and V. An add of two full-size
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

The passes before the anchor fusion count an attention anchor as an anchor,
as they count a matmul:

- `hip-rocmlir-merge-sibling-anchors` merges the Q, K and V projections of one
  activation in front of an attention into one matmul or gemm (with the three
  biases of a gemm in one). The attention kernel reads Q, K and V as slices of
  the merged result: three views of one kernel argument, no copy. One wide
  projection kernel fills the device where three narrow ones each leave part
  of it idle and pay a launch each.
- `hip-rocmlir-pre-fusion` turns a `hip.gather` of a constant index that an
  attention reads into a slice. Q, K and V that an exporter takes with three
  gathers from one packed `[3, B, N, S, H]` tensor are then three views of
  that tensor in the attention kernel. Without this the three gathers stay
  HIP kernels, each a copy.
- `hip-hoist-pointwise-over-views` moves a pointwise op behind a view chain
  onto the result of an attention, where the attention kernel takes it as its
  epilogue. The reason is the one for every anchor: the kernel computes the
  op where it stores the result, and no separate kernel reads a strided view.

An attention that is no anchor (a form no kernel takes, or `attention=false`)
is a HIP-op reader: its projections stay separate, because the operation
would copy each slice.

### Kernel lowering and fallback

An attention kernel goes down the same ladder as every kernel, hip to TOSA to
rock, in two steps:

```text
hip.multi_head_attention / hip.rocmlir_attention      (kernel from the fusion)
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
| `implementation_attrs` | `v1;scale=<number>;keys=rows\|columns;causal=0\|1;factor=none\|<shape>\|<shape>*<number>;terms=none\|<term>,...;last_valid_key=0\|1` |
| Result | `[G, S, Hv]`, the element type of the queries |

| Input | Shape | Meaning |
|---|---|---|
| 1 | `[G, S, H]` | The queries. |
| 2 | `[G, T, H]` with `keys=rows`, `[G, H, T]` with `keys=columns` | The keys. |
| 3 | `[G, T, Hv]` | The values. |
| next, when `factor` is a shape | broadcasts to that shape | A tensor the scores are multiplied by. |
| next, one for each term of `terms` | broadcasts to the shape of the term | The tensors applied to the scores, in order: a float tensor that is added, or, for a term with a fill value, i8 flags that select between the score and that value. |
| last, when `last_valid_key=1` | `[G]`, i32 | The inclusive index of the last valid key of each group. |

```text
score  = f32(Q . K) * scale * factor * <number>, then each term in order:
           <shape>               score = score + term
           keep:<fill>:<shape>   score = flag != 0 ? score : fill
           drop:<fill>:<shape>   score = flag != 0 ? fill : score
causal:          a key behind the query (t > s) is masked
last valid key:  a key behind the index is masked
result = softmax over the unmasked keys(score) . V
```

Q, K, V and the result have one float type (f16, bf16 or f32). The scores,
the factor, the terms and the softmax are f32 for every one of them; this is
part of version 1 and has no field. A factor or an added term has any of
these float types and is widened; the second step refuses a wider type (f64),
which it would have to narrow. The flags of a term with a fill value are i8,
and the fill value is an f32 that is finite or -inf (`-inf`, or a number
written as `scale` is). The selection replaces the score whatever it holds,
which an addition of the fill value would not: inf + -inf is NaN.

A `<term>` is a `<shape>`, or `keep:<fill>:<shape>` or `drop:<fill>:<shape>`.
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
| Heads-major Q, K, V and result of an attention in pieces | Reshapes to `[G, S, H]`, `[G, H, T]` (`keys=columns`) or `[G, T, H]`, `[G, T, Hv]`, and of the result to its shape. | |
| Projection bias | `tosa.add` of the bias slice on Q, K and V before the views to groups (Q only when K and V arrive split into heads). | |
| Scale | `scale`. | Multiplication of the scores by a constant in the pre-softmax body. |
| f16 / bf16 | | The body widens the scores to f32 before the scale; `softmaxType = f32`. |
| Score terms (`attention_bias` `[B\|1, N\|1, S, T]`; the added tensors of an attention in pieces) | One term input each, reshaped to the rank of its view of the scores. | A broadcast view to that shape and on to `[G, S, T]`; one body input each, added after the scale in order. |
| Tensor scale | The factor input; a scalar behind it is the number after `*` in `factor`. | Body input, multiplied in after the scale; then the scalar behind it. |
| `key_padding_mask` lengths `[B]` with a `mask_filter_value` that masks: at most -10000, which includes the default, the lowest float and -inf | `max(length, 1) - 1`, once per head: the last input. | `lastValidKVIndex`. |
| Other `key_padding_mask` (`[B, T]`, `[B, S, T]`, lengths with a filter value above -10000) | `tosa.select(keep, 0, mask_filter_value)` in f32, the last term. A finite filter value beyond 2^127 in magnitude is given as 2^127 with its sign. | As any term. |
| A `hip.where` on run-time flags, of an attention in pieces | The flags as a term with the fill value (`keep:` or `drop:`), reshaped to the rank of their view of the scores, at their place among the terms. A finite fill value beyond 2^127 in magnitude is given as 2^127 with its sign. | A broadcast view as for any term; an i8 body input that is compared with 0, and an `arith.select` between the scores and the fill value. |
| `unidirectional` with more than one query; a constant causal mask of an attention in pieces | `causal=1`. | The `causal` attribute. |

The key padding flags of the operation are thus no feature of the op: they
are an added term that TOSA computes, because the operation defines its mask
as an addition. The flags of a `hip.where` are a selection in the body,
because the graph selects.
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
kernel then runs, or the ops of a `hip.rocmlir_attention`, which run as HIP
ops (matmul, softmax and the pointwise ops between them), and the views and
pointwise ops the kernel took, which run as HIP ops. This
covers a failure of `tosa-attention-to-rock` or of the rocMLIR high-level
pipeline, of the compile, and of a deferred compile of the autotuner (no
candidate compiles or runs). The other kernels of the module keep their
binaries. The fusion report gets a `{"kind":"fallback"}` record with the
kernel name and the failed stage. In strict mode (`HIPDNN_EP_STRICT`) the
failure fails the module instead.

## Options

`arch` and `gemm-gemm-accel-types` describe the target.
`standalone-elementwise`, `int4-weights`, `attention` and `force-attention`
are the fusion switches. `num-cu`, `cache-bytes` and `max-f32-head-dim` are
target facts that the choice of the attention kernels reads.

| Option | EP value | Effect |
|---|---|---|
| `arch=<gfx>` | detected | Stamps `rock.arch` on each kernel. |
| `gemm-gemm-accel-types=<types>` | detected | The element types for the gemm-gemm gate. |
| `standalone-elementwise=<bool>` | `true`; `false` with `HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE=1` | Outlines a module that no anchor takes as an elementwise kernel. |
| `int4-weights=<bool>` | on when rocMLIR autotuning is on | Takes packed-int4 weight dequantizes into the kernel. |
| `attention=<bool>` | `true`; `false` with `HIPDNN_EP_ROCMLIR_NO_ATTENTION=1` | Outlines every supported `hip.multi_head_attention` into a rocMLIR kernel, and wraps and outlines an attention that arrives as separate ops where the kernel pays. `false` keeps every such operation on the HIP runtime kernel and the separate ops as two matmul kernels and a softmax, to compare the two paths. |
| `force-attention=<bool>` | `false`; `true` with `HIPDNN_EP_ROCMLIR_FORCE_ATTENTION=1` | Takes every attention in pieces a kernel can take, also where the kernel does not pay, to measure the choice. No effect on a `hip.multi_head_attention`, or with `attention=false`. |
| `num-cu=<n>` | detected; 0 when the device is not the target | The compute units, for the choice of the attention kernels in pieces. |
| `cache-bytes=<n>` | from the arch | The last-level cache, for the choice of the attention kernels in pieces. |
| `max-f32-head-dim=<n>` | from the arch; 0 where f32 has matrix instructions | The widest head for which an f32 attention kernel in pieces is taken; 0 is no limit. |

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
- `test/lit/Dialect/hip-fuse-rocmlir-attention-projections.mlir` checks that
  the passes before the anchor fusion treat an attention anchor as an anchor:
  the merged projections with their slices as views of one kernel argument,
  the gathers that become slices, the hoisted epilogue op, and the
  projections that must stay separate in front of an attention that is no
  anchor.
- `test/lit/Dialect/hip-fuse-rocmlir-attention-choice.mlir` checks the choice
  of the attention kernels on a stated target: every supported operation
  taken whatever its size, an attention in pieces taken or declined (the plan
  of `attention=false` for that attention), the force, a target without
  facts, and the decision records of the report.
  `test/unit/test_rocmlir_attention_profit.cpp`
  (`RocMlirAttentionProfitUnit`) checks the rule on the measured shapes, its
  boundaries, unknown facts, and the choice: an operation always taken, an
  attention in pieces by the rule or the force.
- `test/lit/Dialect/hip-fuse-rocmlir-attention-pieces.mlir` has, for each rule
  of an attention in pieces, a case that `hip-fuse-rocmlir-attention` wraps
  and the nearest case that it leaves alone.
  `hip-fuse-rocmlir-attention-pieces-kernel.mlir` checks the kernels of such
  an attention through the whole fusion, the `attention` option, and that no
  `hip.rocmlir_attention` is left in `main_graph`.
- `test/unit/test_rocmlir_attention_pieces.cpp` (`RocMlirAttentionPiecesUnit`)
  takes each form of an attention in pieces from the fusion to its binary:
  the description, one `rock.attention` with the `causal` attribute and the
  body inputs the form needs, and a rejected kernel that puts the ops of the
  graph back exactly. It checks each refused form against its rule.
- `test/lit/Conversion/hip-to-tosa/test_mha.mlir` and
  `test_attention_pieces.mlir` check the TOSA that `convert-hip-to-tosa`
  writes for each form of the operation and of an attention in pieces: the
  inputs of the attention op in their order, its `implementation_attrs`, and
  the ops around it. `test/lit/Conversion/tosa-to-rock/test_attention.mlir`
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
  one attention kernel, with the fusion's own choice: `TestChoice` checks the
  decision record (taken, `supported`) on shapes that the rule for pieces
  would decline, with and without `HIPDNN_EP_ROCMLIR_FORCE_ATTENTION=1`.
  `TestScoresAndMasks` checks f16 scores past the range of f16, rows whose
  keys are all masked, and a score tensor past 32-bit offsets.
  `test_mha_rocmlir_neighbours.py` does the same for
  graphs with views and pointwise ops around the operation and with projection
  MatMuls on each side, and asserts which ops the attention kernel holds.
- `test/numeric/tests/test_attention_pieces_rocmlir.py` runs one model for
  each form of an attention in pieces, shaped after the model family that
  exports it, against a float64 reference, and asserts from the fusion report
  that the ops ran as one attention kernel; the forms that are not one
  attention must stay apart and be right.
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
- `HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW` is the provider's counterpart of
  `hip-rocmlir-compiler --enable-problem-cache-rw[=value]`, and both turn the
  external problem cache on or off. It is on by default; `0`, `false`, `off` or
  `no` turn it off, and any other value (an empty one too) leaves it on with a
  warning. It never names a file: the cache is one generated file per GPU arch,
  `rocmlir_problem_cache_<arch>.json`, in `HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_DIR`
  or, when that is unset, in `hipep/` under the user cache directory. The file
  is the external problem cache for the compile's autotune, consulted after the
  shipped LUT and the in-session winner and before the search, and once the
  kernels are embedded the winners the search benchmarked are merged into it
  (tiles borrowed from the file are not written back). A provided
  `HIPDNN_EP_ROCMLIR_AUTOTUNE` skips the shipped LUT and the file for hits:
  every problem is searched and its winner replaces that problem's row in the
  file. It is one table across compiles, so unlike the dumps its path is not
  numbered. It needs autotune on; with `HIP_ROCMLIR_SKIP_BENCHMARKING` it is
  ignored and says so. The file is checked before the compile: one the rewrite
  would refuse (not a LUT, another `gpu_arch`, malformed, read-only, not a
  regular file, in a directory it cannot write to, or a `.fb`) is reported,
  then neither read nor updated, and the compile goes on. A failed write is
  reported the same way.
- `HIPDNN_EP_ROCMLIR_NEAREST_CONFIG=1` lets a problem-cache miss borrow the
  tile of the nearest measured problem of the same kernel kind, instead of
  searching. It is off by default, so the shipped LUT and an external problem
  cache answer only for identical problem strings. `hip-rocmlir-compiler` reads
  the same variable and also takes `--enable-nearest-config` for one run.
- `HIPDNN_EP_ROCMLIR_FUSION_REPORT=<file>` (pipeline option `report`)
  appends one JSON line for each kernel and each host function, after one
  line for each decision on an attention kernel. Two runs make
  the same kernels when their records are equal as multisets.
- `HIPDNN_EP_ROCMLIR_VERBOSE=1` prints the autotune progress to stderr: one line
  per candidate and kernel, the nearest-tune and compile summaries, and at the
  end the perfConfig compile and benchmark wall times, as
  `hip-rocmlir-compiler --verbose` does. The HIP-to-LLVM time is not printed,
  since the provider lowers the module later in the tail.
