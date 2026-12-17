<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# rocMLIR kernel fusion

The rocMLIR path outlines each convolution, matmul and gemm of `main_graph`,
together with the pointwise ops and views around it, into one `rock.kernel`
function. `main_graph` calls the kernel through `hip.rocmlir`, and
`convert-hip-to-tosa` lowers the kernel body for the rocMLIR compiler. This
document describes how the fusion chooses the ops of each kernel.

## Pipeline

`addRocMlirFusionPasses` (`lib/Dialect/Hip/Transforms/Pipelines.cpp`) builds the
fusion for the EP, `hip-rocmlir-compiler`, `rocmlir-pipeline` and the
`hip-rocmlir-fusion` pipeline of `hip-mlir-opt`:

```
func.func(hip-fuse-mul-reduce-sum-count)
func.func(hip-merge-sibling-matmuls)
func.func(hip-rocmlir-max-pool-as-views)
func.func(hip-hoist-pointwise-over-views)
func.func(hip-rocmlir-prepare-quant)
func.func(hip-fuse-rocmlir-elementwise)
func.func(hip-rocmlir-pre-fusion)
hip-fuse-rocmlir-anchor
duplicate-function-elimination
hip-rocmlir-fusion-report        (only with a report file)
```

The passes change only `main_graph`. `hip-decompose-conv-transpose` runs
before the fusion, because rocMLIR has no transposed-convolution anchor.

`hip-fuse-mul-reduce-sum-count` runs first. A product, the mask
`cast(less(0, abs(product)))` of its non-zero terms, the sum of the product
masked by it and the sum of the mask become one `hip.mul_reduce_sum_count`,
which is not a rocMLIR op and stays outside every kernel. Run later, the
elementwise grouping would take the cast and the masked product into a module
of its own, and the product, abs and compare, which the in-kernel lowering does
not take (a compare writes a byte mask, not an `i1`), would run as three more
launches around it.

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
  dequantize that feeds a convolution, matmul or gemm of dequantizes that
  becomes an integer anchor gets no role, because the anchor pass reads its
  integer operand directly.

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
and a `hip.qlinear_matmul` that can become integer anchors, and a `hip.conv`,
`hip.matmul` or `hip.gemm` of dequantizes. An anchor has static shapes and no
i32 input. The pass makes a plan for every anchor first, and then outlines the
plans.

A `hip.matmul` or `hip.gemm` of dequantizes becomes `hip.quant_matmul` on the
quantized operands (`planDequantizedMatMul`), as the conv does. The matmul
has rank 2, or rank 3 or 4 with equal batch dimensions and no broadcast, as in
attention; a batched matmul has per-tensor scales and no zero-point correction.
The input is a per-tensor i8 or u8 dequantize with inline parameters, and B an
i8 dequantize with zero point 0 and inline per-tensor or per-column scales. A
gemm has alpha = beta = 1, no transA, and a constant C (an f32 constant or a
dequantize of inline integers). The kernel adds the zero-point correction
(`-z' * colsum(B)`, so B must then be inline) in i32, scales by
`a_scale * b_scale`, and adds C in f32. With transB, an inline B is transposed
at compile time, and any other B by a `hip.transpose` that the kernel reads as
an input view, because `hip.quant_matmul` has no transB. Anything
else keeps the float matmul.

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
operands are the conv input and the matmul and gemm A and B operands, not the
conv filter or the gemm C operand. For a conv of dequantizes they are the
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
A transpose that reads its source through an `expand_shape` is judged on the
input side by the stride at which it reads its output innermost dimension
instead of by the input innermost extent. This is the form the canonicalizer
gives two transposes separated by a reshape once it composes them into one
(`lib/Dialect/IR/HipTransposeReshapeCanonicalize.cpp`): the input innermost
dimension is often a short fragment left in place, while the output innermost
dimension is gathered at a large stride.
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
elementwise kernel, and outside strict mode a kernel that fails to compile
falls back to its HIP ops.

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
Max, Min, Equal or Less, which `convert-hip-to-tosa` computes in i32. A conv or gemm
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

### Attention

Before the gemm-elementwise-gemm merge, a gemm kernel, the
`hip.miopen.softmax` that reads its only result, and the gemm kernel that
reads the softmax as its A operand merge into one kernel, which rocMLIR
lowers to `rock.attention`. The gates are:

- Q, K and V share one float element type. Each gemm reads a type in
  `gemm-gemm-accel-types`, or f32 with a score matrix strictly larger than
  `attention-f32-min-score-bytes` and head dims of at most
  `attention-f32-max-head-dim` (0: no limit).
- Both head dims (k of Q·Kᵀ and g of P·V) are static and at most 256.
  rocMLIR tiles larger head dims, but none are tested, so they keep the
  three kernels.
- Lowered to rank-3 `tosa.matmul` the way HipToTosa does (a B with only
  unit batch dims folds A's batch dims into m), both gemms have the same
  batch and m and the second reduces over the first's n. A K shared across
  batches with a batched V, or a reshape before the softmax that regroups
  the score rows, keeps the three kernels.
- The scores and the probabilities have no other reader, and the second gemm
  does not transpose the probabilities.
- Between the first gemm and the softmax sit only pointwise ops and
  reshapes, in the first kernel or (reshapes) on the host, and the softmax's
  last dim is the first gemm's n with as many elements as the gemm result.
  A reshape keeps the row-major order, so each softmax row is still one score
  row; this admits a relative-position bias added to the scores viewed as
  [batch, rows, h, w] (rocMLIR folds the views and adds into the attention's
  pre-softmax region). A transpose, slice or broadcast of the scores keeps
  the three kernels.
- Between the softmax and the second gemm sit only reshapes that regroup the
  batch dims (rows and columns unchanged, in the second kernel or on the
  host) and at most one cast. A cast there
  must be matched by a cast to the softmax type in the first kernel (f16
  gemm, cast to f32, f32 softmax, cast to f16, f16 gemm), and the softmax
  type must then be f32: HipToTosa computes an f16 or bf16 softmax in f32
  between casts of its own, so a cast pair around it would put two casts in
  a row. Those are the chains rocMLIR's attention matcher takes. It rejects
  others, and a gemm kernel that fails to compile has no fallback.

HipToTosa lowers an f16 or bf16 `hip.miopen.softmax` between casts to and
from f32, so the merged attention's softmax (rocMLIR reads the casts as its
softmax type) and every other rocMLIR softmax accumulate the exp and the row
sum in f32; long score rows lose accuracy in f16.

The f32 cutoff is the L2 size that the HIP runtime reports for the calling
thread's current device (device 0 only when the runtime cannot report one, as
on a single-GPU host), used only when that device is the target chip (target
features such as `:xnack-` are ignored). On a multi-GPU host the cutoff therefore follows that thread's device; pin it
with `HIPDNN_EP_ROCMLIR_ATTENTION_F32_MIN_SCORE_BYTES`. The `-f32=` artifact
suffix records the value that was resolved. On a chip with a larger last-level cache behind L2,
scores between the two sizes stay on chip unfused as well, so the L2 size is
a lower bound and not a tuned threshold.
A target that accelerates f32 lists it in `gemm-gemm-accel-types` and never
reaches the cutoff. f16 and bf16 merge at every score size.

The f32 merge on gfx1151 is also limited by head dim (default 64,
`defaultRocMlirAttentionF32MaxHeadDim`; `HIPDNN_EP_ROCMLIR_ATTENTION_F32_MAX_HEAD_DIM`
overrides it and 0 lifts it; the artifact suffix records it as `-hd=`). With
head dims of 32 and 64 the fused kernel uses 184 to 224 VGPRs and runs 0.5x to
0.9x the time of the unfused gemms and softmax on the attentions of the
bevformer decoder, deimv2, ecdet, ecseg-m and maptr (sequences of 900 to 1601
per head). With head dims of 72 and above, K and V read through the fused
slice and transpose of a packed qkv tensor make rocMLIR pick a tile that needs
all 256 VGPRs and spills about 440 B of scratch per lane, and the kernel runs
1.6x to 2.6x the time of the unfused kernels (sam2_tiny head dim 96, sam2_large
head dim 72). With plain Q and K it does not spill but is no faster: 1.4x
the unfused time at 1601 per head, a tie at 4096. A score cutoff alone cannot separate the two: the
cutoff that keeps sam2 unfused also unfuses the models that gain from the
merge. Short sequences (below about 512 per head) lose to the unfused kernels
at every head dim, by small amounts in absolute time, and are not gated.

An f16 `hip.multi_head_attention` with a query sequence above 1 reaches this
merge through the `prefill-min-scores` option of
`hip-decompose-multi-head-attention`: a static f16 prefill (value head dim equal
to the query's, padded head dim at most 256) whose query sequence times key
sequence is at least that many scores per head is split into the two matmuls
and the softmax, and then merges here. A projection bias and a key padding mask
of per-batch lengths or `[B, S_kv]` flags split too when the mask filter is
finite: the bias adds ride into the merged kernel ahead of the first matmul,
and the mask becomes an f32 additive input of the scores epilogue, after the
cast of the scores to f32 (below), so the filter is added in f32 as the
runtime kernel does. It is computed by one small elementwise kernel. A
non-finite filter stays on the runtime path. The EP sets
the option to `HIPDNN_EP_MHA_DECOMPOSE_PREFILL_MIN_SCORES`, else `1`: the merged
kernel beats the runtime kernel for 12 heads of dim 64 from 16 to 1500 queries,
masked or not. `0` keeps every f16 prefill on the runtime kernel, and so does
`HIPDNN_EP_ROCMLIR_NO_ATTENTION=1`, since a split without the merge would write
the score matrix to memory. The artifact target records a nonzero value as
`-mha=<n>` after `+attention`.

The runtime kernel keeps f16 scores in fp32 through the scale and the softmax;
a split writes them as f16 unless this merge keeps them on chip. The pass option
`decompose-f16` is therefore false in the EP when the merge is off
(`HIPDNN_EP_ROCMLIR_NO_ATTENTION=1`) or the target does not list f16 in
`gemm-gemm-accel-types`, and every f16 op, decode included, stays on the runtime
kernel. f32 always splits, because the runtime kernel cannot run it. The merge
takes head dims of at most 256, so an f16 op whose query or value head dim is
wider stays on the runtime kernel too: its split would keep f16 scores in
memory.

A score tensor of more than INT32_MAX elements (batch x heads x query sequence
x key sequence) is split only for this merge. The merged kernel never writes
the scores to memory, while the unmerged matmul, mask, and softmax kernels
index the score buffer with 32-bit offsets. So with `decompose-f16=false` such
an op stays on the runtime kernel, f32 included: the runtime kernel rejects
f32, which is an error instead of a wrapped offset.

The fusion outlines and merges only the entry block of `main_graph`, so the pass
splits an f16 op only there. An f16 op in an outlined If or Loop body stays on
the runtime kernel. The scale is an f32 constant for f16 too (see below), so
any scale splits, including the default 1/sqrt(head_dim). The standalone
`rocmlir-pipeline` passes the fusion no accel types, so it runs the pass with
`decompose-f16=false`.

An f16 split casts the scores to f32 directly after the first matmul (f16
matmul, cast to f32, f32 scale, f32 softmax, cast to f16, f16 matmul). The
merge accepts that cast pair (see the gates above), and HipToTosa adds no
casts of its own around an f32 softmax. rocMLIR's attention lowering narrows
the f32 accumulator of the first gemm to the matmul's f16 result type before
the pre-softmax region, which then starts with the cast back to f32. The
fast-math pass of rocMLIR's kernel pipeline folds that narrow-and-widen pair,
so the accumulator reaches the scale and the softmax in f32 and a dot product
above the f16 maximum stays finite. Any f16 op between the first matmul and
the cast, such as an f16 scale, would sit between the two casts and keep the
narrowing: such a score overflows to infinity and the softmax returns NaN.
The merged result therefore skips the f16 rounding of the score matrix that
the same graph written as separate matmuls would apply, so it is closer to the
exact one and matches the runtime kernel. The fusion tests compare against an
fp64 reference for that reason.

## Options

`arch`, `gemm-gemm-accel-types`, `attention-f32-min-score-bytes` and
`attention-f32-max-head-dim` describe
the target. `standalone-elementwise`, `int4-weights` and `attention` are the
fusion switches.

| Option | EP value | Effect |
|---|---|---|
| `arch=<gfx>` | detected | Stamps `rock.arch` on each kernel. |
| `gemm-gemm-accel-types=<types>` | detected | The element types for the gemm-gemm and attention gates. |
| `standalone-elementwise=<bool>` | `true`; `false` with `HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE=1` | Outlines a module that no anchor takes as an elementwise kernel. |
| `int4-weights=<bool>` | on when rocMLIR autotuning is on | Takes packed-int4 weight dequantizes into the kernel. |
| `attention=<bool>` | on, off with `HIPDNN_EP_ROCMLIR_NO_ATTENTION=1` | Merges gemm -> softmax -> gemm into one attention kernel. |
| `attention-f32-min-score-bytes=<n>` | `HIPDNN_EP_ROCMLIR_ATTENTION_F32_MIN_SCORE_BYTES`, else the L2 cache size of the current HIP device when it is the target arch, else 0 | When `gemm-gemm-accel-types` lacks f32, f32 attention merges only when its score matrix is strictly larger than `n` bytes, and `n = 0` keeps it apart. An f32 listed there merges at any size, like f16. |
| `attention-f32-max-head-dim=<n>` | `HIPDNN_EP_ROCMLIR_ATTENTION_F32_MAX_HEAD_DIM`, else 64 on gfx1151 and 0 elsewhere | When `gemm-gemm-accel-types` lacks f32, f32 attention merges only when both head dims are at most `n`; `n = 0` sets no limit. An f32 listed there is never limited. |

## Tests and tools

- `test/lit/Dialect/hip-fuse-rocmlir*.mlir` check the kernels of the whole
  fusion. `hip-fuse-rocmlir-elementwise.mlir` checks one grouping rule in each
  test, and `hip-fuse-rocmlir-anchor.mlir` checks the planning rules.
  `hip-rocmlir-pre-fusion.mlir` checks each pre-fusion rule, and that
  the fusion absorbs the slices it makes.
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
