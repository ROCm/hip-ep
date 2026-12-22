<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# HIP Graph Dialect: quantization as element types

The HIP Graph Dialect is how the hip dialect represents quantization. A hip
op is quantized when its tensors have `!quant.uniform` element types (upstream
MLIR `quant` dialect). The same op with float tensors is the float op. So there is one `hip.add` for QDQ and float models, and a fusion written
against `hip.add` applies to both. The types, not the op name, select the
kernel and decide whether the kernel dequantizes/quantizes.

Status: every hip DPS op is quant-capable (`HipQuantCapableOpInterface`) except
a deny-list (see "Quant-capable ops"). Only `hip.add`, `hip.matmul` and
`hip.gemm` have quantized kernels so far. `hip.mul` and `hip.sigmoid` stay on
their Q-specific ops and PDLL fusions, as do the cases below that types cannot
carry.

The Q-specific PDLL fusions in `hip-fusion-transform` are unchanged from `main`,
including `HipQAdd` and the per-tensor `HipQMatMul` / `HipQGemm`. In the
pipeline `hip-fold-qdq-to-quant-types` runs first and folds per-tensor add,
matmul and gemm into quant types, so those patterns only fire when
`hip-fusion-transform` runs alone.

## IR

```mlir
// Float model
%s = hip.add(%ctx) ins(%a, %b : tensor<8xf32>, tensor<8xf32>)
                   outs(%e : tensor<8xf32>) -> tensor<8xf32>

// QDQ model, after hip-fusion-transform
%qa = hip.storage_cast %a : tensor<8xui16> to tensor<8x!quant.uniform<u16:f32, 0.25:32768>>
%qb = hip.storage_cast %b : tensor<8xui16> to tensor<8x!quant.uniform<u16:f32, 0.5:32768>>
%s  = hip.add(%ctx) ins(%qa, %qb : ...) outs(%e : tensor<8x!quant.uniform<u16:f32, 0.125:32768>>)
%r  = hip.storage_cast %s : tensor<8x!quant.uniform<u16:f32, 0.125:32768>> to tensor<8xui16>
```

- `hip.storage_cast` is a bit-preserving view between a quantized tensor and
  its hip storage tensor (`uiN` for unsigned, signless `iN` for signed). It
  exists because `quant.scast` rejects `uiN`. A cast pair that restores the
  original type folds, so consecutive quantized ops connect directly.
- An op may mix quantized and float tensors, e.g. a weight-only matmul
  (`f16 × !quant.uniform<i8:…> → f16`); each tensor's type says how to read
  it.
- After legalization, every `hip.add` carries `quant_types`: the quantized
  types for a QDQ add, its own float or integer types for any other
  (`[f32, f32, f32]`). Lowering asks only whether those entries are quantized,
  so a `ui16` quantized add is never mistaken for an integer add.

## Granularity

Each tensor's element type carries its own granularity, using the upstream
`quant` types. Ops, the interface, the casts and legalization treat them alike;
only kernels (none yet beyond per-tensor) care which one they get.

| ONNX Q/DQ | Element type | Example |
|---|---|---|
| per-tensor: one scale and zero point | `UniformQuantizedType` | `!quant.uniform<i8:f32, 0.5:3>` |
| per-axis: 1-D scale along `axis` | `UniformQuantizedPerAxisType` | `!quant.uniform<i8:f32:1, {0.5, 0.25}>` |
| blocked: `block_size` > 0, scale of the input's rank | `UniformQuantizedSubChannelType` | `!quant.uniform<u4:f16:{0:32, 1:1}, {{...}}>` |

- A per-axis `axis` is normalized to be non-negative. A splat scale with one
  zero point is per-tensor whatever `axis` and `block_size` say; a splat scale
  with per-index zero points is per-axis.
- A blocked Q/DQ lists every dim: block size `block_size` on `axis`, 1
  elsewhere (one scale per element). As in ONNX, the last block may be
  partial: a dim of size d has ceil(d / `block_size`) scales. The hip verifiers
  use that rule; upstream's `quant` cast ops (which hip does not use) would
  require `block_size` to divide the dim.
- Dynamic dims are allowed for per-axis and blocked types: the constant scale
  shape stands for them, and only static dims are checked.
- `packed_int4` storage folds to 4-bit storage (`i4` / `u4`) on a DQ; a Q is
  never packed, since its result would be a packed runtime tensor. The tensor
  stays an 8-bit tensor at the logical element count, as the `packed_int4`
  layout has it: `hip.storage_cast` and legalization map 4-bit storage to
  `i8` / `ui8`. Packed zero points are decoded (two per byte, low nibble
  first, flattened row-major): a one-element one from its byte, a larger one
  from its ceil(n/2) packed bytes in a file. An inline multi-element zero point
  holds a byte per element and is not packed data, so it does not fold.
- Scales and zero points are read from inline or file-backed `hip.constant`s
  (`readConstantData`); the fold runs before `hip-externalize-constants`. A
  runtime scale, or a memory-address constant, does not fold: memory addresses
  are process-local and never resolved by the compiler (see "Known gaps").
- A per-axis or sub-channel type carries all its scales and zero points, so
  it is as large as they are, is kept by the MLIRContext for the whole
  compilation, and is printed in full in IR dumps (attribute eliding does not
  reach into types).
- The parameters of a per-axis or sub-channel type are laid out along the
  tensor's dims, so a reshape, transpose or collapse invalidates them. The
  verifiers (`hip.storage_cast`, the interface verifier and the check in
  `hip-legalize-quant-types`) reject a type that does not fit its tensor's
  shape, and the bias collapses in `gemm_to_matmul.cpp` / `MatmulBiasFusion.pdll`
  skip such a bias (`isLayoutDependentQuantType`).

## Flow

| Step | Where | What |
|---|---|---|
| Fold Q/DQ into types | `hip-fold-qdq-to-quant-types` (`FoldQdqToGraphDialect.cpp`), run just before `hip-fusion-transform` | Per operand: each DQ input with a quant type (constant scale and zero point, integer storage; see "Granularity") folds into the input's type, and a single same-shaped Q folds into the result type. Float inputs and a result without a Q stay float, so ops may mix quantized and float types. A DQ input that does not fold leaves the op to the Q-specific fusions, and an op with a non-float result (comparison, index op) is left alone. Kernels are not checked here. The production pipeline sets `fold-per-axis-and-blocked=false` (only per-tensor, unpacked Q/DQ fold) until kernels take the other granularities; see "Known gaps". |
| Quant-type-agnostic fusions | `hip-fusion-transform`, PDLL in `fusion_pattern/` (`MatmulBiasFusion.pdll`) and native `gemm_to_matmul.cpp` | Read element types only, so float and quant-typed chains share them. See below. |
| Legalize | `hip-legalize-quant-types`, before bufferization | Memrefs cannot hold quant types: the element types of every quant-capable op (float or quantized) move into its `quant_types` attribute, quantized tensors become storage integers, casts disappear. |
| Lower | `convert-hip-to-llvm` | quantized `quant_types` → `wrap_qelementwise` (scales/zero points from the types); otherwise `wrap_elementwise`. |

## Matmul and gemm

Same fold, same attribute: `hip.matmul` and `hip.gemm` are quantized by their
element types, and `quant_types` holds [A, B, (C), output] after legalization.
`hip.gemm` keeps `alpha`, `beta`, `transA` and `transB` as attributes. Lowering
calls the existing `wrap_qmatmul` / `wrap_qgemm` with the same arguments the
attribute forms (`hip.qmatmul`, `hip.qgemm`) produce, so the kernels are
unchanged.

Per-column, blocked and packed 4-bit weights fold into per-axis, sub-channel
and 4-bit types (see "Granularity"), but no matmul or gemm kernel takes those
types yet. In the production pipeline they therefore stay on `hip.qmatmul` /
`hip.qgemm` (QMatMulFusion.pdll, QGemmFusion.pdll), and on `hip.matmul_nbits` /
rocMLIR for blocked weight-only matmuls.

Matmul + bias Add is not fused into a gemm yet.

## Quant-capable ops

Ops are quant-capable through `HipQuantCapableOpInterface`
(`include/hip/Dialect/Hip/IR/HipQuantCapableOpInterface.td`). The interface is
front end only: it says which tensors carry quantization and answers queries,
never whether a kernel exists.

- `hip.add`, `hip.matmul` and `hip.gemm` declare it in ODS.
- Every other hip DPS op gets it when the dialect loads
  (`attachQuantCapableInterface` in `HipGraphDialect.cpp`), except the
  deny-list `kNotQuantCapable` there: Q/DQ and already-quantized ops,
  `hip.mul` / `hip.sigmoid` (still on their Q kernels), layout ops (run on
  storage ints by `QdqRoundTrip`), `hip.cast` and graph containers. Excluding
  an op is an entry in that list.
- `getQuantOperands()` lists the tensors that carry the quantization, in
  `quant_types` order (data inputs, optional ones only when present, then the
  output): the DPS inputs and inits. Integer operands (indices) are listed
  but never quantized.
- The interface verifier allows mixed quantized and float operands and,
  after legalization, checks that `quant_types` matches the storage types. It
  runs only on the ops that declare the interface;
  `hip-legalize-quant-types` runs the same check on the others.

### Asking an op about its quantization

Every implementing op can be asked, quantized or not. The queries are
default-implemented in the interface, so an op gets them for free:

| Method | Float add | Quantized add |
|---|---|---|
| `isQuantized()` | `false` | `true` |
| `getOperandQuantTypes()` | `[f32, f32, f32]` | `[!quant.uniform<…>, …]` |
| `getInputQuantType(i)` / `getResultQuantType()` | `f32` | `!quant.uniform<…>` |
| `getUniformQuantType(i)` (scale, zero point) | null | the per-tensor type (null for per-axis / sub-channel) |

The answer does not depend on the stage: it is read from the tensor element
types before `hip-legalize-quant-types` and from `quant_types` after.

Call the methods on `cast<HipQuantCapableOpInterface>(op)`, or directly on an
op that declares the interface (`AddOp`, `MatmulOp`, `GemmOp`). For any
`Operation *`, use `hip::isQuantizedOp(op)` / `hip::getOperandQuantTypes(op)`
(`HipGraphDialect.h`), which also answer for ops without the interface.

## Kernel capability

Kernel support is backend knowledge, kept out of the ops: a table in
`lib/Conversion/HipToLLVM/QuantKernels.cpp`, queried through
`hip::hasQuantKernel(op, inputTypes, resultType)`
(`include/hip/Conversion/HipToLLVM/QuantKernels.h`). Only
`hip-legalize-quant-types` asks it; the folds and fusions do not (see "Known
gaps"). Adding a quantized kernel means adding a table entry.

| Op | Kernel | Types |
|---|---|---|
| `hip.add` | `wrap_qelementwise` | per-tensor, one storage type for lhs, rhs and output (i8/ui8/i16/ui16/i32) |
| `hip.matmul` | `wrap_qmatmul`, `wrap_qgemm` (bias) | per-tensor; A and result 8/16-bit, B 8-bit (only A is split into byte planes), optional bias 8/16/32-bit |
| `hip.gemm` | `wrap_qgemm` | as matmul, with C as the bias; `alpha`, `beta`, `transA`, `transB` stay attributes |

Lowering reads the scales and zero points from `quant_types` and calls the
same kernels as the Q-specific ops, so the kernel contract is unchanged.

## Gemm (`gemm_to_matmul.cpp`)

A `hip.gemm` that is a plain matmul plus a row bias (alpha = 1; no C, or
beta = 1 with a `[N]` / `[1, N]` C) becomes `hip.matmul` (with its bias), so
fusions and quant types are written against one op. Other gemms stay
`hip.gemm` and keep their own Q/DQ folds. A weight with per-channel or packed
4-bit Q/DQ also keeps `hip.gemm`, since only `QGemmFusion.pdll` handles those
in the production pipeline. A `[1, N]` C with a per-axis or sub-channel type
also stays `hip.gemm`: collapsing it to `[N]` would invalidate its type.
The rewrite is type-agnostic, so its order against the Q/DQ folds does not
matter (the generic fold covers the converted form).

## Matmul + bias (`MatmulBiasFusion.pdll`)

`hip.matmul` followed by a row-bias `hip.add` becomes one `hip.matmul` with an
optional `bias` operand (rank-1 `[N]`; either add operand order; a `[1, N]`
bias is collapsed to `[N]`):

```mlir
%y = hip.matmul(%ctx) ins(%a, %w, %bias : tensor<1x196x512xT>, tensor<512x1536xT>, tensor<1536xT>)
                      outs(%init : tensor<1x196x1536xT>) : tensor<1x196x1536xT>
```

The op keeps A's shape; its leading dims fold into the rows at lowering (a
view, as for a batched matmul), so there is no reshape in the IR. That needs a
rank-2 weight and `transA = 0` for rank > 2 A, which the op verifier enforces.
Dynamic extents are fine.

The pattern checks structure only, not kernels: float and quant-typed chains
fuse alike. A float chain must use one element type throughout. Lowering: a
quantized matmul with a bias calls `wrap_qgemm`, a float one `wrap_gemm`
(hipBLASLt bias epilogue, with a `GemmState` op state).

- **Intermediate quantization is dropped.** A QDQ model has a Q/DQ between the
  matmul and the bias add; the fused kernel accumulates, adds the bias and
  quantizes once. The result is not bit-identical to the unfused chain.
- The Q/DQ must first fold into types, and the matmul and add must agree on the
  intermediate quant type, i.e. no requantization between them.
- Not covered: `transA` with rank > 2, an add whose Q/DQ do not fold (e.g.
  an int32 bias against a 16-bit matmul result), and a `[1, N]` bias with a
  per-axis or sub-channel type (the collapse to `[N]` would invalidate it).

## Known gaps

**The Q/DQ folds do not check kernels (temporary).** A fold fires whenever
every Q/DQ has a quant type, so that later fusions are not blocked
by a kernel that only the unfused op would need. Example: an int32-bias
MatMul + Add, whose add (u16 + i32 -> u16) has no elementwise kernel but is
fused into `hip.matmul(a, w, bias)`, which has one.

The kernel question is asked once, in `hip-legalize-quant-types`, and a typed op
without a kernel is a compile error there (no fallback to DQ -> op -> Q). Known
cases that hit it today:

- An A16W16 matmul (`u16 x u16 -> u16`), e.g. attention between two 16-bit
  activations: the quantized matmul kernel takes 8-bit B only, so it does not
  compile until an A16W16 quantized matmul kernel exists.
- A mixed-width add that is not fused away (e.g. u16 + i8 -> u16).
- A matmul with a 16-bit weight.
- Any op with a per-axis, sub-channel or 4-bit type. This is why the production
  pipeline runs the fold with `fold-per-axis-and-blocked=false`: folded, these
  would replace working `hip.qmatmul` / `hip.qgemm` / `hip.qconv` paths with ops
  that fail here. Flip the option once kernels (table entries in
  `QuantKernels.cpp`) take these types.

**Per-axis and blocked parameters behind memory addresses do not fold.** The
ORT bridge passes every initializer larger than its external-data threshold
(127 bytes by default), and every 4-bit one, as a memory-address
`hip.constant`, which the compiler does not dereference. Through ORT, per-axis
scales of more than 31 f32 channels, nearly all blocked scales and all packed
zero points of more than one element are therefore not readable when the fold
runs, and those Q/DQ stay unfolded even with `fold-per-axis-and-blocked=true`.
File-backed and inline parameters (the hip-compile and LIT paths) fold.

Revisit once the missing kernels exist or the fallback policy is decided.
