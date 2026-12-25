//
// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//

#ifndef HIP_DIALECT_GGML_IR_GGMLOPS_TD
#define HIP_DIALECT_GGML_IR_GGMLOPS_TD

include "hip/Dialect/Ggml/IR/GgmlDialect.td"
include "hip/Dialect/Ggml/IR/GgmlAttrs.td"
include "hip/Dialect/Ggml/IR/GgmlShapeRule.td"
include "hip/Dialect/Ggml/IR/GgmlSource.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/ViewLikeInterface.td"

/// One GGML operation, as the dialect has it.
///
/// Every operation states what it is and what shape its result has -- the
/// verifier and the shape rule are not opt-in, because an operation that
/// answers neither is an operation nobody checked. One that cannot answer the
/// second says so, in a sentence, where the answer would have been.
class Ggml_Op<string mnemonic, list<Trait> traits = []> :
    Op<Ggml_Dialect, mnemonic,
       !listconcat(traits, [DeclareOpInterfaceMethods<Ggml_ShapeRule>])> {
  let hasVerifier = 1;
  // Keep operand and result types explicit: GGML views and repeated batch
  // axes can change shapes and layouts without changing element types.
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
  /// The GGML operation this one is, spelled as `ggml_op_name` gives it.
  /// Empty means the capture has no typed semantics for it, and a graph that
  /// uses it is refused.
  string ggmlOperation = "";
  /// The struct the capture records this operation's configuration in.
  /// Operations that share a configuration share a struct; empty means the
  /// operation is configured with nothing.
  string ggmlParameters = "";
  /// Where each configured value comes from. Empty beside a non-empty struct
  /// means the operation is not regular enough to generate, and its traversals
  /// are written out.
  list<GgmlParam> ggmlSources = [];
  /// The operand slot the result reads through, or -1 when the result owns its
  /// own bytes. This is what `ViewLikeOpInterface` and
  /// `DestinationStyleOpInterface` say about the operation, said where the
  /// emitter can reach it before the operation exists.
  int ggmlAliasedOperand = -1;
  /// Other GGML operations that are this one. Each is a spelling GGML keeps
  /// separately because it fixes part of the configuration.
  list<GgmlSpelling> ggmlAlsoSpelled = [];
  /// Arguments whose value is which optional operands GGML was given, rather
  /// than anything GGML stored. `operandSegmentSizes` is not among them: an
  /// operation that declares `AttrSizedOperandSegments` needs it, and its own
  /// argument list says what it holds.
  list<FromOperandPresence> ggmlOperandArguments = [];
}

class Ggml_BinaryTensorOp<string mnemonic, list<Trait> traits = []> :
    Ggml_Op<mnemonic, !listconcat(traits, [Pure])> {
  let arguments = (ins AnyRankedTensor:$lhs, AnyRankedTensor:$rhs);
  let results = (outs AnyRankedTensor:$result);

  // GGML repeats the second operand into the first, which says something
  // about the first's extents where the two were captured equal.
  let extraClassDeclaration = [{
    void constrainOperands(::mlir::ggml::ShapeConstraints &constraints);
  }];
}

// A GGML view does not copy. It hands back the same bytes read through
// different extents, strides, or a different starting offset, which is what
// makes aliasing in a captured graph something the operations themselves say
// rather than something a side table has to record.
class Ggml_ViewLikeOp<string mnemonic, list<Trait> traits = []> :
    Ggml_Op<mnemonic, !listconcat(traits, [
      Pure, DeclareOpInterfaceMethods<ViewLikeOpInterface>])> {
  let extraClassDefinition = [{
    ::mlir::Value $cppClass::getViewSource() { return getInput(); }
  }];
}

def Ggml_GetRowsOp : Ggml_Op<"get_rows", [Pure]> {
  let summary = "Gather logical rows with GGML batch semantics";
  let arguments = (ins AnyRankedTensor:$data, AnyRankedTensor:$indices);
  let results = (outs AnyRankedTensor:$result);

  // Every other operation is content with the interface's silence; this one
  // asserts something about its operands that GGML asserts too, and the
  // declaration is what lets it say so.
  let extraClassDeclaration = [{
    void constrainOperands(::mlir::ggml::ShapeConstraints &constraints);
  }];

  let ggmlOperation = "GET_ROWS";
}

def Ggml_RmsNormOp : Ggml_Op<"rms_norm", [Pure]> {
  let summary = "Apply unscaled RMS normalization along GGML dimension zero";
  let arguments = (ins AnyRankedTensor:$input, F32Attr:$epsilon);
  let results = (outs AnyRankedTensor:$result);

  let ggmlOperation = "RMS_NORM";
  let ggmlParameters = "NormParameters";
  let ggmlSources = [
    FromF32<"epsilon", 0>
  ];
}

def Ggml_NormOp : Ggml_Op<"norm", [Pure]> {
  let summary = "Apply unscaled layer normalization along GGML dimension zero";
  let description = [{
    GGML's NORM (`ggml_norm`): each row less its mean, over the square root of
    its variance plus `epsilon`. A model's scale and bias follow as MUL and
    ADD.
  }];
  let arguments = (ins AnyRankedTensor:$input, F32Attr:$epsilon);
  let results = (outs AnyRankedTensor:$result);

  let ggmlOperation = "NORM";
  let ggmlParameters = "LayerNormParameters";
  let ggmlSources = [
    FromF32<"epsilon", 0>
  ];
}

def Ggml_MulMatOp : Ggml_Op<"mul_mat", [Pure]> {
  let summary = "Apply GGML matrix multiplication with repeated batch axes";
  let arguments = (ins
    AnyRankedTensor:$weight,
    AnyRankedTensor:$input,
    Ggml_ComputePrecisionAttr:$precision,
    I64Attr:$hint
  );
  let results = (outs AnyRankedTensor:$result);

  // GGML repeats the weight across the input's batch axes, which says
  // something about the input's where the two were captured equal.
  let extraClassDeclaration = [{
    void constrainOperands(::mlir::ggml::ShapeConstraints &constraints);
  }];

  let ggmlOperation = "MUL_MAT";
  let ggmlParameters = "MatmulParameters";
  let ggmlSources = [
    FromI32Enum<"precision", 0, "compute_precision_name">,
    FromI32<"hint", 1>
  ];
}

def Ggml_MulMatIdOp : Ggml_Op<"mul_mat_id", [Pure]> {
  let summary = "Indirect matrix multiplication selected by expert IDs";
  let description = [{
    A mixture of experts' products: each route of each token by the matrix of
    the expert `expert_ids` chose for it (weights [K, N, experts],
    activations [K, routes, tokens], ids [selected, tokens] in GGML's order).
  }];
  let arguments = (ins
    AnyRankedTensor:$weights,
    AnyRankedTensor:$activations,
    AnyRankedTensor:$expert_ids
  );
  let results = (outs AnyRankedTensor:$result);
  // What GGML asserts of its operands, said where the two were captured
  // equal.
  let extraClassDeclaration = [{
    void constrainOperands(::mlir::ggml::ShapeConstraints &constraints);
  }];

  let ggmlOperation = "MUL_MAT_ID";
}

def Ggml_AddIdOp : Ggml_Op<"add_id", [Pure]> {
  let summary = "Add each column the bias row its index chooses";
  let description = [{
    The bias half of a mixture of experts' projection (GGML's ADD_ID): each
    route of each token (`input` [N, routes, tokens]) plus the row of `bias`
    [N, experts] of the expert `indices` [routes, tokens] chose for it, in
    GGML's order.
  }];
  let arguments = (ins
    AnyRankedTensor:$input,
    AnyRankedTensor:$bias,
    AnyRankedTensor:$indices
  );
  let results = (outs AnyRankedTensor:$result);
  // What GGML asserts of its operands, said where the two were captured
  // equal.
  let extraClassDeclaration = [{
    void constrainOperands(::mlir::ggml::ShapeConstraints &constraints);
  }];

  let ggmlOperation = "ADD_ID";
}

def Ggml_AddOp : Ggml_BinaryTensorOp<"add"> {
  let summary = "Add tensors using GGML repeat semantics";

  let ggmlOperation = "ADD";
}
def Ggml_MulOp : Ggml_BinaryTensorOp<"mul"> {
  let summary = "Multiply tensors using GGML repeat semantics";

  let ggmlOperation = "MUL";
}
def Ggml_SubOp : Ggml_BinaryTensorOp<"sub"> {
  let summary = "Subtract tensors using GGML repeat semantics";

  let ggmlOperation = "SUB";
}
def Ggml_DivOp : Ggml_BinaryTensorOp<"div"> {
  let summary = "Divide tensors using GGML repeat semantics";

  let ggmlOperation = "DIV";
}

def Ggml_ScaleOp : Ggml_Op<"scale", [Pure]> {
  let summary = "Multiply by a constant and add another";
  let arguments = (ins AnyRankedTensor:$input, F32Attr:$scale, F32Attr:$bias);
  let results = (outs AnyRankedTensor:$result);

  let ggmlOperation = "SCALE";
  let ggmlParameters = "ScaleParameters";
  let ggmlSources = [
    FromF32<"scale", 0>,
    FromF32<"bias", 1>
  ];
}

def Ggml_ClampOp : Ggml_Op<"clamp", [Pure]> {
  let summary = "Bound every element below and above";
  let arguments = (ins AnyRankedTensor:$input, F32Attr:$minimum,
                   F32Attr:$maximum);
  let results = (outs AnyRankedTensor:$result);

  let ggmlOperation = "CLAMP";
  let ggmlParameters = "ClampParameters";
  let ggmlSources = [
    FromF32<"minimum", 0>,
    FromF32<"maximum", 1>
  ];
}

def Ggml_SumRowsOp : Ggml_Op<"sum_rows", [Pure]> {
  let summary = "Sum GGML rows along logical dimension zero";
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);

  let ggmlOperation = "SUM_ROWS";
}

def Ggml_SoftMaxOp : Ggml_Op<"soft_max", [Pure, AttrSizedOperandSegments]> {
  let summary = "GGML softmax with optional mask and attention sinks";
  let arguments = (ins
    AnyRankedTensor:$input,
    Optional<AnyRankedTensor>:$mask,
    Optional<AnyRankedTensor>:$sinks,
    F32Attr:$scale,
    F32Attr:$max_bias
  );
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $input (`mask` $mask^)? (`sinks` $sinks^)? attr-dict
    `:` functional-type(operands, results)
  }];
  // What GGML asserts of its operands, said where the two were captured
  // equal.
  let extraClassDeclaration = [{
    void constrainOperands(::mlir::ggml::ShapeConstraints &constraints);
  }];

  let ggmlOperation = "SOFT_MAX";
  let ggmlParameters = "SoftMaxParameters";
  let ggmlSources = [
    FromF32<"scale", 0>,
    FromF32<"max_bias", 1, "maxBias">
  ];
}

def Ggml_ArgsortOp : Ggml_Op<"argsort", [Pure]> {
  let summary = "Return per-row indices in ascending or descending order";
  let arguments = (ins AnyRankedTensor:$input, Ggml_SortOrderAttr:$order);
  let results = (outs AnyRankedTensor:$result);

  let ggmlOperation = "ARGSORT";
  let ggmlParameters = "ArgsortParameters";
  let ggmlSources = [
    FromI32Enum<"order", 0, "sort_order_name">
  ];
}

def Ggml_TopKOp : Ggml_Op<"top_k", [Pure]> {
  let summary = "Return the indices of each row's k largest elements";
  let description = [{
    Per row, the indices of its k largest elements, k the result's extent
    along GGML dimension zero. GGML returns them in no order; a lowering may
    order them.
  }];
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);

  let ggmlOperation = "TOP_K";
}

def Ggml_ReshapeOp : Ggml_ViewLikeOp<"reshape", []> {
  let summary = "Reinterpret a tensor with the same logical element count";
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);

  let ggmlOperation = "RESHAPE";
  let ggmlAliasedOperand = 0;
}

def Ggml_ViewOp : Ggml_ViewLikeOp<"view", []> {
  let summary = "Read an existing buffer through different extents or strides";
  let description = [{
    The strides this walks and the byte it starts at are the result's
    `#ggml.layout`: they are what the result *is*, and for a view those are the
    same thing. GGML moves no bytes here.
  }];
  let arguments = (ins
    AnyRankedTensor:$input,
    OptionalAttr<AnyAttr>:$byte_offset,
    OptionalAttr<ArrayAttr>:$byte_strides
  );
  let results = (outs AnyRankedTensor:$result);

  let ggmlOperation = "VIEW";
  let ggmlAliasedOperand = 0;
  let ggmlParameters = "ViewParameters";
  let ggmlSources = [
    FromTensor<"byte_offset", "int64_t", "viewOffs", "byteOffset">
  ];
}

def Ggml_PermuteOp : Ggml_ViewLikeOp<"permute", []> {
  let summary = "Permute four raw GGML dimensions";
  let description = [{
    Applies the source GGML axis permutation to a rank-4 tensor. The verifier
    checks both that `axes` is a permutation and that the result type has the
    corresponding permuted shape and unchanged element type.
  }];
  let arguments = (ins AnyRankedTensor:$input, I64ArrayAttr:$axes);
  let results = (outs AnyRankedTensor:$result);

  let ggmlOperation = "PERMUTE";
  let ggmlAliasedOperand = 0;
  let ggmlParameters = "PermuteParameters";
  let ggmlSources = [
    FromI32Run<"axes", 0, 4>
  ];
  // GGML spells the swap of the first two axes separately, and stores no axes
  // for it because the name is the axes.
  let ggmlAlsoSpelled = [
    GgmlSpelling<"TRANSPOSE", [Fixed<"axes", "{1, 0, 2, 3}">]>
  ];
}

def Ggml_RopeOp : Ggml_Op<"rope", [Pure]> {
  let arguments = (ins
    AnyRankedTensor:$input,
    AnyRankedTensor:$positions,
    Optional<AnyRankedTensor>:$frequency_factors,
    DefaultValuedAttr<I64Attr, "0">:$n_past,
    I64Attr:$dimensions,
    Ggml_RopeModeAttr:$mode,
    DefaultValuedAttr<I64Attr, "0">:$legacy_context,
    I64Attr:$original_context,
    F32Attr:$frequency_base,
    F32Attr:$frequency_scale,
    F32Attr:$extension_factor,
    F32Attr:$attention_factor,
    F32Attr:$beta_fast,
    F32Attr:$beta_slow,
    OptionalAttr<I64ArrayAttr>:$sections,
    DefaultValuedAttr<I64Attr, "0">:$n_offs
  );
  let results = (outs AnyRankedTensor:$result);
  // What GGML asserts of its operands, said where the two were captured
  // equal.
  let extraClassDeclaration = [{
    void constrainOperands(::mlir::ggml::ShapeConstraints &constraints);
  }];

  let ggmlOperation = "ROPE";
  let ggmlParameters = "RopeParameters";
  let ggmlSources = [
    FromI32<"n_past", 0, "pastTokenCount">,
    FromI32<"dimensions", 1>,
    FromI32Enum<"mode", 2, "rope_mode_name">,
    FromI32<"legacy_context", 3>,
    FromI32<"original_context", 4>,
    FromF32<"frequency_base", 5>,
    FromF32<"frequency_scale", 6>,
    FromF32<"extension_factor", 7>,
    FromF32<"attention_factor", 8>,
    FromF32<"beta_fast", 9>,
    FromF32<"beta_slow", 10>,
    FromI32Run<"sections", 11, 4>,
    FromI32<"n_offs", 15, "offsetCount">
  ];
}

def Ggml_SetRowsOp : Ggml_Op<"set_rows", [Pure, DestinationStyleOpInterface]> {
  let summary = "Functionally updates selected rows of a destination tensor";
  let description = [{
    GGML writes the selected rows into the destination's own buffer. The import
    turns that into a value, but the destination is still where the result
    lives, which is what makes this a destination-style operation and what
    lets the state donation proof ask whether the buffer may be reused.
  }];
  let arguments = (ins
    AnyRankedTensor:$updates,
    AnyRankedTensor:$indices,
    AnyRankedTensor:$destination
  );
  let results = (outs AnyRankedTensor:$result);
  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getDestinationMutable();
    }
    // What GGML asserts of its operands, said where the two were captured
    // equal.
    void constrainOperands(::mlir::ggml::ShapeConstraints &constraints);
  }];

  let ggmlOperation = "SET_ROWS";
  let ggmlAliasedOperand = 2;
}

def Ggml_PadOp : Ggml_Op<"pad", [Pure]> {
  let summary = "Widen a tensor with zeroes on either side of each axis";
  let description = [{
    GGML's PAD (`ggml_pad_ext`). `padding` is eight values in GGML's order --
    before and after, for each of the four dimensions -- so each extent grows
    by the two that belong to it. GGML can also wrap around instead of
    filling with zeroes (`ggml_pad_circular`), which the verifier refuses.
  }];
  let arguments = (ins
    AnyRankedTensor:$input,
    I64ArrayAttr:$padding,
    DefaultValuedAttr<BoolAttr, "false">:$circular
  );
  let results = (outs AnyRankedTensor:$result);

  let ggmlOperation = "PAD";
  let ggmlParameters = "PadParameters";
  let ggmlSources = [
    FromI32Run<"padding", 0, 8>,
    FromI32Flag<"circular", 8>
  ];
}

def Ggml_ConcatOp : Ggml_Op<"concat", [Pure]> {
  let summary = "Join two tensors along one GGML dimension";
  let description = [{
    GGML's CONCAT (`ggml_concat`): `rhs` after `lhs` along GGML dimension
    `dimension`, every other extent the two share.
  }];
  let arguments = (ins AnyRankedTensor:$lhs, AnyRankedTensor:$rhs,
                       I64Attr:$dimension);
  let results = (outs AnyRankedTensor:$result);
  // GGML asserts the extents the two do not join along are equal, which
  // says so where they were captured equal.
  let extraClassDeclaration = [{
    void constrainOperands(::mlir::ggml::ShapeConstraints &constraints);
  }];

  let ggmlOperation = "CONCAT";
  let ggmlParameters = "ConcatParameters";
  let ggmlSources = [
    FromI32<"dimension", 0>
  ];
}

def Ggml_UnaryOp : Ggml_Op<"unary", [Pure]> {
  let summary = "One elementwise function of one tensor";
  let description = [{
    GGML's UNARY (`ggml_unary` and its named forms: `ggml_silu`,
    `ggml_sigmoid`, `ggml_softplus`, ...): `unary_kind` applied to every
    element.
  }];
  let arguments = (ins AnyRankedTensor:$input, Ggml_UnaryKindAttr:$unary_kind);
  let results = (outs AnyRankedTensor:$result);

  let ggmlOperation = "UNARY";
  let ggmlParameters = "UnaryParameters";
  let ggmlSources = [
    FromI32Enum<"unary_kind", 0, "unary_kind_name", "kind">
  ];
}

/// One elementwise function GGML spells as an operation of its own.
class Ggml_ElementwiseFunctionOp<string mnemonic, string operation,
                                 string what>
    : Ggml_Op<mnemonic, [Pure]> {
  let summary = what;
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);

  let ggmlOperation = operation;
}

def Ggml_SqrOp : Ggml_ElementwiseFunctionOp<"sqr", "SQR",
                                            "The square of every element">;
def Ggml_SqrtOp : Ggml_ElementwiseFunctionOp<"sqrt", "SQRT",
                                             "The square root of every element">;
def Ggml_LogOp : Ggml_ElementwiseFunctionOp<"log", "LOG",
                                            "The natural logarithm of every element">;

def Ggml_Pool1dOp : Ggml_Op<"pool_1d", [Pure]> {
  let summary = "A reduction of windows along GGML dimension zero";
  let description = [{
    GGML's POOL_1D (`ggml_pool_1d`): windows of `kernel` elements, `stride`
    apart, of dimension zero padded by `padding` on both sides, each reduced
    to its maximum or its average; the other dimensions are carried through.
    The result's dimension zero is GGML's `(extent + 2 * padding - kernel) /
    stride + 1`.
  }];
  let arguments = (ins
    AnyRankedTensor:$input,
    Ggml_PoolKindAttr:$pool_kind,
    I64Attr:$kernel,
    I64Attr:$stride,
    I64Attr:$padding
  );
  let results = (outs AnyRankedTensor:$result);

  let ggmlOperation = "POOL_1D";
  let ggmlParameters = "Pool1dParameters";
  let ggmlSources = [
    FromI32Enum<"pool_kind", 0, "pool_kind_name", "poolKind">,
    FromI32<"kernel", 1>,
    FromI32<"stride", 2>,
    FromI32<"padding", 3>
  ];
}

def Ggml_Pool2dOp : Ggml_Op<"pool_2d", [Pure]> {
  let summary = "A reduction of windows over GGML dimensions zero and one";
  let description = [{
    GGML's POOL_2D (`ggml_pool_2d`): windows of `kernel0` by `kernel1`
    elements, `stride0` and `stride1` apart, of dimensions zero and one padded
    by `padding0` and `padding1` on both sides, each reduced to its maximum or
    its average over the whole window; dimensions two and three are carried
    through. Dimension d of the result is GGML's `(extent + 2 * padding -
    kernel) / stride + 1`.
  }];
  let arguments = (ins
    AnyRankedTensor:$input,
    Ggml_PoolKindAttr:$pool_kind,
    I64Attr:$kernel0,
    I64Attr:$kernel1,
    I64Attr:$stride0,
    I64Attr:$stride1,
    I64Attr:$padding0,
    I64Attr:$padding1
  );
  let results = (outs AnyRankedTensor:$result);

  let ggmlOperation = "POOL_2D";
  let ggmlParameters = "Pool2dParameters";
  let ggmlSources = [
    FromI32Enum<"pool_kind", 0, "pool_kind_name", "poolKind">,
    FromI32<"kernel0", 1>,
    FromI32<"kernel1", 2>,
    FromI32<"stride0", 3>,
    FromI32<"stride1", 4>,
    FromI32<"padding0", 5>,
    FromI32<"padding1", 6>
  ];
}

def Ggml_UpscaleOp : Ggml_Op<"upscale", [Pure]> {
  let summary = "An interpolation to the result's extents";
  let description = [{
    GGML's UPSCALE (`ggml_interpolate`): the input resampled to the result's
    extents, which whoever built the graph chose. `mode`'s low byte is GGML's
    scale mode (nearest, bilinear, bicubic), its higher bits its flags (align
    corners, antialias).
  }];
  let arguments = (ins AnyRankedTensor:$input, I64Attr:$mode);
  let results = (outs AnyRankedTensor:$result);

  let ggmlOperation = "UPSCALE";
  let ggmlParameters = "UpscaleParameters";
  let ggmlSources = [
    FromI32<"mode", 0>
  ];
}

def Ggml_Im2colOp : Ggml_Op<"im2col", [Pure]> {
  let summary = "Each window of an image as a column";
  let description = [{
    GGML's IM2COL (`ggml_im2col`): for each window of a convolution of the
    `image` [width, height, channels, batch] by a kernel of `kernel`'s extents
    [kernel width, kernel height, channels, outputs] - `stride*`,
    `padding*` and `dilation*` apart along dimensions zero and one - the
    window's elements in a row [channels * kernel height * kernel width]. The
    result is [that row, output width, output height, batch] (`two_d`; a 1-D
    im2col is not lowered). Only `kernel`'s extents are read.
  }];
  let arguments = (ins
    AnyRankedTensor:$kernel,
    AnyRankedTensor:$image,
    I64Attr:$stride0,
    I64Attr:$stride1,
    I64Attr:$padding0,
    I64Attr:$padding1,
    I64Attr:$dilation0,
    I64Attr:$dilation1,
    BoolAttr:$two_d
  );
  let results = (outs AnyRankedTensor:$result);

  // The image has the kernel's channels.
  let extraClassDeclaration = [{
    void constrainOperands(::mlir::ggml::ShapeConstraints &constraints);
  }];

  let ggmlOperation = "IM2COL";
  let ggmlParameters = "Im2colParameters";
  let ggmlSources = [
    FromI32<"stride0", 0>,
    FromI32<"stride1", 1>,
    FromI32<"padding0", 2>,
    FromI32<"padding1", 3>,
    FromI32<"dilation0", 4>,
    FromI32<"dilation1", 5>,
    FromI32Flag<"two_d", 6>
  ];
}

def Ggml_Conv2dDwOp : Ggml_Op<"conv_2d_dw", [Pure]> {
  let summary = "A direct depthwise 2-D convolution";
  let description = [{
    GGML's CONV_2D_DW (`ggml_conv_2d_dw_direct`): each channel of the input
    [W, H, C, N] convolved with its own kernel of the kernel [KW, KH, 1, C],
    with GGML's strides, paddings and dilations, to [OW, OH, C, N] where
    OW is `(W + 2 * pad_w - dilation_w * (KW - 1) - 1) / stride_w + 1` (OH
    alike).
  }];
  let arguments = (ins
    AnyRankedTensor:$kernel,
    AnyRankedTensor:$input,
    I64Attr:$stride_w,
    I64Attr:$stride_h,
    I64Attr:$pad_w,
    I64Attr:$pad_h,
    I64Attr:$dilation_w,
    I64Attr:$dilation_h
  );
  let results = (outs AnyRankedTensor:$result);

  let ggmlOperation = "CONV_2D_DW";
  let extraClassDeclaration = [{
    void constrainOperands(::mlir::ggml::ShapeConstraints &constraints);
  }];
  let ggmlParameters = "Conv2dDwParameters";
  let ggmlSources = [
    FromI32<"stride_w", 0>,
    FromI32<"stride_h", 1>,
    FromI32<"pad_w", 2>,
    FromI32<"pad_h", 3>,
    FromI32<"dilation_w", 4>,
    FromI32<"dilation_h", 5>
  ];
}

def Ggml_RepeatOp : Ggml_Op<"repeat", [Pure]> {
  let summary = "The input tiled to the result's extents";
  let description = [{
    GGML's REPEAT (`ggml_repeat`, `ggml_repeat_4d`): the input repeated
    along each dimension as many times as the result's extent is the
    input's, which it divides.
  }];
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);

  let ggmlOperation = "REPEAT";
}

def Ggml_ContOp : Ggml_Op<"cont", [Pure]> {
  let summary = "The input's elements, in their logical order, densely";
  let description = [{
    GGML's CONT (`ggml_cont` and `ggml_cont_1d` to `ggml_cont_4d`): the
    input's elements in GGML's logical order, in fresh dense storage of the
    result's extents, which hold as many elements.
  }];
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);

  let ggmlOperation = "CONT";
}

def Ggml_CpyOp : Ggml_Op<"cpy",
    [Pure, DeclareOpInterfaceMethods<ViewLikeOpInterface>]> {
  let summary = "The source's elements, written into a destination";
  let description = [{
    GGML's CPY (`ggml_cpy`, `ggml_cast`): the source's elements in GGML's
    logical order, converted to the destination's element type and written
    into it, which the result is. `ggml_cast` makes the destination itself
    (`implicit_destination`): the result then owns its bytes.
  }];
  let arguments = (ins
    AnyRankedTensor:$source,
    Optional<AnyRankedTensor>:$destination,
    DefaultValuedAttr<BoolAttr, "false">:$implicit_destination
  );
  let results = (outs AnyRankedTensor:$result);
  let extraClassDeclaration = [{
    void constrainOperands(::mlir::ggml::ShapeConstraints &constraints);
  }];
  let extraClassDefinition = [{
    ::mlir::Value $cppClass::getViewSource() {
      return getImplicitDestination() ? ::mlir::Value() : getDestination();
    }
  }];

  let ggmlOperation = "CPY";
  let ggmlAliasedOperand = 1;
  let ggmlParameters = "CopyParameters";
  let ggmlSources = [
    FromTensor<"implicit_destination", "bool", "src[1] == &tensor">
  ];
}

def Ggml_FillOp : Ggml_Op<"fill",
    [Pure, DeclareOpInterfaceMethods<ViewLikeOpInterface>]> {
  let summary = "One value everywhere, shaped like the input";
  let description = [{
    GGML's FILL (`ggml_fill`, `ggml_fill_inplace`): the input's shape and
    element type, `value` in every element. The in-place form writes the
    input's own bytes (llama.cpp zeroes a recurrent state with it).
  }];
  let arguments = (ins
    AnyRankedTensor:$input,
    F32Attr:$value,
    DefaultValuedAttr<BoolAttr, "false">:$in_place
  );
  let results = (outs AnyRankedTensor:$result);
  let extraClassDefinition = [{
    ::mlir::Value $cppClass::getViewSource() {
      return getInPlace() ? getInput() : ::mlir::Value();
    }
  }];

  let ggmlOperation = "FILL";
  let ggmlParameters = "FillParameters";
  let ggmlSources = [
    FromF32<"value", 0>,
    FromTensor<"in_place", "bool", "viewSrc != nullptr">
  ];
}

def Ggml_SsmConvOp : Ggml_Op<"ssm_conv", [Pure]> {
  let summary = "A state-space model's depthwise causal convolution";
  let description = [{
    GGML's SSM_CONV (`ggml_ssm_conv`): over an input of the carried state's
    columns and the step's, [kernel - 1 + tokens, channels, sequences, 1], a
    unit-stride valid depthwise convolution by a kernel [kernel, channels, 1,
    1], to [channels, tokens, sequences, 1].
  }];
  let arguments = (ins AnyRankedTensor:$input, AnyRankedTensor:$kernel);
  let results = (outs AnyRankedTensor:$result);
  let extraClassDeclaration = [{
    void constrainOperands(::mlir::ggml::ShapeConstraints &constraints);
  }];

  let ggmlOperation = "SSM_CONV";
}

def Ggml_SsmScanOp : Ggml_Op<"ssm_scan", [Pure]> {
  let summary = "A selective state-space scan (Mamba)";
  let description = [{
    GGML's SSM_SCAN (`ggml_ssm_scan`): each sequence continues the state row
    `ids` names; one row of the per-token outputs, then
    `state_snapshot_count` snapshots of each sequence's state. `a` is one
    decay a head (Mamba-2) or one a state channel and head (Mamba-1).
  }];
  let arguments = (ins
    AnyRankedTensor:$state,
    AnyRankedTensor:$x,
    AnyRankedTensor:$dt,
    AnyRankedTensor:$a,
    AnyRankedTensor:$b,
    AnyRankedTensor:$c,
    AnyRankedTensor:$ids,
    I64Attr:$state_snapshot_count
  );
  let results = (outs AnyRankedTensor:$result);

  let ggmlOperation = "SSM_SCAN";
  let ggmlParameters = "SsmScanParameters";
  let ggmlSources = [
    FromI32<"state_snapshot_count", 0, "stateSnapshotCount">
  ];
}

def Ggml_GatedDeltaNetOp : Ggml_Op<"gated_delta_net", [Pure]> {
  let summary = "Gated delta rule recurrent attention";
  let description = [{
    GGML's GATED_DELTA_NET (`ggml_gated_delta_net_ext`). Per value head h of
    a state S (S[v][k], each row a value channel), for each token:
    S = exp(g) S; S += k (x) beta (v - S k); out = S q / sqrt(Sv). Query
    and key heads repeat over the value heads (head h reads h mod their
    count).
    The result is packed: [Sv * H, tokens * sequences] of attention rows,
    then `state_snapshot_count` states of every sequence, the newest first
    (slot i the state i tokens back; slots past the step's tokens are not
    written).

    With a `replay` (speculative decoding's rollback: GGML's pending keys
    [Sk, Hk, P, B], pending values [Sv, H, P, B], their gates then betas
    [1, H, 2 P, B], and the counts I32 [B]), the first counts[b] of the
    `replay_tokens` (P) pending tokens of sequence b run first, from the
    state. The state the result holds is then the state after the replay
    when `keep_replayed` is set, else the final one; one snapshot.
  }];
  let arguments = (ins
    AnyRankedTensor:$query,
    AnyRankedTensor:$key,
    AnyRankedTensor:$value,
    AnyRankedTensor:$decay,
    AnyRankedTensor:$beta,
    AnyRankedTensor:$state,
    Variadic<AnyRankedTensor>:$replay,
    I64Attr:$state_snapshot_count,
    DefaultValuedAttr<I64Attr, "0">:$replay_tokens,
    DefaultValuedAttr<I64Attr, "0">:$keep_replayed
  );
  let results = (outs AnyRankedTensor:$result);
  let extraClassDeclaration = [{
    void constrainOperands(::mlir::ggml::ShapeConstraints &constraints);
    /// Whether the pending tokens of a replay run first.
    bool hasReplay() { return !getReplay().empty(); }
    ::mlir::Value getPendingKeys() { return getReplay()[0]; }
    ::mlir::Value getPendingValues() { return getReplay()[1]; }
    ::mlir::Value getPendingGates() { return getReplay()[2]; }
    ::mlir::Value getPendingCounts() { return getReplay()[3]; }
    ::mlir::LogicalResult verifyReplay();
  }];

  let ggmlOperation = "GATED_DELTA_NET";
  let ggmlParameters = "GatedDeltaNetParameters";
  let ggmlSources = [
    FromI32<"state_snapshot_count", 0, "stateSnapshotCount">,
    FromI32<"replay_tokens", 1, "replayTokens">,
    FromI32<"keep_replayed", 2, "keepReplayed">
  ];
}

def Ggml_ArangeOp : Ggml_Op<"arange", [Pure]> {
  let summary = "Evenly spaced values";
  let description = [{
    GGML's ARANGE (`ggml_arange`): `start`, `start + step`, ... below
    `stop`, ceil((stop - start) / step) F32 values.
  }];
  let arguments = (ins F32Attr:$start, F32Attr:$stop, F32Attr:$step);
  let results = (outs AnyRankedTensor:$result);

  let ggmlOperation = "ARANGE";
  let ggmlParameters = "ArangeParameters";
  let ggmlSources = [
    FromF32<"start", 0>,
    FromF32<"stop", 1>,
    FromF32<"step", 2>
  ];
}

def Ggml_StoreOp : Ggml_Op<"store", [Pure, DestinationStyleOpInterface]> {
  let summary = "A state with a span of it replaced";
  let description = [{
    No GGML operation: what a GGML write through a view of a dense span of a
    state (a FILL or CPY into a view of it, as llama.cpp zeroes a recurrent
    state's cell, keeps a step's last states or a speculative step's pending
    inputs) leaves the state holding. `value` is the write's result, its
    layout the span it covers in the state's bytes; `storage` the state
    before.
  }];
  let arguments = (ins AnyRankedTensor:$storage, AnyRankedTensor:$value);
  let results = (outs AnyRankedTensor:$result);
  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getStorageMutable();
    }
  }];
}

def Ggml_FlashAttentionExtOp : Ggml_Op<"flash_attention_ext", [Pure, AttrSizedOperandSegments]> {
  let arguments = (ins
    AnyRankedTensor:$query,
    AnyRankedTensor:$key,
    AnyRankedTensor:$value,
    Optional<AnyRankedTensor>:$mask,
    Optional<AnyRankedTensor>:$sinks,
    F32Attr:$scale,
    F32Attr:$max_bias,
    F32Attr:$logit_softcap,
    Ggml_ComputePrecisionAttr:$precision
  );
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $query `,` $key `,` $value (`mask` $mask^)? (`sinks` $sinks^)? attr-dict
    `:` functional-type(operands, results)
  }];
  // What GGML asserts of its operands, said where the two were captured
  // equal.
  let extraClassDeclaration = [{
    void constrainOperands(::mlir::ggml::ShapeConstraints &constraints);
  }];

  let ggmlOperation = "FLASH_ATTN_EXT";
  let ggmlParameters = "FlashAttentionParameters";
  let ggmlSources = [
    FromF32<"scale", 0>,
    FromF32<"max_bias", 1, "maxBias">,
    FromF32<"logit_softcap", 2, "logitSoftcap">,
    FromI32Enum<"precision", 3, "compute_precision_name">
  ];
}

def Ggml_GluOp : Ggml_Op<"glu", [Pure]> {
  let arguments = (ins
    AnyRankedTensor:$gate,
    Optional<AnyRankedTensor>:$up,
    Ggml_GluKindAttr:$glu_kind,
    DefaultValuedAttr<BoolAttr, "true">:$split,
    DefaultValuedAttr<BoolAttr, "false">:$swapped,
    DefaultValuedAttr<F32Attr, "0.0">:$alpha,
    DefaultValuedAttr<F32Attr, "0.0">:$limit
  );
  let results = (outs AnyRankedTensor:$result);
  // What GGML asserts of its operands, said where the two were captured
  // equal.
  let extraClassDeclaration = [{
    void constrainOperands(::mlir::ggml::ShapeConstraints &constraints);
  }];

  let ggmlOperation = "GLU";
  let ggmlParameters = "GluParameters";
  // A GLU splits one operand in half unless it was given two.
  let ggmlOperandArguments = [FromOperandPresence<"split", 1>];
  let ggmlSources = [
    FromI32Enum<"glu_kind", 0, "glu_kind_name", "kind">,
    FromI32Flag<"swapped", 1>,
    FromF32<"alpha", 2>,
    FromF32<"limit", 3>
  ];
}

def Ggml_LightningIndexerOp : Ggml_Op<"lightning_indexer", [Pure]> {
  let summary = "Sparse attention's indexer scores";
  let description = [{
    GGML's LIGHTNING_INDEXER (`ggml_lightning_indexer`): the score of key
    `j` for token `t` is the sum over the indexer's heads `h` of the rectified
    dot product of `q` [d, heads, tokens, streams] and `k` [d, 1, keys,
    streams], weighted by `weights` [heads, tokens, 1, streams], plus the F16
    `mask` [keys, tokens, 1, streams'] - to [keys, tokens, 1, streams].
  }];
  let arguments = (ins
    AnyRankedTensor:$q,
    AnyRankedTensor:$k,
    AnyRankedTensor:$weights,
    AnyRankedTensor:$mask
  );
  let results = (outs AnyRankedTensor:$result);

  // What GGML asserts of its operands, said where the two were captured
  // equal.
  let extraClassDeclaration = [{
    void constrainOperands(::mlir::ggml::ShapeConstraints &constraints);
  }];

  let ggmlOperation = "LIGHTNING_INDEXER";
}

def Ggml_TopKMaskOp : Ggml_Op<"top_k_mask", [Pure, AttrSizedOperandSegments]> {
  let summary = "An attention mask that keeps only the picked cells";
  let description = [{
    GGML's TOP_K_MASK (`ggml_top_k_mask`): each row [cells] of the result is
    minus infinity but at the cells it keeps, which hold `mask`'s value
    (broadcast to the rows): the members of the picks `top_k` [picks, rows]
    names - each pick a cell, or, with `blocks` [members, picks], a block of
    cells - whose `score` [picks, rows] is above minus infinity, and the
    `extra` [cells, rows] cells. A cell outside the row is kept nowhere.
  }];
  let arguments = (ins
    AnyRankedTensor:$mask,
    AnyRankedTensor:$top_k,
    Optional<AnyRankedTensor>:$score,
    Optional<AnyRankedTensor>:$blocks,
    Optional<AnyRankedTensor>:$extra
  );
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $mask `,` $top_k (`score` $score^)? (`blocks` $blocks^)?
    (`extra` $extra^)? attr-dict `:` functional-type(operands, results)
  }];

  // What GGML asserts of its operands, said where the two were captured
  // equal.
  let extraClassDeclaration = [{
    void constrainOperands(::mlir::ggml::ShapeConstraints &constraints);
  }];

  let ggmlOperation = "TOP_K_MASK";
}

def Ggml_Dsv4HcPreOp : Ggml_Op<"dsv4_hc_pre", [Pure]> {
  let summary = "Hyper-connections' streams reduced to one";
  let description = [{
    GGML's DSV4_HC_PRE (`ggml_dsv4_hc_pre`, `ggml_dsv4_hc_pre_gated`): of
    `x` [n_embd, streams, tokens], `scale` times the sum over the streams of
    each stream weighted by `weights` [streams, tokens] - or, `gated`, by the
    sigmoid of `weights` [n_embd, streams, tokens] - to [n_embd, tokens].
  }];
  let arguments = (ins
    AnyRankedTensor:$x,
    AnyRankedTensor:$weights,
    F32Attr:$scale,
    BoolAttr:$gated
  );
  let results = (outs AnyRankedTensor:$result);

  // What GGML asserts of its operands, said where the two were captured
  // equal.
  let extraClassDeclaration = [{
    void constrainOperands(::mlir::ggml::ShapeConstraints &constraints);
  }];

  let ggmlOperation = "DSV4_HC_PRE";
  let ggmlParameters = "HcPreParameters";
  let ggmlSources = [
    FromF32<"scale", 0>,
    FromI32Flag<"gated", 1>
  ];
}

def Ggml_Dsv4HcPostOp : Ggml_Op<"dsv4_hc_post", [Pure]> {
  let summary = "A block's output written back into hyper-connections' streams";
  let description = [{
    GGML's DSV4_HC_POST (`ggml_dsv4_hc_post`): stream `d` of the result
    [n_embd, streams, tokens] is `x` [n_embd, tokens] times `post` [streams,
    tokens] at `d`, plus the `residual` streams mixed by `comb` [streams
    (to), streams (from), tokens] - without it, `residual`'s stream `d`.
  }];
  let arguments = (ins
    AnyRankedTensor:$x,
    AnyRankedTensor:$residual,
    AnyRankedTensor:$post,
    Optional<AnyRankedTensor>:$comb
  );
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $x `,` $residual `,` $post (`comb` $comb^)? attr-dict
    `:` functional-type(operands, results)
  }];

  // What GGML asserts of its operands, said where the two were captured
  // equal.
  let extraClassDeclaration = [{
    void constrainOperands(::mlir::ggml::ShapeConstraints &constraints);
  }];

  let ggmlOperation = "DSV4_HC_POST";
}

#endif // HIP_DIALECT_GGML_IR_GGMLOPS_TD
