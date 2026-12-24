/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip_fusion_transform.hpp -- native support for the HIP-to-HIP rewrite
// patterns in this directory.
//
// `run()` below is the generic half: it parses the embedded PDL module, binds
// the native helpers, and applies the patterns. It is indifferent to what the
// patterns do, so a one-to-many, many-to-one or many-to-many `hip.*` rewrite
// all go through it unchanged.
//
// The helpers come in two groups:
//
//   * op-agnostic helpers that any pattern can reuse;
//   * readers for a specific op family, currently the Q/DQ quantization
//     parameters.
//
// Adding a pattern that needs a new native helper means adding it below,
// registering it in `registerNativeHelpers`, and declaring it in
// HipFusionTransformPatterns.pdll. Prefer extending the op-agnostic group.
//
// A native C++ pattern, on the other hand, is its own `<name>.hpp` + `.cpp`
// pair holding a populate function that `run()` calls. The split is what
// keeps this header from growing a pattern's implementation every time one is
// added: only the declaration crosses into the translation units that
// instantiate `run()`.
#pragma once

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/IR/HipQdqIo.h"

#include "batch_norm_fusion.hpp"
#include "decomposed_attention_fusion.hpp"
#include "fusion_utils.hpp"
#include "geglu_fusion.hpp"
#include "gelu_fusion.hpp"
#include "gemm_to_matmul.hpp"
#include "hc_pre_mix_gemm_fusion.hpp"
#include "hyper_connection_up_pre_mix.hpp"
#include "linear_attention_group_fold.hpp"
#include "matmul_nbits_group.hpp"
#include "mla_attention_fusion.hpp"
#include "pad_pad_fusion.hpp"
#include "patch_embed_conv_to_gemm.hpp"
#include "reduce_chain_fusion.hpp"
#include "scaled_masked_softmax_fusion.hpp"
#include "swiglu_fusion.hpp"
#include "transpose_removal/transpose_removal.hpp"
#include "vision_attention_fusion.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/PDL/IR/PDL.h"
#include "mlir/Dialect/PDL/IR/PDLOps.h"
#include "mlir/Dialect/PDLInterp/IR/PDLInterp.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MemoryBufferRef.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

namespace hip {
namespace fusion_transform {

//===----------------------------------------------------------------------===//
// IR readers
//===----------------------------------------------------------------------===//

/// value is const op and return value as DenseElementsAttr, if not return {}
inline mlir::DenseElementsAttr tryHipConstantPayload(mlir::Value value) {
  if (!value)
    return {};
  auto constOp =
      mlir::dyn_cast_or_null<mlir::hip::ConstantOp>(value.getDefiningOp());
  if (!constOp)
    return {};
  return mlir::dyn_cast_or_null<mlir::DenseElementsAttr>(
      constOp->getAttr("value"));
}

/// value is a splat float constant and return it as float, if not return
/// nullopt
inline std::optional<float> tryHipSplatScale(mlir::Value value) {
  mlir::DenseElementsAttr payload = tryHipConstantPayload(value);
  // A non-splat scale is per-axis and has no single scalar equivalent.
  if (!payload || !payload.isSplat())
    return std::nullopt;
  // getSplatValue<FloatAttr> asserts on a non-float payload, so the element
  // type is what guards the read rather than a dyn_cast on its result.
  if (!mlir::isa<mlir::FloatType>(payload.getElementType()))
    return std::nullopt;
  return static_cast<float>(
      payload.getSplatValue<mlir::FloatAttr>().getValueAsDouble());
}

inline mlir::Value getQdqZeroPoint(mlir::Operation *op) {
  // Read through the ODS accessor, not an operand index: the zero point is
  // optional, and an absent one shifts the DPS init operand into its slot.
  if (auto quantOp = mlir::dyn_cast_or_null<mlir::hip::QuantizeLinearOp>(op))
    return quantOp.getZeroPoint();
  if (auto dequantOp =
          mlir::dyn_cast_or_null<mlir::hip::DequantizeLinearOp>(op))
    return dequantOp.getZeroPoint();
  return {};
}

inline mlir::IntegerType getQdqQuantizedElementType(mlir::Operation *op) {
  mlir::Type type;
  if (auto quantOp = mlir::dyn_cast_or_null<mlir::hip::QuantizeLinearOp>(op))
    type = quantOp.getOutput().getType();
  else if (auto dequantOp =
               mlir::dyn_cast_or_null<mlir::hip::DequantizeLinearOp>(op))
    type = dequantOp.getInput().getType();
  auto shaped = mlir::dyn_cast_or_null<mlir::ShapedType>(type);
  if (!shaped)
    return {};
  return mlir::dyn_cast<mlir::IntegerType>(shaped.getElementType());
}

/// op is a Q/DQ whose zero point is a splat constant and return it as int64,
/// an absent operand returns absentValue, anything else nullopt
inline std::optional<int64_t> tryHipQdqZeropoint(mlir::Operation *op,
                                                 int64_t absentValue) {
  if (!op)
    return std::nullopt;
  mlir::Value zeroPoint = getQdqZeroPoint(op);
  // ONNX makes the operand optional and defines its absence as zero.
  if (!zeroPoint)
    return absentValue;
  mlir::DenseElementsAttr payload = tryHipConstantPayload(zeroPoint);
  if (!payload || !payload.isSplat())
    return std::nullopt;
  if (!mlir::isa<mlir::IntegerType>(payload.getElementType()))
    return std::nullopt;
  // The payload's own element type carries no signedness for the signless
  // integers the importer produces, so the stored type of the quantized side
  // is what decides how the raw bits are read.
  auto intType = getQdqQuantizedElementType(op);
  if (!intType)
    return std::nullopt;
  llvm::APInt raw = payload.getSplatValue<llvm::APInt>();
  return intType.isUnsigned() ? static_cast<int64_t>(raw.getZExtValue())
                              : raw.getSExtValue();
}

/// op's `name` attribute as a signed int64, absentValue when it is missing,
/// nullopt when it is present but not a 64-bit integer
inline std::optional<int64_t>
tryHipIntAttr(mlir::Operation *op, llvm::StringRef name, int64_t defaultValue) {
  if (!op)
    return std::nullopt;
  auto attr = op->getAttrOfType<mlir::IntegerAttr>(name);
  if (!attr)
    return defaultValue;
  // Every hip op attribute read this way is declared I64Attr, so a different
  // width means the name does not refer to the attribute the caller meant.
  if (!attr.getType().isInteger(64))
    return std::nullopt;
  return attr.getValue().getSExtValue();
}

/// op's `name` array attribute holds exactly `size` integers, all equal to
/// `expected`
inline bool hipListAttrAllEqual(mlir::Operation *op, llvm::StringRef name,
                                int64_t size, int64_t expected) {
  auto arrayAttr = op->getAttrOfType<mlir::ArrayAttr>(name);
  // Unlike their ONNX counterparts these attributes are declared required on
  // the hip op, so an absent one is a malformed op rather than a per-axis
  // default to be filled in. The length is checked because a replacement that
  // hard-codes the geometry is only justified for the rank it was written for.
  if (!arrayAttr || static_cast<int64_t>(arrayAttr.size()) != size)
    return false;
  return llvm::all_of(arrayAttr, [&](mlir::Attribute entry) {
    auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(entry);
    return intAttr && intAttr.getValue().getSExtValue() == expected;
  });
}

//===----------------------------------------------------------------------===//
// Match constraints
//===----------------------------------------------------------------------===//
// Result-free by construction, so several patterns rooted at the same op may
// share them. A constraint that returned a value would make the PDL module
// fail to lower ("operand does not dominate this use"); every extraction
// therefore happens in the rewrite section below.

/// resultType and shapeSource are ranked tensors of the same rank
inline bool isBuildableInit(mlir::Type resultType, mlir::Value shapeSource) {
  auto initType = mlir::dyn_cast_or_null<mlir::RankedTensorType>(resultType);
  if (!initType || !shapeSource)
    return false;
  auto sourceType =
      mlir::dyn_cast<mlir::RankedTensorType>(shapeSource.getType());
  return sourceType && sourceType.getRank() == initType.getRank();
}

/// resultType and shapeSource are accepted by BuildInit
inline mlir::LogicalResult canBuildInit(mlir::PatternRewriter &,
                                        mlir::PDLResultList &,
                                        llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 2)
    return mlir::failure();
  // BuildInit itself has no failure path: a native rewrite that returns
  // failure without pushing its declared result trips an assert in the PDL
  // bytecode, so every precondition it needs is checked here instead.
  return mlir::success(isBuildableInit(args[0].dyn_cast<mlir::Type>(),
                                       args[1].dyn_cast<mlir::Value>()));
}

/// op has exactly one result with exactly one use
inline mlir::LogicalResult
hasSingleUseResult(mlir::PatternRewriter &, mlir::PDLResultList &,
                   llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 1)
    return mlir::failure();
  auto *op = args[0].dyn_cast<mlir::Operation *>();
  if (!op || op->getNumResults() != 1)
    return mlir::failure();
  // A second consumer keeps the matched ops alive beside their replacement,
  // so the graph would compute the same thing twice.
  return mlir::success(op->getResult(0).hasOneUse());
}

inline mlir::LogicalResult
isHipSplatScale(mlir::PatternRewriter &, mlir::PDLResultList &,
                llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 1)
    return mlir::failure();
  return mlir::success(
      tryHipSplatScale(args[0].dyn_cast<mlir::Value>()).has_value());
}

inline mlir::LogicalResult
hasExtractableQdqZeropoint(mlir::PatternRewriter &, mlir::PDLResultList &,
                           llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 1)
    return mlir::failure();
  auto *op = args[0].dyn_cast<mlir::Operation *>();
  return mlir::success(tryHipQdqZeropoint(op, /*absentValue=*/0).has_value());
}

/// op is a Q/DQ whose quantized side has one of the element widths listed in
/// the `widths` array attribute
inline mlir::LogicalResult
isHipQdqQuantizedWidth(mlir::PatternRewriter &, mlir::PDLResultList &,
                       llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 2)
    return mlir::failure();
  auto widths = mlir::dyn_cast_or_null<mlir::ArrayAttr>(
      args[1].dyn_cast<mlir::Attribute>());
  auto intType =
      getQdqQuantizedElementType(args[0].dyn_cast<mlir::Operation *>());
  if (!widths || !intType)
    return mlir::failure();
  // A width the kernel does not implement must leave the unfused chain in
  // place rather than fuse into a kernel that would reject it at runtime.
  return mlir::success(llvm::any_of(widths, [&](mlir::Attribute width) {
    auto widthAttr = mlir::dyn_cast<mlir::IntegerAttr>(width);
    return widthAttr &&
           widthAttr.getInt() == static_cast<int64_t>(intType.getWidth());
  }));
}

/// op is a Q/DQ whose quantized side has an unsigned element type
inline mlir::LogicalResult
isHipQdqUnsignedQuantized(mlir::PatternRewriter &, mlir::PDLResultList &,
                          llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 1)
    return mlir::failure();
  auto intType =
      getQdqQuantizedElementType(args[0].dyn_cast<mlir::Operation *>());
  // Signedness selects how a stored code is widened, so it is not a detail a
  // kernel written for one of them can absorb. Kept separate from the width
  // check because the two are independent properties of the same operand.
  return mlir::success(intType && intType.isUnsigned());
}

/// every op is a Q/DQ and all of them share one quantized element type
inline mlir::LogicalResult
hasSameHipQdqElementType(mlir::PatternRewriter &, mlir::PDLResultList &,
                         llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.empty())
    return mlir::failure();
  mlir::IntegerType first;
  for (const mlir::PDLValue &arg : args) {
    auto intType =
        getQdqQuantizedElementType(arg.dyn_cast<mlir::Operation *>());
    if (!intType || (first && intType != first))
      return mlir::failure();
    first = intType;
  }
  // The quantized elementwise kernels take one data type for both operands
  // and the output, so a mixed chain such as a uint16 activation plus an int8
  // constant would read the narrower operand at the wider width.
  return mlir::success();
}

/// lhs and rhs are ranked tensors of the same shape
inline mlir::LogicalResult hasSameShape(mlir::PatternRewriter &,
                                        mlir::PDLResultList &,
                                        llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 2)
    return mlir::failure();
  auto lhs = mlir::dyn_cast<mlir::RankedTensorType>(
      args[0].cast<mlir::Value>().getType());
  auto rhs = mlir::dyn_cast<mlir::RankedTensorType>(
      args[1].cast<mlir::Value>().getType());
  return mlir::success(lhs && rhs && lhs.getShape() == rhs.getShape());
}

/// bias broadcasts over every row of an [..., N] result: static, N along its
/// last dim and 1 everywhere else
inline mlir::LogicalResult isRowBias(mlir::PatternRewriter &,
                                     mlir::PDLResultList &,
                                     llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 2)
    return mlir::failure();
  auto bias = mlir::dyn_cast<mlir::RankedTensorType>(
      args[0].cast<mlir::Value>().getType());
  auto result = mlir::dyn_cast<mlir::RankedTensorType>(
      args[1].cast<mlir::Value>().getType());
  if (!bias || !result || result.getRank() == 0)
    return mlir::failure();
  int64_t n = result.getShape().back();
  return mlir::success(bias.hasStaticShape() && bias.getRank() >= 1 &&
                       bias.getRank() <= result.getRank() &&
                       bias.getShape().back() == n &&
                       llvm::all_of(bias.getShape().drop_back(),
                                    [](int64_t dim) { return dim == 1; }));
}

/// matmul meets hip.matmul's bias rules: rank-2 B, rank >= 2 A, and transA = 0
/// when A has rank > 2
inline mlir::LogicalResult
canTakeMatmulBias(mlir::PatternRewriter &, mlir::PDLResultList &,
                  llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 1)
    return mlir::failure();
  auto matmul = mlir::dyn_cast_or_null<mlir::hip::MatmulOp>(
      args[0].cast<mlir::Operation *>());
  if (!matmul)
    return mlir::failure();
  auto a = mlir::dyn_cast<mlir::RankedTensorType>(matmul.getA().getType());
  auto b = mlir::dyn_cast<mlir::RankedTensorType>(matmul.getB().getType());
  return mlir::success(a && b && b.getRank() == 2 && a.getRank() >= 2 &&
                       (a.getRank() == 2 || matmul.getTransA() == 0));
}

/// all values (A, B, bias, matmul and add results) share one element type, and
/// GemmLowering accepts it (a bias of another precision has no single meaning
/// on the fused op, and an integer matmul cannot be lowered with a bias)
inline mlir::LogicalResult
hasOneGemmElementType(mlir::PatternRewriter &, mlir::PDLResultList &,
                      llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.empty())
    return mlir::failure();
  mlir::Type first =
      mlir::getElementTypeOrSelf(args.front().cast<mlir::Value>().getType());
  if (!isGemmLoweringElementType(first))
    return mlir::failure();
  return mlir::success(llvm::all_of(args, [&](const mlir::PDLValue &arg) {
    return mlir::getElementTypeOrSelf(arg.cast<mlir::Value>().getType()) ==
           first;
  }));
}

/// rms computes an L2 normalization over the trailing axis
///
/// `onnx.LpNormalization` never reaches this layer: LpNormalizationConversion
/// decomposes it, and for exactly the p=2 trailing-axis static-extent case
/// this pattern wants, it emits a SimplifiedLayerNormalization that becomes
/// `hip.rms_norm`. So the fusable shape here is an RMS norm, recognized by
/// the identity its op documentation records:
///
///   rms_norm(x, scale, eps) = x / sqrt(mean(x^2) + eps) * scale
///                           = L2(x)   when eps = 0 and scale = 1/sqrt(N)
///
/// This is a statement about the math, not about where the op came from: an
/// RMS norm written by hand with those parameters is an L2 normalization too,
/// and fusing it is equally correct.
inline mlir::LogicalResult
isHipL2EquivalentRmsNorm(mlir::PatternRewriter &, mlir::PDLResultList &,
                         llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 1)
    return mlir::failure();
  auto rms = mlir::dyn_cast_or_null<mlir::hip::RmsNormOp>(
      args[0].dyn_cast<mlir::Operation *>());
  if (!rms)
    return mlir::failure();

  // Read generically rather than through the ODS accessor: F32Attr hands back
  // an APFloat whose zero test is the same either way, and this keeps the
  // read next to the axis one below.
  auto epsilon = rms->getAttrOfType<mlir::FloatAttr>("epsilon");
  if (!epsilon || !epsilon.getValue().isZero())
    return mlir::failure();

  auto inputType =
      mlir::dyn_cast<mlir::RankedTensorType>(rms.getInput().getType());
  if (!inputType || inputType.getRank() == 0)
    return mlir::failure();
  int64_t rank = inputType.getRank();

  // Only the trailing axis: hip.qlpnormalization reduces the innermost
  // dimension, and nothing else would give it a contiguous reduction.
  std::optional<int64_t> axis = tryHipIntAttr(rms, "axis", -1);
  if (!axis)
    return mlir::failure();
  int64_t normAxis = *axis < 0 ? *axis + rank : *axis;
  if (normAxis != rank - 1)
    return mlir::failure();

  // N has to be known to compare the scale against 1/sqrt(N) at all. Only the
  // trailing extent matters -- the batch dimensions may stay dynamic, and
  // BuildInit recovers them.
  int64_t n = inputType.getDimSize(rank - 1);
  if (n == mlir::ShapedType::kDynamic || n <= 0)
    return mlir::failure();

  mlir::DenseElementsAttr payload = tryHipConstantPayload(rms.getScale());
  if (!payload || !payload.isSplat() ||
      !mlir::isa<mlir::FloatType>(payload.getElementType()))
    return mlir::failure();
  // Splat alone is not enough: the scale is applied per trailing element, so
  // the identity needs one entry per reduced element, all equal.
  if (payload.getNumElements() != n)
    return mlir::failure();
  llvm::APFloat actual = payload.getSplatValue<llvm::APFloat>();

  // 1/sqrt(N) is computed in f32 and then rounded into the tensor's element
  // type, so the comparison has to round the same way before it can be exact:
  // an f16 scale never equals the f32 quotient it was rounded from.
  llvm::APFloat expected(1.0f / std::sqrt(static_cast<float>(n)));
  bool losesInfo = false;
  expected.convert(actual.getSemantics(), llvm::APFloat::rmNearestTiesToEven,
                   &losesInfo);
  return mlir::success(actual.bitwiseIsEqual(expected));
}

/// dq and q carry identical per-tensor parameters, so the pair returns every
/// code it is given unchanged
inline mlir::LogicalResult
hasMatchingHipQdqParams(mlir::PatternRewriter &, mlir::PDLResultList &,
                        llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 2)
    return mlir::failure();
  auto dq = mlir::dyn_cast_or_null<mlir::hip::DequantizeLinearOp>(
      args[0].dyn_cast<mlir::Operation *>());
  auto q = mlir::dyn_cast_or_null<mlir::hip::QuantizeLinearOp>(
      args[1].dyn_cast<mlir::Operation *>());
  if (!dq || !q)
    return mlir::failure();

  // The two ends have to agree on the storage type before agreeing on the
  // numbers means anything: the same scale against a different code range is a
  // different mapping.
  mlir::IntegerType dqType = getQdqQuantizedElementType(dq);
  if (!dqType || dqType != getQdqQuantizedElementType(q))
    return mlir::failure();

  // block_size > 0 subdivides each slice, a granularity a single splat
  // parameter cannot describe even when both ends declare the same one.
  if (dq.getBlockSize() != 0 || q.getBlockSize() != 0)
    return mlir::failure();

  // Splat rather than scalar: a per-axis parameter whose entries are all equal
  // applies the same mapping everywhere, which makes the axis immaterial.
  std::optional<float> dqScale = tryHipSplatScale(dq.getScale());
  std::optional<float> qScale = tryHipSplatScale(q.getScale());
  if (!dqScale || !qScale || *dqScale != *qScale)
    return mlir::failure();

  // Agreeing on a degenerate scale is not enough to survive the round trip: a
  // subnormal one collapses distinct codes onto one value, and one large
  // enough to overflow the dequantized range cannot be requantized back.
  unsigned width = dqType.getWidth();
  float maxCode = width >= 32
                      ? static_cast<float>(std::numeric_limits<uint32_t>::max())
                      : static_cast<float>((1u << width) - 1);
  if (!std::isfinite(*dqScale) ||
      *dqScale < std::numeric_limits<float>::min() ||
      *dqScale > std::numeric_limits<float>::max() / maxCode)
    return mlir::failure();

  std::optional<int64_t> dqZp = tryHipQdqZeropoint(dq, /*absentValue=*/0);
  std::optional<int64_t> qZp = tryHipQdqZeropoint(q, /*absentValue=*/0);
  return mlir::success(dqZp && qZp && *dqZp == *qZp);
}

/// dq's quantized input and q's quantized output are the same type, so the
/// pair is a round trip with nothing in between to reshape it
inline mlir::LogicalResult
isHipQdqIdentityRoundTrip(mlir::PatternRewriter &, mlir::PDLResultList &,
                          llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 2)
    return mlir::failure();
  auto dq = mlir::dyn_cast_or_null<mlir::hip::DequantizeLinearOp>(
      args[0].dyn_cast<mlir::Operation *>());
  auto q = mlir::dyn_cast_or_null<mlir::hip::QuantizeLinearOp>(
      args[1].dyn_cast<mlir::Operation *>());
  if (!dq || !q)
    return mlir::failure();
  // The replacement hands the dequantize's input straight to the quantize's
  // users, so the two have to be interchangeable rather than merely carry the
  // same element type.
  return mlir::success(dq.getInput().getType() == q.getOutput().getType());
}

/// relu is `hip.max(x, zero)` or `hip.max(zero, x)` on float tensors, where
/// zero is a constant of zeros and the result has the type of x: a Relu of x
inline mlir::LogicalResult isHipReluOf(mlir::PatternRewriter &,
                                       mlir::PDLResultList &,
                                       llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 3)
    return mlir::failure();
  auto relu = mlir::dyn_cast_or_null<mlir::hip::MaxOp>(
      args[0].dyn_cast<mlir::Operation *>());
  mlir::Value x = args[1].dyn_cast<mlir::Value>();
  mlir::Value zero = args[2].dyn_cast<mlir::Value>();
  if (!relu || relu->getNumResults() != 1 || !x || !zero)
    return mlir::failure();
  bool xIsLhs = relu.getLhs() == x && relu.getRhs() == zero;
  bool xIsRhs = relu.getRhs() == x && relu.getLhs() == zero;
  if (!xIsLhs && !xIsRhs)
    return mlir::failure();
  // A zero that broadcasts x to a larger tensor is more than a Relu of x.
  if (x.getType() != relu->getResult(0).getType())
    return mlir::failure();
  mlir::DenseElementsAttr payload = tryHipConstantPayload(zero);
  if (!payload || !payload.isSplat() ||
      !mlir::isa<mlir::FloatType>(payload.getElementType()))
    return mlir::failure();
  return mlir::success(payload.getSplatValue<llvm::APFloat>().isZero());
}

/// q maps every input at or below zero, and a NaN, to its zero point: the
/// zero point of every element is the lowest code of an 8- or 16-bit storage
/// type and every scale is positive, so `rint(x / scale) + zero_point` is at
/// most the lowest code there and saturates to it
inline mlir::LogicalResult
quantizeSaturatesNegativesToZeropoint(mlir::PatternRewriter &,
                                      mlir::PDLResultList &,
                                      llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 1)
    return mlir::failure();
  auto q = mlir::dyn_cast_or_null<mlir::hip::QuantizeLinearOp>(
      args[0].dyn_cast<mlir::Operation *>());
  // A packed 4-bit target keeps an 8-bit element type, whose lowest code is
  // not the lowest 4-bit one.
  if (!q || q.getPackedInt4())
    return mlir::failure();
  mlir::IntegerType storage = getQdqQuantizedElementType(q);
  if (!storage || (storage.getWidth() != 8 && storage.getWidth() != 16))
    return mlir::failure();
  llvm::APInt lowest = storage.isUnsigned()
                           ? llvm::APInt::getZero(storage.getWidth())
                           : llvm::APInt::getSignedMinValue(storage.getWidth());

  // An absent zero point is zero, the lowest code of unsigned storage only.
  if (mlir::Value zeroPoint = q.getZeroPoint()) {
    mlir::DenseElementsAttr payload = tryHipConstantPayload(zeroPoint);
    if (!payload || !mlir::isa<mlir::IntegerType>(payload.getElementType()) ||
        payload.getElementType().getIntOrFloatBitWidth() != storage.getWidth())
      return mlir::failure();
    if (!llvm::all_of(payload.getValues<llvm::APInt>(),
                      [&](const llvm::APInt &zp) { return zp == lowest; }))
      return mlir::failure();
  } else if (!storage.isUnsigned()) {
    return mlir::failure();
  }

  mlir::DenseElementsAttr scales = tryHipConstantPayload(q.getScale());
  if (!scales || !mlir::isa<mlir::FloatType>(scales.getElementType()))
    return mlir::failure();
  return mlir::success(llvm::all_of(
      scales.getValues<llvm::APFloat>(), [](const llvm::APFloat &scale) {
        return scale.isFiniteNonZero() && !scale.isNegative();
      }));
}

/// The code a quantize of `scale`, `zeroPoint` and `storage` gives `value`:
/// round to nearest even, add the zero point, saturate. Nullopt when the
/// value or the scale is not finite or the scale is not positive.
inline std::optional<int64_t> quantizeToCode(double value, float scale,
                                             int64_t zeroPoint,
                                             mlir::IntegerType storage) {
  if (!std::isfinite(value) || !std::isfinite(scale) || !(scale > 0.0f))
    return std::nullopt;
  // In f32, as the quantize kernel divides.
  float scaled = static_cast<float>(value) / scale;
  if (!std::isfinite(scaled))
    return std::nullopt;
  double code = std::nearbyint(static_cast<double>(scaled)) +
                static_cast<double>(zeroPoint);
  unsigned width = storage.getWidth();
  double low = storage.isUnsigned() ? 0.0 : -std::ldexp(1.0, width - 1);
  double high = storage.isUnsigned() ? std::ldexp(1.0, width) - 1.0
                                     : std::ldexp(1.0, width - 1) - 1.0;
  return static_cast<int64_t>(std::clamp(code, low, high));
}

/// The fill value of a constant-mode pad as a float: its
/// `static_constant_value`, else its constant `constant_value` operand, else
/// 0. Nullopt when the operand is not a readable float constant of one
/// element.
inline std::optional<double> tryPadFillValue(mlir::hip::PadOp pad) {
  if (mlir::Attribute attr = pad.getStaticConstantValueAttr()) {
    auto value = mlir::dyn_cast<mlir::FloatAttr>(attr);
    if (!value)
      return std::nullopt;
    return value.getValueAsDouble();
  }
  mlir::Value operand = pad.getConstantValue();
  if (!operand)
    return 0.0;
  mlir::DenseElementsAttr payload = tryHipConstantPayload(operand);
  if (!payload || payload.getNumElements() != 1 ||
      !mlir::isa<mlir::FloatType>(payload.getElementType()))
    return std::nullopt;
  return (*payload.value_begin<llvm::APFloat>()).convertToDouble();
}

/// The code that fills the pad cells when `pad`, read by the quantize `q`,
/// runs on the codes instead: the code `q` gives the float fill value.
/// Nullopt when that code cannot be told or cannot be passed to the pad.
///
/// A pad copies its input elements and writes one value into the others, so
/// between a dequantize and a quantize of one set of parameters the copied
/// elements keep their codes and the pad cells get the code of the fill
/// value. The modes other than "constant" only copy.
inline std::optional<int64_t> tryPadFillCode(mlir::hip::PadOp pad,
                                             mlir::hip::QuantizeLinearOp q) {
  mlir::IntegerType storage = getQdqQuantizedElementType(q);
  // The 8- and 16-bit storage the pad kernel copies.
  if (!storage || (storage.getWidth() != 8 && storage.getWidth() != 16))
    return std::nullopt;
  if (pad.getMode() != "constant")
    return 0;
  std::optional<double> fill = tryPadFillValue(pad);
  std::optional<float> scale = tryHipSplatScale(q.getScale());
  std::optional<int64_t> zeroPoint = tryHipQdqZeropoint(q, /*absentValue=*/0);
  if (!fill || !scale || !zeroPoint)
    return std::nullopt;
  std::optional<int64_t> code =
      quantizeToCode(*fill, *scale, *zeroPoint, storage);
  // Without a fill operand or attribute the kernel fills with 0. An operand
  // cannot be added to a pad that has none; the attribute goes with
  // `static_lower_pads` only.
  if (code && *code != 0 && !pad.getConstantValue() &&
      !pad.getStaticConstantValueAttr() && !pad.getStaticLowerPadsAttr())
    return std::nullopt;
  return code;
}

/// layout only moves or relabels elements, and a copy of it producing
/// resultType can be built
/// pool is a max pool that gives the same codes on the quantized tensor as
/// between a dequantize and a quantize of one set of parameters, and whose
/// lowering takes `storage`
///
/// A dequantize and a quantize of one scale and zero point are the same
/// non-decreasing map and its inverse on the codes, and the maximum of a
/// window commutes with a non-decreasing map: the largest code of a window is
/// the code of its largest value. The integer kernel has 8- and 16-bit
/// storage, reads no pad cell and writes 0 for a window that holds none but pad
/// cells, where the float kernel writes the lowest float; so every window must
/// hold an input element, which static shapes or an unpadded floor-mode pool
/// prove.
inline bool isMaxPoolOnCodes(mlir::hip::PoolOp pool,
                             mlir::IntegerType storage) {
  if (pool.getPoolMode() != mlir::hip::kPoolMax || !storage ||
      (storage.getWidth() != 8 && storage.getWidth() != 16))
    return false;
  auto inputType =
      mlir::dyn_cast<mlir::RankedTensorType>(pool.getInput().getType());
  auto resultType =
      mlir::dyn_cast<mlir::RankedTensorType>(pool->getResult(0).getType());
  if (!inputType || !resultType || inputType.getRank() < 3 ||
      resultType.getRank() != inputType.getRank())
    return false;
  auto values = [](mlir::ArrayAttr attr) {
    llvm::SmallVector<int64_t> result;
    for (mlir::Attribute element : attr)
      result.push_back(mlir::cast<mlir::IntegerAttr>(element).getInt());
    return result;
  };
  llvm::SmallVector<int64_t> pads = values(pool.getPads());
  llvm::SmallVector<int64_t> strides = values(pool.getStrides());
  size_t spatialRank = static_cast<size_t>(inputType.getRank()) - 2;
  if (pads.size() != 2 * spatialRank || strides.size() != spatialRank)
    return false;
  if (pool.getCeilMode() == 0 &&
      llvm::all_of(pads, [](int64_t pad) { return pad == 0; }))
    return true;
  // Tap k of window i of an axis reads i * stride - pad_begin + k * dilation.
  // A window holds an input element when every axis has a tap inside the
  // input; with a dilation the taps can straddle a short input, so each
  // window is checked.
  llvm::SmallVector<int64_t> kernel = values(pool.getKernelShape());
  llvm::SmallVector<int64_t> dilations = values(pool.getDilations());
  if (kernel.size() != spatialRank || dilations.size() != spatialRank)
    return false;
  for (size_t axis = 0; axis < spatialRank; ++axis) {
    int64_t extent = inputType.getDimSize(axis + 2);
    int64_t outputs = resultType.getDimSize(axis + 2);
    if (mlir::ShapedType::isDynamic(extent) ||
        mlir::ShapedType::isDynamic(outputs) || outputs < 1 ||
        strides[axis] < 1 || dilations[axis] < 1 || kernel[axis] < 1)
      return false;
    for (int64_t window = 0; window < outputs; ++window) {
      int64_t start = window * strides[axis] - pads[axis];
      bool inside = false;
      for (int64_t tap = 0; tap < kernel[axis] && !inside; ++tap) {
        int64_t at = start + tap * dilations[axis];
        inside = at >= 0 && at < extent;
      }
      if (!inside)
        return false;
    }
  }
  return true;
}

/// op reads a dequantize and is read by one quantize that carry every code
/// through unchanged: the dequantized tensor is f32, which holds each 8- and
/// 16-bit code times a scale exactly enough to round back to it (f16 does
/// not: it has 11 significant bits and overflows at large scales), and
/// neither end is packed int4, whose bytes hold two codes each.
///
/// The ops that pick an element by its value (max pool, pad fill, reduce
/// max / min) need this on top of matching parameters. The pure layout ops
/// keep the behaviour they had.
inline bool readsAndWritesExactCodes(mlir::Operation *op) {
  if (op->getNumOperands() < 2 || !op->hasOneUse())
    return false;
  auto dq = op->getOperand(1).getDefiningOp<mlir::hip::DequantizeLinearOp>();
  auto q = mlir::dyn_cast<mlir::hip::QuantizeLinearOp>(
      *op->getResult(0).user_begin());
  if (!dq || !q || dq->hasAttr("packed_int4") || q->hasAttr("packed_int4"))
    return false;
  auto floatType = mlir::dyn_cast<mlir::ShapedType>(dq->getResult(0).getType());
  return floatType && floatType.getElementType().isF32();
}

/// layout moves or relabels elements, or picks one of them in a way that
/// commutes with quantization, and a copy of it producing resultType can be
/// built
inline mlir::LogicalResult
canRequantizeLayoutOp(mlir::PatternRewriter &, mlir::PDLResultList &,
                      llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 2)
    return mlir::failure();
  auto *layout = args[0].dyn_cast<mlir::Operation *>();
  auto resultType = mlir::dyn_cast_or_null<mlir::RankedTensorType>(
      args[1].dyn_cast<mlir::Type>());
  if (!layout || !resultType || layout->getNumResults() != 1)
    return mlir::failure();

  // A name list rather than a property test, on two counts that are both
  // per-op review rather than anything inferable: the op must move elements
  // without changing them, and its existing lowering must already accept
  // narrow integer storage, since this rewrite creates no quantized-specific
  // op or kernel. Extending the mechanism is an entry here.
  llvm::StringRef name = layout->getName().getStringRef();
  if (auto pool = mlir::dyn_cast<mlir::hip::PoolOp>(layout)) {
    // Not a layout op: it picks the largest element of each window, which
    // is the element with the largest code (see isMaxPoolOnCodes).
    if (!readsAndWritesExactCodes(layout) ||
        !isMaxPoolOnCodes(pool, mlir::dyn_cast<mlir::IntegerType>(
                                    resultType.getElementType())))
      return mlir::failure();
  } else if (auto pad = mlir::dyn_cast<mlir::hip::PadOp>(layout)) {
    // Copies elements and fills the rest with one value, which becomes a
    // code; the quantize that reads the pad supplies the parameters.
    auto q = pad->hasOneUse() ? mlir::dyn_cast<mlir::hip::QuantizeLinearOp>(
                                    *pad->getResult(0).user_begin())
                              : mlir::hip::QuantizeLinearOp();
    if (!q || !readsAndWritesExactCodes(layout) || !tryPadFillCode(pad, q))
      return mlir::failure();
  } else if (name == "hip.reduce_max" || name == "hip.reduce_min") {
    // Not layout ops: they pick the largest or smallest element of each
    // slice, which is the element with the largest or smallest code. The
    // reduce kernels compare 8- and 16-bit storage in its own type.
    auto storage =
        mlir::dyn_cast<mlir::IntegerType>(resultType.getElementType());
    if (!storage || (storage.getWidth() != 8 && storage.getWidth() != 16) ||
        !readsAndWritesExactCodes(layout))
      return mlir::failure();
  } else if (name != "hip.transpose" && name != "tensor.collapse_shape" &&
             name != "tensor.expand_shape") {
    return mlir::failure();
  }

  // A DPS op's init decides its result type, so a retyped result needs a
  // retyped init and the existing one supplies the extents. Ops outside DPS
  // carry their result type directly and need nothing built.
  auto dps = mlir::dyn_cast<mlir::DestinationStyleOpInterface>(layout);
  if (!dps)
    return mlir::success();
  if (dps.getNumDpsInits() != 1)
    return mlir::failure();
  return mlir::success(isBuildableInit(resultType, dps.getDpsInits()[0]));
}

/// conv is a 1x1 window over two spatial dims with unit stride and dilation,
/// no padding and no grouping
inline mlir::LogicalResult
isHipFusableQConvGeometry(mlir::PatternRewriter &, mlir::PDLResultList &,
                          llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 1)
    return mlir::failure();
  auto *op = args[0].dyn_cast<mlir::Operation *>();
  if (!op)
    return mlir::failure();
  // This is the only geometry that collapses to a per-position dot product
  // down the channel axis, and the replacement restates it as hard-coded
  // attributes, so the check has to be strict enough to justify every one of
  // them. hip.conv resolves ONNX's per-axis defaults during conversion and
  // carries no auto_pad, so the explicit values are the whole story.
  std::optional<int64_t> group = tryHipIntAttr(op, "group", 1);
  return mlir::success(
      group && *group == 1 &&
      hipListAttrAllEqual(op, "kernel_shape", /*size=*/2, /*expected=*/1) &&
      hipListAttrAllEqual(op, "strides", /*size=*/2, /*expected=*/1) &&
      hipListAttrAllEqual(op, "dilations", /*size=*/2, /*expected=*/1) &&
      hipListAttrAllEqual(op, "pads", /*size=*/4, /*expected=*/0));
}

/// dq applies one f32 scale and one zero point per slice along `expectedAxis`
/// of a statically shaped rank-`rank` 8-bit storage weight
inline bool isPerSliceQuantizedWeight(mlir::hip::DequantizeLinearOp dq,
                                      int64_t rank, int64_t expectedAxis) {
  // The per-slice form has no way to express an absent zero point.
  mlir::Value zeroPoints = dq.getZeroPoint();
  if (!zeroPoints)
    return false;

  // block_size > 0 subdivides each slice, a second and finer granularity that
  // one scale per slice cannot represent.
  if (dq.getBlockSize() != 0)
    return false;

  auto weightType =
      mlir::dyn_cast<mlir::RankedTensorType>(dq.getInput().getType());
  if (!weightType || !weightType.hasStaticShape() ||
      weightType.getRank() != rank || !weightType.getElementType().isInteger(8))
    return false;

  // ONNX allows a negative axis, so normalize before comparing it against the
  // axis the consumer's layout puts the slices on.
  int64_t axis = dq.getAxis();
  if (axis < 0)
    axis += weightType.getRank();
  if (axis != expectedAxis)
    return false;
  int64_t slices = weightType.getDimSize(axis);

  auto scaleType =
      mlir::dyn_cast<mlir::RankedTensorType>(dq.getScale().getType());
  if (!scaleType || scaleType.getRank() != 1 ||
      scaleType.getDimSize(0) != slices || !scaleType.getElementType().isF32())
    return false;

  // ONNX guarantees zero_point.dtype == x.dtype, so the zero point carries the
  // weight's element type and its value width. That is what lets one packed
  // 4-bit marker describe both operands.
  auto zpType = mlir::dyn_cast<mlir::RankedTensorType>(zeroPoints.getType());
  return zpType && zpType.getRank() == 1 && zpType.getDimSize(0) == slices &&
         zpType.getElementType() == weightType.getElementType();
}

/// dq is a hip.dequantize_linear quantizing a rank-`rank` weight per slice
/// along `axis`, with packed_int4 set exactly when `packedInt4` is true
inline mlir::LogicalResult
isHipPerAxisQuantizedWeight(mlir::PatternRewriter &, mlir::PDLResultList &,
                            llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 4)
    return mlir::failure();
  auto dq = mlir::dyn_cast_or_null<mlir::hip::DequantizeLinearOp>(
      args[0].dyn_cast<mlir::Operation *>());
  auto rankAttr = mlir::dyn_cast_or_null<mlir::IntegerAttr>(
      args[1].dyn_cast<mlir::Attribute>());
  auto axisAttr = mlir::dyn_cast_or_null<mlir::IntegerAttr>(
      args[2].dyn_cast<mlir::Attribute>());
  auto packedAttr = mlir::dyn_cast_or_null<mlir::BoolAttr>(
      args[3].dyn_cast<mlir::Attribute>());
  if (!dq || !rankAttr || !axisAttr || !packedAttr)
    return mlir::failure();

  // A PDLL `op<>` literal cannot make an attribute conditional, so a fused op
  // that spells the value width as a unit marker needs one pattern per width,
  // and each must reject the other's weight. The element type cannot tell them
  // apart -- a packed 4-bit operand keeps 8-bit storage and its logical
  // element count -- so the marker convert-onnx-to-hip carried over from
  // constant lowering is what decides.
  if (dq.getPackedInt4() != packedAttr.getValue())
    return mlir::failure();
  return mlir::success(
      isPerSliceQuantizedWeight(dq, rankAttr.getInt(), axisAttr.getInt()));
}

/// dq is a hip.dequantize_linear quantizing its weight per output feature of
/// consumer, whose transB decides which of the weight's two axes that feature
/// runs along
inline mlir::LogicalResult
isHipPerChannelQuantizedWeight(mlir::PatternRewriter &, mlir::PDLResultList &,
                               llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 2)
    return mlir::failure();
  auto dq = mlir::dyn_cast_or_null<mlir::hip::DequantizeLinearOp>(
      args[0].dyn_cast<mlir::Operation *>());
  auto *consumer = args[1].dyn_cast<mlir::Operation *>();
  if (!dq || !consumer)
    return mlir::failure();

  // Transposing the weight swaps its two extents and so moves the output
  // feature with them. Any nonzero transB counts as a transpose, which is how
  // the fused op reads the same flag it is handed verbatim.
  std::optional<int64_t> transB = tryHipIntAttr(consumer, "transB", 0);
  if (!transB)
    return mlir::failure();
  int64_t channelAxis = *transB != 0 ? 0 : 1;
  if (!isPerSliceQuantizedWeight(dq, /*rank=*/2, channelAxis))
    return mlir::failure();

  // A lone output feature is per-tensor quantization written as a length-1
  // array. Leaving it unmatched keeps it on the per-tensor path, where the
  // coefficient folds into the instruction stream rather than costing a load
  // per output.
  auto weightType = mlir::cast<mlir::RankedTensorType>(dq.getInput().getType());
  return mlir::success(weightType.getDimSize(channelAxis) >= 2);
}

/// op's `name` attribute equals expected, an absent one being absentValue
inline mlir::LogicalResult
hasHipIntAttrEqual(mlir::PatternRewriter &, mlir::PDLResultList &,
                   llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 4)
    return mlir::failure();
  auto *op = args[0].dyn_cast<mlir::Operation *>();
  auto nameAttr = mlir::dyn_cast_or_null<mlir::StringAttr>(
      args[1].dyn_cast<mlir::Attribute>());
  auto expected = mlir::dyn_cast_or_null<mlir::IntegerAttr>(
      args[2].dyn_cast<mlir::Attribute>());
  auto absentValue = mlir::dyn_cast_or_null<mlir::IntegerAttr>(
      args[3].dyn_cast<mlir::Attribute>());
  if (!op || !nameAttr || !expected || !absentValue)
    return mlir::failure();
  std::optional<int64_t> value =
      tryHipIntAttr(op, nameAttr.getValue(), absentValue.getInt());
  return mlir::success(value && *value == expected.getInt());
}

//===----------------------------------------------------------------------===//
// Rewrite helpers
//===----------------------------------------------------------------------===//

/// a tensor.empty of resultType whose dynamic dims are read off shapeSource
/// a tensor.empty of initType, sizing each dynamic dim from shapeSource
inline mlir::Value buildInitValue(mlir::PatternRewriter &rewriter,
                                  mlir::RankedTensorType initType,
                                  mlir::Value shapeSource) {
  mlir::Location loc = shapeSource.getLoc();

  llvm::SmallVector<mlir::Value> dynSizes;
  for (int64_t dim : llvm::seq<int64_t>(initType.getRank()))
    if (initType.isDynamicDim(dim))
      dynSizes.push_back(
          mlir::tensor::DimOp::create(rewriter, loc, shapeSource, dim));

  return mlir::tensor::EmptyOp::create(rewriter, loc, initType.getShape(),
                                       initType.getElementType(), dynSizes)
      .getResult();
}

inline mlir::LogicalResult buildInit(mlir::PatternRewriter &rewriter,
                                     mlir::PDLResultList &results,
                                     llvm::ArrayRef<mlir::PDLValue> args) {
  // Guarded by CanBuildInit, so the casts hold.
  // getResult(), not the op: an op wrapper converts to both Value and
  // Operation *, which makes push_back ambiguous.
  results.push_back(buildInitValue(
      rewriter,
      mlir::cast<mlir::RankedTensorType>(args[0].dyn_cast<mlir::Type>()),
      args[1].dyn_cast<mlir::Value>()));
  return mlir::success();
}

/// bias as the rank-1 [N] row hip.matmul takes: unchanged, or [1, ..., 1, N]
/// collapsed
inline mlir::LogicalResult toRowBias(mlir::PatternRewriter &rewriter,
                                     mlir::PDLResultList &results,
                                     llvm::ArrayRef<mlir::PDLValue> args) {
  // Guarded by IsRowBias, so the cast holds.
  mlir::Value bias = args[0].cast<mlir::Value>();
  auto type = mlir::cast<mlir::RankedTensorType>(bias.getType());
  if (type.getRank() > 1)
    bias = mlir::tensor::CollapseShapeOp::create(
        rewriter, bias.getLoc(), bias,
        llvm::SmallVector<mlir::ReassociationIndices>{
            llvm::to_vector(llvm::seq<int64_t>(0, type.getRank()))});
  results.push_back(bias);
  return mlir::success();
}

/// a copy of layout reading dq's quantized input and producing q's result type
inline mlir::LogicalResult
createRequantizedLayoutOp(mlir::PatternRewriter &rewriter,
                          mlir::PDLResultList &results,
                          llvm::ArrayRef<mlir::PDLValue> args) {
  // Guarded by CanRequantizeLayoutOp, so the casts and the single init hold.
  auto dq = mlir::cast<mlir::hip::DequantizeLinearOp>(
      args[0].dyn_cast<mlir::Operation *>());
  auto *layout = args[1].dyn_cast<mlir::Operation *>();
  auto *q = args[2].dyn_cast<mlir::Operation *>();
  auto resultType =
      mlir::cast<mlir::RankedTensorType>(q->getResult(0).getType());

  mlir::Value newInit;
  if (auto dps = mlir::dyn_cast<mlir::DestinationStyleOpInterface>(layout))
    newInit = buildInitValue(rewriter, resultType, dps.getDpsInits()[0]);

  // The dequantized float is the only operand whose meaning changes. Whatever
  // else the op carries describes the layout -- a permutation, a reassociation,
  // an output extent -- and the rewrite moves the same elements, so all of it
  // carries over untouched.
  mlir::Value rebuilt = rebuildOnInputValue(rewriter, layout, dq.getResult(0),
                                            dq.getInput(), newInit, resultType);
  // A constant-mode pad fills with the code of its float fill value.
  auto oldPad = mlir::dyn_cast<mlir::hip::PadOp>(layout);
  auto newPad = rebuilt.getDefiningOp<mlir::hip::PadOp>();
  if (oldPad && newPad && oldPad.getMode() == "constant") {
    auto storage = mlir::cast<mlir::IntegerType>(resultType.getElementType());
    int64_t code =
        *tryPadFillCode(oldPad, mlir::cast<mlir::hip::QuantizeLinearOp>(q));
    llvm::APInt bits = llvm::APInt(64, static_cast<uint64_t>(code),
                                   /*isSigned=*/true)
                           .trunc(storage.getWidth());
    if (mlir::Value operand = oldPad.getConstantValue()) {
      auto operandType = mlir::cast<mlir::RankedTensorType>(operand.getType());
      auto codeType = operandType.clone(storage);
      // In front of the pad that reads it.
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(newPad);
      mlir::Value codeValue = mlir::hip::ConstantOp::create(
                                  rewriter, layout->getLoc(), codeType,
                                  mlir::DenseElementsAttr::get(codeType, bits))
                                  .getResult();
      newPad.getConstantValueMutable().assign(codeValue);
    }
    if (oldPad.getStaticConstantValueAttr() ||
        (!oldPad.getConstantValue() && oldPad.getStaticLowerPadsAttr() &&
         code != 0))
      newPad.setStaticConstantValueAttr(mlir::IntegerAttr::get(storage, bits));
  }
  results.push_back(rebuilt);
  return mlir::success();
}

/// op's `name` attribute as a signless i64 attribute, defaultValue when absent
/// a copy of q that quantizes x instead of q's input
inline mlir::LogicalResult
createHipQuantizeOf(mlir::PatternRewriter &rewriter,
                    mlir::PDLResultList &results,
                    llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 2)
    return mlir::failure();
  auto q = mlir::dyn_cast_or_null<mlir::hip::QuantizeLinearOp>(
      args[0].dyn_cast<mlir::Operation *>());
  mlir::Value x = args[1].dyn_cast<mlir::Value>();
  if (!q || !x || x.getType() != q.getInput().getType())
    return mlir::failure();
  rewriter.setInsertionPoint(q);
  auto copy = mlir::cast<mlir::hip::QuantizeLinearOp>(rewriter.clone(*q));
  copy.getInputMutable().assign(x);
  results.push_back(copy->getResult(0));
  return mlir::success();
}

inline mlir::LogicalResult
extractHipIntAttr(mlir::PatternRewriter &rewriter, mlir::PDLResultList &results,
                  llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 3)
    return mlir::failure();
  auto *op = args[0].dyn_cast<mlir::Operation *>();
  auto nameAttr = mlir::dyn_cast_or_null<mlir::StringAttr>(
      args[1].dyn_cast<mlir::Attribute>());
  auto defaultValue = mlir::dyn_cast_or_null<mlir::IntegerAttr>(
      args[2].dyn_cast<mlir::Attribute>());
  if (!op || !nameAttr || !defaultValue)
    return mlir::failure();
  // No companion constraint: the attributes read here are declared
  // DefaultValuedAttr<I64Attr>, so ODS has already pinned the width and an
  // absent one only means the op is carrying its default. The fallback keeps
  // this total, because a native rewrite that declines still has to push a
  // result or the PDL bytecode asserts.
  std::optional<int64_t> value =
      tryHipIntAttr(op, nameAttr.getValue(), defaultValue.getInt());
  // Signless, because it feeds a hip op attribute declared as I64Attr.
  results.push_back(
      rewriter.getI64IntegerAttr(value.value_or(defaultValue.getInt())));
  return mlir::success();
}

/// op's `name` attribute as an f32 attribute, defaultValue when absent
inline mlir::LogicalResult
extractHipFloatAttr(mlir::PatternRewriter &rewriter,
                    mlir::PDLResultList &results,
                    llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 3)
    return mlir::failure();
  auto *op = args[0].dyn_cast<mlir::Operation *>();
  auto nameAttr = mlir::dyn_cast_or_null<mlir::StringAttr>(
      args[1].dyn_cast<mlir::Attribute>());
  auto defaultValue = mlir::dyn_cast_or_null<mlir::FloatAttr>(
      args[2].dyn_cast<mlir::Attribute>());
  if (!op || !nameAttr || !defaultValue)
    return mlir::failure();
  // No companion constraint, for the same reason as ExtractHipIntAttr: the
  // attributes read here are declared DefaultValuedAttr<F32Attr>, so an absent
  // one only means the op is carrying its default.
  auto attr = op->getAttrOfType<mlir::FloatAttr>(nameAttr.getValue());
  // f32, because it feeds a hip op attribute declared as F32Attr.
  results.push_back(rewriter.getF32FloatAttr(
      static_cast<float>((attr ? attr : defaultValue).getValueAsDouble())));
  return mlir::success();
}

/// dq's quantized value width in bits: 4 when its quantized operands hold two
/// values per byte, otherwise the storage element type's own width
inline mlir::LogicalResult
extractHipQdqValueBits(mlir::PatternRewriter &rewriter,
                       mlir::PDLResultList &results,
                       llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 1)
    return mlir::failure();
  auto *op = args[0].dyn_cast<mlir::Operation *>();
  auto dq = mlir::dyn_cast_or_null<mlir::hip::DequantizeLinearOp>(op);
  mlir::IntegerType intType = getQdqQuantizedElementType(op);
  if (!dq || !intType)
    return mlir::failure();
  // A packed operand keeps its logical element count and an 8-bit element
  // type, so the type cannot report the value width; the marker
  // convert-onnx-to-hip carried over from constant lowering is what can.
  results.push_back(rewriter.getI64IntegerAttr(
      dq.getPackedInt4() ? 4 : static_cast<int64_t>(intType.getWidth())));
  return mlir::success();
}

inline mlir::LogicalResult
extractHipSplatScale(mlir::PatternRewriter &rewriter,
                     mlir::PDLResultList &results,
                     llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 1)
    return mlir::failure();
  std::optional<float> scale =
      tryHipSplatScale(args[0].dyn_cast<mlir::Value>());
  if (!scale)
    return mlir::failure();
  results.push_back(rewriter.getF32FloatAttr(*scale));
  return mlir::success();
}

inline mlir::LogicalResult
extractHipQdqZeropoint(mlir::PatternRewriter &rewriter,
                       mlir::PDLResultList &results,
                       llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 2)
    return mlir::failure();
  auto absentValue = mlir::dyn_cast_or_null<mlir::IntegerAttr>(
      args[1].dyn_cast<mlir::Attribute>());
  if (!absentValue)
    return mlir::failure();
  std::optional<int64_t> zeropoint = tryHipQdqZeropoint(
      args[0].dyn_cast<mlir::Operation *>(), absentValue.getInt());
  if (!zeropoint)
    return mlir::failure();
  results.push_back(rewriter.getI64IntegerAttr(*zeropoint));
  return mlir::success();
}
/// The scale or zero point with which a dequantize also does an elementwise
/// op of its result with a constant
struct FoldedDequantizeOperand {
  bool isScale;
  mlir::DenseElementsAttr value;
};

/// binop is `dq * k`, `k * dq`, `dq / k`, `dq + k`, `k + dq` or `dq - k` with
/// k one constant value for every element and a result of dq's type; for a
/// mul, k may also be the `hip.reciprocal` of such a constant, which is how a
/// Div by a constant arrives. Since
/// `(x - z) * s * k == (x - z) * (s * k)`, a mul or div by a positive k
/// becomes the scale; since `(x - z) * s + m * s == (x - (z - m)) * s`, an add
/// or sub of a whole number m of quantization steps becomes the zero point,
/// when the new zero point is still a code of the storage type. nullopt for
/// anything else
inline std::optional<FoldedDequantizeOperand>
foldScalarIntoDequantize(mlir::hip::DequantizeLinearOp dq,
                         mlir::Operation *binop, mlir::Value k) {
  if (!dq || !binop || !k || binop->getNumResults() != 1)
    return std::nullopt;
  // A k that broadcasts dq's result to a larger tensor is more than a change
  // of the parameters.
  if (binop->getResult(0).getType() != dq->getResult(0).getType())
    return std::nullopt;

  bool scales = false;
  bool inverse = false;
  if (mlir::isa<mlir::hip::MulOp>(binop)) {
    scales = true;
  } else if (auto div = mlir::dyn_cast<mlir::hip::DivOp>(binop)) {
    if (div.getRhs() != k)
      return std::nullopt;
    scales = true;
    inverse = true;
  } else if (auto sub = mlir::dyn_cast<mlir::hip::SubOp>(binop)) {
    if (sub.getRhs() != k)
      return std::nullopt;
    inverse = true;
  } else if (!mlir::isa<mlir::hip::AddOp>(binop)) {
    return std::nullopt;
  }

  // A mul by the reciprocal of a constant is a div by it.
  if (auto reciprocal =
          mlir::dyn_cast_or_null<mlir::hip::ReciprocalOp>(k.getDefiningOp())) {
    if (!mlir::isa<mlir::hip::MulOp>(binop))
      return std::nullopt;
    k = reciprocal.getX();
    inverse = true;
  }
  mlir::DenseElementsAttr constant = tryHipConstantPayload(k);
  if (!constant || !constant.isSplat() ||
      !mlir::isa<mlir::FloatType>(constant.getElementType()))
    return std::nullopt;
  llvm::APFloat value = constant.getSplatValue<llvm::APFloat>();
  mlir::DenseElementsAttr scale = tryHipConstantPayload(dq.getScale());
  if (!scale || !mlir::isa<mlir::FloatType>(scale.getElementType()) ||
      !mlir::isa<mlir::RankedTensorType>(scale.getType()))
    return std::nullopt;

  if (scales) {
    // A negative factor would give a negative scale, which the quantized
    // patterns that read the scale later do not expect.
    if (!value.isFiniteNonZero() || value.isNegative())
      return std::nullopt;
    bool losesInfo = false;
    llvm::APFloat factor = value;
    factor.convert(
        mlir::cast<mlir::FloatType>(scale.getElementType()).getFloatSemantics(),
        llvm::APFloat::rmNearestTiesToEven, &losesInfo);
    llvm::SmallVector<llvm::APFloat> folded;
    for (llvm::APFloat entry : scale.getValues<llvm::APFloat>()) {
      if (!entry.isFiniteNonZero())
        return std::nullopt;
      if (inverse)
        entry.divide(factor, llvm::APFloat::rmNearestTiesToEven);
      else
        entry.multiply(factor, llvm::APFloat::rmNearestTiesToEven);
      if (!entry.isFiniteNonZero() || entry.isDenormal())
        return std::nullopt;
      folded.push_back(entry);
    }
    return FoldedDequantizeOperand{
        true, mlir::DenseElementsAttr::get(scale.getType(), folded)};
  }

  // The zero point of a packed 4-bit source is packed too, and an absent one
  // has no constant to replace.
  mlir::DenseElementsAttr zeroPoint = tryHipConstantPayload(dq.getZeroPoint());
  mlir::IntegerType storage = getQdqQuantizedElementType(dq);
  if (dq.getPackedInt4() || !zeroPoint || !storage || !value.isFinite() ||
      !mlir::isa<mlir::IntegerType>(zeroPoint.getElementType()) ||
      zeroPoint.getElementType().getIntOrFloatBitWidth() !=
          storage.getWidth() ||
      storage.getWidth() > 32 ||
      !mlir::isa<mlir::RankedTensorType>(zeroPoint.getType()) ||
      zeroPoint.getNumElements() != scale.getNumElements())
    return std::nullopt;
  int64_t lowest =
      storage.isUnsigned() ? 0 : -(int64_t(1) << (storage.getWidth() - 1));
  int64_t highest = storage.isUnsigned()
                        ? (int64_t(1) << storage.getWidth()) - 1
                        : (int64_t(1) << (storage.getWidth() - 1)) - 1;
  llvm::SmallVector<llvm::APInt> folded;
  auto zeroPoints = zeroPoint.getValues<llvm::APInt>();
  for (auto [index, entry] :
       llvm::enumerate(scale.getValues<llvm::APFloat>())) {
    if (!entry.isFiniteNonZero())
      return std::nullopt;
    double step = entry.convertToDouble();
    double steps = std::nearbyint(value.convertToDouble() / step);
    if (!(std::abs(steps) <= double(int64_t(1) << 32)))
      return std::nullopt;
    // k has to be that many steps exactly: a rest would be lost.
    bool losesInfo = false;
    llvm::APFloat product(steps * step);
    product.convert(value.getSemantics(), llvm::APFloat::rmNearestTiesToEven,
                    &losesInfo);
    if (!product.bitwiseIsEqual(value))
      return std::nullopt;
    const llvm::APInt &raw = zeroPoints[index];
    int64_t current = storage.isUnsigned()
                          ? static_cast<int64_t>(raw.getZExtValue())
                          : raw.getSExtValue();
    int64_t moved = inverse ? current + static_cast<int64_t>(steps)
                            : current - static_cast<int64_t>(steps);
    if (moved < lowest || moved > highest)
      return std::nullopt;
    folded.push_back(
        llvm::APInt(64, static_cast<uint64_t>(moved), /*isSigned=*/true)
            .trunc(storage.getWidth()));
  }
  return FoldedDequantizeOperand{
      false, mlir::DenseElementsAttr::get(zeroPoint.getType(), folded)};
}

inline mlir::LogicalResult
canFoldScalarIntoDequantize(mlir::PatternRewriter &, mlir::PDLResultList &,
                            llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 3)
    return mlir::failure();
  return mlir::success(
      foldScalarIntoDequantize(
          mlir::dyn_cast_or_null<mlir::hip::DequantizeLinearOp>(
              args[0].dyn_cast<mlir::Operation *>()),
          args[1].dyn_cast<mlir::Operation *>(),
          args[2].dyn_cast<mlir::Value>())
          .has_value());
}

/// a copy of dq whose scale or zero point also does binop with k
inline mlir::LogicalResult
createDequantizeWithScalar(mlir::PatternRewriter &rewriter,
                           mlir::PDLResultList &results,
                           llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 3)
    return mlir::failure();
  auto dq = mlir::dyn_cast_or_null<mlir::hip::DequantizeLinearOp>(
      args[0].dyn_cast<mlir::Operation *>());
  auto *binop = args[1].dyn_cast<mlir::Operation *>();
  std::optional<FoldedDequantizeOperand> folded =
      foldScalarIntoDequantize(dq, binop, args[2].dyn_cast<mlir::Value>());
  if (!folded)
    return mlir::failure();
  rewriter.setInsertionPoint(binop);
  mlir::Value constant =
      mlir::hip::ConstantOp::create(
          rewriter, binop->getLoc(),
          mlir::cast<mlir::RankedTensorType>(folded->value.getType()),
          folded->value)
          .getResult();
  auto copy = mlir::cast<mlir::hip::DequantizeLinearOp>(rewriter.clone(*dq));
  if (folded->isScale)
    copy.getScaleMutable().assign(constant);
  else
    copy.getZeroPointMutable().assign(constant);
  results.push_back(copy->getResult(0));
  return mlir::success();
}

//===----------------------------------------------------------------------===//
// Quantized I/O of a float kernel (QdqKernelIo.pdll)
//===----------------------------------------------------------------------===//

/// op has a kernel that takes quantized I/O (it declares Hip_QdqIoAttrs and
/// its lowering and runtime read them), and this instance of it is one the
/// kernel handles. Adding an op to the mechanism is one entry here, next to
/// the kernel and lowering change.
inline bool hasQdqIoKernel(mlir::Operation *op) {
  // Softmax over the last dim: every form the float op takes, except the
  // log softmax, which has no kernel with quantized I/O.
  if (auto softmax = mlir::dyn_cast<mlir::hip::MiopenSoftmaxOp>(op)) {
    if (softmax.getLogOutput())
      return false;
    auto type =
        mlir::dyn_cast<mlir::RankedTensorType>(softmax.getInput().getType());
    return softmax.getAxis() == -1 ||
           (type && softmax.getAxis() == type.getRank() - 1);
  }
  // A window pool of any mode with the pooled values as its one output: the
  // float kernels reduce each window, so average, max and Lp all apply. (A
  // max pool between matching parameters could also compare the codes; this
  // form does not need them to match.)
  if (auto pool = mlir::dyn_cast<mlir::hip::PoolOp>(op))
    return pool.getOutputs().size() == 1;
  // A layer norm that writes the normalized rows only. Scale and bias stay
  // float; the kernel reads them as fp32.
  if (auto norm = mlir::dyn_cast<mlir::hip::LayerNormOp>(op)) {
    auto isF32 = [](mlir::Value value) {
      auto type = mlir::dyn_cast<mlir::ShapedType>(value.getType());
      return type && type.getElementType().isF32();
    };
    return norm.getOutputs().size() == 1 && isF32(norm.getScale()) &&
           (!norm.getBias() || isF32(norm.getBias()));
  }
  // Instance and group norm, channels first or last, with or without the
  // fused SiLU: the kernels read scale and bias as fp32. A group norm with a
  // residual or with another activation has the float kernel only.
  auto isF32 = [](mlir::Value value) {
    auto type = mlir::dyn_cast<mlir::ShapedType>(value.getType());
    return type && type.getElementType().isF32();
  };
  if (auto norm = mlir::dyn_cast<mlir::hip::InstanceNormOp>(op))
    return isF32(norm.getScale()) && isF32(norm.getBias());
  if (auto norm = mlir::dyn_cast<mlir::hip::GroupNormOp>(op))
    return !norm.getResidual() && norm.getActivation() <= 1 &&
           isF32(norm.getScale()) && isF32(norm.getBias());
  if (auto norm = mlir::dyn_cast<mlir::hip::BatchNormOp>(op))
    return isF32(norm.getScale()) && isF32(norm.getBias()) &&
           isF32(norm.getMean()) && isF32(norm.getVariance());
  // A sum or a mean over given axes: the kernel adds the codes of a slice as
  // integers and converts once. With empty axes and noop_with_empty_axes the
  // reduction is an identity, which is left to the other Q/DQ patterns.
  if (mlir::isa<mlir::hip::ReduceSumOp, mlir::hip::ReduceMeanOp>(op)) {
    auto axesType =
        mlir::dyn_cast<mlir::ShapedType>(op->getOperand(2).getType());
    auto noop = mlir::dyn_cast_or_null<mlir::IntegerAttr>(
        op->getAttr("noop_with_empty_axes"));
    return axesType && axesType.hasStaticShape() &&
           !(axesType.getNumElements() == 0 && noop && noop.getInt() != 0);
  }
  return false;
}

/// op has a kernel that takes two quantized data inputs (operands 1 and 2,
/// Hip_QdqSecondInputAttrs), and this instance of it is one the kernel
/// handles.
inline bool hasTwoInputQdqIoKernel(mlir::Operation *op) {
  // The residual layer norm that writes the normalized rows only, with fp32
  // gamma, beta and bias.
  if (auto norm = mlir::dyn_cast<mlir::hip::SkipLayerNormOp>(op)) {
    auto isF32 = [](mlir::Value value) {
      auto type = mlir::dyn_cast<mlir::ShapedType>(value.getType());
      return type && type.getElementType().isF32();
    };
    return norm.getOutputs().size() == 1 && isF32(norm.getGamma()) &&
           (!norm.getBeta() || isF32(norm.getBeta())) &&
           (!norm.getBias() || isF32(norm.getBias()));
  }
  return false;
}

/// dq is a dequantize a kernel can do itself when it reads `storage`: per
/// tensor, unpacked, to f32, with a positive finite scale and a readable
/// zero point.
inline bool isQdqKernelInput(mlir::hip::DequantizeLinearOp dq,
                             mlir::IntegerType storage) {
  if (!dq || getQdqQuantizedElementType(dq) != storage ||
      dq.getBlockSize() != 0 || dq->hasAttr("packed_int4"))
    return false;
  auto type =
      mlir::dyn_cast<mlir::RankedTensorType>(dq->getResult(0).getType());
  std::optional<float> scale = tryHipSplatScale(dq.getScale());
  return type && type.getElementType().isF32() && scale &&
         std::isfinite(*scale) && *scale > 0.0f &&
         tryHipQdqZeropoint(dq, /*absentValue=*/0).has_value();
}

/// op and q are a float op with one result, read once, and the quantize of
/// it that op's kernel can do itself: per tensor, saturating, unpacked, with
/// a positive finite scale, a readable zero point, 8- or 16-bit storage and
/// the shape op writes. Returns that storage type, or null.
inline mlir::IntegerType getQdqKernelOutput(mlir::Operation *op,
                                            mlir::hip::QuantizeLinearOp q) {
  if (!op || !q || op->getNumResults() != 1 || !op->getResult(0).hasOneUse() ||
      mlir::hip::getQdqIo(op))
    return {};
  auto dps = mlir::dyn_cast<mlir::DestinationStyleOpInterface>(op);
  if (!dps || dps.getNumDpsInits() != 1)
    return {};
  mlir::IntegerType storage = getQdqQuantizedElementType(q);
  // The kernels divide in fp32, which is what an unset `precision` (0) or
  // an explicit FLOAT (1, the ONNX TensorProto enum) asks for; the quantize
  // kernel takes the same two.
  if (!storage || !mlir::hip::isQdqIoStorageType(storage) ||
      q.getBlockSize() != 0 || q.getSaturate() == 0 ||
      (q.getPrecision() != 0 && q.getPrecision() != 1) ||
      q->hasAttr("packed_int4"))
    return {};
  auto floatType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  auto quantizedType =
      mlir::dyn_cast<mlir::RankedTensorType>(q->getResult(0).getType());
  std::optional<float> scale = tryHipSplatScale(q.getScale());
  if (!floatType || !quantizedType || !floatType.getElementType().isF32() ||
      floatType.getShape() != quantizedType.getShape() ||
      !isBuildableInit(quantizedType, dps.getDpsInits()[0]) || !scale ||
      !std::isfinite(*scale) || *scale <= 0.0f ||
      !tryHipQdqZeropoint(q, /*absentValue=*/0))
    return {};
  return storage;
}

/// The kernel of a quantized sum or mean adds the codes as integers, which is
/// exact, where the float chain rounds in fp32. This tells whether the two
/// agree: static, non-empty shapes; no dequantized value and no sum of a
/// slice near the fp32 range; and the fp32 rounding of the float chain's sum
/// below a quarter of an output code, so that the chain is not what decides
/// the code away from a tie. The float kernel adds the n terms of a slice in
/// a block of up to 256 threads, each thread its share one after the other,
/// and then the threads' sums pairwise; a term goes through at most that many
/// additions, each taken as a rounding of the sum's largest value, and two
/// more for the dequantize and the division.
inline bool qdqReductionMatchesFloatChain(mlir::hip::DequantizeLinearOp dq,
                                          mlir::hip::QuantizeLinearOp q,
                                          bool mean) {
  std::optional<float> inScale = tryHipSplatScale(dq.getScale());
  std::optional<float> outScale = tryHipSplatScale(q.getScale());
  auto inType = mlir::dyn_cast<mlir::ShapedType>(dq->getResult(0).getType());
  auto outType = mlir::dyn_cast<mlir::ShapedType>(q->getResult(0).getType());
  mlir::IntegerType storage = getQdqQuantizedElementType(dq);
  if (!inScale || !outScale || !inType || !outType || !storage ||
      !inType.hasStaticShape() || !outType.hasStaticShape() ||
      inType.getNumElements() <= 0 || outType.getNumElements() <= 0 ||
      !(*outScale > 0.0f))
    return false;
  double terms = static_cast<double>(inType.getNumElements()) /
                 static_cast<double>(outType.getNumElements());
  // A code is at most 2^width away from its zero point.
  double largest = std::ldexp(1.0, static_cast<int>(storage.getWidth())) *
                   static_cast<double>(*inScale);
  double largestSum = largest * terms;
  if (!(largestSum < static_cast<double>(std::numeric_limits<float>::max())))
    return false;
  double block = 1.0;
  while (block < terms && block < 256.0)
    block *= 2.0;
  double roundings = std::ceil(terms / block) + std::log2(block) + 2.0;
  double error =
      roundings * std::ldexp(1.0, -24) * (mean ? largest : largestSum);
  return error < 0.25 * static_cast<double>(*outScale);
}

/// dq, op and q are a dequantize, a float op and a quantize that op's kernel
/// computes on its own with quantized I/O: per-tensor parameters, one 8- or
/// 16-bit storage type on both ends, the dequantized tensor in f32 as op's
/// data input (operand 1, behind the context) and nowhere else, and one
/// result of the shape the quantize writes.
inline mlir::LogicalResult
canFuseQdqIntoKernel(mlir::PatternRewriter &, mlir::PDLResultList &,
                     llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 3)
    return mlir::failure();
  auto dq = mlir::dyn_cast_or_null<mlir::hip::DequantizeLinearOp>(
      args[0].dyn_cast<mlir::Operation *>());
  auto *op = args[1].dyn_cast<mlir::Operation *>();
  auto q = mlir::dyn_cast_or_null<mlir::hip::QuantizeLinearOp>(
      args[2].dyn_cast<mlir::Operation *>());
  if (!dq || !op || !q || !hasQdqIoKernel(op))
    return mlir::failure();
  // The float tensor is the data input only: as a second operand (a weight,
  // an init) it would still be needed in float.
  mlir::Value dequantized = dq.getResult(0);
  if (op->getNumOperands() < 2 || op->getOperand(1) != dequantized ||
      llvm::count(op->getOperands(), dequantized) != 1)
    return mlir::failure();
  if (mlir::isa<mlir::hip::ReduceSumOp, mlir::hip::ReduceMeanOp>(op) &&
      !qdqReductionMatchesFloatChain(dq, q,
                                     mlir::isa<mlir::hip::ReduceMeanOp>(op)))
    return mlir::failure();
  mlir::IntegerType storage = getQdqKernelOutput(op, q);
  return mlir::success(storage && isQdqKernelInput(dq, storage));
}

/// The same for an op with two quantized data inputs: dqA feeds operand 1,
/// dqB operand 2, each nowhere else in op, and the three ends share one
/// storage type. The two inputs keep their own parameters.
inline mlir::LogicalResult
canFuseTwoInputQdqIntoKernel(mlir::PatternRewriter &, mlir::PDLResultList &,
                             llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 4)
    return mlir::failure();
  auto dqA = mlir::dyn_cast_or_null<mlir::hip::DequantizeLinearOp>(
      args[0].dyn_cast<mlir::Operation *>());
  auto dqB = mlir::dyn_cast_or_null<mlir::hip::DequantizeLinearOp>(
      args[1].dyn_cast<mlir::Operation *>());
  auto *op = args[2].dyn_cast<mlir::Operation *>();
  auto q = mlir::dyn_cast_or_null<mlir::hip::QuantizeLinearOp>(
      args[3].dyn_cast<mlir::Operation *>());
  if (!dqA || !dqB || !op || !q || !hasTwoInputQdqIoKernel(op))
    return mlir::failure();
  mlir::Value a = dqA.getResult(0);
  mlir::Value b = dqB.getResult(0);
  if (a == b || op->getNumOperands() < 3 || op->getOperand(1) != a ||
      op->getOperand(2) != b || llvm::count(op->getOperands(), a) != 1 ||
      llvm::count(op->getOperands(), b) != 1)
    return mlir::failure();
  mlir::IntegerType storage = getQdqKernelOutput(op, q);
  return mlir::success(storage && isQdqKernelInput(dqA, storage) &&
                       isQdqKernelInput(dqB, storage));
}

/// a copy of op that reads dq's quantized input, writes q's result type and
/// carries the parameters of the two as its qdq_* attributes
inline mlir::LogicalResult
createQdqKernelOp(mlir::PatternRewriter &rewriter, mlir::PDLResultList &results,
                  llvm::ArrayRef<mlir::PDLValue> args) {
  // Guarded by CanFuseQdqIntoKernel, so the casts and the readers hold.
  auto dq = mlir::cast<mlir::hip::DequantizeLinearOp>(
      args[0].dyn_cast<mlir::Operation *>());
  auto *op = args[1].dyn_cast<mlir::Operation *>();
  auto q = mlir::cast<mlir::hip::QuantizeLinearOp>(
      args[2].dyn_cast<mlir::Operation *>());
  auto resultType =
      mlir::cast<mlir::RankedTensorType>(q->getResult(0).getType());
  auto dps = mlir::cast<mlir::DestinationStyleOpInterface>(op);

  // Everything else the op carries describes the computation, which stays
  // the same.
  mlir::Value newInit =
      buildInitValue(rewriter, resultType, dps.getDpsInits()[0]);
  mlir::Value fused = rebuildOnInputValue(rewriter, op, dq.getResult(0),
                                          dq.getInput(), newInit, resultType);
  mlir::hip::setQdqIo(fused.getDefiningOp(),
                      {*tryHipSplatScale(dq.getScale()),
                       *tryHipQdqZeropoint(dq, /*absentValue=*/0),
                       *tryHipSplatScale(q.getScale()),
                       *tryHipQdqZeropoint(q, /*absentValue=*/0)});
  results.push_back(fused);
  return mlir::success();
}

/// dq, pool and q are a dequantize, an average hip.global_pool and a
/// quantize that hip.reduce_mean over the spatial dims computes with
/// quantized I/O. The default flow reaches this pass with the op as
/// converted (its canonicalization to hip.reduce_mean has not run).
inline mlir::LogicalResult
canFuseQdqGlobalAveragePool(mlir::PatternRewriter &, mlir::PDLResultList &,
                            llvm::ArrayRef<mlir::PDLValue> args) {
  if (args.size() != 3)
    return mlir::failure();
  auto dq = mlir::dyn_cast_or_null<mlir::hip::DequantizeLinearOp>(
      args[0].dyn_cast<mlir::Operation *>());
  auto pool = mlir::dyn_cast_or_null<mlir::hip::GlobalPoolOp>(
      args[1].dyn_cast<mlir::Operation *>());
  auto q = mlir::dyn_cast_or_null<mlir::hip::QuantizeLinearOp>(
      args[2].dyn_cast<mlir::Operation *>());
  if (!dq || !pool || !q || pool.getInput() != dq.getResult(0))
    return mlir::failure();
  auto inputType =
      mlir::dyn_cast<mlir::RankedTensorType>(pool.getInput().getType());
  // Mode 0 is the average (HIPDNN_EP_GLOBAL_POOL_AVERAGE).
  if (pool.getMode() != 0 || !inputType || inputType.getRank() < 3)
    return mlir::failure();
  mlir::IntegerType storage = getQdqKernelOutput(pool, q);
  return mlir::success(storage && isQdqKernelInput(dq, storage) &&
                       qdqReductionMatchesFloatChain(dq, q, /*mean=*/true));
}

/// hip.reduce_mean over the spatial dims of dq's quantized input, which stay
/// in the result with extent 1, with the parameters of dq and q as its qdq_*
/// attributes
inline mlir::LogicalResult
createQdqGlobalAverageMean(mlir::PatternRewriter &rewriter,
                           mlir::PDLResultList &results,
                           llvm::ArrayRef<mlir::PDLValue> args) {
  // Guarded by CanFuseQdqGlobalAveragePool.
  auto dq = mlir::cast<mlir::hip::DequantizeLinearOp>(
      args[0].dyn_cast<mlir::Operation *>());
  auto pool = mlir::cast<mlir::hip::GlobalPoolOp>(
      args[1].dyn_cast<mlir::Operation *>());
  auto q = mlir::cast<mlir::hip::QuantizeLinearOp>(
      args[2].dyn_cast<mlir::Operation *>());
  auto resultType =
      mlir::cast<mlir::RankedTensorType>(q->getResult(0).getType());
  int64_t rank =
      mlir::cast<mlir::RankedTensorType>(pool.getInput().getType()).getRank();
  llvm::SmallVector<int64_t> spatial;
  for (int64_t axis : llvm::seq<int64_t>(2, rank))
    spatial.push_back(axis);
  auto axesType = mlir::RankedTensorType::get(
      {static_cast<int64_t>(spatial.size())}, rewriter.getI64Type());
  mlir::Value axes = mlir::hip::ConstantOp::create(
                         rewriter, pool->getLoc(), axesType,
                         mlir::DenseElementsAttr::get(
                             axesType, llvm::ArrayRef<int64_t>(spatial)))
                         .getResult();
  auto mean = mlir::hip::ReduceMeanOp::create(
      rewriter, pool->getLoc(), mlir::TypeRange{resultType}, pool.getCtx(),
      dq.getInput(), axes,
      buildInitValue(rewriter, resultType, pool.getOutput()),
      rewriter.getI64IntegerAttr(/*keepdims=*/1),
      rewriter.getI64IntegerAttr(/*noop_with_empty_axes=*/0),
      rewriter.getDenseI64ArrayAttr(spatial));
  mlir::hip::setQdqIo(mean.getOperation(),
                      {*tryHipSplatScale(dq.getScale()),
                       *tryHipQdqZeropoint(dq, /*absentValue=*/0),
                       *tryHipSplatScale(q.getScale()),
                       *tryHipQdqZeropoint(q, /*absentValue=*/0)});
  results.push_back(mean.getResult(0));
  return mlir::success();
}

/// the same for two quantized inputs: the copy reads the inputs of dqA and
/// dqB and also carries dqB's parameters (qdq_input2_*)
inline mlir::LogicalResult
createTwoInputQdqKernelOp(mlir::PatternRewriter &rewriter,
                          mlir::PDLResultList &results,
                          llvm::ArrayRef<mlir::PDLValue> args) {
  // Guarded by CanFuseTwoInputQdqIntoKernel.
  auto dqA = mlir::cast<mlir::hip::DequantizeLinearOp>(
      args[0].dyn_cast<mlir::Operation *>());
  auto dqB = mlir::cast<mlir::hip::DequantizeLinearOp>(
      args[1].dyn_cast<mlir::Operation *>());
  auto *op = args[2].dyn_cast<mlir::Operation *>();
  auto q = mlir::cast<mlir::hip::QuantizeLinearOp>(
      args[3].dyn_cast<mlir::Operation *>());
  auto resultType =
      mlir::cast<mlir::RankedTensorType>(q->getResult(0).getType());
  auto dps = mlir::cast<mlir::DestinationStyleOpInterface>(op);

  mlir::Value newInit =
      buildInitValue(rewriter, resultType, dps.getDpsInits()[0]);
  mlir::Value fused = rebuildOnInputValue(rewriter, op, dqA.getResult(0),
                                          dqA.getInput(), newInit, resultType);
  mlir::Operation *fusedOp = fused.getDefiningOp();
  fusedOp->setOperand(2, dqB.getInput());
  mlir::hip::setQdqIo(fusedOp, {*tryHipSplatScale(dqA.getScale()),
                                *tryHipQdqZeropoint(dqA, /*absentValue=*/0),
                                *tryHipSplatScale(q.getScale()),
                                *tryHipQdqZeropoint(q, /*absentValue=*/0)});
  mlir::hip::setQdqSecondInput(fusedOp,
                               {*tryHipSplatScale(dqB.getScale()),
                                *tryHipQdqZeropoint(dqB, /*absentValue=*/0)});
  results.push_back(fused);
  return mlir::success();
}

//===----------------------------------------------------------------------===//
// Driver
//===----------------------------------------------------------------------===//

inline void registerNativeHelpers(mlir::PDLPatternModule &pdlPatterns) {
  // A name declared in HipFusionTransformPatterns.pdll but missing here
  // aborts when the pattern runs.
  pdlPatterns.registerConstraintFunction("HasSingleUseResult",
                                         hasSingleUseResult);
  pdlPatterns.registerConstraintFunction("CanBuildInit", canBuildInit);
  pdlPatterns.registerRewriteFunction("BuildInit", buildInit);
  pdlPatterns.registerConstraintFunction("HasHipIntAttrEqual",
                                         hasHipIntAttrEqual);
  pdlPatterns.registerRewriteFunction("ExtractHipIntAttr", extractHipIntAttr);
  pdlPatterns.registerRewriteFunction("ExtractHipFloatAttr",
                                      extractHipFloatAttr);
  pdlPatterns.registerConstraintFunction("IsHipSplatScale", isHipSplatScale);
  pdlPatterns.registerConstraintFunction("HasExtractableQdqZeropoint",
                                         hasExtractableQdqZeropoint);
  pdlPatterns.registerConstraintFunction("IsHipQdqQuantizedWidth",
                                         isHipQdqQuantizedWidth);
  pdlPatterns.registerConstraintFunction("IsHipQdqUnsignedQuantized",
                                         isHipQdqUnsignedQuantized);
  pdlPatterns.registerConstraintFunction("HasSameHipQdqElementType",
                                         hasSameHipQdqElementType);
  pdlPatterns.registerConstraintFunction("HasSameShape", hasSameShape);
  pdlPatterns.registerConstraintFunction("IsRowBias", isRowBias);
  pdlPatterns.registerConstraintFunction("CanTakeMatmulBias",
                                         canTakeMatmulBias);
  pdlPatterns.registerConstraintFunction("HasOneGemmElementType",
                                         hasOneGemmElementType);
  pdlPatterns.registerRewriteFunction("ToRowBias", toRowBias);
  pdlPatterns.registerConstraintFunction("IsHipFusableQConvGeometry",
                                         isHipFusableQConvGeometry);
  pdlPatterns.registerConstraintFunction("IsHipPerAxisQuantizedWeight",
                                         isHipPerAxisQuantizedWeight);
  pdlPatterns.registerConstraintFunction("IsHipPerChannelQuantizedWeight",
                                         isHipPerChannelQuantizedWeight);
  pdlPatterns.registerRewriteFunction("ExtractHipSplatScale",
                                      extractHipSplatScale);
  pdlPatterns.registerRewriteFunction("ExtractHipQdqZeropoint",
                                      extractHipQdqZeropoint);
  pdlPatterns.registerRewriteFunction("ExtractHipQdqValueBits",
                                      extractHipQdqValueBits);
  pdlPatterns.registerConstraintFunction("IsHipL2EquivalentRmsNorm",
                                         isHipL2EquivalentRmsNorm);
  pdlPatterns.registerConstraintFunction("HasMatchingHipQdqParams",
                                         hasMatchingHipQdqParams);
  pdlPatterns.registerConstraintFunction("IsHipQdqIdentityRoundTrip",
                                         isHipQdqIdentityRoundTrip);
  pdlPatterns.registerConstraintFunction("CanRequantizeLayoutOp",
                                         canRequantizeLayoutOp);
  pdlPatterns.registerRewriteFunction("CreateRequantizedLayoutOp",
                                      createRequantizedLayoutOp);
  pdlPatterns.registerConstraintFunction("IsHipReluOf", isHipReluOf);
  pdlPatterns.registerConstraintFunction(
      "QuantizeSaturatesNegativesToZeropoint",
      quantizeSaturatesNegativesToZeropoint);
  pdlPatterns.registerRewriteFunction("CreateHipQuantizeOf",
                                      createHipQuantizeOf);
  pdlPatterns.registerConstraintFunction("CanFoldScalarIntoDequantize",
                                         canFoldScalarIntoDequantize);
  pdlPatterns.registerRewriteFunction("CreateDequantizeWithScalar",
                                      createDequantizeWithScalar);

  pdlPatterns.registerConstraintFunction("CanFuseQdqIntoKernel",
                                         canFuseQdqIntoKernel);
  pdlPatterns.registerRewriteFunction("CreateQdqKernelOp", createQdqKernelOp);
  pdlPatterns.registerConstraintFunction("CanFuseQdqGlobalAveragePool",
                                         canFuseQdqGlobalAveragePool);
  pdlPatterns.registerRewriteFunction("CreateQdqGlobalAverageMean",
                                      createQdqGlobalAverageMean);
  pdlPatterns.registerConstraintFunction("CanFuseTwoInputQdqIntoKernel",
                                         canFuseTwoInputQdqIntoKernel);
  pdlPatterns.registerRewriteFunction("CreateTwoInputQdqKernelOp",
                                      createTwoInputQdqKernelOp);

  registerTransposeRemovalHelpers(pdlPatterns);
}

/// Benefit of the native patterns added alongside the PDLL ones.
///
/// `PatternApplicator` merges native patterns and PDL matches into one
/// benefit-ordered sequence per root op, so these numbers are directly
/// comparable to the `with benefit(N)` in the .pdll files. Keeping the
/// conv-to-gemm rewrite below the Q/DQ fusions means a quantized conv is
/// offered to `hip.qconv` first and only decomposed into a GEMM if that
/// declines -- which is the whole reason QConvFusion roots at `hip.conv`
/// rather than at the `hip.quantize_linear` it replaces.
constexpr unsigned kPatchEmbedConvToGemmBenefit = 5;
/// No other pattern roots at `hip.matmul_nbits`.
constexpr unsigned kMatMulNBitsGroupBenefit = 1;

/// The SwiGLU, GEGLU, and GELU fusions are rooted at `hip.mul` but match
/// disjoint chains. `HipQMul` also matches a `hip.mul`, but it roots at the
/// `hip.quantize_linear` that consumes it.
constexpr unsigned kSwigluFusionBenefit = 2;
constexpr unsigned kGegluFusionBenefit = 2;
constexpr unsigned kGeluFusionBenefit = 2;

/// Rooted at the last op of the chain: the bias add, else the last multiply or
/// divide.
constexpr unsigned kBatchNormFusionBenefit = 2;

/// The only pattern rooted at `hip.gemm`. The per-channel and packed 4-bit
/// QGemm patterns it must not pre-empt are excluded by its own check, not by
/// benefit (they root at `hip.quantize_linear`).
constexpr unsigned kGemmToMatmulBenefit = 1;

/// The only pattern rooted at `hip.linear_attention`.
constexpr unsigned kLinearAttentionGroupFoldBenefit = 1;

/// The only pattern rooted at `hip.pad`.
constexpr unsigned kPadPadFusionBenefit = 1;

/// Both rooted at `hip.miopen.softmax`, but no softmax satisfies both: the
/// scaled masked softmax fusion needs the `hip.where` frame mask in front of
/// it, the decomposed attention fusion an unmasked `hip.matmul`.
constexpr unsigned kScaledMaskedSoftmaxFusionBenefit = 1;
constexpr unsigned kDecomposedAttentionFusionBenefit = 1;

/// The only pattern rooted at `hip.reduce_sum`, `hip.reduce_mean`,
/// `hip.reduce_max` and `hip.reduce_min`.
constexpr unsigned kReduceChainFusionBenefit = 1;
/// The only pattern rooted at `hip.transpose`. It consumes the
/// `hip.scaled_masked_softmax` the scaled masked softmax fusion produces; the
/// greedy driver revisits the chain once that exists.
constexpr unsigned kVisionAttentionFusionBenefit = 1;

/// Fuse the gate GEMM when the full Swish chain cannot be consumed.
constexpr unsigned kHcPreMixGemmFusionBenefit = 1;
/// Prefer consuming Swish with the gate GEMM over fusing the GEMM alone.
constexpr unsigned kHyperConnectionUpPreMixBenefit = 2;

/// The MLA attention fusion is the only pattern rooted at `hip.gqa_cached`.
constexpr unsigned kMlaAttentionFusionBenefit = 1;

/// apply this directory's patterns to every function body in module, failure
/// means the embedded PDLL patterns will not parse or the driver failed
///
/// The PDLL half is optional: a build without mlir-pdll embeds an empty
/// buffer, and the native patterns added below still run.
inline mlir::LogicalResult run(mlir::ModuleOp module,
                               llvm::MemoryBufferRef pdlBuffer) {
  mlir::MLIRContext *ctx = module.getContext();

  mlir::RewritePatternSet patterns(ctx);
  // add c++ patterns here
  populatePatchEmbedConvToGemmPattern(
      patterns, mlir::PatternBenefit(kPatchEmbedConvToGemmBenefit));
  populateMatMulNBitsGroupPattern(
      patterns, mlir::PatternBenefit(kMatMulNBitsGroupBenefit));
  populateGemmToMatmulPattern(patterns,
                              mlir::PatternBenefit(kGemmToMatmulBenefit));
  populateSwigluFusionPattern(patterns,
                              mlir::PatternBenefit(kSwigluFusionBenefit));
  populateGeluFusionPattern(patterns, mlir::PatternBenefit(kGeluFusionBenefit));
  populateReduceChainFusionPattern(
      patterns, mlir::PatternBenefit(kReduceChainFusionBenefit));
  // After GeluFusion so expanded erf/tanh chains become hip.gelu first.
  populateGegluFusionPattern(patterns,
                             mlir::PatternBenefit(kGegluFusionBenefit));
  populateBatchNormFusionPattern(patterns,
                                 mlir::PatternBenefit(kBatchNormFusionBenefit));
  populateLinearAttentionGroupFoldPattern(
      patterns, mlir::PatternBenefit(kLinearAttentionGroupFoldBenefit));
  populateScaledMaskedSoftmaxFusionPattern(
      patterns, mlir::PatternBenefit(kScaledMaskedSoftmaxFusionBenefit));
  populateDecomposedAttentionFusionPattern(
      patterns, mlir::PatternBenefit(kDecomposedAttentionFusionBenefit));
  populatePadPadFusionPattern(patterns,
                              mlir::PatternBenefit(kPadPadFusionBenefit));
  populateVisionAttentionFusionPattern(
      patterns, mlir::PatternBenefit(kVisionAttentionFusionBenefit));
  populateHcPreMixGemmFusionPattern(
      patterns, mlir::PatternBenefit(kHcPreMixGemmFusionBenefit));
  populateHyperConnectionUpPreMixPattern(
      patterns, mlir::PatternBenefit(kHyperConnectionUpPreMixBenefit));
  populateMlaAttentionFusionPattern(
      patterns, mlir::PatternBenefit(kMlaAttentionFusionBenefit));

  // pdl patterns here
  if (pdlBuffer.getBufferSize() != 0) {
    mlir::ParserConfig parseConfig(ctx);
    mlir::OwningOpRef<mlir::ModuleOp> pdlModule =
        mlir::parseSourceString<mlir::ModuleOp>(
            pdlBuffer.getBuffer(), parseConfig,
            pdlBuffer.getBufferIdentifier());
    if (!pdlModule)
      return mlir::failure();

    if (!pdlModule->getOps<mlir::pdl::PatternOp>().empty()) {
      mlir::PDLPatternModule pdlPatterns(std::move(pdlModule));
      registerNativeHelpers(pdlPatterns);
      patterns.add(std::move(pdlPatterns));
    }
  }

  // Freeze once for the whole module: this is what lowers PDL to PDLInterp
  // and generates the matcher bytecode, which is far too expensive to redo
  // per function.
  mlir::FrozenRewritePatternSet frozen(std::move(patterns));

  mlir::LogicalResult result = mlir::success();
  module.walk([&](mlir::func::FuncOp funcOp) {
    if (funcOp.isDeclaration())
      return;
    if (mlir::failed(mlir::applyPatternsGreedily(funcOp, frozen)))
      result = mlir::failure();
  });
  return result;
}

} // namespace fusion_transform
} // namespace hip
