/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- geglu_fusion.cpp - complementary slices and GELU to hip.geglu ------===//
//
//   Before:
//
//     %value = tensor.extract_slice %input[..., 0:F]
//     %gate  = tensor.extract_slice %input[..., F:2F]
//     %gelu  = hip.gelu(%ctx) ins(%gate) {approximate = "none"}
//     %y     = hip.mul(%ctx) ins(%value, %gelu)
//
//   After:
//
//     %y = hip.geglu(%ctx) ins(%input)
//
// Matching the canonical HIP form makes the rewrite independent of the
// frontend. Dynamic leading dimensions are accepted when each slice takes the
// full runtime extent from the same input. The trailing dimension is static
// and even so the two slices can be proven to be complementary halves.
//
//===----------------------------------------------------------------------===//

#include "geglu_fusion.hpp"

#include "fusion_utils.hpp"

#include "hip/Dialect/IR/HipDialect.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include <optional>
#include <utility>

namespace hip {
namespace fusion_transform {
namespace {

struct HalfSlice {
  mlir::tensor::ExtractSliceOp op;
  mlir::Value source;
  int64_t start;
  int64_t size;
};

bool isConstant(mlir::OpFoldResult value, int64_t expected) {
  std::optional<int64_t> constant = mlir::getConstantIntValue(value);
  return constant && *constant == expected;
}

bool isFullLeadingSize(mlir::OpFoldResult size, mlir::Value source,
                       mlir::RankedTensorType sourceType, int64_t axis) {
  if (!sourceType.isDynamicDim(axis))
    return isConstant(size, sourceType.getDimSize(axis));

  auto value = mlir::dyn_cast<mlir::Value>(size);
  auto dim = value ? value.getDefiningOp<mlir::tensor::DimOp>()
                   : mlir::tensor::DimOp();
  std::optional<int64_t> dimIndex = dim ? dim.getConstantIndex() : std::nullopt;
  return dim && dim.getSource() == source && dimIndex && *dimIndex == axis;
}

std::optional<HalfSlice> matchHalfSlice(mlir::Value value) {
  auto slice = value.getDefiningOp<mlir::tensor::ExtractSliceOp>();
  if (!slice)
    return std::nullopt;

  mlir::Value source = slice.getSource();
  auto sourceType = mlir::dyn_cast<mlir::RankedTensorType>(source.getType());
  auto resultType =
      mlir::dyn_cast<mlir::RankedTensorType>(slice.getResult().getType());
  if (!sourceType || !resultType || sourceType.getRank() < 1 ||
      sourceType.getRank() != resultType.getRank())
    return std::nullopt;

  const int64_t rank = sourceType.getRank();
  const int64_t last = rank - 1;
  if (sourceType.isDynamicDim(last))
    return std::nullopt;
  const int64_t twoF = sourceType.getDimSize(last);
  if (twoF <= 0 || twoF % 2 != 0)
    return std::nullopt;
  const int64_t f = twoF / 2;
  if (resultType.isDynamicDim(last) || resultType.getDimSize(last) != f ||
      resultType.getElementType() != sourceType.getElementType())
    return std::nullopt;

  auto offsets = slice.getMixedOffsets();
  auto sizes = slice.getMixedSizes();
  auto strides = slice.getMixedStrides();
  for (int64_t axis = 0; axis < rank; ++axis) {
    if (!isConstant(strides[axis], 1))
      return std::nullopt;
    if (axis == last)
      continue;
    if (!isConstant(offsets[axis], 0) ||
        !isFullLeadingSize(sizes[axis], source, sourceType, axis) ||
        resultType.getDimSize(axis) != sourceType.getDimSize(axis))
      return std::nullopt;
  }

  std::optional<int64_t> start = mlir::getConstantIntValue(offsets[last]);
  std::optional<int64_t> size = mlir::getConstantIntValue(sizes[last]);
  if (!start || !size || *size != f)
    return std::nullopt;
  return HalfSlice{slice, source, *start, *size};
}

struct GegluFusion : public mlir::OpRewritePattern<mlir::hip::MulOp> {
  using OpRewritePattern::OpRewritePattern;
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(GegluFusion)

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::MulOp root,
                  mlir::PatternRewriter &rewriter) const override {
    if (root->getNumResults() != 1)
      return rewriter.notifyMatchFailure(root, "expected tensor-form hip.mul");

    mlir::hip::GeluOp gelu;
    mlir::Value value;
    // Prefer an explicit null check over `op && op.foo()`: Op's boolean
    // conversion is fine, but keeping the accessor off a null op matches the
    // SwiGLU matcher style and avoids any doubt around overloaded operators.
    auto takeExactGelu = [&](mlir::Value geluOperand, mlir::Value other) {
      auto candidate = geluOperand.getDefiningOp<mlir::hip::GeluOp>();
      if (!candidate || candidate.getApproximate() != llvm::StringRef("none"))
        return false;
      gelu = candidate;
      value = other;
      return true;
    };
    if (!takeExactGelu(root.getLhs(), root.getRhs()) &&
        !takeExactGelu(root.getRhs(), root.getLhs()))
      return rewriter.notifyMatchFailure(root, "no exact hip.gelu operand");
    if (gelu.getCtx() != root.getCtx())
      return rewriter.notifyMatchFailure(root,
                                         "GEGLU ops must share a context");

    std::optional<HalfSlice> valueSlice = matchHalfSlice(value);
    std::optional<HalfSlice> gateSlice = matchHalfSlice(gelu.getInput());
    if (!valueSlice || !gateSlice || valueSlice->source != gateSlice->source)
      return rewriter.notifyMatchFailure(
          root, "operands are not slices of one projection");
    if (valueSlice->start != 0 || gateSlice->start != valueSlice->size)
      return rewriter.notifyMatchFailure(
          root, "slices are not complementary last-axis halves");

    auto resultType =
        mlir::dyn_cast<mlir::RankedTensorType>(root->getResult(0).getType());
    if (!resultType || value.getType() != resultType ||
        gelu.getInput().getType() != resultType ||
        gelu->getResult(0).getType() != resultType)
      return rewriter.notifyMatchFailure(root,
                                         "GEGLU chain changes tensor shape");
    mlir::Type elementType = resultType.getElementType();
    if (!elementType.isF16() && !elementType.isF32())
      return rewriter.notifyMatchFailure(root,
                                         "GEGLU supports only f16 and f32");

    if (!hasSingleValueUse(valueSlice->op.getResult(), root) ||
        !hasSingleValueUse(gateSlice->op.getResult(), gelu) ||
        !hasSingleValueUse(gelu->getResult(0), root))
      return rewriter.notifyMatchFailure(
          root, "GEGLU intermediates must have one value use");

    mlir::Operation *geluInit = gelu.getOutput().getDefiningOp();
    // tensor.dim does not read tensor contents. Since the value, gate and GELU
    // result have the same type, retarget shape queries from the intermediates
    // that will be erased to the value slice.
    retargetShapeQueries(rewriter, gateSlice->op.getResult(),
                         valueSlice->op.getResult());
    retargetShapeQueries(rewriter, gelu->getResult(0),
                         valueSlice->op.getResult());

    mlir::hip::GegluOp fused = mlir::hip::GegluOp::create(
        rewriter, root.getLoc(), resultType, root.getCtx(), valueSlice->source,
        root.getOutput());
    rewriter.replaceOp(root, fused.getResult(0));
    rewriter.eraseOp(gelu);
    if (gateSlice->op->use_empty())
      rewriter.eraseOp(gateSlice->op);
    if (valueSlice->op->use_empty())
      rewriter.eraseOp(valueSlice->op);
    if (geluInit && mlir::isOpTriviallyDead(geluInit))
      rewriter.eraseOp(geluInit);
    return mlir::success();
  }
};

} // namespace

void populateGegluFusionPattern(mlir::RewritePatternSet &patterns,
                                mlir::PatternBenefit benefit) {
  patterns.add<GegluFusion>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
