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
// GemmGegluFusion then folds the biased hip.gemm feeding that hip.geglu:
//
//   Before:
//     %c = tensor.collapse_shape %x [[0, 1], [2]]
//            : tensor<2x4096x320xf16> into tensor<8192x320xf16>
//     %p = hip.gemm(%ctx) ins(%c, %w, %b : tensor<8192x320xf16>,
//            tensor<320x2560xf16>, tensor<2560xf16>) outs(%e0 : ...)
//            : tensor<8192x2560xf16>
//     %q = tensor.expand_shape %p [[0, 1], [2]] output_shape [2, 4096, 2560]
//     %y = hip.geglu(%ctx) ins(%q : tensor<2x4096x2560xf16>)
//            outs(%e1 : tensor<2x4096x1280xf16>)
//   After:
//     %o = tensor.collapse_shape %e1 [[0, 1], [2]]
//     %f = hip.gemm_geglu(%ctx) ins(%c, %w, %b : ...)
//            outs(%o : tensor<8192x1280xf16>)
//     %y = tensor.expand_shape %f [[0, 1], [2]] output_shape [2, 4096, 1280]
//
// The expand_shape is optional; when present its last reassociation group
// must be the projection's last axis alone, so the halves stay contiguous.
// The GEMM must be f16, untransposed, with alpha = beta = 1 and a rank-1
// bias over its columns, and K and H must be multiples of the fused kernel's
// K tile (32) and column tile (64): other shapes keep the pair rather than
// paying for the runtime's unfused fallback.
//
//===----------------------------------------------------------------------===//

#include "geglu_fusion.hpp"

#include "fusion_utils.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/SmallVector.h"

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

constexpr int64_t kKTile = 32;
constexpr int64_t kColumnTile = 64;

bool isF16Rank(mlir::RankedTensorType type, int64_t rank) {
  return type && type.getRank() == rank && type.getElementType().isF16();
}

struct GemmGegluFusion : public mlir::OpRewritePattern<mlir::hip::GegluOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::GegluOp geglu,
                  mlir::PatternRewriter &rewriter) const override {
    if (geglu->getNumResults() != 1)
      return rewriter.notifyMatchFailure(geglu, "expected tensor-form geglu");

    mlir::Value projection = geglu.getInput();
    auto expand = projection.getDefiningOp<mlir::tensor::ExpandShapeOp>();
    mlir::Value gemmResult = expand ? expand.getSrc() : projection;
    auto gemm = gemmResult.getDefiningOp<mlir::hip::GemmOp>();
    if (!gemm || gemm->getNumResults() != 1)
      return rewriter.notifyMatchFailure(geglu, "input is not a hip.gemm");
    if (gemm.getCtx() != geglu.getCtx())
      return rewriter.notifyMatchFailure(
          geglu, "gemm and geglu use different contexts");
    if (gemm.getTransA() != 0 || gemm.getTransB() != 0 ||
        gemm.getAlpha().convertToFloat() != 1.0f ||
        gemm.getBeta().convertToFloat() != 1.0f)
      return rewriter.notifyMatchFailure(
          gemm, "needs no transposes and alpha = beta = 1");
    mlir::Value bias = gemm.getInputC();
    if (!bias)
      return rewriter.notifyMatchFailure(gemm, "no bias");

    auto aType =
        mlir::dyn_cast<mlir::RankedTensorType>(gemm.getInputA().getType());
    auto bType =
        mlir::dyn_cast<mlir::RankedTensorType>(gemm.getInputB().getType());
    auto cType = mlir::dyn_cast<mlir::RankedTensorType>(bias.getType());
    auto pType = mlir::dyn_cast<mlir::RankedTensorType>(gemmResult.getType());
    if (!isF16Rank(aType, 2) || !isF16Rank(bType, 2) || !isF16Rank(cType, 1) ||
        !isF16Rank(pType, 2))
      return rewriter.notifyMatchFailure(
          gemm, "needs f16 [M, K] x [K, N] with an [N] bias");
    const int64_t k = aType.getDimSize(1), n = bType.getDimSize(1);
    if (mlir::ShapedType::isDynamic(k) || mlir::ShapedType::isDynamic(n) ||
        cType.getDimSize(0) != n || pType.getDimSize(1) != n || n % 2 != 0)
      return rewriter.notifyMatchFailure(gemm, "needs static K and N = 2H");
    const int64_t h = n / 2;
    if (k % kKTile != 0 || h % kColumnTile != 0)
      return rewriter.notifyMatchFailure(gemm, "K or H off the fused tile");

    llvm::SmallVector<mlir::ReassociationIndices> reassociation;
    if (expand) {
      reassociation = expand.getReassociationIndices();
      auto qType = expand.getResultType();
      if (reassociation.back().size() != 1 ||
          qType.getDimSize(qType.getRank() - 1) != n)
        return rewriter.notifyMatchFailure(
            expand, "expand_shape splits the projection's last axis");
      if (!hasSingleValueUse(gemmResult, expand) ||
          !hasSingleValueUse(expand.getResult(), geglu))
        return rewriter.notifyMatchFailure(geglu,
                                           "projection has another consumer");
    } else if (!hasSingleValueUse(gemmResult, geglu)) {
      return rewriter.notifyMatchFailure(geglu,
                                         "projection has another consumer");
    }
    auto hasDynamicDimQuery = [](mlir::Value value) {
      return llvm::any_of(value.getUsers(), [](mlir::Operation *user) {
        auto dim = mlir::dyn_cast<mlir::tensor::DimOp>(user);
        return dim && !dim.getConstantIndex();
      });
    };
    if (hasDynamicDimQuery(gemmResult) ||
        (expand && hasDynamicDimQuery(expand.getResult())))
      return rewriter.notifyMatchFailure(geglu, "dynamic dim index");

    mlir::Location loc = geglu.getLoc();
    rewriter.setInsertionPoint(geglu);
    mlir::Value init = geglu.getOutput();
    if (expand)
      init = mlir::tensor::CollapseShapeOp::create(rewriter, loc, init,
                                                   reassociation);
    auto fused = mlir::hip::GemmGegluOp::create(rewriter, loc, init.getType(),
                                                gemm.getCtx(), gemm.getInputA(),
                                                gemm.getInputB(), bias, init);
    mlir::Value result = fused->getResult(0);
    if (expand) {
      llvm::SmallVector<mlir::OpFoldResult> shape =
          expand.getMixedOutputShape();
      shape.back() = rewriter.getIndexAttr(h);
      result = mlir::tensor::ExpandShapeOp::create(
          rewriter, loc, geglu->getResult(0).getType(), result, reassociation,
          shape);
    }

    // Shape queries of the erased projection: the last extent is N, the
    // leading ones are A's rows (2-D) or the expand_shape's output_shape
    // (N-D), both of which dominate every query.
    auto replaceDims = [&](mlir::Value value, auto leadingExtent) {
      llvm::SmallVector<mlir::tensor::DimOp> dims;
      for (mlir::Operation *user : value.getUsers())
        if (auto dim = mlir::dyn_cast<mlir::tensor::DimOp>(user))
          dims.push_back(dim);
      const int64_t last =
          mlir::cast<mlir::RankedTensorType>(value.getType()).getRank() - 1;
      for (mlir::tensor::DimOp dim : dims) {
        const int64_t axis = *dim.getConstantIndex();
        rewriter.setInsertionPoint(dim);
        mlir::Value extent =
            axis == last ? mlir::arith::ConstantIndexOp::create(rewriter,
                                                                dim.getLoc(), n)
                               .getResult()
                         : leadingExtent(dim.getLoc(), axis);
        rewriter.replaceOp(dim, extent);
      }
    };
    replaceDims(gemmResult, [&](mlir::Location dimLoc, int64_t axis) {
      return mlir::tensor::DimOp::create(rewriter, dimLoc, gemm.getInputA(),
                                         axis)
          .getResult();
    });
    if (expand) {
      llvm::SmallVector<mlir::OpFoldResult> expandShape =
          expand.getMixedOutputShape();
      replaceDims(expand.getResult(), [&](mlir::Location dimLoc, int64_t axis) {
        if (auto value = mlir::dyn_cast<mlir::Value>(expandShape[axis]))
          return value;
        return mlir::arith::ConstantIndexOp::create(
                   rewriter, dimLoc,
                   *mlir::getConstantIntValue(expandShape[axis]))
            .getResult();
      });
    }

    rewriter.replaceOp(geglu, result);
    if (expand)
      rewriter.eraseOp(expand);
    rewriter.eraseOp(gemm);
    return mlir::success();
  }
};

} // namespace

void populateGegluFusionPattern(mlir::RewritePatternSet &patterns,
                                mlir::PatternBenefit benefit) {
  patterns.add<GegluFusion>(patterns.getContext(), benefit);
}

void populateGemmGegluFusionPattern(mlir::RewritePatternSet &patterns,
                                    mlir::PatternBenefit benefit) {
  patterns.add<GemmGegluFusion>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
