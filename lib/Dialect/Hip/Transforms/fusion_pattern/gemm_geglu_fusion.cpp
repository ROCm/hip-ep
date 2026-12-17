/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- gemm_geglu_fusion.cpp - biased GEMM into hip.geglu -----------------===//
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
// paying for the runtime's scratch fallback.
//
//===----------------------------------------------------------------------===//

#include "gemm_geglu_fusion.hpp"

#include "fusion_utils.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/SmallVector.h"

namespace hip {
namespace fusion_transform {
namespace {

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

void populateGemmGegluFusionPattern(mlir::RewritePatternSet &patterns,
                                    mlir::PatternBenefit benefit) {
  patterns.add<GemmGegluFusion>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
