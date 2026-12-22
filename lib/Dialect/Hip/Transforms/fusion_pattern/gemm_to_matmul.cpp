/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- gemm_to_matmul.cpp - hip.gemm to hip.matmul ------------------------===//
//
//   Before:
//     %y = hip.gemm(%ctx) ins(%a, %w, %c : tensor<64x128xT>, tensor<32x128xT>,
//                                          tensor<32xT>)
//                         outs(%e : tensor<64x32xT>) {transB = 1 : i64}
//   After:
//     %y = hip.matmul(%ctx) ins(%a, %w, %c : ...) outs(%e : tensor<64x32xT>)
//                           {transB = 1 : i64}
//
// Type-agnostic: float and quant-typed gemms convert alike. A gemm still fed by
// a DQ keeps hip.gemm for QGemmFusion.pdll; in the pipeline the quant-type
// fold runs first, so only Q/DQ it leaves (per-channel, packed 4-bit) get here.
//===----------------------------------------------------------------------===//

#include "gemm_to_matmul.hpp"

#include "hip/Dialect/Hip/IR/HipGraphDialect.h"
#include "hip/Dialect/IR/HipDialect.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {
namespace {

using namespace mlir;
using namespace mlir::hip;

/// Some input of `gemm` is a DequantizeLinear result.
bool hasDequantizedInput(GemmOp gemm) {
  return llvm::any_of(gemm->getOperands(), [](Value value) {
    return value.getDefiningOp<DequantizeLinearOp>() != nullptr;
  });
}

struct GemmToMatmul : public OpRewritePattern<GemmOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(GemmOp gemm,
                                PatternRewriter &rewriter) const override {
    if (gemm->getNumResults() != 1 || !gemm.getAlpha().isExactlyValue(1.0))
      return failure();
    if (hasDequantizedInput(gemm))
      return rewriter.notifyMatchFailure(gemm, "left to QGemmFusion.pdll");

    // A gemm without a C stays hip.gemm: its matmul would run on the runtime
    // matmul, not wrap_gemm, which is a different kernel and dtype handling.
    Value bias = gemm.getInputC();
    if (!bias)
      return rewriter.notifyMatchFailure(gemm, "no bias");

    // Only a row bias is a matmul bias; beta scales it.
    auto yType = cast<RankedTensorType>(gemm->getResult(0).getType());
    auto cType = cast<RankedTensorType>(bias.getType());
    int64_t n = yType.getShape().back();
    bool rowBias = cType.hasStaticShape() && !ShapedType::isDynamic(n) &&
                   (cType.getRank() == 1 ||
                    (cType.getRank() == 2 && cType.getDimSize(0) == 1)) &&
                   cType.getShape().back() == n;
    if (!rowBias || !gemm.getBeta().isExactlyValue(1.0))
      return rewriter.notifyMatchFailure(gemm, "not a row bias");
    // The [1, N] -> [N] collapse below would leave a per-axis or blocked
    // element type describing the wrong dims.
    if (cType.getRank() == 2 && mlir::hip::isLayoutDependentQuantType(cType))
      return rewriter.notifyMatchFailure(gemm, "C quant type tied to [1, N]");
    if (cType.getRank() == 2)
      bias = tensor::CollapseShapeOp::create(
          rewriter, gemm.getLoc(), bias,
          SmallVector<ReassociationIndices>{{0, 1}});

    auto matmul = MatmulOp::create(
        rewriter, gemm.getLoc(), TypeRange{yType}, gemm.getCtx(),
        gemm.getInputA(), gemm.getInputB(), bias, gemm.getOutput(),
        gemm.getTransAAttr(), gemm.getTransBAttr(), gemm.getQuantTypesAttr());
    rewriter.replaceOp(gemm, matmul->getResults());
    return success();
  }
};

} // namespace

void populateGemmToMatmulPattern(RewritePatternSet &patterns,
                                 PatternBenefit benefit) {
  patterns.add<GemmToMatmul>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
