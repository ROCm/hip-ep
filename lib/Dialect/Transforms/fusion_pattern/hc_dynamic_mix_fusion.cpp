/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- hc_dynamic_mix_fusion.cpp - hyper-connection mix weight chain ------===//
//
//   Before (Qwen3.8-Flash-Next, per layer for attn and for mlp):
//     %d  = hip.matmul_nbits(%ctx) ins(%x, %wd, %sd) {N = 324, K = 10240}
//     %a  = tensor.extract_slice %d[0, 0, 0] [%B, %S, 320] [1, 1, 1]
//     %g  = tensor.extract_slice %d[0, 0, 320] [%B, %S, 4] [1, 1, 1]
//     %m  = hip.mul(%ctx) ins(%a, %c)          %c = hip.constant dense<0.25>
//     %s  = hip.swish(%ctx) ins(%m)            alpha = 1
//     %u  = hip.matmul_nbits(%ctx) ins(%s, %wu, %su) {N = 10240, K = 320}
//     %y  = hip.hyper_connection_pre_mix(%ctx) ins(%x, %u)
//             {gate_layout = "feature", gate_sigmoid = 1, flattened = 1}
//   After:
//     %r:2 = hip.hc_dynamic_mix(%ctx) ins(%x, %wd, %sd, %wu, %su)
//              outs(%y_init, %g_init) {branches = 4, hidden = 2560, mix = 320,
//              block_size = 32, silu_scale = 0.25, reduction_scale = 0.25}
//     %y -> %r#0, %g -> %r#1
//
// Both projections must be symmetric int4 with fp16 scales and no bias, and
// every intermediate must have no other user, so nothing but the two results
// survives the rewrite.
//
//===----------------------------------------------------------------------===//

#include "hc_dynamic_mix_fusion.hpp"

#include "hip/Dialect/IR/HipDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/SmallVector.h"

#include <optional>

namespace hip {
namespace fusion_transform {
namespace {

/// A plain int4 projection: no zero points, group index or bias, fp16 scales.
bool isPlainInt4(mlir::hip::MatMulNBitsOp op) {
  return op && !op.getZeroPoints() && !op.getGIdx() && !op.getBias() &&
         op.getBits() == 4 && op.getScaleElemSize() == 2;
}

/// The f16 value of a rank-0 or single-element hip.constant.
std::optional<float> scalarConstant(mlir::Value v) {
  auto cst = v.getDefiningOp<mlir::hip::ConstantOp>();
  if (!cst || !cst.getValue())
    return std::nullopt;
  auto dense = mlir::dyn_cast<mlir::DenseFPElementsAttr>(*cst.getValue());
  if (!dense || dense.getNumElements() != 1)
    return std::nullopt;
  return (*dense.getValues<llvm::APFloat>().begin()).convertToFloat();
}

/// `slice` takes [lo, lo + width) of the last axis of `src`, every leading
/// axis whole (sizes are tensor.dim of `src` or its static extents).
bool isLastAxisBand(mlir::tensor::ExtractSliceOp slice, mlir::Value src,
                    int64_t lo, int64_t width) {
  if (!slice || slice.getSource() != src)
    return false;
  auto type = mlir::cast<mlir::RankedTensorType>(src.getType());
  const int64_t rank = type.getRank();
  if (slice.getStaticOffsets().size() != static_cast<size_t>(rank))
    return false;
  llvm::SmallVector<mlir::OpFoldResult> sizes = slice.getMixedSizes();
  for (int64_t a = 0; a < rank; ++a) {
    if (slice.getStaticOffsets()[a] != (a == rank - 1 ? lo : 0) ||
        slice.getStaticStrides()[a] != 1)
      return false;
    if (a == rank - 1) {
      auto w = mlir::getConstantIntValue(sizes[a]);
      if (!w || *w != width)
        return false;
      continue;
    }
    if (auto c = mlir::getConstantIntValue(sizes[a])) {
      if (type.isDynamicDim(a) || *c != type.getDimSize(a))
        return false;
      continue;
    }
    auto dim =
        mlir::cast<mlir::Value>(sizes[a]).getDefiningOp<mlir::tensor::DimOp>();
    if (!dim || dim.getSource() != src || dim.getConstantIndex() != a)
      return false;
  }
  return true;
}

/// True when every user of `v` is `user` or a tensor.dim of a leading axis,
/// which the rewrite re-reads from the streams; the dims go to `dims`.
bool onlyUsedBy(mlir::Value v, mlir::Operation *user,
                llvm::SmallVectorImpl<mlir::tensor::DimOp> &dims) {
  const int64_t rank =
      mlir::cast<mlir::RankedTensorType>(v.getType()).getRank();
  bool seen = false;
  for (mlir::Operation *u : v.getUsers()) {
    if (u == user) {
      seen = true;
      continue;
    }
    auto dim = mlir::dyn_cast<mlir::tensor::DimOp>(u);
    std::optional<int64_t> axis = dim ? dim.getConstantIndex() : std::nullopt;
    if (!axis || *axis < 0 || *axis >= rank - 1)
      return false;
    dims.push_back(dim);
  }
  return seen;
}

struct HcDynamicMixFusion
    : public mlir::OpRewritePattern<mlir::hip::HyperConnectionPreMixOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::HyperConnectionPreMixOp pre,
                  mlir::PatternRewriter &rewriter) const override {
    if (pre.getGateSigmoid() != 1 || pre.getGateLayout() != "feature" ||
        pre.getFlattened() != 1)
      return rewriter.notifyMatchFailure(pre, "not a sigmoid feature gate");
    const int64_t branches = pre.getBranches(), hidden = pre.getHidden();
    mlir::Value x = pre.getStreams();
    auto xType = mlir::dyn_cast<mlir::RankedTensorType>(x.getType());
    if (!xType || !xType.getElementType().isF16() || xType.getRank() < 2 ||
        xType.getDimSize(xType.getRank() - 1) != branches * hidden)
      return rewriter.notifyMatchFailure(pre, "streams are not f16 (..., C*H)");

    // Leading-axis dims of the intermediates, rewritten onto the streams.
    llvm::SmallVector<mlir::tensor::DimOp> dims;
    auto up = pre.getPreMix().getDefiningOp<mlir::hip::MatMulNBitsOp>();
    if (!isPlainInt4(up) || up.getN() != branches * hidden ||
        !onlyUsedBy(up->getResult(0), pre, dims))
      return rewriter.notifyMatchFailure(pre,
                                         "gate is not an int4 up projection");
    const int64_t mix = up.getK(), blockSize = up.getBlockSize();
    auto swish = up.getA().getDefiningOp<mlir::hip::SwishOp>();
    if (!swish || swish.getAlpha().convertToDouble() != 1.0 ||
        !onlyUsedBy(swish->getResult(0), up, dims))
      return rewriter.notifyMatchFailure(pre, "up input is not swish");
    auto mul = swish.getInput().getDefiningOp<mlir::hip::MulOp>();
    if (!mul || !onlyUsedBy(mul->getResult(0), swish, dims))
      return rewriter.notifyMatchFailure(pre,
                                         "swish input is not a scaling mul");
    mlir::Value scaled = mul.getLhs();
    std::optional<float> siluScale = scalarConstant(mul.getRhs());
    if (!siluScale) {
      scaled = mul.getRhs();
      siluScale = scalarConstant(mul.getLhs());
    }
    if (!siluScale)
      return rewriter.notifyMatchFailure(pre, "mul scale is not a constant");
    auto act = scaled.getDefiningOp<mlir::tensor::ExtractSliceOp>();
    if (!act || !onlyUsedBy(act.getResult(), mul, dims))
      return rewriter.notifyMatchFailure(pre, "mul input is not a slice");
    mlir::Value d = act.getSource();
    auto down = d.getDefiningOp<mlir::hip::MatMulNBitsOp>();
    if (!isPlainInt4(down) || down.getA() != x ||
        down.getN() != mix + branches || down.getK() != branches * hidden ||
        down.getBlockSize() != blockSize)
      return rewriter.notifyMatchFailure(pre,
                                         "slice is not the down projection");
    if (!isLastAxisBand(act, d, 0, mix))
      return rewriter.notifyMatchFailure(pre, "activation slice is not [:mix]");
    // The down projection may otherwise feed only the gate slice and dims.
    mlir::tensor::ExtractSliceOp gate;
    const int64_t dRank =
        mlir::cast<mlir::RankedTensorType>(d.getType()).getRank();
    for (mlir::Operation *user : d.getUsers()) {
      if (user == act)
        continue;
      if (auto dim = mlir::dyn_cast<mlir::tensor::DimOp>(user)) {
        std::optional<int64_t> axis = dim.getConstantIndex();
        if (!axis || *axis < 0 || *axis >= dRank - 1)
          return rewriter.notifyMatchFailure(pre, "dim of the projected axis");
        dims.push_back(dim);
        continue;
      }
      auto slice = mlir::dyn_cast<mlir::tensor::ExtractSliceOp>(user);
      if (!slice || gate || !isLastAxisBand(slice, d, mix, branches))
        return rewriter.notifyMatchFailure(pre,
                                           "down projection has other users");
      gate = slice;
    }
    if (!gate)
      return rewriter.notifyMatchFailure(pre, "no branch gate slice");
    // The gate may be consumed before the pre-mix, so the fused op takes the
    // down projection's place. The up projection's weights then have to be
    // available there: graph arguments or operand-free constants, moved up.
    for (mlir::Value w : {up.getB(), up.getScales()}) {
      mlir::Operation *def = w.getDefiningOp();
      if (def && (def->getNumOperands() != 0 ||
                  !mlir::isa<mlir::hip::ConstantOp>(def)))
        return rewriter.notifyMatchFailure(pre, "up weights are not constants");
    }

    mlir::Location loc = pre.getLoc();
    for (mlir::Value w : {up.getB(), up.getScales()})
      if (mlir::Operation *def = w.getDefiningOp();
          def && def->getBlock() == down->getBlock() &&
          down->isBeforeInBlock(def))
        rewriter.moveOpBefore(def, down);
    rewriter.setInsertionPoint(down);
    auto initOf = [&](int64_t last) {
      llvm::SmallVector<mlir::OpFoldResult> sizes;
      for (int64_t a = 0; a + 1 < xType.getRank(); ++a)
        sizes.push_back(xType.isDynamicDim(a)
                            ? mlir::OpFoldResult(mlir::tensor::DimOp::create(
                                                     rewriter, loc, x, a)
                                                     .getResult())
                            : mlir::OpFoldResult(
                                  rewriter.getIndexAttr(xType.getDimSize(a))));
      sizes.push_back(rewriter.getIndexAttr(last));
      return mlir::tensor::EmptyOp::create(rewriter, loc, sizes,
                                           xType.getElementType())
          .getResult();
    };
    mlir::Value mixedInit = initOf(hidden);
    mlir::Value gateInit = initOf(branches);
    auto fused = mlir::hip::HcDynamicMixOp::create(
        rewriter, loc, mlir::TypeRange{mixedInit.getType(), gateInit.getType()},
        pre->getOperand(0), x, down.getB(), down.getScales(), up.getB(),
        up.getScales(), mlir::ValueRange{mixedInit, gateInit},
        rewriter.getI64IntegerAttr(branches),
        rewriter.getI64IntegerAttr(hidden), rewriter.getI64IntegerAttr(mix),
        rewriter.getI64IntegerAttr(blockSize),
        rewriter.getF32FloatAttr(*siluScale), pre.getReductionScaleAttr());
    auto castTo = [&](mlir::Value v, mlir::Type t) -> mlir::Value {
      return v.getType() == t
                 ? v
                 : mlir::tensor::CastOp::create(rewriter, loc, t, v)
                       .getResult();
    };
    mlir::Value gateOut = castTo(fused->getResult(1), gate.getType());
    mlir::Value mixedOut =
        castTo(fused->getResult(0), pre.getResult(0).getType());
    rewriter.replaceOp(gate, gateOut);
    rewriter.replaceOp(pre, mixedOut);
    // The intermediates' leading extents are the streams' (both projections
    // keep every axis but the last).
    for (mlir::tensor::DimOp dim : dims) {
      const int64_t axis = *dim.getConstantIndex();
      rewriter.setInsertionPoint(dim);
      if (xType.isDynamicDim(axis))
        rewriter.replaceOpWithNewOp<mlir::tensor::DimOp>(dim, x, axis);
      else
        rewriter.replaceOpWithNewOp<mlir::arith::ConstantIndexOp>(
            dim, xType.getDimSize(axis));
    }
    return mlir::success();
  }
};

} // namespace

void populateHcDynamicMixFusionPattern(mlir::RewritePatternSet &patterns,
                                       mlir::PatternBenefit benefit) {
  patterns.add<HcDynamicMixFusion>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
