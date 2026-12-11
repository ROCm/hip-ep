/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- pad_pad_fusion.cpp - two constant hip.pad ops to one ---------------===//
//
// Each hip.pad launches a kernel that writes its whole output, so two in a row
// write the data twice. Exporters emit the pair when a module pads its input
// and the convolution wrapper inside it pads again.
//
// Before:
//   %pads0 = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]>}
//   %p = hip.pad(%ctx) ins(%x, %pads0 : tensor<1x8x4x4xf32>, tensor<8xi64>)
//                      outs(%e0 : tensor<1x8x6x6xf32>)
//        {mode = "constant", static_lower_pads = array<i64: 0, 0, 1, 1>}
//   %pads1 = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 2]>}
//   %y = hip.pad(%ctx) ins(%p, %pads1 : tensor<1x8x6x6xf32>, tensor<8xi64>)
//                      outs(%e1 : tensor<1x8x8x9xf32>)
//        {mode = "constant", static_lower_pads = array<i64: 0, 0, 1, 1>}
// After:
//   %pads = hip.constant {value = dense<[0, 0, 2, 2, 0, 0, 2, 3]>}
//   %y = hip.pad(%ctx) ins(%x, %pads : tensor<1x8x4x4xf32>, tensor<8xi64>)
//                      outs(%e1 : tensor<1x8x8x9xf32>)
//        {mode = "constant", static_lower_pads = array<i64: 0, 0, 2, 2>}
//
// The sum holds only for pads that add: a negative amount crops, and the outer
// pad would then fill what the inner one cropped, where the summed pad keeps
// the data. Only the constant mode qualifies, because reflect, edge and wrap
// read the border of their own input, which the inner pad has moved.
//===----------------------------------------------------------------------===//

#include "pad_pad_fusion.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/IR/HipShapeUtils.h"

#include "mlir/IR/Matchers.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"

using namespace mlir;
using namespace mlir::hip;

namespace {

/// An inline constant: an `arith.constant`, or a `hip.constant` that still
/// holds its payload.
DenseElementsAttr getInlineConstant(Value value) {
  DenseElementsAttr dense;
  if (matchPattern(value, m_Constant(&dense)))
    return dense;
  if (auto carrier = value.getDefiningOp<ConstantOp>())
    return dyn_cast_if_present<DenseElementsAttr>(carrier.getValueAttr());
  return {};
}

bool matchInlineInts(Value value, SmallVectorImpl<int64_t> &out) {
  return parseDenseIntElements(getInlineConstant(value), out,
                               /*expectedRank=*/1);
}

/// The begin and end pad of every data axis.
struct PadAmounts {
  SmallVector<int64_t> begin;
  SmallVector<int64_t> end;
};

/// The amounts of `pad`, from constant `pads` and `axes`, or from
/// `static_lower_pads` and the extents of a static shape. An absent or empty
/// `axes` names every axis. A repeated axis is not resolved: the runtime
/// keeps the pads of its last occurrence only.
std::optional<PadAmounts> getPadAmounts(PadOp pad) {
  auto dataType = dyn_cast<RankedTensorType>(pad.getData().getType());
  auto resultType = dyn_cast<RankedTensorType>(pad->getResult(0).getType());
  if (!dataType || !resultType || dataType.getRank() != resultType.getRank())
    return std::nullopt;
  int64_t rank = dataType.getRank();
  PadAmounts amounts{SmallVector<int64_t>(rank, 0),
                     SmallVector<int64_t>(rank, 0)};

  SmallVector<int64_t> pads;
  if (matchInlineInts(pad.getPads(), pads)) {
    SmallVector<int64_t> axes;
    if (Value axesOperand = pad.getAxes())
      if (!matchInlineInts(axesOperand, axes))
        return std::nullopt;
    if (axes.empty())
      axes.assign(llvm::seq<int64_t>(0, rank).begin(),
                  llvm::seq<int64_t>(0, rank).end());
    if (pads.size() != 2 * axes.size())
      return std::nullopt;
    SmallVector<bool> seen(rank, false);
    for (auto [slot, axis] : llvm::enumerate(axes)) {
      int64_t dim = axis < 0 ? axis + rank : axis;
      if (dim < 0 || dim >= rank || seen[dim])
        return std::nullopt;
      seen[dim] = true;
      amounts.begin[dim] = pads[slot];
      amounts.end[dim] = pads[slot + axes.size()];
    }
    return amounts;
  }

  DenseI64ArrayAttr lowerPads = pad.getStaticLowerPadsAttr();
  if (!lowerPads || lowerPads.size() != rank || !dataType.hasStaticShape() ||
      !resultType.hasStaticShape())
    return std::nullopt;
  for (int64_t dim : llvm::seq<int64_t>(0, rank)) {
    amounts.begin[dim] = lowerPads[dim];
    amounts.end[dim] =
        resultType.getDimSize(dim) - dataType.getDimSize(dim) - lowerPads[dim];
  }
  return amounts;
}

/// The value a constant-mode `pad` fills with, or null when only the runtime
/// knows it. `static_constant_value` is the fill whenever it is present, with
/// or without a `constant_value` operand; a pad with neither fills with zero.
Attribute getFillValue(PadOp pad) {
  Type elementType =
      cast<RankedTensorType>(pad.getData().getType()).getElementType();
  if (Attribute fill = pad.getStaticConstantValueAttr())
    return fill;
  Value operand = pad.getConstantValue();
  if (!operand)
    return Builder(pad.getContext()).getZeroAttr(elementType);
  DenseElementsAttr dense = getInlineConstant(operand);
  if (!dense || dense.getNumElements() != 1 ||
      dense.getElementType() != elementType)
    return {};
  return *dense.value_begin<Attribute>();
}

bool fillWithSameValue(PadOp inner, PadOp outer) {
  // One fill operand is one value only where no static_constant_value
  // replaces it.
  if (inner.getConstantValue() &&
      inner.getConstantValue() == outer.getConstantValue() &&
      !inner.getStaticConstantValueAttr() &&
      !outer.getStaticConstantValueAttr())
    return true;
  Attribute innerFill = getFillValue(inner);
  return innerFill && innerFill == getFillValue(outer);
}

struct MergeConstantPads : public OpRewritePattern<PadOp> {
  MergeConstantPads(MLIRContext *context, PatternBenefit benefit)
      : OpRewritePattern<PadOp>(context, benefit) {}

  LogicalResult matchAndRewrite(PadOp outer,
                                PatternRewriter &rewriter) const override {
    if (outer->getNumResults() != 1)
      return rewriter.notifyMatchFailure(outer, "not in tensor form");
    auto inner = outer.getData().getDefiningOp<PadOp>();
    if (!inner || inner->getNumResults() != 1 || !outer.getData().hasOneUse())
      return rewriter.notifyMatchFailure(outer, "no pad that only it reads");
    if (inner.getCtx() != outer.getCtx())
      return rewriter.notifyMatchFailure(outer, "pads on another context");
    if (inner.getMode() != "constant" || outer.getMode() != "constant")
      return rewriter.notifyMatchFailure(outer, "not constant mode");
    if (!fillWithSameValue(inner, outer))
      return rewriter.notifyMatchFailure(outer, "fill values may differ");

    std::optional<PadAmounts> innerAmounts = getPadAmounts(inner);
    std::optional<PadAmounts> outerAmounts = getPadAmounts(outer);
    if (!innerAmounts || !outerAmounts)
      return rewriter.notifyMatchFailure(outer, "a pad amount is not constant");
    auto isNegative = [](int64_t amount) { return amount < 0; };
    for (const PadAmounts &amounts : {*innerAmounts, *outerAmounts})
      if (llvm::any_of(amounts.begin, isNegative) ||
          llvm::any_of(amounts.end, isNegative))
        return rewriter.notifyMatchFailure(outer, "a pad crops");

    // `pads` in the ONNX layout: every begin, then every end.
    int64_t rank = innerAmounts->begin.size();
    SmallVector<int64_t> begin(rank);
    SmallVector<int64_t> pads(2 * rank);
    for (int64_t dim : llvm::seq<int64_t>(0, rank)) {
      begin[dim] = innerAmounts->begin[dim] + outerAmounts->begin[dim];
      pads[dim] = begin[dim];
      pads[rank + dim] = innerAmounts->end[dim] + outerAmounts->end[dim];
    }

    Location loc = outer.getLoc();
    auto padsType = RankedTensorType::get({2 * rank}, rewriter.getI64Type());
    Value padsValue = ConstantOp::create(
        rewriter, loc, padsType,
        DenseIntElementsAttr::get(padsType, ArrayRef<int64_t>(pads)));

    // As the conversion does, pass the pads from the host only when the fill
    // value does not have to be read back either.
    Value fillOperand = outer.getConstantValue();
    Attribute staticFill = outer.getStaticConstantValueAttr();
    DenseI64ArrayAttr lowerPads;
    if (rank > 0 && (!fillOperand || staticFill))
      lowerPads = rewriter.getDenseI64ArrayAttr(begin);

    auto merged = PadOp::create(
        rewriter, loc, TypeRange{outer->getResult(0).getType()}, outer.getCtx(),
        inner.getData(), padsValue, fillOperand, /*axes=*/Value(),
        outer.getOutput(), rewriter.getStringAttr("constant"), lowerPads,
        lowerPads ? staticFill : Attribute());
    rewriter.replaceOp(outer, merged->getResults());
    rewriter.eraseOp(inner);
    return success();
  }
};

} // namespace

void ::hip::fusion_transform::populatePadPadFusionPattern(
    RewritePatternSet &patterns, PatternBenefit benefit) {
  patterns.add<MergeConstantPads>(patterns.getContext(), benefit);
}
