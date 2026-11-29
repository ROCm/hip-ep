/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- vision_rotary_fusion.cpp - decomposed half-rotated RoPE ------------===//
//
//   Before (Qwen3.8-Flash-Next vision, per block for q and for k):
//     %lo = tensor.extract_slice %x[0, 0, 0] [%S, 16, 36] [1, 1, 1]
//     %hi = tensor.extract_slice %x[0, 0, 36] [%S, 16, 36] [1, 1, 1]
//     %n  = hip.neg(%ctx) ins(%hi) outs(%e0)
//     %r0 = tensor.insert_slice %n into %e1[0, 0, 0] [%S, 16, 36] [1, 1, 1]
//     %rx = tensor.insert_slice %lo into %r0[0, 0, 36] [%S, 16, 36] [1, 1, 1]
//     %F0 = tensor.insert_slice %f into %e2[0, 0] [%S, 36] [1, 1]
//     %F  = tensor.insert_slice %f into %F0[0, 36] [%S, 36] [1, 1]
//     %c  = tensor.expand_shape (hip.cast (hip.cos %F)) -> [%S, 1, 72]
//     %s  = tensor.expand_shape (hip.cast (hip.sin %F)) -> [%S, 1, 72]
//     %y  = hip.add(%ctx) ins(hip.mul(%x, %c), hip.mul(%rx, %s))
//   After:
//     %ch = hip.cast (hip.cos %f) -> [%S, 36];  %sh = hip.cast (hip.sin %f)
//     %r  = hip.rope(%ctx) ins([1, %S, 1152] view of %x, [1, %S, 36] views of
//             %ch / %sh) {interleaved = 0, num_heads = 16,
//             rotary_embedding_dim = 72}
//     %y  = [%S, 16, 72] view of %r
//
// Exactness. hip.rope computes out[d] = x[d] cos[d] - x[d + D/2] sin[d] and
// out[d + D/2] = x[d] sin[d] + x[d + D/2] cos[d] from one cos / sin row of
// D/2 per token; the decomposed form reads a D-wide row whose halves must
// therefore be equal, which holds when both come from one %f inserted twice.
// The rotate-half concatenation has to cover the head dim exactly (two
// half-width slices of %x at offsets 0 and D/2, the negated one first), and
// cos and sin must share that %F.
//
//===----------------------------------------------------------------------===//

#include "vision_rotary_fusion.hpp"

#include "hip/Dialect/IR/HipDialect.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/SmallVector.h"

#include <optional>

namespace hip {
namespace fusion_transform {
namespace {

/// True when `size` spans all of axis `axis` of values with the rows of `x`:
/// a static size equal to the static extent, or a tensor.dim on that axis of
/// one of `rowsLike`.
bool isFullExtent(mlir::OpFoldResult size, mlir::RankedTensorType type,
                  int64_t axis, llvm::ArrayRef<mlir::Value> rowsLike) {
  if (auto attr = mlir::dyn_cast<mlir::Attribute>(size)) {
    auto i = mlir::dyn_cast<mlir::IntegerAttr>(attr);
    return i && !type.isDynamicDim(axis) && i.getInt() == type.getDimSize(axis);
  }
  auto dim = mlir::cast<mlir::Value>(size).getDefiningOp<mlir::tensor::DimOp>();
  if (!dim || dim.getConstantIndex() != axis)
    return false;
  return llvm::is_contained(rowsLike, dim.getSource());
}

/// Offsets 0 except `last` on the last axis, unit strides, full extent on all
/// but the last axis and `width` on it, measured against `type`.
template <typename SliceOp>
bool isLastAxisBand(SliceOp op, mlir::RankedTensorType type, int64_t last,
                    int64_t width, llvm::ArrayRef<mlir::Value> rowsLike) {
  const int64_t rank = type.getRank();
  if (op.getStaticOffsets().size() != static_cast<size_t>(rank))
    return false;
  for (int64_t a = 0; a < rank; ++a) {
    if (op.getStaticOffsets()[a] != (a == rank - 1 ? last : 0) ||
        op.getStaticStrides()[a] != 1)
      return false;
  }
  llvm::SmallVector<mlir::OpFoldResult> sizes = op.getMixedSizes();
  for (int64_t a = 0; a + 1 < rank; ++a)
    if (!isFullExtent(sizes[a], type, a, rowsLike))
      return false;
  auto lastSize = mlir::getConstantIntValue(sizes[rank - 1]);
  return lastSize && *lastSize == width;
}

/// The value inserted at last-axis offset `offset` by a two-slice
/// concatenation `outer(inner(empty))` along the last axis of `type`, with
/// halves of width `half`; null when `concat` is not such a concatenation.
struct HalfConcat {
  mlir::Value low, high; // inserted at offsets 0 and half
};
std::optional<HalfConcat>
matchHalfConcat(mlir::Value concat, mlir::RankedTensorType type, int64_t half,
                llvm::ArrayRef<mlir::Value> rowsLike) {
  auto outer = concat.getDefiningOp<mlir::tensor::InsertSliceOp>();
  if (!outer || outer.getType() != type)
    return std::nullopt;
  auto inner = outer.getDest().getDefiningOp<mlir::tensor::InsertSliceOp>();
  if (!inner || !inner.getDest().getDefiningOp<mlir::tensor::EmptyOp>())
    return std::nullopt;
  llvm::SmallVector<mlir::Value> rows(rowsLike);
  rows.append({outer.getSource(), inner.getSource()});
  HalfConcat out;
  for (mlir::tensor::InsertSliceOp op : {inner, outer}) {
    if (isLastAxisBand(op, type, 0, half, rows))
      out.low = op.getSource();
    else if (isLastAxisBand(op, type, half, half, rows))
      out.high = op.getSource();
  }
  if (!out.low || !out.high)
    return std::nullopt;
  return out;
}

/// `v` = expand_shape(cast?(Trig(%F)), [S,1,D]); returns the trig op and the
/// cast (null when the trig result already is the element type).
template <typename TrigOp> struct TrigTable {
  TrigOp trig;
  mlir::hip::CastOp cast;
};
template <typename TrigOp>
std::optional<TrigTable<TrigOp>> matchTrigTable(mlir::Value v,
                                                mlir::Type elementType) {
  auto expand = v.getDefiningOp<mlir::tensor::ExpandShapeOp>();
  if (!expand)
    return std::nullopt;
  auto resType = mlir::cast<mlir::RankedTensorType>(expand.getType());
  auto srcType = mlir::cast<mlir::RankedTensorType>(expand.getSrc().getType());
  if (resType.getRank() != 3 || srcType.getRank() != 2 ||
      resType.getDimSize(1) != 1 || resType.getElementType() != elementType)
    return std::nullopt;
  llvm::SmallVector<mlir::ReassociationIndices> reassoc =
      expand.getReassociationIndices();
  if (reassoc.size() != 2 || reassoc[0] != mlir::ReassociationIndices{0} ||
      reassoc[1] != mlir::ReassociationIndices{1, 2})
    return std::nullopt;
  TrigTable<TrigOp> out{};
  mlir::Value src = expand.getSrc();
  if (auto cast = src.getDefiningOp<mlir::hip::CastOp>()) {
    out.cast = cast;
    src = cast.getInput();
  }
  out.trig = src.getDefiningOp<TrigOp>();
  if (!out.trig)
    return std::nullopt;
  return out;
}

struct VisionRotaryFusion : public mlir::OpRewritePattern<mlir::hip::AddOp> {
  using OpRewritePattern::OpRewritePattern;

  struct Match {
    mlir::Value x, f;
    TrigTable<mlir::hip::CosOp> cos;
    TrigTable<mlir::hip::SinOp> sin;
  };

  /// direct = mul(x, cos), crossed = mul(rotate_half(x), sin).
  static std::optional<Match> matchTerms(mlir::hip::MulOp direct,
                                         mlir::hip::MulOp crossed) {
    for (int swapDirect = 0; swapDirect < 2; ++swapDirect) {
      mlir::Value x = swapDirect ? direct.getRhs() : direct.getLhs();
      mlir::Value c = swapDirect ? direct.getLhs() : direct.getRhs();
      auto xType = mlir::dyn_cast<mlir::RankedTensorType>(x.getType());
      if (!xType || xType.getRank() != 3 || !xType.getElementType().isF16() ||
          xType.isDynamicDim(1) || xType.isDynamicDim(2) ||
          xType.getDimSize(2) % 2 != 0 ||
          direct->getResult(0).getType() != xType ||
          crossed->getResult(0).getType() != xType)
        continue;
      const int64_t half = xType.getDimSize(2) / 2;
      auto cosT = matchTrigTable<mlir::hip::CosOp>(c, xType.getElementType());
      if (!cosT)
        continue;
      for (int swapCrossed = 0; swapCrossed < 2; ++swapCrossed) {
        mlir::Value rx = swapCrossed ? crossed.getRhs() : crossed.getLhs();
        mlir::Value s = swapCrossed ? crossed.getLhs() : crossed.getRhs();
        auto sinT = matchTrigTable<mlir::hip::SinOp>(s, xType.getElementType());
        if (!sinT || sinT->trig.getX() != cosT->trig.getX() ||
            static_cast<bool>(sinT->cast) != static_cast<bool>(cosT->cast))
          continue;
        auto rot = matchHalfConcat(rx, xType, half, {x});
        if (!rot)
          continue;
        auto neg = rot->low.getDefiningOp<mlir::hip::NegOp>();
        auto lo = rot->high.getDefiningOp<mlir::tensor::ExtractSliceOp>();
        auto hi = neg ? neg.getX().getDefiningOp<mlir::tensor::ExtractSliceOp>()
                      : mlir::tensor::ExtractSliceOp();
        if (!lo || !hi || lo.getSource() != x || hi.getSource() != x)
          continue;
        llvm::SmallVector<mlir::Value> rows = {x, lo, hi, neg->getResult(0)};
        if (!isLastAxisBand(lo, xType, 0, half, rows) ||
            !isLastAxisBand(hi, xType, half, half, rows))
          continue;
        // Both cos and sin read F = concat(f, f).
        mlir::Value fullAngles = cosT->trig.getX();
        auto fType =
            mlir::dyn_cast<mlir::RankedTensorType>(fullAngles.getType());
        if (!fType || fType.getRank() != 2 || fType.getDimSize(1) != 2 * half)
          continue;
        auto angles = matchHalfConcat(fullAngles, fType, half, {});
        if (!angles || angles->low != angles->high)
          continue;
        // hip.rope reads table row s for token s: the table may not be a
        // broadcast single row. Dynamic on both sides is accepted -- the
        // tables are built per token from the same patch positions.
        if (fType.isDynamicDim(0) != xType.isDynamicDim(0) ||
            (!xType.isDynamicDim(0) &&
             fType.getDimSize(0) != xType.getDimSize(0)))
          continue;
        return Match{x, angles->low, *cosT, *sinT};
      }
    }
    return std::nullopt;
  }

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::AddOp add,
                  mlir::PatternRewriter &rewriter) const override {
    // With a dynamic patch count a returned [S,H,D] view of the [1,S,H*D]
    // rope result reports the rope's shape as the graph output's.
    for (mlir::Operation *user : add->getUsers())
      if (user->hasTrait<mlir::OpTrait::ReturnLike>())
        return rewriter.notifyMatchFailure(add, "result is a graph output");
    auto a = add.getLhs().getDefiningOp<mlir::hip::MulOp>();
    auto b = add.getRhs().getDefiningOp<mlir::hip::MulOp>();
    if (!a || !b)
      return rewriter.notifyMatchFailure(add, "operands are not hip.mul");
    std::optional<Match> m = matchTerms(a, b);
    if (!m)
      m = matchTerms(b, a);
    if (!m)
      return rewriter.notifyMatchFailure(add, "not a half-rotated RoPE");

    mlir::Location loc = add.getLoc();
    mlir::Value ctx = add->getOperand(0);
    auto xType = mlir::cast<mlir::RankedTensorType>(m->x.getType());
    auto fType = mlir::cast<mlir::RankedTensorType>(m->f.getType());
    const int64_t heads = xType.getDimSize(1), headDim = xType.getDimSize(2);
    const int64_t half = headDim / 2;

    rewriter.setInsertionPoint(add);
    mlir::OpFoldResult rows =
        xType.isDynamicDim(0)
            ? mlir::OpFoldResult(
                  mlir::tensor::DimOp::create(rewriter, loc, m->x, 0)
                      .getResult())
            : mlir::OpFoldResult(rewriter.getIndexAttr(xType.getDimSize(0)));
    mlir::OpFoldResult angleRows =
        fType.isDynamicDim(0)
            ? mlir::OpFoldResult(
                  mlir::tensor::DimOp::create(rewriter, loc, m->f, 0)
                      .getResult())
            : mlir::OpFoldResult(rewriter.getIndexAttr(fType.getDimSize(0)));
    auto empty = [&](llvm::ArrayRef<mlir::OpFoldResult> sizes,
                     mlir::Type element) {
      return mlir::tensor::EmptyOp::create(rewriter, loc, sizes, element)
          .getResult();
    };

    // Half-width cos / sin rows, cast to the input type like the originals.
    auto table = [&](auto trig, mlir::hip::CastOp cast) -> mlir::Value {
      using Trig = decltype(trig);
      mlir::Value t =
          Trig::create(rewriter, loc, fType, ctx, m->f,
                       empty({angleRows, rewriter.getIndexAttr(half)},
                             fType.getElementType()))
              ->getResult(0);
      if (cast) {
        auto castType = mlir::RankedTensorType::get(fType.getShape(),
                                                    xType.getElementType());
        t = mlir::hip::CastOp::create(
                rewriter, loc, castType, ctx, t,
                empty({angleRows, rewriter.getIndexAttr(half)},
                      xType.getElementType()),
                cast.getToAttr())
                ->getResult(0);
      }
      auto viewType = mlir::RankedTensorType::get(
          {1, fType.getDimSize(0), half}, xType.getElementType());
      return mlir::tensor::ExpandShapeOp::create(
                 rewriter, loc, viewType, t,
                 llvm::ArrayRef<mlir::ReassociationIndices>{{0, 1}, {2}},
                 llvm::ArrayRef<mlir::OpFoldResult>{
                     rewriter.getIndexAttr(1), angleRows,
                     rewriter.getIndexAttr(half)})
          .getResult();
    };
    mlir::Value cosRows = table(m->cos.trig, m->cos.cast);
    mlir::Value sinRows = table(m->sin.trig, m->sin.cast);

    // [S, H, D] -> [1, S, H * D], the 3-D layout hip.rope reads as BSNH.
    const int64_t hidden = heads * headDim;
    auto flatType = mlir::RankedTensorType::get({xType.getDimSize(0), hidden},
                                                xType.getElementType());
    auto bshType = mlir::RankedTensorType::get({1, xType.getDimSize(0), hidden},
                                               xType.getElementType());
    mlir::Value flat = mlir::tensor::CollapseShapeOp::create(
        rewriter, loc, flatType, m->x,
        llvm::ArrayRef<mlir::ReassociationIndices>{{0}, {1, 2}});
    mlir::Value input = mlir::tensor::ExpandShapeOp::create(
        rewriter, loc, bshType, flat,
        llvm::ArrayRef<mlir::ReassociationIndices>{{0, 1}, {2}},
        llvm::ArrayRef<mlir::OpFoldResult>{rewriter.getIndexAttr(1), rows,
                                           rewriter.getIndexAttr(hidden)});
    mlir::Value init =
        empty({rewriter.getIndexAttr(1), rows, rewriter.getIndexAttr(hidden)},
              xType.getElementType());
    auto rope = mlir::hip::RopeOp::create(
        rewriter, loc, ctx, input, /*position_ids=*/mlir::Value(), cosRows,
        sinRows, init, rewriter.getI64IntegerAttr(0),
        rewriter.getI64IntegerAttr(heads), rewriter.getI64IntegerAttr(headDim));
    mlir::Value outFlat = mlir::tensor::CollapseShapeOp::create(
        rewriter, loc, flatType, rope->getResult(0),
        llvm::ArrayRef<mlir::ReassociationIndices>{{0, 1}, {2}});
    mlir::Value out = mlir::tensor::ExpandShapeOp::create(
        rewriter, loc, xType, outFlat,
        llvm::ArrayRef<mlir::ReassociationIndices>{{0}, {1, 2}},
        llvm::ArrayRef<mlir::OpFoldResult>{rows, rewriter.getIndexAttr(heads),
                                           rewriter.getIndexAttr(headDim)});
    rewriter.replaceOp(add, out);
    return mlir::success();
  }
};

} // namespace

void populateVisionRotaryFusionPattern(mlir::RewritePatternSet &patterns,
                                       mlir::PatternBenefit benefit) {
  patterns.add<VisionRotaryFusion>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
