/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- QMoENextRouter.cpp - Next QMoE's router on the current input -------===//
//
// What the pass does and why is in its Passes.td description; this file holds
// the matcher and the rewrite.
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/Dominance.h>
#include <mlir/IR/IRMapping.h>
#include <mlir/IR/PatternMatch.h>

#include <llvm/ADT/SmallVector.h>

namespace mlir::hip {
#define GEN_PASS_DEF_QMOENEXTROUTERPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

/// The router feeding `qmoe`'s router_probs: a hip.matmul_nbits reading the
/// op's input, the extract_slice taking the router's columns when the matmul
/// is merged with others that read the same input, and the collapse_shape
/// flattening it, each if any.
struct Router {
  MatMulNBitsOp matmul;
  tensor::ExtractSliceOp slice;
  tensor::CollapseShapeOp collapse;
};

/// Whether `slice` takes a static range of the last dimension of its source,
/// all of every other dimension, with unit strides and the same rank. A
/// dynamic size counts as all of a dimension when it is that dimension of the
/// source or of `input`, whose leading dimensions are the source's.
bool isLastDimSlice(tensor::ExtractSliceOp slice, Value input) {
  auto src = dyn_cast<RankedTensorType>(slice.getSource().getType());
  RankedTensorType res = slice.getResultType();
  if (!src || src.getRank() != res.getRank() || src.getRank() == 0)
    return false;
  const int64_t last = src.getRank() - 1;
  for (int64_t d = 0; d <= last; ++d) {
    if (slice.getStaticStrides()[d] != 1)
      return false;
    const int64_t off = slice.getStaticOffsets()[d];
    const int64_t size = slice.getStaticSizes()[d];
    if (d == last) {
      if (ShapedType::isDynamic(off) || ShapedType::isDynamic(size))
        return false;
      continue;
    }
    if (off != 0)
      return false;
    if (!ShapedType::isDynamic(size) && size != src.getDimSize(d))
      return false;
    if (ShapedType::isDynamic(size)) {
      auto sizeValue = dyn_cast<Value>(slice.getMixedSizes()[d]);
      auto dim = sizeValue ? sizeValue.getDefiningOp<tensor::DimOp>()
                           : tensor::DimOp();
      std::optional<int64_t> idx = dim ? dim.getConstantIndex() : std::nullopt;
      if (!dim || idx != d ||
          (dim.getSource() != slice.getSource() && dim.getSource() != input))
        return false;
    }
  }
  return true;
}

std::optional<Router> matchRouter(QMoEOp qmoe) {
  Value probs = qmoe.getRouterProbs();
  auto collapse = probs.getDefiningOp<tensor::CollapseShapeOp>();
  Value logits = collapse ? collapse.getSrc() : probs;
  auto slice = logits.getDefiningOp<tensor::ExtractSliceOp>();
  if (slice) {
    if (!isLastDimSlice(slice, qmoe.getInput()))
      return std::nullopt;
    logits = slice.getSource();
  }
  auto matmul = logits.getDefiningOp<MatMulNBitsOp>();
  if (!matmul || matmul->getNumResults() != 1 ||
      matmul.getA() != qmoe.getInput())
    return std::nullopt;
  return Router{matmul, slice, collapse};
}

/// Whether `qmoe` meets the conditions hip-externalize-constants checks
/// before it offloads a hip.qmoe's expert tables, as far as they are known
/// here, and routes by softmax.
bool mayOffload(QMoEOp qmoe) {
  return qmoe->getNumResults() == 1 && qmoe.getRoutingType() == "softmax" &&
         !qmoe.getFc1ZeroPoints() && !qmoe.getFc2ZeroPoints();
}

/// The offloaded hip.qmoe ops share one slot cache, so they share one expert
/// layout.
bool sameExpertLayout(QMoEOp a, QMoEOp b) {
  auto typeOf = [](Value v) { return v ? v.getType() : Type(); };
  return typeOf(a.getFc1ExpertsWeights()) == typeOf(b.getFc1ExpertsWeights()) &&
         typeOf(a.getFc1Scales()) == typeOf(b.getFc1Scales()) &&
         typeOf(a.getFc1ExpertsBias()) == typeOf(b.getFc1ExpertsBias()) &&
         typeOf(a.getFc2ExpertsWeights()) == typeOf(b.getFc2ExpertsWeights()) &&
         typeOf(a.getFc2Scales()) == typeOf(b.getFc2Scales()) &&
         typeOf(a.getFc2ExpertsBias()) == typeOf(b.getFc2ExpertsBias());
}

/// Clones `next`'s router to read `cur`'s input and feeds the clone to
/// `cur`'s next_router_probs. Returns false, changing nothing, when the
/// router does not match or cannot be computed before `cur`.
bool addNextRouter(QMoEOp cur, QMoEOp next, DominanceInfo &dom, OpBuilder &b) {
  std::optional<Router> router = matchRouter(next);
  Value x = cur.getInput();
  if (!router || x.getType() != next.getInput().getType())
    return false;
  MatMulNBitsOp mm = router->matmul;
  for (OpOperand &operand : mm->getOpOperands()) {
    if (operand.get() == mm.getA() || operand.get() == mm.getOutput())
      continue;
    if (!dom.properlyDominates(operand.get(), cur))
      return false;
  }
  auto outType = dyn_cast<RankedTensorType>(mm.getOutput().getType());
  auto xType = dyn_cast<RankedTensorType>(x.getType());
  if (!outType || !xType || outType.getRank() != xType.getRank())
    return false;

  Location loc = mm.getLoc();
  b.setInsertionPoint(cur);
  SmallVector<Value> dynSizes;
  for (int64_t d = 0; d < outType.getRank(); ++d) {
    if (!outType.isDynamicDim(d))
      continue;
    if (d + 1 == outType.getRank())
      return false;
    dynSizes.push_back(tensor::DimOp::create(b, loc, x, d));
  }
  Value init = tensor::EmptyOp::create(b, loc, outType.getShape(),
                                       outType.getElementType(), dynSizes);
  IRMapping map;
  map.map(mm.getA(), x);
  map.map(mm.getOutput(), init);
  Operation *clone = b.clone(*mm, map);
  clone->setAttr(kQMoEGuessAttrName, b.getUnitAttr());
  Value logits = clone->getResult(0);
  if (tensor::ExtractSliceOp slice = router->slice) {
    const int64_t rank = outType.getRank();
    SmallVector<OpFoldResult> offsets(rank, b.getIndexAttr(0));
    SmallVector<OpFoldResult> sizes;
    SmallVector<OpFoldResult> strides(rank, b.getIndexAttr(1));
    for (int64_t d = 0; d + 1 < rank; ++d) {
      if (outType.isDynamicDim(d))
        sizes.push_back(
            tensor::DimOp::create(b, slice.getLoc(), logits, d).getResult());
      else
        sizes.push_back(b.getIndexAttr(outType.getDimSize(d)));
    }
    offsets.back() = b.getIndexAttr(slice.getStaticOffsets().back());
    sizes.push_back(b.getIndexAttr(slice.getStaticSizes().back()));
    logits =
        tensor::ExtractSliceOp::create(b, slice.getLoc(), slice.getResultType(),
                                       logits, offsets, sizes, strides);
  }
  if (tensor::CollapseShapeOp collapse = router->collapse)
    logits = tensor::CollapseShapeOp::create(
        b, collapse.getLoc(), collapse.getResultType(), logits,
        collapse.getReassociationIndices());
  cur.getNextRouterProbsMutable().assign(logits);
  return true;
}

struct QMoENextRouterPass
    : public impl::QMoENextRouterPassBase<QMoENextRouterPass> {
  void runOnOperation() override {
    SmallVector<QMoEOp> qmoes;
    getOperation().walk([&](QMoEOp qmoe) { qmoes.push_back(qmoe); });
    DominanceInfo dom(getOperation());
    OpBuilder b(&getContext());
    for (size_t i = 0; i + 1 < qmoes.size(); ++i) {
      QMoEOp cur = qmoes[i];
      QMoEOp next = qmoes[i + 1];
      if (cur.getNextRouterProbs() || cur->getBlock() != next->getBlock() ||
          !mayOffload(cur) || !mayOffload(next) || !sameExpertLayout(cur, next))
        continue;
      addNextRouter(cur, next, dom, b);
    }
  }
};

} // namespace
} // namespace mlir::hip
